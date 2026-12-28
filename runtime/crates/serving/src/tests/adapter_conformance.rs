// =============================================================================
// File: adapter_conformance.rs
// Description: Conformance tests verifying AdapterModelStepExecutor driving prefill
//              and decode across the versioned Plugin C ABI / BackendAdapter.
// =============================================================================

use crate::execute::{
    AdapterModelStepExecutor, AdapterModelStepExecutorOptions, BackendDeclarations, BatchedStep,
    ExecutorFlowRuntime, ModelBinding, ModelStepExecutor, SharedExecutor,
};
use crate::ports::FlowRuntime;
use crate::tests::LargestRemaining;
use std::cell::RefCell;
use std::io::Read;
use std::num::NonZeroUsize;
use std::os::unix::net::UnixStream;
use std::rc::Rc;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tenta_core_types::{PhysicalDeviceId, RequestId};
use tenta_device::concurrency::{BatchMutationCapabilities, ExecutionConcurrencyCapabilities};
use tenta_device::isolation::ExecutionIsolationCapabilities;
use tenta_device::plugin::OriginalSourceParent;
use tenta_device::plugin::api::{
    BackendCreateInfo, BindInfoRepr, ExecuteInfoRepr, ExecuteResultRepr, OptionalApiTable,
    PluginTables, ServingSupportApi,
};
use tenta_device::plugin::bridge::{BridgeClient, WorkerExit, serve};
use tenta_device::plugin::error::RefusalCode;
use tenta_device::plugin::fixture::{self, Behaviour, conforming_tables};
use tenta_device::plugin::hosting::{HostingMode, InProcessAdapter};
use tenta_device::plugin::repr::{
    ArtifactRepr, ContentHashRepr, DeviceHandle, EventHandle, ExecutableHandle, MutSliceRepr,
    ProfileRefRepr, SeatContextRepr, SecurityEnvelope, SliceRepr,
};
use tenta_device::plugin::session::{
    EventRetentionPolicy, ExecutionBufferBinding, ExecutionResourceOwner, ModelCall,
    ModelOperation, TrustedExecutionHost,
};

use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_executor::slot::RequestSlotId;

const SERVING_STEP_OBSERVATIONS: usize = 97;
const EVENTS_PER_SERVING_STEP: usize = 3;
const INITIAL_READINESS_PROBE_EVENTS: usize = 1;
const SERVING_EVENT_RECORD_ALLOWANCE: usize =
    INITIAL_READINESS_PROBE_EVENTS + SERVING_STEP_OBSERVATIONS * EVENTS_PER_SERVING_STEP;

fn serving_event_retention_policy() -> EventRetentionPolicy {
    EventRetentionPolicy::new(
        NonZeroUsize::new(SERVING_EVENT_RECORD_ALLOWANCE)
            .expect("the serving event allowance is nonzero"),
    )
}

fn test_security_envelope() -> SecurityEnvelope {
    SecurityEnvelope {
        security_context: 42,
        tenant: 7,
    }
}

struct ConformingFixture {
    _lock: MutexGuard<'static, ()>,
    host: Option<TrustedExecutionHost>,
    /// The source parent of the fixture's resident model, when it has one: the model port's
    /// operations on that model run under its row.
    source: Option<Rc<OriginalSourceParent<()>>>,
}

impl Drop for ConformingFixture {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl ConformingFixture {
    fn shutdown(&mut self) {
        if let Some(host) = self.host.take() {
            let _ = host.shutdown();
        }
    }

    fn shutdown_checked(&mut self) {
        self.host
            .take()
            .expect("the fixture host is still owned")
            .shutdown()
            .expect("the fixture host shuts down after resource cleanup");
    }

    /// The source parent the fixture's resident model was loaded under.
    fn source(&self) -> &OriginalSourceParent<()> {
        self.source
            .as_ref()
            .expect("the fixture holds a resident model's source parent")
    }

    /// A second front on the same session, for a witness that has to move the backend's own figures
    /// without the executor under test knowing — which is what another process serving the same
    /// card does.
    fn execution(&self) -> tenta_device::plugin::session::ExecutionFront {
        self.host
            .as_ref()
            .expect("the fixture host is still owned")
            .execution()
    }
}

fn create_conforming_adapter_and_handles(
    vocab: u32,
) -> (ConformingFixture, ExecutionResourceOwner) {
    let lock = tenta_device::plugin::fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let host = TrustedExecutionHost::from_owned(
        Box::new(
            InProcessAdapter::new(conforming_tables(), 1).expect("conforming tables are admitted"),
        ),
        1,
        serving_event_retention_policy(),
    )
    .expect("trusted fixture host");
    let execution = host.execution();
    create_handles_for_execution(lock, host, execution, vocab)
}

fn create_handles_for_execution(
    lock: MutexGuard<'static, ()>,
    host: TrustedExecutionHost,
    execution: tenta_device::plugin::session::ExecutionFront,
    vocab: u32,
) -> (ConformingFixture, ExecutionResourceOwner) {
    let fixture = ConformingFixture {
        _lock: lock,
        host: Some(host),
        source: None,
    };

    let sec = test_security_envelope();
    let create_info = BackendCreateInfo {
        struct_size: std::mem::size_of::<BackendCreateInfo>(),
        abi_version: PLUGIN_ABI_VERSION,
        generation: 1,
        security: sec,
    };
    let backend = execution.create(create_info).expect("backend created");

    let device = execution
        .open_device(&backend, 0, sec)
        .expect("device opened");

    let artifact = ArtifactRepr::NULL;
    let executable = execution
        .compile_region(&device, &artifact)
        .expect("executable compiled");

    let profile = ProfileRefRepr::new("decoder", 1, ContentHashRepr::ZERO, ContentHashRepr::ZERO)
        .expect("profile created");
    let bind_info = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: profile,
        carries_exact_requirement: 0,
        security: sec,
        allocations: SliceRepr::empty(),
    };
    let input_bytes = 4096_u64;
    let output_bytes = (vocab as u64) * 4;
    let input_alloc = execution.alloc(&device, input_bytes).expect("input alloc");
    let output_alloc = execution
        .alloc(&device, output_bytes)
        .expect("output alloc");

    let input_binding = ExecutionBufferBinding::new(
        &input_alloc,
        0,
        input_bytes,
        0,
        tenta_device::plugin::repr::ExecutionBufferRepr::ACCESS_READ,
    )
    .expect("input binding");
    let output_binding = ExecutionBufferBinding::new(
        &output_alloc,
        0,
        output_bytes,
        1,
        tenta_device::plugin::repr::ExecutionBufferRepr::ACCESS_WRITE,
    )
    .expect("output binding");
    execution
        .bind(&executable, &bind_info, &[input_binding, output_binding])
        .expect("buffer bindings accepted");

    let resources = ExecutionResourceOwner::new(
        execution,
        backend,
        device,
        executable,
        input_alloc,
        output_alloc,
    )
    .unwrap_or_else(|_| panic!("resource owner constructed"));
    (fixture, resources)
}

fn create_conforming_executor(
    vocab: u32,
) -> (
    ConformingFixture,
    AdapterModelStepExecutor,
    tenta_device::plugin::session::ExecutionFront,
) {
    let (fixture, resources) = create_conforming_adapter_and_handles(vocab);
    let execution = resources.execution().clone();
    let (fixture, executor) = create_executor_for_resources(fixture, resources, vocab);
    (fixture, executor, execution)
}

fn create_executor_for_resources(
    fixture: ConformingFixture,
    resources: ExecutionResourceOwner,
    vocab: u32,
) -> (ConformingFixture, AdapterModelStepExecutor) {
    let options = executor_options(resources, vocab);
    (
        fixture,
        AdapterModelStepExecutor::new(options).expect("executor constructed"),
    )
}

fn executor_options(
    resources: ExecutionResourceOwner,
    vocab: u32,
) -> AdapterModelStepExecutorOptions {
    let recovery = tenta_executor::recovery::AttemptRecoveryCapabilities::declare(
        vec![
            tenta_executor::recovery::AttemptRecoveryOperationCapability::new(
                tenta_executor::recovery::BackendOperationKind::Submit,
                tenta_executor::recovery::AttemptRecoveryLevel::None,
                None,
                None,
            ),
        ],
        tenta_executor::identity::BackendIncarnationId::new(1).expect("an incarnation"),
        tenta_executor::identity::AttemptRecoveryDomainId::new(1).expect("a domain"),
        Vec::new(),
        std::time::Duration::from_secs(1),
    )
    .expect("a recovery declaration");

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

    AdapterModelStepExecutorOptions {
        resources,
        vocabulary: vocab,
        declarations,
        versions: crate::fixture::versions(),
        security: test_security_envelope(),
        attestation_provider: None,
        model: None,
        eos_token: Some(50256),
        model_binding: None,
        prefix_store_budget: None,
        observer: None,
        host_available: None,
    }
}

// ---- ADR-0034 Stage 2: the model-bound executor and the sixteen words -------------------------

/// How many seats the canonical fixture workspace declares. It is the policy's number, not this
/// file's: the output allocation, `validate_slot` and the backend's own seat count are one number.
const FIXTURE_WORKSPACE_SEATS: u32 = 2;

/// A conforming fixture with a sealed model, a workspace and an executor bound to the pair.
///
/// Everything an ADR-0034 Stage 2 witness needs, built once: the output allocation is cut for
/// `seats` rows, the executable is bound over it, and `bind_default` has issued the `bind_model`
/// that tells the backend which model these steps are for.
fn create_model_bound_executor(
    vocab: u32,
) -> (ConformingFixture, AdapterModelStepExecutor, ModelBinding) {
    let (fixture, executor, binding, port, workspace) = create_model_bound_parts(vocab);
    std::mem::forget((port, workspace));
    (fixture, executor, binding)
}

/// [`create_model_bound_executor`], keeping the model port and the workspace front, for a witness
/// that has to take the workspace away from under the executor.
fn create_model_bound_parts(
    vocab: u32,
) -> (
    ConformingFixture,
    AdapterModelStepExecutor,
    ModelBinding,
    tenta_device::plugin::session::ModelPort,
    tenta_device::plugin::session::WorkspaceFront,
) {
    create_model_bound_parts_with(vocab, Behaviour::conforming(), &|_| {})
}

/// [`create_model_bound_parts`] with the fixture misbehaving as `behaviour` says and the executor's
/// options edited by `configure` before it is built.
fn create_model_bound_parts_with(
    vocab: u32,
    behaviour: Behaviour,
    configure: &dyn Fn(&mut AdapterModelStepExecutorOptions),
) -> (
    ConformingFixture,
    AdapterModelStepExecutor,
    ModelBinding,
    tenta_device::plugin::session::ModelPort,
    tenta_device::plugin::session::WorkspaceFront,
) {
    create_model_bound_parts_with_tables(vocab, behaviour, conforming_tables(), configure)
}

/// [`create_model_bound_parts_with`], with the plugin's own tables replaced by `tables`.
///
/// The seam a witness uses to bind an executor to a backend that never declares a group at all
/// (`serving_support` absent, say), rather than one that declares the group and misbehaves inside
/// it — which is what [`Behaviour`] is for.
fn create_model_bound_parts_with_tables(
    vocab: u32,
    behaviour: Behaviour,
    tables: PluginTables,
    configure: &dyn Fn(&mut AdapterModelStepExecutorOptions),
) -> (
    ConformingFixture,
    AdapterModelStepExecutor,
    ModelBinding,
    tenta_device::plugin::session::ModelPort,
    tenta_device::plugin::session::WorkspaceFront,
) {
    create_model_bound_parts_seated(vocab, behaviour, tables, FIXTURE_WORKSPACE_SEATS, configure)
}

/// [`create_model_bound_executor`] over a workspace of `seats` seats.
fn create_model_bound_executor_with_seats(
    vocab: u32,
    seats: u32,
) -> (ConformingFixture, AdapterModelStepExecutor, ModelBinding) {
    let (fixture, executor, binding, port, workspace) = create_model_bound_parts_seated(
        vocab,
        Behaviour::conforming(),
        conforming_tables(),
        seats,
        &|_| {},
    );
    std::mem::forget((port, workspace));
    (fixture, executor, binding)
}

/// [`create_model_bound_parts_with_tables`] over a workspace of `seats` seats.
fn create_model_bound_parts_seated(
    vocab: u32,
    behaviour: Behaviour,
    tables: PluginTables,
    seats: u32,
    configure: &dyn Fn(&mut AdapterModelStepExecutorOptions),
) -> (
    ConformingFixture,
    AdapterModelStepExecutor,
    ModelBinding,
    tenta_device::plugin::session::ModelPort,
    tenta_device::plugin::session::WorkspaceFront,
) {
    let lock = tenta_device::plugin::fixture::behaviour_lock();
    fixture::configure(behaviour);
    let host = TrustedExecutionHost::from_owned(
        Box::new(InProcessAdapter::new(tables, 1).expect("tables are admitted")),
        1,
        serving_event_retention_policy(),
    )
    .expect("trusted fixture host");
    let port = host.model_port();
    let resident =
        seat_resident_model_configured(&host.execution(), &port, vocab, seats, configure);
    // The fronts are kept alive for the life of the fixture: dropping a `ModelFront` retires the
    // typed child, and the handles in the binding must keep naming something the adapter holds.
    let ResidentModel {
        executor,
        binding,
        load,
        workspace,
        model,
        source,
        row: _,
    } = resident;
    std::mem::forget((load, model));
    let fixture = ConformingFixture {
        _lock: lock,
        host: Some(host),
        source: Some(source),
    };
    (fixture, executor, binding, port, workspace)
}

/// One resident model and the serving executor bound to it, with the typed model fronts that name
/// it, so a witness can release it in the order the session requires.
struct ResidentModel {
    executor: AdapterModelStepExecutor,
    binding: ModelBinding,
    load: tenta_device::plugin::session::ModelLoadFront,
    workspace: tenta_device::plugin::session::WorkspaceFront,
    model: tenta_device::plugin::session::ModelFront,
    /// The source parent the model was loaded under, shared by every model of the session.
    source: Rc<OriginalSourceParent<()>>,
    /// The parent's row the model was loaded under, on the model's own device.
    row: usize,
}

/// **Seals one model and builds the serving executor bound to it, over its own resource bundle.**
///
/// Its own backend, its own device, the model sealed on that device, and an executable and two
/// allocations on it: ADR-0026's bundle, every parent in it exactly once. Two of them over one
/// host are two resident models in one process, each with its own executor
/// ([`two_resident_models`]). The workspace has `seats` seats: the canonical policy with its seat
/// count replaced, an output allocation cut for that many rows and an executor declaring them.
fn seat_resident_model_with_seats(
    execution: &tenta_device::plugin::session::ExecutionFront,
    port: &tenta_device::plugin::session::ModelPort,
    vocab: u32,
    seats: u32,
) -> ResidentModel {
    seat_resident_model_configured(execution, port, vocab, seats, &|_| {})
}

/// [`seat_resident_model_with_seats`], with the executor's options edited by `configure` after the
/// binding and the seats are set and before the executor is built.
fn seat_resident_model_configured(
    execution: &tenta_device::plugin::session::ExecutionFront,
    port: &tenta_device::plugin::session::ModelPort,
    vocab: u32,
    seats: u32,
    configure: &dyn Fn(&mut AdapterModelStepExecutorOptions),
) -> ResidentModel {
    let (backend, device) = open_model_device(execution);
    // One row on this device, for the one model load.
    let source = publish_model_source(execution, port, &[&device]);
    seat_resident_model_on(
        execution,
        port,
        (backend, device),
        (&source, 0),
        vocab,
        seats,
        configure,
    )
}

/// The backend and the device one resident model is sealed on, opened through `execution`.
fn open_model_device(
    execution: &tenta_device::plugin::session::ExecutionFront,
) -> (
    tenta_device::plugin::session::BackendFront,
    tenta_device::plugin::session::DeviceFront,
) {
    let sec = test_security_envelope();
    let backend = execution
        .create(BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: 1,
            security: sec,
        })
        .expect("backend created");
    let device = execution
        .open_device(&backend, 0, sec)
        .expect("device opened");
    (backend, device)
}

/// The session's one source parent, with one row per device in `devices`, in that order.
///
/// An in-process session installs the source endpoint on each device; a worker-hosted one does
/// not, because the worker side of the installation is not built.
fn publish_model_source(
    execution: &tenta_device::plugin::session::ExecutionFront,
    port: &tenta_device::plugin::session::ModelPort,
    devices: &[&tenta_device::plugin::session::DeviceFront],
) -> Rc<OriginalSourceParent<()>> {
    let install = execution.hosting() == HostingMode::InProcess;
    Rc::new(fixture::published_source_parent(port, devices, install))
}

/// [`seat_resident_model_configured`] on an opened backend and device, loading the model under a
/// row of a source parent, which must be that device's row.
fn seat_resident_model_on(
    execution: &tenta_device::plugin::session::ExecutionFront,
    port: &tenta_device::plugin::session::ModelPort,
    (backend, device): (
        tenta_device::plugin::session::BackendFront,
        tenta_device::plugin::session::DeviceFront,
    ),
    (source, row): (&Rc<OriginalSourceParent<()>>, usize),
    vocab: u32,
    seats: u32,
    configure: &dyn Fn(&mut AdapterModelStepExecutorOptions),
) -> ResidentModel {
    let execution = execution.clone();
    let sec = test_security_envelope();
    let loan = source
        .issue(row)
        .expect("a source loan for the model's row");
    let current = loan.current().expect("the current source operation");

    let manifest = fixture::canonical_fixture_manifest();
    let artifact_hash = fixture::canonical_fixture_hash(&manifest);
    let snapshot = fixture::canonical_fixture_snapshot();
    let mut policy = fixture::canonical_fixture_policy();
    policy.seats = seats;

    let pair = match port
        .try_begin_call(ModelOperation::BeginModelLoad)
        .expect("the model port admits a begin")
    {
        ModelCall::BeginModelLoad(call) => {
            let mut prepared = call
                .prepare(
                    &current,
                    sec,
                    &device,
                    &manifest,
                    artifact_hash,
                    &snapshot,
                    &policy,
                )
                .expect("the begin is prepared");
            prepared
                .check_authenticated_owner()
                .expect("the retained owner is this envelope");
            prepared
                .dispatch()
                .settle_with(|result| result.expect("the model load began"))
        }
        other => panic!("the port answered {:?}", other.operation()),
    };
    let (load, workspace) = pair.split();

    let payload = fixture::canonical_fixture_payload();
    let chunk_hash = fixture::canonical_fixture_chunk_hash(&payload);
    match port
        .try_begin_call(ModelOperation::WriteModelChunk)
        .expect("the model port admits a write")
    {
        ModelCall::WriteModelChunk(call) => {
            let mut prepared = call
                .prepare(&current, sec, &load, 0, 0, &payload, chunk_hash)
                .expect("the write is prepared");
            prepared
                .check_authenticated_owner()
                .expect("the retained owner is this envelope");
            prepared
                .dispatch()
                .settle_with(|result| result.expect("the chunk was written"));
        }
        other => panic!("the port answered {:?}", other.operation()),
    }

    let model = match port
        .try_begin_call(ModelOperation::SealModel)
        .expect("the model port admits a seal")
    {
        ModelCall::SealModel(call) => {
            let mut prepared = call
                .prepare(&current, sec, &load, &workspace)
                .expect("the seal is prepared");
            prepared
                .check_authenticated_owner()
                .expect("the retained owner is this envelope");
            prepared
                .dispatch()
                .settle_with(|result| result.expect("the model sealed"))
        }
        other => panic!("the port answered {:?}", other.operation()),
    };
    loan.settle()
        .unwrap_or_else(|_| panic!("the source loan settles after the seal"));

    let binding = ModelBinding {
        model: model.handle(),
        workspace: workspace.handle(),
        device_incarnation: model.retained_owner().device_incarnation(),
    };

    let artifact = ArtifactRepr::NULL;
    let executable = execution
        .compile_region(&device, &artifact)
        .expect("executable compiled");
    let input_bytes = 4096_u64;
    let output_bytes = u64::from(vocab) * 4 * u64::from(seats);
    let input_alloc = execution.alloc(&device, input_bytes).expect("input alloc");
    let output_alloc = execution
        .alloc(&device, output_bytes)
        .expect("output alloc");
    let profile = ProfileRefRepr::new("decoder", 1, ContentHashRepr::ZERO, ContentHashRepr::ZERO)
        .expect("profile created");
    let bind_info = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: profile,
        carries_exact_requirement: 0,
        security: sec,
        allocations: SliceRepr::empty(),
    };
    let input_binding = ExecutionBufferBinding::new(
        &input_alloc,
        0,
        input_bytes,
        0,
        tenta_device::plugin::repr::ExecutionBufferRepr::ACCESS_READ,
    )
    .expect("input binding");
    let output_binding = ExecutionBufferBinding::new(
        &output_alloc,
        0,
        output_bytes,
        1,
        tenta_device::plugin::repr::ExecutionBufferRepr::ACCESS_WRITE,
    )
    .expect("output binding");
    execution
        .bind(&executable, &bind_info, &[input_binding, output_binding])
        .expect("buffer bindings accepted");
    let resources = ExecutionResourceOwner::new(
        execution,
        backend,
        device,
        executable,
        input_alloc,
        output_alloc,
    )
    .unwrap_or_else(|_| panic!("resource owner constructed"));

    let mut options = executor_options(resources, vocab);
    options.model_binding = Some(binding);
    options.declarations.concurrency.request_slots = 1..=seats;
    // Several seats, so a request may join a batch another is running: the declaration the
    // concurrent driver asks of any executor that seats more than one request.
    options.declarations.batch_mutation.active_mask = true;
    configure(&mut options);
    let mut executor = AdapterModelStepExecutor::new(options).expect("executor constructed");
    executor
        .bind_default()
        .expect("the executable binds and names its model");
    ResidentModel {
        executor,
        binding,
        load,
        workspace,
        model,
        source: Rc::clone(source),
        row,
    }
}

/// Releases the workspace a bound executor names, through the typed model port, under a fresh
/// loan on the row its model was loaded under.
fn release_bound_workspace(
    port: &tenta_device::plugin::session::ModelPort,
    source: &OriginalSourceParent<()>,
    row: usize,
    workspace: &tenta_device::plugin::session::WorkspaceFront,
) {
    let ((), settled) = source
        .with_operation(row, |current| {
            match port
                .try_begin_call(ModelOperation::ReleaseWorkspace)
                .expect("the model port admits a release")
            {
                ModelCall::ReleaseWorkspace(call) => {
                    let mut prepared = call
                        .prepare(current, test_security_envelope(), workspace)
                        .expect("the release is prepared");
                    prepared
                        .check_authenticated_owner()
                        .expect("the retained owner is this envelope");
                    prepared
                        .dispatch()
                        .settle_with(|result| result.expect("the workspace was released"));
                }
                other => panic!("the port answered {:?}", other.operation()),
            }
        })
        .expect("a source loan for the model's row");
    settled.expect("the source loan settles after the release");
}

/// The bit patterns of a row, for a comparison that must not be `f32` equality: a fixture row is an
/// arbitrary bit pattern and `assert_eq` on `f32` fails on a NaN even when the bytes are exact.
fn bits_of(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

/// The row the conforming fixture prepares for one batched step, as bytes.
fn expected_row(vocab: u32, slot: u32, token: u32, position: u64) -> Vec<f32> {
    let row_bytes = (vocab as usize) * 4;
    let bytes: Vec<u8> = (0..row_bytes)
        .map(|index| fixture::batched_row_byte(slot, token, position, index))
        .collect();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| {
            let mut value = [0_u8; 4];
            value.copy_from_slice(word);
            f32::from_le_bytes(value)
        })
        .collect()
}

/// **A figure of the workspace is asked of a seat that was acquired** (ADR-0067 step 4). Under a
/// seat lifecycle a seat nobody acquired is one a backend may have no state for, so the pool, the
/// snapshot store, the precision plan and the ledger are read through an anchor seat the executor
/// acquires on first use; the driver's first `acquire_seat` is that seat (it is idle, nothing is
/// wasted), and retiring it hands it back to the anchor, never to the backend.
///
/// **Mutation caught.** A workspace read naming seat zero without acquiring it (the supply would
/// stay full); the anchor counted as lost to the driver (the supply would fall by one); the
/// anchor retired at the backend (the supply would climb back and the next figure would name a
/// seat nobody holds).
#[test]
fn a_workspace_figure_is_asked_of_an_acquired_anchor_seat_the_driver_takes_first() {
    let (_fixture, mut executor, _binding) = create_model_bound_executor_with_seats(8, 8);
    assert!(executor.seat_lifecycle(), "the fixture declares group 38");
    let supply = |executor: &AdapterModelStepExecutor| {
        executor
            .seat_supply()
            .expect("the supply is answered")
            .free_seats
    };
    assert_eq!(supply(&executor), 8);
    assert_eq!(
        executor.pool_blocks(),
        Some(fixture::FIXTURE_POOL_BLOCKS as usize),
        "the pool reads before any request acquired a seat"
    );
    assert_eq!(
        fixture::acquired_seat_count(),
        1,
        "the read acquired one seat to name"
    );
    assert_eq!(
        supply(&executor),
        8,
        "the idle anchor still counts as free for the driver"
    );
    let first = executor.acquire_seat().expect("the driver's first seat");
    assert_eq!(
        first,
        RequestSlotId::new(0),
        "it is the anchor, nothing new is taken"
    );
    assert_eq!(fixture::acquired_seat_count(), 1);
    let second = executor.acquire_seat().expect("the second seat");
    assert_eq!(second, RequestSlotId::new(1));
    assert_eq!(supply(&executor), 6);
    executor
        .retire_seat(first)
        .expect("the anchor goes back to the executor");
    assert_eq!(
        fixture::acquired_seat_count(),
        2,
        "the backend still holds the anchor"
    );
    assert_eq!(supply(&executor), 7);
    assert!(
        executor.pool_blocks().is_some(),
        "and the figures are still readable"
    );
    executor
        .retire_seat(second)
        .expect("the second seat goes back");
    assert_eq!(fixture::acquired_seat_count(), 1);
    assert_eq!(supply(&executor), 8);
}

/// **Every figure comes off the ABI, per slot, and none is answered from before the first read.**
///
/// The capacity and the placement report come back in one call. `held_blocks` is the named slot's:
/// it was the last-read slot's pair whatever slot was asked, so two seats holding different blocks
/// read the same number. And the workspace-wide figures are asked for when nothing is kept, so the
/// pool reads as a pool before the first reservation rather than as "no pool".
///
/// **Mutation caught.** `held_blocks` answering the kept pair's figure instead of the slot's; the
/// workspace figures answering `None` when nothing is kept; `prefix_bytes` pricing a count that is
/// not a whole number of blocks.
#[test]
fn a_bound_executor_reads_its_seat_and_pool_figures_off_the_abi() {
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    let first = RequestSlotId::new(0);
    let second = RequestSlotId::new(1);

    // Before anything was reserved, the pool is still the pool.
    assert_eq!(
        executor.pool_blocks(),
        Some(fixture::FIXTURE_POOL_BLOCKS as usize),
        "the first read of the pool is a read and not \"no pool\""
    );
    assert_eq!(
        executor.parked_prefix_bytes(),
        fixture::FIXTURE_WIDEST_PARKED_PREFIX_BYTES as usize
    );

    assert_eq!(
        executor.reserve_seat(first, 64).expect("seat 0 reserved"),
        None,
        "a reservation the pool can hold answers no shortfall"
    );
    assert_eq!(
        executor.reserve_seat(second, 32).expect("seat 1 reserved"),
        None
    );
    let capacity = executor.seat_capacity().expect("a capacity");
    assert_eq!(capacity.pool_blocks, fixture::FIXTURE_POOL_BLOCKS);
    assert_eq!(
        capacity.minimum_prefill_chunk,
        fixture::FIXTURE_MINIMUM_PREFILL_CHUNK
    );
    assert_eq!(
        executor.minimum_prefill_chunk(),
        fixture::FIXTURE_MINIMUM_PREFILL_CHUNK as usize
    );
    // Each seat answers its own blocks, asked in either order.
    assert_eq!(executor.held_blocks(second), 2, "seat 1 holds 32 positions");
    assert_eq!(executor.held_blocks(first), 4, "seat 0 holds 64 positions");
    assert_eq!(executor.held_blocks(second), 2, "and seat 1 still its own");
    // A prefix is a whole number of blocks, and nothing else is priced.
    assert_eq!(
        executor.prefix_bytes(3),
        0,
        "three positions are not a block"
    );
    assert_eq!(
        executor.prefix_bytes(32),
        2 * fixture::FIXTURE_PREFIX_BYTES_PER_BLOCK as usize
    );
    assert_eq!(
        executor.parked_prefix_capacity(),
        fixture::FIXTURE_PARKED_PREFIX_CAPACITY as usize
    );

    // The placement report is the operator's line, and every field of it crossed.
    let placement = executor.placement_report().expect("a placement");
    assert_eq!(placement.blocks, fixture::FIXTURE_POOL_BLOCKS);
    assert_eq!(
        placement.free,
        fixture::FIXTURE_POOL_BLOCKS - 6,
        "the free count is read after both reservations"
    );
    assert_eq!(placement.fitted_present, 1);
    assert_eq!(placement.card_free_present, 1);
    assert_eq!(placement.asked_kind, 1, "the policy asked for positions");
    assert_eq!(placement.asked_value, 7);

    // A truncation gives one seat's blocks back and leaves the other's alone.
    executor
        .truncate_seat(first, 0)
        .expect("the seat truncated");
    assert_eq!(executor.held_blocks(first), 0);
    assert_eq!(executor.held_blocks(second), 2);

    // And a reservation the pool cannot hold answers the shortfall rather than refusing.
    let shortfall = executor
        .reserve_seat(
            first,
            (fixture::FIXTURE_POOL_BLOCKS * fixture::FIXTURE_BLOCK_POSITIONS * 4) as usize,
        )
        .expect("the reservation answered");
    let (wanted, available) = shortfall.expect("a shortfall, not a promise");
    assert!(wanted > available, "{wanted} is not more than {available}");
    fixture.shutdown();
}

/// **The seven prefix operations, over the ABI, on the seat the caller named.**
///
/// Slot 1 and not slot 0, so an executor or a transport that drops the slot lands on seat 0 and
/// the witness sees it: the fixture parks bytes keyed on the seat it captured, and an unpark or a
/// restore grows the seat it wrote into. The miss/refusal split is preserved: a handle the store
/// does not hold is a miss and not an error.
///
/// **Mutation caught.** Any of `park_prefix`, `unpark_prefix`, `restore_prefix_bytes` naming slot 0
/// rather than the caller's slot; `read_parked_prefix` sizing its destination to anything but the
/// prefix, or returning a copy cut to another length.
#[test]
fn a_bound_executor_parks_unparks_reads_admits_restores_and_grafts_a_prefix() {
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    let first = RequestSlotId::new(0);
    let second = RequestSlotId::new(1);
    let positions = 2 * fixture::FIXTURE_BLOCK_POSITIONS as usize;
    let expected_bytes = fixture::parked_prefix_bytes(1, positions as u64);
    assert_ne!(
        expected_bytes,
        fixture::parked_prefix_bytes(0, positions as u64),
        "the witness depends on the two seats' bytes differing"
    );

    assert_eq!(
        executor
            .unpark_prefix(second, 77)
            .expect("a miss, not an error"),
        None
    );
    assert!(!executor.drop_parked_prefix(77).expect("a drop"));
    assert_eq!(
        executor
            .read_parked_prefix(77, positions)
            .expect("a miss, not an error"),
        None
    );

    assert!(
        executor
            .park_prefix(second, positions, 77)
            .expect("the park answered"),
        "the store had room"
    );
    let (read_positions, bytes) = executor
        .read_parked_prefix(77, positions)
        .expect("the read answered")
        .expect("the store holds it");
    assert_eq!(read_positions, positions);
    assert_eq!(
        bytes, expected_bytes,
        "the park captured seat 1, not seat 0"
    );
    // A record that disagrees with the store is refused by name, never cut or padded: a record
    // naming more than the store holds sizes a destination the store's bytes fit, and the answer is
    // still refused because the counts differ; one naming fewer is refused by the store itself.
    for record in [3, 1] {
        assert!(
            executor
                .read_parked_prefix(77, record * fixture::FIXTURE_BLOCK_POSITIONS as usize)
                .is_err(),
            "a read naming {record} blocks against a store holding 2 was answered"
        );
    }

    assert_eq!(executor.held_blocks(first), 0);
    assert_eq!(executor.held_blocks(second), 0);
    assert_eq!(
        executor.unpark_prefix(second, 77).expect("an unpark"),
        Some(positions)
    );
    assert_eq!(
        executor.held_blocks(second),
        2,
        "the unpark wrote into seat 1"
    );
    assert_eq!(executor.held_blocks(first), 0, "and not into seat 0");

    assert!(
        executor
            .admit_parked_prefix(78, positions, &bytes)
            .expect("the admission answered")
    );
    executor.truncate_seat(second, 0).expect("seat 1 emptied");
    assert!(
        executor
            .restore_prefix_bytes(second, positions, &bytes)
            .expect("the restore answered")
    );
    assert_eq!(
        executor.held_blocks(second),
        2,
        "the restore wrote into seat 1"
    );
    assert_eq!(executor.held_blocks(first), 0, "and not into seat 0");
    assert!(
        executor
            .graft_prefix_bytes(second, 32, 0, positions, &bytes)
            .expect("the graft answered")
    );
    assert_eq!(
        executor.held_blocks(second),
        4,
        "the graft wrote into seat 1"
    );
    assert_eq!(executor.held_blocks(first), 0, "and not into seat 0");
    assert!(executor.drop_parked_prefix(77).expect("a drop"));
    assert!(
        !executor.drop_parked_prefix(77).expect("a drop"),
        "it is gone now"
    );
    fixture.shutdown();
}

/// **A bound executor's single steps run on the request's seat.**
///
/// A decode goes through the ADR-0038 word, which names the seat in the step it carries, and the
/// conforming fixture folds that seat into the row — so the row a decode on slot 1 answers is slot
/// 1's, and slot 0's is a different row. A prefill still takes the older road, where the seat
/// crosses in the payload's own framing, and both halves are checked here.
///
/// **Mutation caught.** `decode` naming another slot in its step; `payload_for` writing the plain
/// framing, or the seat framing with slot 0, for a bound executor's prefill; `seat_step_payload`
/// dropping the seat word.
#[test]
fn a_bound_executor_names_the_seat_of_every_step() {
    let vocab = 32_u32;
    let row_bytes = (vocab as usize) * 4;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(vocab);
    let second = RequestSlotId::new(1);

    let row = executor.decode(second, 5, 3).expect("a decode on seat 1");
    let bits: Vec<u32> = row.iter().map(|value| value.to_bits()).collect();
    assert_eq!(
        bits,
        bits_of(&expected_row(vocab, 1, 5, 3)),
        "the decode named seat 1"
    );
    assert_ne!(
        bits,
        bits_of(&expected_row(vocab, 0, 5, 3)),
        "a step naming seat 0 answers another row"
    );
    // The older road's framing is what a prefill still uses, and it carries the seat in its own
    // header; the word offsets are pinned here because nothing else pins them.
    let on_seat_one = crate::execute::seat_step_payload(&[5], 3, second);
    assert_eq!(&on_seat_one[..4], b"TFS2");
    assert_eq!(
        on_seat_one.len(),
        crate::execute::STEP_PAYLOAD_SEAT_HEADER_BYTES + 4
    );
    assert_eq!(&on_seat_one[16..20], &1_u32.to_le_bytes(), "the seat word");
    assert_eq!(&on_seat_one[20..24], &[0; 4], "the reserved word");

    let prefill = executor
        .prefill(second, &[10, 20, 30], 7, true)
        .expect("a prefill on seat 1")
        .expect("a row");
    let bits: Vec<u32> = prefill.iter().map(|value| value.to_bits()).collect();
    assert_eq!(
        bits,
        expected_row_bits(
            &crate::execute::seat_step_payload(&[10, 20, 30], 7, second),
            row_bytes
        ),
        "the prefill's payload named seat 1"
    );
    fixture.shutdown();
}

#[test]
fn a_batched_decode_pairs_each_row_to_the_step_it_was_computed_for() {
    // The presence bytes are in submitted order, the count equals the ones, and the row a `decode`
    // takes is the one computed for its exact triple.
    let vocab = 8_u32;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(vocab);
    let first = RequestSlotId::new(0);
    let second = RequestSlotId::new(1);
    executor.reserve_seat(first, 64).expect("seat 0 reserved");

    let steps = [
        crate::execute::BatchedStep {
            slot: first,
            token: 11,
            position: 5,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: 22,
            position: 9,
        },
    ];
    assert_eq!(
        executor
            .decode_batched(&steps)
            .expect("the batch dispatched"),
        2
    );
    // Each row is the one its own triple produces, and not the other's.
    assert_eq!(
        executor.decode(first, 11, 5).expect("seat 0 row"),
        expected_row(vocab, 0, 11, 5)
    );
    assert_eq!(
        executor.decode(second, 22, 9).expect("seat 1 row"),
        expected_row(vocab, 1, 22, 9)
    );

    // A genuine subset: the absent token asks the fixture to prepare no row for that step, so the
    // count is one and the row belongs to the step that was present.
    let mixed = [
        crate::execute::BatchedStep {
            slot: first,
            token: fixture::FIXTURE_ABSENT_STEP_TOKEN,
            position: 6,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: 33,
            position: 10,
        },
    ];
    assert_eq!(
        executor
            .decode_batched(&mixed)
            .expect("the batch dispatched"),
        1
    );
    assert_eq!(
        executor.decode(second, 33, 10).expect("seat 1 row"),
        expected_row(vocab, 1, 33, 10),
        "the single row was paired to the step that was present, not to the first step"
    );

    // A row is taken only by the step it was computed for: a decode naming another position runs
    // the ordinary dispatch and does not answer with the prepared row. Two steps wide, because a
    // batch narrower than `BATCHED_DECODE_FLOOR` is not dispatched at all (ADR-0034 Stage 3, S4).
    let again = [
        crate::execute::BatchedStep {
            slot: first,
            token: 44,
            position: 7,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: fixture::FIXTURE_ABSENT_STEP_TOKEN,
            position: 11,
        },
    ];
    assert_eq!(
        executor
            .decode_batched(&again)
            .expect("the batch dispatched"),
        1
    );
    let mismatched = executor.decode(first, 44, 8).expect("an ordinary dispatch");
    assert_ne!(
        mismatched,
        expected_row(vocab, 0, 44, 7),
        "a row computed for another position was handed out"
    );
    fixture.shutdown();
}

/// **`decode_batched` reads a batch's rows back at the same offset `bind_default` bound the output
/// buffer at — one number, not two independently assumed zeros.**
///
/// `output_offset` is set from the exact local `bind_default` passes to `ExecutionBufferBinding`,
/// so the two cannot drift apart the way a call site that reads `self.output_allocation()` at a
/// literal `0` and a bind that used a different offset could. This is the read side of that
/// agreement: after `bind_default`, the offset the executor will read batched rows back at is the
/// one it just told the backend to write them at.
///
/// **Mutation.** Hard-coding `decode_batched`'s `copy_to_host` offset back to a literal `0` while
/// `bind_default` binds at a nonzero offset would read the wrong bytes silently; this test pins the
/// single field both sides now share, so a future nonzero bind cannot reintroduce that drift.
#[test]
fn decode_batched_reads_at_the_offset_bind_default_bound() {
    let (mut fixture, executor, _binding) = create_model_bound_executor(8);
    assert_eq!(
        executor.output_offset(),
        0,
        "bind_default's own offset was not carried into the field decode_batched reads"
    );
    fixture.shutdown();
}

/// The token [`crate::tests::LargestRemaining`] selects from a row: the first strictly largest.
fn selected_from(row: &[f32]) -> u32 {
    let mut best = 0_u32;
    let mut best_value = f32::NEG_INFINITY;
    for (index, value) in row.iter().enumerate() {
        if *value > best_value {
            best_value = *value;
            best = u32::try_from(index).unwrap_or(0);
        }
    }
    best
}

/// **Through the real concurrent driver, a batch is dispatched once and claimed over its turns,
/// and each request continues from its own row.**
///
/// The driver offers the ready set before *every* turn and a turn grants one seat, so a batch of
/// two is claimed over two turns. The adapter executor used to dispatch on every offer: the second
/// turn's offer dispatched again, and the seat that had not yet claimed its row sent the same step
/// to the backend a second time — on a recurrent model, a state that folded the same token twice
/// and a silently wrong row. `PreparedRows::still_held` is the rule, and this is it end to end:
/// two requests seated at once through `ConcurrentServing`, the bound adapter executor over the
/// conforming fixture, and the fixture's own record of every batch that reached it.
///
/// **Mutation.** Delete the `still_held` guard from `AdapterModelStepExecutor::decode_batched`:
/// a step reaches the fixture in two batches and this fails.
#[test]
fn a_concurrent_batch_is_dispatched_once_and_each_request_continues_from_its_own_row() {
    let vocab = 16_u32;
    let (mut fixture, executor, _binding) = create_model_bound_executor(vocab);
    let concrete = Rc::new(RefCell::new(executor));
    let shared: SharedExecutor = Rc::clone(&concrete) as SharedExecutor;
    let mut driver = crate::tests::BatchingDriver::over(shared).expect("a two-seat driver");
    driver
        .seat_generation()
        .expect("the first request is seated");
    driver
        .seat_generation()
        .expect("the second request is seated");
    driver.run().expect("both requests run to the end");
    assert_eq!(
        driver.serving.take_answers().len(),
        2,
        "both requests were answered"
    );

    let batches = fixture::batched_steps();
    assert!(
        batches.len() >= 2,
        "the driver never batched two seats, so this test says nothing: {batches:?}"
    );
    assert!(
        batches.iter().all(|batch| batch.len() == 2),
        "a batch named other than both generating seats: {batches:?}"
    );
    // **One dispatch a batch.** A step that reached the backend twice is a seat that folded the
    // same token twice.
    let mut seen = std::collections::BTreeSet::new();
    for step in batches.iter().flatten() {
        assert!(
            seen.insert(*step),
            "the step {step:?} was dispatched in two batches: {batches:?}"
        );
    }
    // **The right rows.** Each seat's next step carries the token its own row for the previous
    // step selects: a request handed another seat's row, or a stale one, continues differently.
    for slot in 0..FIXTURE_WORKSPACE_SEATS {
        let own: Vec<(u32, u64)> = batches
            .iter()
            .flatten()
            .filter(|(at, _, _)| *at == slot)
            .map(|(_, token, position)| (*token, *position))
            .collect();
        assert!(own.len() >= 2, "seat {slot} was batched once or never");
        for pair in own.windows(2) {
            let [(token, position), (next, next_position)] = pair else {
                continue;
            };
            assert_eq!(
                *next_position,
                position + 1,
                "seat {slot} skipped a position"
            );
            assert_eq!(
                *next,
                selected_from(&expected_row(vocab, slot, *token, *position)),
                "seat {slot} continued from a row that was not its own step's"
            );
        }
    }
    drop(driver);
    drop(concrete);
    fixture.shutdown();
}

/// **A released seat gives the pool back its blocks and its promise, through the ABI's release.**
///
/// What an abandoned seat asks for. A seat promised the whole pool keeps every other seat out of
/// it until it is released; the adapter executor reaches the backend's `release_seat`, which gives
/// back both, so the other seat is then granted the whole pool.
///
/// **Mutation.** Answer `Ok(())` from `AdapterModelStepExecutor::release_seat` without the ABI
/// call: the promise stands and the last reservation is refused.
#[test]
fn a_released_seat_gives_the_pool_back_its_blocks_and_its_promise() {
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    let first = RequestSlotId::new(0);
    let second = RequestSlotId::new(1);
    let whole = (fixture::FIXTURE_POOL_BLOCKS * fixture::FIXTURE_BLOCK_POSITIONS) as usize;
    assert_eq!(
        executor.reserve_seat(first, whole).expect("an answer"),
        None,
        "the first seat is promised the whole pool"
    );
    assert!(
        executor
            .reserve_seat(second, 16)
            .expect("an answer")
            .is_some(),
        "the pool was not promised to the first seat, so this test says nothing"
    );
    executor.release_seat(first).expect("the seat is released");
    assert_eq!(
        executor.held_blocks(first),
        0,
        "a released seat held blocks"
    );
    assert_eq!(
        executor.reserve_seat(second, whole).expect("an answer"),
        None,
        "a released seat's promise still stood between the pool and the other seat"
    );
    fixture.shutdown();
}

/// **The ask behind a count keeps the record both wrote** (ABI 95): beside three requests a promise is short of a smaller room
/// than beside nobody, both name the same missing ring, and the second answer's record is still the reservation's own; it is
/// so for that one ask, and a third over a room that moved reads the sentence as another word's, as before.
///
/// **Mutation.** Compare the two answers as those of two equal asks: the ring's record is lost behind the count.
#[test]
fn the_ask_behind_a_count_keeps_its_record() {
    let ring = Behaviour {
        blocks_for_each_waiting: 1,
        short_promise_record: Some("records-short bytes=4096 need=ring"),
        ..Behaviour::conforming()
    };
    let (mut fixture, mut executor, _, port, workspace) =
        create_model_bound_parts_with(8, ring, &|_| {});
    std::mem::forget((port, workspace));
    let (first, second) = (RequestSlotId::new(0), RequestSlotId::new(1));
    let whole = (fixture::FIXTURE_POOL_BLOCKS * fixture::FIXTURE_BLOCK_POSITIONS) as usize;
    assert_eq!(executor.reserve_seat(first, whole / 2).expect("held"), None);
    let ring = |executor: &AdapterModelStepExecutor| {
        executor.reserve_short("ring").map(|short| short.bytes)
    };
    let mut short = |waiting| {
        let answer = executor.reserve_seat_beside(second, whole, waiting);
        (answer.expect("an answer").expect("short"), ring(&executor))
    };
    let (counted, _) = short(3);
    let (promise, record) = short(0);
    assert_eq!(counted.1 + 3, promise.1, "the rooms do not differ");
    assert_eq!(record, Some(4096));
    assert_eq!(short(0), (promise, Some(4096)), "the same ask again");
    assert_eq!(executor.reserve_seat(first, whole / 4).expect("held"), None);
    let moved = executor.reserve_seat(second, whole).expect("an answer");
    assert_ne!(moved, Some(promise));
    assert_eq!(ring(&executor), None);
    fixture.shutdown();
}

/// **A later batch that prepared no row for a slot takes that slot's earlier row away.**
///
/// A step absent from a batch is one the backend did not compute this time, and a row still held
/// from an earlier batch belongs to a hint the driver has since replaced. Handing it out would
/// answer a decode from a batch the scheduler no longer stands behind.
///
/// **Mutation caught.** Keeping, in `PreparedRows::still_held`, a row no step of the new batch
/// names by its whole triple: the stale row is then handed to the decode below.
#[test]
fn a_batch_absent_for_a_slot_drops_the_row_an_earlier_batch_prepared_for_it() {
    let vocab = 8_u32;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(vocab);
    let first = RequestSlotId::new(0);
    let second = RequestSlotId::new(1);
    let prepared = [
        crate::execute::BatchedStep {
            slot: first,
            token: 11,
            position: 5,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: 22,
            position: 9,
        },
    ];
    assert_eq!(executor.decode_batched(&prepared).expect("a batch"), 2);
    let replaced = [
        crate::execute::BatchedStep {
            slot: first,
            token: 12,
            position: 6,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: fixture::FIXTURE_ABSENT_STEP_TOKEN,
            position: 9,
        },
    ];
    assert_eq!(executor.decode_batched(&replaced).expect("a batch"), 1);
    // **The observable is that a step ran**, not that the bytes differ: a fixture's row is a
    // function of `(slot, token, position)`, so a fresh step for the triple answers exactly what
    // the stale prepared row held. A row handed out of the prepared map dispatches nothing, and a
    // dropped one makes the decode dispatch — which the fixture's own log records.
    let before = fixture::batched_steps().len();
    let answered = executor
        .decode(second, 22, 9)
        .expect("an ordinary dispatch");
    let dispatched = fixture::batched_steps();
    assert_eq!(
        dispatched.len(),
        before + 1,
        "a row from a batch the later one replaced was handed out without a step"
    );
    assert_eq!(
        dispatched.last().map(Vec::as_slice),
        Some(&[(1, 22, 9)][..]),
        "the dispatch was this seat's step and nothing else"
    );
    assert_eq!(bits_of(&answered), bits_of(&expected_row(vocab, 1, 22, 9)));
    fixture.shutdown();
}

/// **A released seat drops its unclaimed row before a new request reuses the slot.**
///
/// A batch prepares a row for this slot and nobody ever claims it — the request that asked for it
/// is cancelled instead. A new request then opens on the same slot and its first decode happens to
/// name the exact same `(token, position)` the abandoned row was computed for. Handing that row out
/// would answer the new request from a step it never took: `AdapterModelStepExecutor::release_seat`
/// calls `prepared.drop_slot` for exactly this reason.
///
/// The fixture's single-step `execute` and its batched `decode_batched` compute a step's row by two
/// different formulas (see `expected_row`, which is the batched one), so a genuine fresh dispatch
/// for the same triple never equals the stale batched row by coincidence — the only way this test
/// passes is that `decode` actually reached the backend instead of taking the old row.
///
/// **Mutation.** Deleting `self.prepared.drop_slot(slot)` from `release_seat`: the stale row is
/// still held under this slot when the new request's decode names the same triple, `take` matches
/// it, and this fails.
#[test]
fn a_released_seat_drops_its_unclaimed_row_before_the_next_request_reuses_it() {
    let vocab = 8_u32;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(vocab);
    let slot = RequestSlotId::new(0);
    let other = RequestSlotId::new(1);
    let abandoned = [
        crate::execute::BatchedStep {
            slot,
            token: 11,
            position: 5,
        },
        crate::execute::BatchedStep {
            slot: other,
            token: 22,
            position: 9,
        },
    ];
    assert_eq!(executor.decode_batched(&abandoned).expect("a batch"), 2);
    // The request on this slot is cancelled with its row unclaimed.
    executor.release_seat(slot).expect("the seat is released");
    // A new request opens on the same slot and its first decode names the same triple.
    // See `a_batch_absent_for_a_slot_...`: the observable is that a step ran.
    let before = fixture::batched_steps().len();
    let answered = executor.decode(slot, 11, 5).expect("an ordinary dispatch");
    assert_eq!(
        fixture::batched_steps().len(),
        before + 1,
        "a row a released, cancelled request left behind was handed to the next request on its slot"
    );
    assert_eq!(bits_of(&answered), bits_of(&expected_row(vocab, 0, 11, 5)));
    fixture.shutdown();
}

/// **A truncated seat drops its unclaimed row before a new request reuses the slot.**
///
/// The truncation path of [`a_released_seat_drops_its_unclaimed_row_before_the_next_request_reuses
/// _it`]: a request opening on a slot truncates it back to the prefix it reuses, and
/// `AdapterModelStepExecutor::truncate_seat` calls `prepared.drop_slot` there for the same reason
/// `release_seat` does — a row prepared above the truncation point belongs to a continuation this
/// seat is no longer taking.
///
/// **Mutation.** Deleting `self.prepared.drop_slot(slot)` from `truncate_seat`: this fails the same
/// way the release test does, and for the same reason.
#[test]
fn a_truncated_seat_drops_its_unclaimed_row_before_the_next_request_reuses_it() {
    let vocab = 8_u32;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(vocab);
    let slot = RequestSlotId::new(0);
    let other = RequestSlotId::new(1);
    let abandoned = [
        crate::execute::BatchedStep {
            slot,
            token: 11,
            position: 5,
        },
        crate::execute::BatchedStep {
            slot: other,
            token: 22,
            position: 9,
        },
    ];
    assert_eq!(executor.decode_batched(&abandoned).expect("a batch"), 2);
    // A new request opens on this slot and truncates it back to nothing, its row unclaimed.
    executor
        .truncate_seat(slot, 0)
        .expect("the seat is truncated");
    // See `a_batch_absent_for_a_slot_...`: the observable is that a step ran.
    let before = fixture::batched_steps().len();
    let answered = executor.decode(slot, 11, 5).expect("an ordinary dispatch");
    assert_eq!(
        fixture::batched_steps().len(),
        before + 1,
        "a row a truncated, reused slot left behind was handed to the request reusing it"
    );
    assert_eq!(bits_of(&answered), bits_of(&expected_row(vocab, 0, 11, 5)));
    fixture.shutdown();
}

/// **A batch naming one slot twice is refused before anything crosses.**
///
/// Two rows for one seat would race for its cache, and the prepared map holds one row per slot, so
/// the second would silently replace the first.
///
/// **Mutation caught.** Dropping the duplicate check from the executor *and* from
/// `admit_batched_request`; the fixture's own check is behind both and would still refuse, which is
/// why the refusal text is the executor's.
#[test]
fn a_batch_naming_one_slot_twice_is_refused() {
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    let slot = RequestSlotId::new(1);
    let steps = [
        crate::execute::BatchedStep {
            slot,
            token: 7,
            position: 1,
        },
        crate::execute::BatchedStep {
            slot,
            token: 8,
            position: 2,
        },
    ];
    let refusal = executor
        .decode_batched(&steps)
        .expect_err("one slot named twice is refused");
    assert!(
        format!("{refusal}").contains("named by two steps"),
        "{refusal}"
    );
    fixture.shutdown();
}

/// **A refused batch drops every kept figure, so none outlives the refusal.**
///
/// The workspace is released under the executor after its pool was read; the batch is then
/// refused, and the pool must be asked again — which the released workspace refuses — rather than
/// answered from the figure kept before.
///
/// **Mutation caught.** Removing `self.capacity.replace(None)` from `decode_batched`'s refusal
/// path: the pool then reads as the stale `Some(64)`.
#[test]
fn a_refused_batch_leaves_no_figure_from_before_the_refusal() {
    let (mut fixture, mut executor, _binding, port, workspace) = create_model_bound_parts(8);
    assert_eq!(
        executor.pool_blocks(),
        Some(fixture::FIXTURE_POOL_BLOCKS as usize),
        "the pool was read and kept"
    );
    release_bound_workspace(&port, fixture.source(), 0, &workspace);
    // Two steps, because a batch narrower than `BATCHED_DECODE_FLOOR` is not dispatched and so is
    // never refused (ADR-0034 Stage 3, S4).
    let steps = [
        crate::execute::BatchedStep {
            slot: RequestSlotId::new(0),
            token: 7,
            position: 1,
        },
        crate::execute::BatchedStep {
            slot: RequestSlotId::new(1),
            token: 8,
            position: 1,
        },
    ];
    executor
        .decode_batched(&steps)
        .expect_err("a batch on a released workspace is refused");
    assert_eq!(
        executor.pool_blocks(),
        None,
        "a pool figure from before the refusal was answered"
    );
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

#[test]
fn a_batch_wider_than_the_seats_is_refused_rather_than_truncated() {
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    let steps: Vec<crate::execute::BatchedStep> = (0..3)
        .map(|index| crate::execute::BatchedStep {
            slot: RequestSlotId::new(index),
            token: 7,
            position: 1,
        })
        .collect();
    let refusal = executor
        .decode_batched(&steps)
        .expect_err("three steps do not fit two seats");
    assert!(
        format!("{refusal}").contains("exceeds the 2 seats"),
        "{refusal}"
    );
    fixture.shutdown();
}

/// **An output allocation of fewer rows than the seats is admitted** (ADR-0067, D-7 revised): the composition cuts the logits rows to what the backend's single-allocation bound
/// holds (the CPU's 4 MiB holds four rows of a 262,144-entry vocabulary), so a server of sixteen seats has an allocation of four rows. The batch wider than the rows is not dispatched
/// by the ABI word's road (the row-buffer road has no such bound), and an allocation smaller than one row is still refused.
///
/// **Mutation caught:** the construction rule read as `seats` rows again (a CPU server of more seats than logits rows refused at start), or a one-row bound dropped.
#[test]
fn a_model_bound_executor_admits_an_output_allocation_cut_for_fewer_rows_than_the_seats() {
    let lock = tenta_device::plugin::fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let host = TrustedExecutionHost::from_owned(
        Box::new(
            InProcessAdapter::new(conforming_tables(), 1).expect("conforming tables are admitted"),
        ),
        1,
        serving_event_retention_policy(),
    )
    .expect("trusted fixture host");
    let execution = host.execution();
    let (mut fixture, resources) = create_handles_for_execution(lock, host, execution, 8);
    let mut options = executor_options(resources, 8);
    options.model_binding = Some(ModelBinding {
        model: tenta_device::plugin::repr::ModelHandle::new(1, 1),
        workspace: tenta_device::plugin::repr::WorkspaceHandle::new(2, 1),
        device_incarnation: 1,
    });
    options.declarations.concurrency.request_slots = 1..=FIXTURE_WORKSPACE_SEATS;
    let executor = AdapterModelStepExecutor::new(options)
        .expect("one row of an allocation is admitted beside more seats");
    // an allocation smaller than one row is still refused
    let resources = executor.into_resource_owner();
    let mut options = executor_options(resources, 64);
    options.model_binding = None;
    let error = AdapterModelStepExecutor::new(options).expect_err("less than one row");
    assert!(matches!(
        error.refusal(),
        tenta_device::plugin::PluginRefusal::MalformedBuffer {
            function: tenta_device::plugin::GroupFunction::Execute
        }
    ));
    drop(error);
    fixture.shutdown();
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StatefulPhase {
    InputCall,
    InputWait,
    ExecuteCall,
    ExecuteWait,
    OutputCall,
    OutputWait,
}

#[derive(Debug)]
struct StatefulWitness {
    phase: StatefulPhase,
    query_count: usize,
    wait_count: usize,
    order_violations: usize,
    fail_wait_at: Option<usize>,
    delay_first_wait: bool,
    skip_output: bool,
}

static STATEFUL_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
static STATEFUL_WITNESS: OnceLock<Mutex<StatefulWitness>> = OnceLock::new();

fn stateful_lock() -> MutexGuard<'static, ()> {
    STATEFUL_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        // Every holder resets the witness first, so a test that failed while holding the lock
        // leaves nothing a later test reads; recovering keeps one failure from cascading.
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn stateful_witness() -> &'static Mutex<StatefulWitness> {
    STATEFUL_WITNESS.get_or_init(|| {
        Mutex::new(StatefulWitness {
            phase: StatefulPhase::InputCall,
            query_count: 0,
            wait_count: 0,
            order_violations: 0,
            fail_wait_at: None,
            delay_first_wait: false,
            skip_output: false,
        })
    })
}

fn reset_stateful_witness(fail_wait_at: Option<usize>) {
    *stateful_witness().lock().expect("stateful witness lock") = StatefulWitness {
        phase: StatefulPhase::InputCall,
        query_count: 0,
        wait_count: 0,
        order_violations: 0,
        fail_wait_at,
        delay_first_wait: false,
        skip_output: false,
    };
}

fn delay_first_stateful_wait() {
    stateful_witness()
        .lock()
        .expect("stateful witness lock")
        .delay_first_wait = true;
}

fn stateful_skip_output() {
    stateful_witness()
        .lock()
        .expect("stateful witness lock")
        .skip_output = true;
}

fn stateful_snapshot() -> (StatefulPhase, usize, usize, usize) {
    let witness = stateful_witness().lock().expect("stateful witness lock");
    (
        witness.phase,
        witness.query_count,
        witness.wait_count,
        witness.order_violations,
    )
}

fn stateful_set_phase(phase: StatefulPhase) {
    stateful_witness()
        .lock()
        .expect("stateful witness lock")
        .phase = phase;
}

fn stateful_call(expected: StatefulPhase, next: StatefulPhase) -> bool {
    let mut witness = stateful_witness().lock().expect("stateful witness lock");
    if witness.phase != expected {
        witness.order_violations += 1;
        return false;
    }
    witness.phase = next;
    true
}

fn stateful_wait(expected: StatefulPhase, next: StatefulPhase) -> Status {
    let mut witness = stateful_witness().lock().expect("stateful witness lock");
    if witness.phase != expected {
        witness.order_violations += 1;
        return Status::INVALID;
    }
    let index = witness.wait_count;
    witness.wait_count += 1;
    if witness.fail_wait_at == Some(index) {
        return Status::BUSY;
    }
    if witness.delay_first_wait && index == 0 {
        witness.delay_first_wait = false;
        return Status::BUSY;
    }
    witness.phase = next;
    Status::OK
}

fn stateful_tables() -> PluginTables {
    let mut tables = conforming_tables();
    tables.memory.table.copy_from_host = Some(stateful_copy_from_host);
    tables.memory.table.copy_to_host = Some(stateful_copy_to_host);
    tables.queues_events.table.query_event = Some(stateful_query_event);
    tables.queues_events.table.wait_event = Some(stateful_wait_event);
    tables.executable.table.execute = Some(stateful_execute);
    tables
}

extern "C" fn stateful_copy_from_host(
    device: DeviceHandle,
    allocation: u64,
    offset: u64,
    source: SliceRepr<u8>,
    out: *mut EventHandle,
) -> Status {
    if !stateful_call(StatefulPhase::InputCall, StatefulPhase::InputWait) {
        return Status::INVALID;
    }
    let callback = conforming_tables()
        .memory
        .table
        .copy_from_host
        .expect("fixture copy callback");
    callback(device, allocation, offset, source, out)
}

extern "C" fn stateful_copy_to_host(
    device: DeviceHandle,
    allocation: u64,
    offset: u64,
    destination: MutSliceRepr<u8>,
    out: *mut EventHandle,
) -> Status {
    if !stateful_call(StatefulPhase::OutputCall, StatefulPhase::OutputWait) {
        return Status::INVALID;
    }
    let callback = conforming_tables()
        .memory
        .table
        .copy_to_host
        .expect("fixture copy callback");
    callback(device, allocation, offset, destination, out)
}

extern "C" fn stateful_execute(
    executable: ExecutableHandle,
    info: *const ExecuteInfoRepr,
    out: *mut ExecuteResultRepr,
) -> Status {
    if !stateful_call(StatefulPhase::ExecuteCall, StatefulPhase::ExecuteWait) {
        return Status::INVALID;
    }
    let callback = conforming_tables()
        .executable
        .table
        .execute
        .expect("fixture execute callback");
    callback(executable, info, out)
}

extern "C" fn stateful_query_event(_event: EventHandle, out: *mut u32) -> Status {
    if out.is_null() {
        return Status::INVALID;
    }
    let callback = conforming_tables()
        .queues_events
        .table
        .query_event
        .expect("fixture query callback");
    let status = callback(_event, out);
    if status == Status::OK {
        stateful_witness()
            .lock()
            .expect("stateful witness lock")
            .query_count += 1;
    }
    status
}

extern "C" fn stateful_wait_event(_event: EventHandle, _timeout_nanoseconds: u64) -> Status {
    let witness = stateful_witness().lock().expect("stateful witness lock");
    let expected = witness.phase;
    let next = match witness.phase {
        StatefulPhase::InputWait => StatefulPhase::ExecuteCall,
        StatefulPhase::ExecuteWait if witness.skip_output => StatefulPhase::InputCall,
        StatefulPhase::ExecuteWait => StatefulPhase::OutputCall,
        StatefulPhase::OutputWait => StatefulPhase::InputCall,
        _ => return Status::INVALID,
    };
    drop(witness);
    stateful_wait(expected, next)
}

fn create_stateful_in_process_executor(
    vocab: u32,
) -> (
    ConformingFixture,
    AdapterModelStepExecutor,
    tenta_device::plugin::session::ExecutionFront,
) {
    let lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let host = TrustedExecutionHost::from_owned(
        Box::new(
            InProcessAdapter::new(stateful_tables(), 1).expect("stateful tables are admitted"),
        ),
        1,
        serving_event_retention_policy(),
    )
    .expect("trusted fixture host");
    let execution = host.execution();
    let execution_alias = execution.clone();
    let (fixture, resources) = create_handles_for_execution(lock, host, execution, vocab);
    let (fixture, executor) = create_executor_for_resources(fixture, resources, vocab);
    (fixture, executor, execution_alias)
}

struct WorkerFixture {
    _inner: ConformingFixture,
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
/// accepted device `tests.rs` fixture and is generous so a loaded host is not mistaken for a lost
/// worker.
const WORKER_EXIT_DEADLINE: Duration = Duration::from_secs(60);

/// Sends the pointer-free summary and retains the original body through acknowledgement. A missing
/// acknowledgement or undelivered summary keeps the same body in Closing.
fn hold_worker_exit(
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

impl Drop for WorkerFixture {
    fn drop(&mut self) {
        if self.worker.is_none() {
            return;
        }
        if std::thread::panicking() {
            self.release_while_panicking();
            return;
        }
        // A fixture dropped without `shutdown_checked` still owes the same checked teardown and
        // the same expected exit.
        self._inner.shutdown_checked();
        self.finish_worker(WorkerExitClass::CleanShutdown, None);
    }
}

impl WorkerFixture {
    /// Shuts the host down and requires the worker's `CleanShutdown`.
    fn shutdown_checked(mut self) {
        self._inner.shutdown_checked();
        self.finish_worker(WorkerExitClass::CleanShutdown, None);
    }

    /// Ends a worker whose serving resources were deliberately left open. The host refuses shutdown
    /// while they are live, so by design the parent closes the endpoint: dropping the executor, the
    /// execution alias and then the host releases the last session owner, `finish_worker` closes the
    /// sending half the observer clone still holds, and the worker must report `PeerClosed` with no
    /// traffic after it.
    fn close_with_live_resources(
        mut self,
        executor: AdapterModelStepExecutor,
        execution: tenta_device::plugin::session::ExecutionFront,
    ) {
        drop(executor);
        drop(execution);
        let host = self
            ._inner
            .host
            .take()
            .expect("the fixture host is still owned");
        assert!(
            matches!(
                host.shutdown(),
                Err(tenta_device::plugin::error::PluginRefusal::PluginRefused {
                    function: tenta_device::plugin::groups::GroupFunction::CloseDevice,
                    status: Status::BUSY,
                })
            ),
            "the host must refuse shutdown while serving resources are live"
        );
        drop(host);
        self.finish_worker(WorkerExitClass::PeerClosed, None);
    }

    /// Closes the client's sending half, receives the summary, verifies no further client traffic,
    /// acknowledges, joins in bounds and asserts the disposition.
    ///
    /// The close comes first, even while the parent still holds the host on the endpoint, so a
    /// worker that did not end on its last request ends at that boundary and reports at once.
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
        let summary = match self.exit_summary.recv_timeout(WORKER_EXIT_DEADLINE) {
            Ok(summary) => summary,
            Err(error) => {
                let worker = self.worker.take().expect("the worker is still owned");
                if worker.is_finished() {
                    let joined = worker.join();
                    panic!("the worker did not report its retained exit: {error}; join={joined:?}");
                }
                panic!("the worker did not report its retained exit before the deadline: {error}");
            }
        };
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
                "the stateful worker endpoint sent traffic after its exit"
            );
        }
        self.exit_ack
            .take()
            .expect("the worker acknowledgement is still owned")
            .send(WorkerExitAck)
            .unwrap_or_else(|_| panic!("the worker stopped waiting for acknowledgement"));
        let worker = self.worker.take().expect("the worker is still owned");
        let deadline = Instant::now() + WORKER_EXIT_DEADLINE;
        while !worker.is_finished() {
            assert!(
                Instant::now() < deadline,
                "stateful worker did not finish after acknowledgement"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let completion = worker
            .join()
            .unwrap_or_else(|_| panic!("the stateful worker thread panicked"));
        assert_eq!(
            completion,
            WorkerCompletion::Acknowledged,
            "the stateful worker completion was quarantined"
        );
        assert_eq!(
            summary,
            WorkerExitSummary {
                class: expected,
                cause,
                generation: self.generation,
            },
            "stateful worker exited with an unexpected disposition"
        );
    }

    /// Releases the worker without asserting a disposition. Reached only while the test is already
    /// unwinding: a second panic would abort the process and hide the original failure, so every
    /// step is bounded and ignores its own failure.
    fn release_while_panicking(&mut self) {
        self._inner.shutdown();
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

fn create_stateful_worker_executor(
    vocab: u32,
) -> (
    WorkerFixture,
    AdapterModelStepExecutor,
    tenta_device::plugin::session::ExecutionFront,
) {
    let lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let (core_stream, worker_stream) = UnixStream::pair().expect("worker socket pair");
    let (summary_sender, exit_summary) = mpsc::sync_channel(1);
    let (exit_ack, ack_receiver) = mpsc::sync_channel(1);
    let observer = core_stream.try_clone().expect("observer endpoint clone");
    let worker = std::thread::spawn(move || {
        let mut original = tenta_device::plugin::bridge::WorkerServeBody::holding(
            tenta_device::plugin::bridge::WorkerAdapterInput::Construct,
            worker_stream,
            1,
        );
        original.construct(|| InProcessAdapter::new(stateful_tables(), 1));
        let exit = serve(std::pin::Pin::new(&mut original));
        hold_worker_exit(exit, summary_sender, ack_receiver)
    });
    let host = TrustedExecutionHost::from_owned(
        Box::new(BridgeClient::new(core_stream, 1)),
        1,
        serving_event_retention_policy(),
    )
    .expect("trusted worker host");
    let execution = host.execution();
    let execution_alias = execution.clone();
    let (inner, resources) = create_handles_for_execution(lock, host, execution, vocab);
    let (inner, executor) = create_executor_for_resources(inner, resources, vocab);
    (
        WorkerFixture {
            _inner: inner,
            worker: Some(worker),
            exit_summary,
            exit_ack: Some(exit_ack),
            observer: Some(observer),
            generation: 1,
            summary_awaited: false,
            summary_received: false,
        },
        executor,
        execution_alias,
    )
}

#[derive(Debug, Default)]
struct CleanupWitness {
    unload_calls: usize,
    free_calls: usize,
    fail_unload_once: bool,
    fail_free_once: bool,
}

static CLEANUP_WITNESS: OnceLock<Mutex<CleanupWitness>> = OnceLock::new();

fn cleanup_witness() -> &'static Mutex<CleanupWitness> {
    CLEANUP_WITNESS.get_or_init(|| Mutex::new(CleanupWitness::default()))
}

fn reset_cleanup_witness(fail_unload_once: bool, fail_free_once: bool) {
    *cleanup_witness().lock().expect("cleanup witness lock") = CleanupWitness {
        unload_calls: 0,
        free_calls: 0,
        fail_unload_once,
        fail_free_once,
    };
}

fn cleanup_snapshot() -> (usize, usize) {
    let witness = cleanup_witness().lock().expect("cleanup witness lock");
    (witness.unload_calls, witness.free_calls)
}

fn cleanup_tables() -> PluginTables {
    let mut tables = conforming_tables();
    tables.executable.table.unload_region = Some(cleanup_unload_region);
    tables.memory.table.free = Some(cleanup_free);
    tables
}

extern "C" fn cleanup_unload_region(executable: ExecutableHandle) -> Status {
    let fail = {
        let mut witness = cleanup_witness().lock().expect("cleanup witness lock");
        witness.unload_calls += 1;
        let fail = witness.fail_unload_once;
        witness.fail_unload_once = false;
        fail
    };
    if fail {
        return Status::PANIC;
    }
    conforming_tables()
        .executable
        .table
        .unload_region
        .expect("fixture unload callback")(executable)
}

extern "C" fn cleanup_free(device: DeviceHandle, allocation: u64) -> Status {
    let fail = {
        let mut witness = cleanup_witness().lock().expect("cleanup witness lock");
        witness.free_calls += 1;
        let fail = witness.fail_free_once;
        witness.fail_free_once = false;
        fail
    };
    if fail {
        return Status::BUSY;
    }
    conforming_tables()
        .memory
        .table
        .free
        .expect("fixture free callback")(device, allocation)
}

fn create_cleanup_executor(
    vocab: u32,
    fail_unload_once: bool,
    fail_free_once: bool,
) -> (ConformingFixture, AdapterModelStepExecutor) {
    let lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    reset_cleanup_witness(fail_unload_once, fail_free_once);
    let host = TrustedExecutionHost::from_owned(
        Box::new(InProcessAdapter::new(cleanup_tables(), 1).expect("cleanup tables are admitted")),
        1,
        serving_event_retention_policy(),
    )
    .expect("trusted cleanup fixture host");
    let execution = host.execution();
    let (fixture, resources) = create_handles_for_execution(lock, host, execution, vocab);
    create_executor_for_resources(fixture, resources, vocab)
}

#[test]
fn adapter_model_step_executor_fixture_teardown_allows_next_backend() {
    {
        let (mut fixture, executor, _execution) = create_conforming_executor(32);
        executor
            .into_resource_owner()
            .close()
            .unwrap_or_else(|_| panic!("the executor resources close before fixture shutdown"));
        fixture.shutdown_checked();
    }

    let (mut fixture, executor, _execution) = create_conforming_executor(32);
    executor
        .into_resource_owner()
        .close()
        .unwrap_or_else(|_| panic!("the executor resources close before fixture shutdown"));
    fixture.shutdown_checked();
}

#[test]
fn adapter_model_step_executor_retains_options_when_output_extent_is_too_small() {
    let (mut fixture, resources) = create_conforming_adapter_and_handles(32);
    let error = AdapterModelStepExecutor::new(executor_options(resources, 64))
        .expect_err("an output allocation smaller than the vocabulary must refuse");
    assert!(matches!(
        error.refusal(),
        tenta_device::plugin::PluginRefusal::MalformedBuffer {
            function: tenta_device::plugin::GroupFunction::Execute
        }
    ));
    let options = error.into_options();
    assert_eq!(options.vocabulary, 64);
    let AdapterModelStepExecutorOptions { resources, .. } = options;
    resources
        .close()
        .unwrap_or_else(|_| panic!("resources returned from construction refusal close"));
    fixture.shutdown_checked();
}

/// An executor rebuilt over the resources of an earlier one keeps serving.
///
/// The execute watermark of ADR-0036 is per executable and attempt domain, so the submission
/// intent must keep increasing across executors built over the same executable. Mutation caught:
/// a per-executor intent that restarts at zero makes every execute of the rebuilt executor a
/// terminal duplicate, and the prefill below is refused BUSY.
#[test]
fn a_rebuilt_executor_continues_above_the_execute_watermark() {
    let vocab = 32_u32;
    let (mut fixture, mut executor, _execution) = create_conforming_executor(vocab);
    let slot = RequestSlotId::new(0);
    executor
        .prefill(slot, &[1, 2, 3, 4], 0, true)
        .expect("the first executor prefills");
    for position in 4..8 {
        executor
            .decode(slot, 5, position)
            .expect("the first executor decodes");
    }

    let resources = executor.into_resource_owner();
    let mut rebuilt =
        AdapterModelStepExecutor::new(executor_options(resources, vocab)).expect("rebuilt");
    let logits = rebuilt
        .prefill(slot, &[9, 8, 7], 0, true)
        .expect("the rebuilt executor serves new content instead of answering BUSY")
        .expect("a decided prefill returns its row");
    assert_eq!(logits.len(), vocab as usize);
    rebuilt
        .decode(slot, 6, 3)
        .expect("and keeps decoding after it");

    rebuilt
        .into_resource_owner()
        .close()
        .unwrap_or_else(|_| panic!("the rebuilt executor's resources close"));
    fixture.shutdown_checked();
}

#[test]
fn adapter_model_step_executor_transfer_does_not_cleanup_until_explicit_close() {
    {
        let (mut fixture, executor, _execution) = create_conforming_executor(32);
        let refusal = fixture
            .host
            .as_ref()
            .expect("the fixture host is still owned")
            .shutdown()
            .expect_err("host shutdown must wait for the transferred owner");
        assert!(matches!(
            refusal,
            tenta_device::plugin::PluginRefusal::PluginRefused {
                status: Status::BUSY,
                ..
            }
        ));

        executor
            .into_resource_owner()
            .close()
            .unwrap_or_else(|_| panic!("explicit owner close succeeds"));
        fixture.shutdown_checked();
    }

    let (worker_fixture, worker_executor, _execution) = create_stateful_worker_executor(32);
    worker_executor
        .into_resource_owner()
        .close()
        .unwrap_or_else(|_| panic!("worker resources close before transport shutdown"));
    worker_fixture.shutdown_checked();
}

/// The one byte transform the conforming fixture backend applies to every input byte it reads.
fn fixture_transform(byte: u8) -> u8 {
    byte.wrapping_mul(3).wrapping_add(7)
}

/// The poison byte the conforming fixture writes past the end of what its inputs produced, mirrored
/// here so the expectation does not read the fixture's own function to predict the fixture's own
/// answer. [`the_fixture_tail_rule_is_one_rule`] asserts the two agree.
fn fixture_tail(index: usize) -> u8 {
    0xA5 ^ (index as u8)
}

/// The output row the fixture backend must produce from `payload`: the transform applied to every
/// byte it was given, then the poison for every index past it, grouped back into little-endian
/// `f32` words. Compared through [`f32::to_bits`] because a transformed byte stream is an arbitrary
/// bit pattern and `assert_eq` on `f32` would fail on a NaN even when the bytes are exactly right.
///
/// **Why the tail is poison and not `transform(0)`.** The input allocation past `16 + 4n` holds
/// zeros on a fresh executor, and `transform(0)` is `7` — so an executor that bound the whole input
/// allocation instead of the declared window would produce exactly the row a `transform(0)` tail
/// predicts, and the mutant this pin exists to catch would pass.
fn expected_row_bits(payload: &[u8], row_bytes: usize) -> Vec<u32> {
    let mut row: Vec<u8> = payload.iter().copied().map(fixture_transform).collect();
    for index in row.len()..row_bytes {
        row.push(fixture_tail(index));
    }
    row.as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect()
}

/// The input layout the executor's contract names: the `TFS1` header — magic, token count and the
/// position the first token occupies — then the token words as little-endian `u32`.
///
/// **No `row_bytes` and no resize.** The payload *is* the binding now: `16 + 4n` bytes, copied and
/// bound, and nothing padded out to the width of a logits row.
fn expected_input_payload(tokens: &[u32], first_position: u64) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&u32::from_le_bytes(*b"TFS1").to_le_bytes());
    payload.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    payload.extend_from_slice(&first_position.to_le_bytes());
    for token in tokens {
        payload.extend_from_slice(&token.to_le_bytes());
    }
    payload
}

/// The fixture's poison rule is one rule: this file's mirror and the fixture's own function answer
/// the same byte at every index a row can reach.
#[test]
fn the_fixture_tail_rule_is_one_rule() {
    for index in 0..1024_usize {
        assert_eq!(
            fixture_tail(index),
            tenta_device::plugin::fixture::execute_tail(index),
            "index {index}"
        );
    }
    assert_eq!(
        tenta_device::plugin::fixture::EXECUTE_TAIL_SEED,
        0xA5,
        "the seed is the one this file mirrors"
    );
    assert_ne!(
        tenta_device::plugin::fixture::execute_tail(0),
        fixture_transform(0),
        "a poison byte is never the transform of a zero"
    );
}

/// The framing this file predicts is the framing the executor writes.
#[test]
fn the_expected_payload_is_the_executors_own_framing() {
    let tokens = [10_u32, 20, 30, 40];
    assert_eq!(
        expected_input_payload(&tokens, 7),
        crate::execute::step_payload(&tokens, 7)
    );
    assert_eq!(expected_input_payload(&tokens, 7).len(), 32);
    assert_eq!(expected_input_payload(&[42], 4).len(), 20);
    assert_eq!(
        &expected_input_payload(&tokens, 7)[..4],
        b"TFS1",
        "the magic dumps as its own name"
    );
}

/// Mutation caught: reading the logits back from the input allocation instead of the output one
/// passed every test while the assertion compared only lengths — the fixture's transform is
/// monotonic per byte, so an argmax over the raw input equals an argmax over the output. The
/// bit-for-bit comparisons are what turn that mutant back into a failure.
///
/// Mutation caught: dropping the `first_position` words from the prefill payload (serializing
/// tokens only) fails the read-back byte for byte. The position now sits at bytes 8..16 of *every*
/// payload, so it is observable even at position zero — the earlier note that the zero padding hid
/// it no longer applies. The chunked prefill is kept anyway, because it is also what proves the
/// plugin does not re-derive the position it was given.
///
/// Mutation caught: an executor that bound the whole input allocation instead of the declared
/// `16 + 4n` window fails the row pins by value at the first tail index, because the fixture's
/// poison past the produced bytes is not the transform of the zeros such a window would carry.
///
/// Mutation caught: a plugin that ignored `token_count` and assumed `(bound_length - 8) / 4` reads
/// a header word as a token and fails the row pins by value.
///
/// Mutation caught: not running `execute` before the read-back leaves the output allocation at
/// its initial zeros, which differ from every transformed word except an all-zero payload.
#[test]
fn adapter_model_step_executor_prefill_and_decode_hold() {
    let vocab = 128_u32;
    let row_bytes = (vocab as usize) * 4;
    let (mut fixture, mut executor, execution) = create_conforming_executor(vocab);
    assert_eq!(executor.vocabulary(), vocab);
    assert_eq!(executor.declarations().concurrency.request_slots, 1..=1);
    assert!(executor.is_end_of_sequence(50256));
    assert!(!executor.is_end_of_sequence(1));

    let slot = RequestSlotId::new(0);
    let tokens = [10_u32, 20, 30, 40];
    let payload = expected_input_payload(&tokens, 0);
    assert_eq!(payload.len(), 32, "header and four token words");

    // Prefill without decide_next_token returns None:
    let no_decision = executor
        .prefill(slot, &tokens, 0, false)
        .expect("prefill without decide");
    assert!(no_decision.is_none());
    let input_alloc = executor.input_allocation();

    // What crossed the boundary is the contract's layout, read back from the input allocation
    // itself — so a word dropped on the way down fails here, not silently.
    let mut input_back = vec![0_u8; payload.len()];
    let input_back_event = execution
        .copy_to_host(input_alloc, 0, &mut input_back)
        .expect("input allocation read back");
    execution
        .wait_event(&input_back_event, u64::MAX)
        .expect("input allocation readback completed");
    assert_eq!(input_back, payload);

    // The second prefill is a chunk that does not start at zero: the position is a header field at
    // a fixed offset now, so it is observable unconditionally, and this is where a backend needs
    // it.
    let continued_at = 7_u64;
    let continued_payload = expected_input_payload(&tokens, continued_at);

    // Prefill with decide_next_token returns logits matching vocabulary size:
    let decision = executor
        .prefill(slot, &tokens, continued_at, true)
        .expect("prefill with decide");
    assert!(decision.is_some());
    let logits = decision.expect("logits present");
    assert_eq!(logits.len(), vocab as usize);
    assert!(executor.last_device_occupancy().is_some());

    // ... and the chunk's position crossed with its tokens, read back the same way.
    let mut continued_back = vec![0_u8; continued_payload.len()];
    let input_alloc = executor.input_allocation();
    let continued_back_event = execution
        .copy_to_host(input_alloc, 0, &mut continued_back)
        .expect("input allocation read back after the chunked prefill");
    execution
        .wait_event(&continued_back_event, u64::MAX)
        .expect("chunked input readback completed");
    assert_eq!(continued_back, continued_payload);

    // The row is the fixture transform of the payload, by value: reading it from the wrong
    // allocation, or not running the execute at all, changes these bits.
    let expected_row = expected_row_bits(&continued_payload, row_bytes);
    assert_eq!(expected_row.len(), vocab as usize);
    for (index, (word, bits)) in logits.iter().zip(&expected_row).enumerate() {
        assert_eq!(word.to_bits(), *bits, "logit {index}");
    }
    // The tail is the poison and not the transform of a zero, which is what makes an over-wide
    // input binding fail by value rather than pass unnoticed.
    assert_eq!(
        expected_row
            .get(continued_payload.len() / 4)
            .copied()
            .expect("a word past the payload"),
        u32::from_le_bytes([
            fixture_tail(continued_payload.len()),
            fixture_tail(continued_payload.len() + 1),
            fixture_tail(continued_payload.len() + 2),
            fixture_tail(continued_payload.len() + 3),
        ]),
        "the first word past the payload is the poison"
    );

    // Decode step produces logits of vocabulary size, again by value:
    let decode_payload = expected_input_payload(&[42], 4);
    assert_eq!(decode_payload.len(), 20, "header and one token word");
    let decode_logits = executor.decode(slot, 42, 4).expect("decode step");
    assert_eq!(decode_logits.len(), vocab as usize);
    assert!(executor.last_device_occupancy().is_some());
    for (index, (word, bits)) in decode_logits
        .iter()
        .zip(expected_row_bits(&decode_payload, row_bytes))
        .enumerate()
    {
        assert_eq!(word.to_bits(), bits, "decode logit {index}");
    }

    // Verbatim token bytes:
    let bytes = executor.token_bytes(42).expect("token bytes");
    assert_eq!(bytes, b"<token_42>");

    executor
        .into_resource_owner()
        .close()
        .unwrap_or_else(|_| panic!("resources close after the prefill and decode witness"));
    fixture.shutdown_checked();
}

#[test]
fn adapter_model_step_executor_retires_96_sequential_steps() {
    let (mut fixture, mut executor, _execution) = create_conforming_executor(32);
    let slot = RequestSlotId::new(0);
    executor
        .prefill(slot, &[1, 2, 3], 0, false)
        .expect("the prompt prefill completed");
    for position in 0..96_u64 {
        let logits = executor
            .decode(slot, position as u32, position + 3)
            .expect("the serving decode completed");
        assert_eq!(logits.len(), 32);
    }
    executor
        .into_resource_owner()
        .close()
        .unwrap_or_else(|_| panic!("resources close after the sequential decode witness"));
    fixture.shutdown_checked();
}

#[test]
fn adapter_model_step_executor_stateful_waits_and_readiness_hold_in_both_modes() {
    let _stateful_lock = stateful_lock();
    reset_stateful_witness(None);
    let (mut fixture, mut executor, execution) = create_stateful_in_process_executor(32);
    let input = executor.input_allocation();
    let probe_event = execution
        .copy_from_host(input, 0, &[0x5a])
        .expect("the readiness probe was copied");
    assert_eq!(execution.query_event(&probe_event), Ok(1));
    assert_eq!(execution.query_event(&probe_event), Ok(1));
    execution
        .wait_event(&probe_event, u64::MAX)
        .expect("the readiness probe completed");
    stateful_set_phase(StatefulPhase::InputCall);
    executor
        .prefill(RequestSlotId::new(0), &[1, 2, 3], 0, true)
        .expect("the stateful prefill completed");
    for position in 0..96_u64 {
        let logits = executor
            .decode(RequestSlotId::new(0), position as u32, position + 3)
            .expect("the stateful serving decode completed");
        assert_eq!(logits.len(), 32);
    }
    let (phase, queries, waits, violations) = stateful_snapshot();
    assert_eq!(phase, StatefulPhase::InputCall);
    assert_eq!(queries, 2);
    assert_eq!(waits, 1 + 3 * 97);
    assert_eq!(violations, 0);
    executor
        .into_resource_owner()
        .close()
        .unwrap_or_else(|_| panic!("in-process resources close after the successful run"));
    fixture.shutdown_checked();
    drop(fixture);

    reset_stateful_witness(None);
    let (worker_fixture, mut executor, execution) = create_stateful_worker_executor(32);
    let input = executor.input_allocation();
    let probe_event = execution
        .copy_from_host(input, 0, &[0x5a])
        .expect("the worker readiness probe was copied");
    assert_eq!(execution.query_event(&probe_event), Ok(1));
    assert_eq!(execution.query_event(&probe_event), Ok(1));
    execution
        .wait_event(&probe_event, u64::MAX)
        .expect("the worker readiness probe completed");
    stateful_set_phase(StatefulPhase::InputCall);
    executor
        .prefill(RequestSlotId::new(0), &[1, 2, 3], 0, true)
        .expect("the worker stateful prefill completed");
    for position in 0..96_u64 {
        let logits = executor
            .decode(RequestSlotId::new(0), position as u32, position + 3)
            .expect("the worker stateful serving decode completed");
        assert_eq!(logits.len(), 32);
    }
    let (phase, queries, waits, violations) = stateful_snapshot();
    assert_eq!(phase, StatefulPhase::InputCall);
    assert_eq!(queries, 2);
    assert_eq!(waits, 1 + 3 * 97);
    assert_eq!(violations, 0);
    executor
        .into_resource_owner()
        .close()
        .unwrap_or_else(|_| panic!("worker resources close after the successful run"));
    worker_fixture.shutdown_checked();
}

#[test]
fn stateful_wait_refusal_stops_serving_before_the_next_callback_in_both_modes() {
    let _stateful_lock = stateful_lock();
    reset_stateful_witness(None);
    let (fixture, mut executor, _execution) = create_stateful_in_process_executor(32);
    reset_stateful_witness(Some(0));
    assert!(
        executor
            .prefill(RequestSlotId::new(0), &[1, 2, 3], 0, true)
            .is_err()
    );
    let (_, _, waits, violations) = stateful_snapshot();
    assert_eq!(waits, 1);
    assert_eq!(violations, 0);
    drop(executor);
    drop(fixture);

    reset_stateful_witness(None);
    let (worker_fixture, mut executor, execution) = create_stateful_worker_executor(32);
    reset_stateful_witness(Some(0));
    assert!(
        executor
            .prefill(RequestSlotId::new(0), &[1, 2, 3], 0, true)
            .is_err()
    );
    let (_, _, waits, violations) = stateful_snapshot();
    assert_eq!(waits, 1);
    assert_eq!(violations, 0);
    worker_fixture.close_with_live_resources(executor, execution);
}

#[test]
fn stateful_execution_and_output_wait_refusals_stop_both_hosting_modes() {
    let _stateful_lock = stateful_lock();
    for fail_wait_at in [1, 2] {
        reset_stateful_witness(None);
        let (fixture, mut executor, _execution) = create_stateful_in_process_executor(32);
        reset_stateful_witness(Some(fail_wait_at));
        let result = executor.prefill(RequestSlotId::new(0), &[1, 2, 3], 0, true);
        assert!(result.is_err(), "wait {fail_wait_at} must refuse");
        let (phase, _, waits, violations) = stateful_snapshot();
        assert_eq!(
            phase,
            if fail_wait_at == 1 {
                StatefulPhase::ExecuteWait
            } else {
                StatefulPhase::OutputWait
            }
        );
        assert_eq!(waits, fail_wait_at + 1);
        assert_eq!(violations, 0);
        drop(executor);
        drop(fixture);

        reset_stateful_witness(None);
        let (worker_fixture, mut executor, execution) = create_stateful_worker_executor(32);
        reset_stateful_witness(Some(fail_wait_at));
        let result = executor.prefill(RequestSlotId::new(0), &[1, 2, 3], 0, true);
        assert!(result.is_err(), "worker wait {fail_wait_at} must refuse");
        let (phase, _, waits, violations) = stateful_snapshot();
        assert_eq!(
            phase,
            if fail_wait_at == 1 {
                StatefulPhase::ExecuteWait
            } else {
                StatefulPhase::OutputWait
            }
        );
        assert_eq!(waits, fail_wait_at + 1);
        assert_eq!(violations, 0);
        worker_fixture.close_with_live_resources(executor, execution);
    }
}

#[test]
fn stateful_prefill_without_logits_has_only_input_and_execution_waits() {
    let _stateful_lock = stateful_lock();
    reset_stateful_witness(None);
    let (fixture, mut executor, _execution) = create_stateful_in_process_executor(32);
    stateful_skip_output();
    executor
        .prefill(RequestSlotId::new(0), &[1, 2, 3], 0, false)
        .expect("prefill without logits completed");
    let (phase, _, waits, violations) = stateful_snapshot();
    assert_eq!(phase, StatefulPhase::InputCall);
    assert_eq!(waits, 2);
    assert_eq!(violations, 0);
    drop(executor);
    drop(fixture);

    reset_stateful_witness(None);
    let (worker_fixture, mut executor, execution) = create_stateful_worker_executor(32);
    stateful_skip_output();
    executor
        .prefill(RequestSlotId::new(0), &[1, 2, 3], 0, false)
        .expect("worker prefill without logits completed");
    let (phase, _, waits, violations) = stateful_snapshot();
    assert_eq!(phase, StatefulPhase::InputCall);
    assert_eq!(waits, 2);
    assert_eq!(violations, 0);
    worker_fixture.close_with_live_resources(executor, execution);
}

#[test]
fn stateful_executor_observes_delayed_readiness_in_both_modes() {
    let _stateful_lock = stateful_lock();
    reset_stateful_witness(None);
    let (fixture, mut executor, _execution) = create_stateful_in_process_executor(32);
    delay_first_stateful_wait();
    let result = executor.prefill(RequestSlotId::new(0), &[1, 2, 3], 0, false);
    match result {
        Err(crate::error::ServingRefusal::ExecutorRefused { subject, reason }) => {
            assert_eq!(subject, "waiting for prefill input copy");
            assert_eq!(reason, "wait_event answered busy");
        }
        other => panic!("the executor returned the wrong delayed-readiness result: {other:?}"),
    }
    let (phase, _, waits, violations) = stateful_snapshot();
    assert_eq!(phase, StatefulPhase::InputWait);
    assert_eq!(waits, 1);
    assert_eq!(violations, 0);
    drop(executor);
    drop(fixture);

    reset_stateful_witness(None);
    let (worker_fixture, mut executor, execution) = create_stateful_worker_executor(32);
    delay_first_stateful_wait();
    let result = executor.prefill(RequestSlotId::new(0), &[1, 2, 3], 0, false);
    match result {
        Err(crate::error::ServingRefusal::ExecutorRefused { subject, reason }) => {
            assert_eq!(subject, "waiting for prefill input copy");
            assert_eq!(reason, "wait_event answered busy");
        }
        other => {
            panic!("the worker executor returned the wrong delayed-readiness result: {other:?}")
        }
    }
    let (phase, _, waits, violations) = stateful_snapshot();
    assert_eq!(phase, StatefulPhase::InputWait);
    assert_eq!(waits, 1);
    assert_eq!(violations, 0);
    worker_fixture.close_with_live_resources(executor, execution);
}

/// Mutation caught: answering `attested_device` with the trait's `None` default (or minting an
/// attestation without calling the provider) fails the first assertion or the identity one,
/// because the provider here mints a device this test chooses and nothing else would name.
#[test]
fn adapter_model_step_executor_attestation_provider_mints_on_demand() {
    let vocab = 64_u32;
    let (mut fixture, mut executor, _execution) = create_conforming_executor(vocab);

    assert!(executor.attested_device().is_none());

    let provider = Rc::new(|| {
        Some(crate::tests::attested_for_this_crate_s_tests(
            PhysicalDeviceId::new(1).expect("physical device"),
        ))
    });
    executor = executor.with_attestation_provider(provider);

    let attested = executor.attested_device().expect("attestation minted");
    assert_eq!(
        attested.device(),
        PhysicalDeviceId::new(1).expect("physical device")
    );

    executor
        .into_resource_owner()
        .close()
        .unwrap_or_else(|_| panic!("resources close after the attestation witness"));
    fixture.shutdown_checked();
}

/// A retired bound allocation is rejected by both serving step paths before lower dispatch.
#[test]
fn adapter_model_step_executor_refuses_when_allocation_freed() {
    let vocab = 64_u32;
    let (mut fixture, mut executor, execution) = create_conforming_executor(vocab);
    let input_alloc = executor.input_allocation();

    // A bound allocation remains live until the executable and its owner release the binding.
    assert!(matches!(
        execution.free(input_alloc),
        Err(tenta_device::plugin::PluginRefusal::PluginRefused {
            function: tenta_device::plugin::GroupFunction::Free,
            status: Status::BUSY,
        })
    ));

    execution
        .unload_region(executor.executable())
        .expect("unload releases both binding dependencies");
    execution
        .free(input_alloc)
        .expect("input allocation releases after unload");
    assert!(matches!(
        execution.free(input_alloc),
        Err(tenta_device::plugin::PluginRefusal::PluginRefused {
            function: tenta_device::plugin::GroupFunction::Free,
            status: Status::ALREADY_RELEASED,
        })
    ));

    let slot = RequestSlotId::new(0);
    let tokens = [1_u32, 2, 3];
    let prefill_refusal = executor
        .prefill(slot, &tokens, 0, true)
        .expect_err("prefill refused when allocation is retired");
    assert!(
        prefill_refusal
            .to_string()
            .contains("the executor refused copying")
            || prefill_refusal.to_string().contains("already-released"),
        "{prefill_refusal}"
    );
    let decode_refusal = executor
        .decode(slot, 4, 3)
        .expect_err("decode refused when allocation is retired");
    assert!(
        decode_refusal
            .to_string()
            .contains("the executor refused copying")
            || decode_refusal.to_string().contains("already-released"),
        "{decode_refusal}"
    );
    let owner = executor.into_resource_owner();
    execution
        .free(owner.output_allocation())
        .expect("output allocation releases after unload");
    execution
        .close_device(owner.device())
        .expect("device closes after owner lifecycle");
    execution
        .destroy(owner.backend())
        .expect("backend destroys after owner lifecycle");
    fixture.shutdown_checked();
}

/// The full serving flow over the adapter executor: prefill, then decode to stop, with the
/// generated sequence committed through the C ABI.
///
/// Mutation caught: committing a token the row does not select (any host-side fabrication of the
/// next token) changes `generated`, which is the flow's committed sequence and not the device's
/// scratch. The row's values themselves are pinned by value in
/// [`adapter_model_step_executor_prefill_and_decode_hold`].
#[test]
fn adapter_model_step_executor_runs_through_executor_flow_runtime() {
    let vocab = 32_u32;
    let (mut fixture, executor, _execution) = create_conforming_executor(vocab);
    let concrete = Rc::new(RefCell::new(executor));
    let shared: SharedExecutor = Rc::clone(&concrete) as SharedExecutor;

    let mut runtime = ExecutorFlowRuntime::over(
        shared,
        crate::fixture::clock(),
        Box::new(|_params| Ok(Box::new(LargestRemaining { suppress: None }))),
    )
    .expect("ExecutorFlowRuntime initialized over adapter executor");

    let authority = Arc::new(
        tenta_security::AuthorizationStateMachine::new().expect("secure installation entropy"),
    );
    authority
        .open(crate::fixture::security_context().expect("fixture context"))
        .expect("context opens");

    let prompt = vec![1_u32, 2, 3, 4];
    let mut plan = crate::fixture::flow_plan(
        Arc::clone(&authority),
        RequestId::new(101).expect("request id"),
        &prompt,
    )
    .expect("plan created");
    plan.prefill_chunk_tokens = prompt.len();

    let mut flow = runtime.open(plan).expect("flow opens over adapter");

    flow.choose_plan(&[tenta_core_types::PlanEpoch::initial()])
        .expect("a plan variant");

    // Prefill:
    flow.prefill().expect("prompt prefills");

    // Decode:
    flow.run_to_stop().expect("continuation runs");

    // Verify tokens were generated deterministically across the ABI.
    //
    // **These four values moved with the `TFS1` framing and that is the whole of the change.** The
    // fixture's row is the transform of the payload bytes followed by the poison, and the argmax
    // over that row is what the flow commits; a payload whose header now precedes the tokens is a
    // different byte string, so a different index wins. The pins that say the row is *correct* are
    // the byte-for-byte ones in `adapter_model_step_executor_prefill_and_decode_hold`; this one
    // says the whole flow is deterministic, and it still does.
    let generated = flow.generated();
    assert_eq!(generated.len(), 4);
    assert_eq!(generated, &[1, 2, 2, 2]);

    drop(flow);
    drop(runtime);
    let executor = Rc::try_unwrap(concrete)
        .expect("the concrete executor is recoverable after the flow aliases are released")
        .into_inner();
    executor
        .into_resource_owner()
        .close()
        .unwrap_or_else(|_| panic!("resources close after the full serving flow"));
    fixture.shutdown_checked();
}

#[test]
fn adapter_model_step_executor_owner_recovery_waits_for_every_alias() {
    let (mut fixture, executor, _execution) = create_conforming_executor(32);
    let concrete = Rc::new(RefCell::new(executor));
    let alias = Rc::clone(&concrete);

    let concrete = match Rc::try_unwrap(concrete) {
        Ok(_) => panic!("owner recovery must refuse while an executor alias exists"),
        Err(concrete) => concrete,
    };
    assert_eq!(Rc::strong_count(&concrete), 2);
    drop(alias);

    let executor = Rc::try_unwrap(concrete)
        .expect("owner recovery succeeds after the final alias is released")
        .into_inner();
    executor
        .into_resource_owner()
        .close()
        .unwrap_or_else(|_| panic!("recovered resources close"));
    fixture.shutdown_checked();
}

#[test]
fn adapter_model_step_executor_cleanup_retries_after_definite_progress() {
    let (mut fixture, executor) = create_cleanup_executor(32, false, true);
    let retained = executor
        .into_resource_owner()
        .close()
        .expect_err("a definite free refusal retains the owner for retry");
    assert!(matches!(
        retained.refusal(),
        tenta_device::plugin::PluginRefusal::PluginRefused {
            function: tenta_device::plugin::GroupFunction::Free,
            status: Status::BUSY,
        }
    ));
    assert_eq!(cleanup_snapshot(), (1, 1));

    retained
        .retry_close()
        .expect("retry completes the retained cleanup");
    assert_eq!(cleanup_snapshot(), (1, 3));
    fixture.shutdown_checked();
}

#[test]
fn adapter_model_step_executor_uncertain_cleanup_is_quarantined() {
    let (fixture, executor) = create_cleanup_executor(32, true, false);
    let retained = executor
        .into_resource_owner()
        .close()
        .expect_err("an uncertain unload refusal retains a quarantined owner");
    assert!(matches!(
        retained.refusal(),
        tenta_device::plugin::PluginRefusal::PluginPanicked {
            function: tenta_device::plugin::GroupFunction::UnloadRegion,
        }
    ));
    assert_eq!(cleanup_snapshot(), (1, 0));

    let retained = retained
        .retry_close()
        .expect_err("a quarantined owner refuses cleanup retry");
    assert_eq!(cleanup_snapshot(), (1, 0));
    drop(retained);
    drop(fixture);
}

/// Mutation caught: any widening of the slot check — admitting every slot, or reading the
/// declaration's *start* instead of its end as the count — leaves this test without the refusal
/// on slot 1 of a `1..=1` declaration, which is the whole of what it pins.
///
/// Mutation caught: turning the count into an inclusive id range (`contains`) refuses the only
/// valid slot, zero, which the prefill test's `admitted: 1, asked: 0` refusal would expose.
#[test]
fn adapter_model_step_executor_refuses_undeclared_slot() {
    let vocab = 64_u32;
    let (mut fixture, mut executor, _execution) = create_conforming_executor(vocab);

    // Serial concurrency declares request_slots: 1..=1 (slot 0 only).
    let undeclared_slot = RequestSlotId::new(1);
    let tokens = [1_u32, 2, 3];

    let prefill_refusal = executor
        .prefill(undeclared_slot, &tokens, 0, true)
        .expect_err("prefill with undeclared slot must refuse");
    assert!(
        matches!(
            prefill_refusal,
            crate::error::ServingRefusal::ConcurrencyNotDeclared {
                admitted: 1,
                asked: 1,
            }
        ),
        "{prefill_refusal:?}"
    );

    let decode_refusal = executor
        .decode(undeclared_slot, 4, 3)
        .expect_err("decode with undeclared slot must refuse");
    assert!(
        matches!(
            decode_refusal,
            crate::error::ServingRefusal::ConcurrencyNotDeclared {
                admitted: 1,
                asked: 1,
            }
        ),
        "{decode_refusal:?}"
    );

    executor
        .into_resource_owner()
        .close()
        .unwrap_or_else(|_| panic!("resources close after the slot refusal witness"));
    fixture.shutdown_checked();
}

// ---- ADR-0034 Stage 2: several resident models, one serving executor each, one process --------

/// Releases one resident model in the order the session requires — its workspace, then the model —
/// and then closes its executor's whole resource bundle, backend and device included.
fn retire_resident_model(port: &tenta_device::plugin::session::ModelPort, resident: ResidentModel) {
    let ResidentModel {
        executor,
        load,
        workspace,
        model,
        source,
        row,
        ..
    } = resident;
    release_bound_workspace(port, &source, row, &workspace);
    let ((), settled) = source
        .with_operation(row, |current| {
            match port
                .try_begin_call(ModelOperation::ReleaseModel)
                .expect("the model port admits a release")
            {
                ModelCall::ReleaseModel(call) => {
                    let mut prepared = call
                        .prepare(current, test_security_envelope(), &model)
                        .expect("the release is prepared");
                    prepared
                        .check_authenticated_owner()
                        .expect("the retained owner is this envelope");
                    prepared
                        .dispatch()
                        .settle_with(|result| result.expect("the model was released"));
                }
                other => panic!("the port answered {:?}", other.operation()),
            }
        })
        .expect("a source loan for the model's row");
    settled.expect("the source loan settles after the release");
    drop((load, workspace, model));
    // The device cannot close while its source row is admitted.
    source
        .retire_row(row)
        .expect("the source row retires after its model and workspace were released");
    executor
        .into_resource_owner()
        .close()
        .unwrap_or_else(|retained| {
            panic!(
                "the executor's resources did not close: {:?}",
                retained.refusal()
            )
        });
}

/// Two conforming resident models over one trusted host, each with its own executor.
fn two_resident_models(
    vocab: u32,
    policy: EventRetentionPolicy,
) -> (
    ConformingFixture,
    tenta_device::plugin::session::ModelPort,
    [ResidentModel; 2],
) {
    two_resident_models_over(
        InProcessAdapter::new(conforming_tables(), 1).expect("conforming tables are admitted"),
        vocab,
        policy,
    )
}

/// [`two_resident_models`] over `adapter` (a registered one is the adapter a core hosts).
fn two_resident_models_over(
    adapter: InProcessAdapter,
    vocab: u32,
    policy: EventRetentionPolicy,
) -> (
    ConformingFixture,
    tenta_device::plugin::session::ModelPort,
    [ResidentModel; 2],
) {
    let lock = tenta_device::plugin::fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let host = TrustedExecutionHost::from_owned(Box::new(adapter), 1, policy)
        .expect("trusted fixture host");
    let port = host.model_port();
    let execution = host.execution();
    // Each model on its own backend and device, and the session's one source parent with a row on
    // each device.
    let (first_backend, first_device) = open_model_device(&execution);
    let (second_backend, second_device) = open_model_device(&execution);
    let source = publish_model_source(&execution, &port, &[&first_device, &second_device]);
    assert_eq!(
        fixture::canonical_fixture_policy().seats,
        FIXTURE_WORKSPACE_SEATS,
        "the canonical workspace policy is what sizes the output allocation"
    );
    let seats = FIXTURE_WORKSPACE_SEATS;
    let first = seat_resident_model_on(
        &execution,
        &port,
        (first_backend, first_device),
        (&source, 0),
        vocab,
        seats,
        &|_| {},
    );
    let second = seat_resident_model_on(
        &execution,
        &port,
        (second_backend, second_device),
        (&source, 1),
        vocab,
        seats,
        &|_| {},
    );
    (
        ConformingFixture {
            _lock: lock,
            host: Some(host),
            source: None,
        },
        port,
        [first, second],
    )
}

/// The row a bound executor answers for one single step of `payload`, for the model sealed
/// `ordinal`-th: the unbound rule with the model's salt mixed into every byte.
fn resident_row_bits(payload: &[u8], row_bytes: usize, ordinal: u32) -> Vec<u32> {
    let mut row: Vec<u8> = (0..row_bytes)
        .map(|index| match payload.get(index) {
            Some(byte) => fixture_transform(*byte),
            None => fixture_tail(index),
        })
        .collect();
    for (index, byte) in row.iter_mut().enumerate() {
        *byte ^= fixture::resident_model_salt(ordinal, index);
    }
    row.as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect()
}

/// The row a bound executor's batched decode prepares for one step, for the model sealed
/// `ordinal`-th.
fn resident_batched_row(
    vocab: u32,
    ordinal: u32,
    slot: u32,
    token: u32,
    position: u64,
) -> Vec<f32> {
    let bytes: Vec<u8> = (0..(vocab as usize) * 4)
        .map(|index| {
            fixture::batched_row_byte(slot, token, position, index)
                ^ fixture::resident_model_salt(ordinal, index)
        })
        .collect();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect()
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

/// Everything one resident model's executor is asked in a round, checked against that model's
/// own rows and seats. `round` moves the tokens and positions so no row is a leftover of the last.
fn exercise_resident_model(
    executor: &mut AdapterModelStepExecutor,
    ordinal: u32,
    vocab: u32,
    round: u32,
) {
    let first = RequestSlotId::new(0);
    let second = RequestSlotId::new(1);
    let token = 5 + round;
    let position = u64::from(3 + round);
    let row = executor
        .decode(second, token, position)
        .expect("a single decode");
    assert_eq!(
        bits(&row),
        bits(&resident_batched_row(vocab, ordinal, 1, token, position)),
        "model {ordinal}'s decode was answered by another model's rows"
    );
    let steps = [
        crate::execute::BatchedStep {
            slot: first,
            token: 11 + round,
            position: u64::from(40 + round),
        },
        crate::execute::BatchedStep {
            slot: second,
            token: 22 + round,
            position: u64::from(50 + round),
        },
    ];
    assert_eq!(
        executor.decode_batched(&steps).expect("a batched decode"),
        2
    );
    for step in &steps {
        assert_eq!(
            bits(
                &executor
                    .decode(step.slot, step.token, step.position)
                    .expect("the prepared row")
            ),
            bits(&resident_batched_row(
                vocab,
                ordinal,
                step.slot.get(),
                step.token,
                step.position
            )),
            "model {ordinal}'s batched row was another model's"
        );
    }
}

/// **Two replicas in one plugin session: replica B's card is lost, replica A keeps serving**
/// (TF-P02-121). B's batched step answers `DEVICE_LOST` (the fixture's `step_rows` for the model
/// sealed second): B's executor answers `DeviceLost` (`503 device_lost`) for that step and every
/// later word, while A's batched decodes and seat words go on with the rows they answer without
/// the fault, and the session is not fenced. Over the unregistered adapter (the old rule) A's next
/// step is refused as the 3090 replicas were.
///
/// **Mutation.** Fence the session on the contained refusal (count `DeviceFenced` as uncertain in
/// `session.rs`): A's second batched decode is refused and the registered case fails.
#[test]
fn a_lost_device_ends_only_its_replica_in_one_session() {
    let vocab = 16_u32;
    let first = RequestSlotId::new(0);
    let second = RequestSlotId::new(1);
    let steps = |round: u32| {
        [
            crate::execute::BatchedStep {
                slot: first,
                token: 11 + round,
                position: u64::from(40 + round),
            },
            crate::execute::BatchedStep {
                slot: second,
                token: 22 + round,
                position: u64::from(50 + round),
            },
        ]
    };
    for registered in [true, false] {
        let adapter = if registered {
            InProcessAdapter::registered(
                conforming_tables(),
                1,
                tenta_device::plugin::lifecycle::LifecycleHandle::active(),
            )
        } else {
            InProcessAdapter::new(conforming_tables(), 1)
        }
        .expect("conforming tables are admitted");
        let (mut fixture, _port, [mut a, mut b]) =
            two_resident_models_over(adapter, vocab, serving_event_retention_policy());
        for executor in [&mut a.executor, &mut b.executor] {
            assert_eq!(executor.reserve_seat(first, 16).expect("seat 0"), None);
            assert_eq!(executor.reserve_seat(second, 16).expect("seat 1"), None);
        }
        assert_eq!(a.executor.decode_batched(&steps(0)).expect("A steps"), 2);
        // B's card is lost from here on.
        fixture::refuse_model_with(
            tenta_device::plugin::GroupFunction::StepRows,
            tenta_device::plugin::Status::DEVICE_LOST,
            Some(1),
        );
        let lost = b.executor.decode_batched(&steps(0));
        assert!(
            matches!(lost, Err(crate::ServingRefusal::DeviceLost { .. })),
            "{registered}: {lost:?}"
        );
        let after = a.executor.decode_batched(&steps(1));
        if !registered {
            assert!(
                matches!(after, Err(crate::ServingRefusal::DeviceLost { .. })),
                "the old rule fences the session: {after:?}"
            );
            assert!(
                fixture
                    .host
                    .as_ref()
                    .expect("the host")
                    .execution()
                    .terminally_fenced()
            );
            continue;
        }
        assert_eq!(after.expect("A steps after B's card is lost"), 2);
        for step in steps(1) {
            assert_eq!(
                bits(
                    &a.executor
                        .decode(step.slot, step.token, step.position)
                        .expect("the prepared row")
                ),
                bits(&resident_batched_row(
                    vocab,
                    0,
                    step.slot.get(),
                    step.token,
                    step.position
                )),
                "A's row after B's loss is not the row it answers without it"
            );
        }
        assert!(a.executor.truncate_seat(first, 0).is_ok());
        assert_eq!(a.executor.reserve_seat(first, 16).expect("A reseats"), None);
        assert!(
            matches!(
                b.executor.reserve_seat(first, 16),
                Err(crate::ServingRefusal::DeviceLost { .. })
            ),
            "B's seat words reach a lost card"
        );
        assert!(
            !fixture
                .host
                .as_ref()
                .expect("the host")
                .execution()
                .terminally_fenced()
        );
        fixture::configure(Behaviour::conforming());
        let _ = &mut fixture;
    }
}

/// **Two resident models in one process, each through its own serving executor.**
///
/// ADR-0034 Stage 2 asks for several models resident on one card in one process, and Stage 3 runs
/// every command through `AdapterModelStepExecutor`. Each executor owns its whole ADR-0026 bundle —
/// its own backend and device, the model sealed on that device, its executable and allocations —
/// over the one host. Their steps, batched decodes and seat operations are interleaved one call at
/// a time, and each answers only its own model's rows (the fixture mixes a resident model's
/// sealing ordinal into every row it answers) and its own workspace's seats.
///
/// **Mutation.** Binding the second executor with the first's `ModelBinding`, or building it over
/// the first's device: its rows and seats are the first model's, and this fails.
#[test]
fn two_resident_models_step_through_their_own_executors_interleaved() {
    let vocab = 16_u32;
    let (mut fixture, port, [mut a, mut b]) =
        two_resident_models(vocab, serving_event_retention_policy());
    assert_eq!(
        fixture::resident_model_ordinal(a.binding.model),
        Some(0),
        "the first executor's binding names the first model"
    );
    assert_eq!(
        fixture::resident_model_ordinal(b.binding.model),
        Some(1),
        "the second executor's binding names the second model"
    );
    assert_ne!(a.binding.workspace, b.binding.workspace);

    let first = RequestSlotId::new(0);
    let second = RequestSlotId::new(1);
    assert_eq!(a.executor.reserve_seat(first, 64).expect("A seat 0"), None);
    assert_eq!(b.executor.reserve_seat(first, 32).expect("B seat 0"), None);
    assert_eq!(b.executor.reserve_seat(second, 16).expect("B seat 1"), None);
    assert_eq!(a.executor.held_blocks(first), 4, "A's seat 0 is A's own");
    assert_eq!(a.executor.held_blocks(second), 0, "A reserved no seat 1");
    assert_eq!(b.executor.held_blocks(first), 2, "B's seat 0 is B's own");
    assert_eq!(b.executor.held_blocks(second), 1, "B's seat 1 is B's own");
    assert_eq!(
        a.executor.placement_report().expect("A's placement").free,
        fixture::FIXTURE_POOL_BLOCKS - 4,
        "A's pool counts only A's seats"
    );
    assert_eq!(
        b.executor.placement_report().expect("B's placement").free,
        fixture::FIXTURE_POOL_BLOCKS - 3,
        "B's pool counts only B's seats"
    );

    // Prefill chunks alternate between the two models, then single and batched decodes do.
    let row_bytes = (vocab as usize) * 4;
    for (index, chunk) in [[10_u32, 20, 30], [40, 50, 60]].iter().enumerate() {
        let at = (index * 3) as u64;
        for (executor, ordinal) in [(&mut a.executor, 0), (&mut b.executor, 1)] {
            let row = executor
                .prefill(first, chunk, at, true)
                .expect("a prefill chunk")
                .expect("a row");
            assert_eq!(
                bits(&row),
                resident_row_bits(
                    &crate::execute::seat_step_payload(chunk, at, first),
                    row_bytes,
                    ordinal
                ),
                "model {ordinal}'s prefill was answered by another model's rows"
            );
        }
    }
    for round in 0..3 {
        exercise_resident_model(&mut a.executor, 0, vocab, round);
        exercise_resident_model(&mut b.executor, 1, vocab, round);
    }

    // A truncation on one model's seat moves only that model's workspace.
    let held_by_b = b.executor.held_blocks(first);
    assert_ne!(
        held_by_b, 0,
        "B's seat 0 holds nothing, so this says nothing"
    );
    a.executor
        .truncate_seat(first, 0)
        .expect("A's seat truncated");
    assert_eq!(a.executor.held_blocks(first), 0);
    assert_eq!(
        b.executor.held_blocks(first),
        held_by_b,
        "A's truncation moved B's seat"
    );

    retire_resident_model(&port, a);
    retire_resident_model(&port, b);
    fixture.shutdown_checked();
}

/// **Retiring one executor leaves the other whole, and either order releases everything.**
///
/// For both orders: the first model's workspace and model are released and its executor's bundle
/// closed — executable, allocations, device and its own backend — while the other keeps reserving,
/// stepping and batching on its own rows. The second then retires the same way, the fixture holds
/// no device and no model, and the host shuts down, which it refuses while any typed child is
/// still live: nothing either bundle owned is left behind.
///
/// **Mutation.** A backend's `destroy` holding up on, or taking with it, another backend's devices
/// (the one-backend rule): the first close is refused, or the survivor's next step is. A `create`
/// refusing a second live backend: the second executor is never built.
#[test]
fn retiring_one_resident_executor_leaves_the_other_whole_in_either_order() {
    let vocab = 8_u32;
    for first_to_go in [0_usize, 1] {
        let (mut fixture, port, [a, b]) =
            two_resident_models(vocab, serving_event_retention_policy());
        let (retired, mut survivor, survivor_ordinal) = if first_to_go == 0 {
            (a, b, 1)
        } else {
            (b, a, 0)
        };
        let mut retired = retired;
        exercise_resident_model(&mut retired.executor, 1 - survivor_ordinal, vocab, 0);
        exercise_resident_model(&mut survivor.executor, survivor_ordinal, vocab, 0);

        retire_resident_model(&port, retired);
        assert_eq!(
            fixture::model_resource_snapshot().devices,
            1,
            "retiring one executor closed a device other than its own"
        );

        // The survivor is fully working: its seats, its single and batched steps, its own rows.
        let slot = RequestSlotId::new(1);
        survivor
            .executor
            .truncate_seat(slot, 0)
            .expect("the survivor truncates");
        assert_eq!(
            survivor
                .executor
                .reserve_seat(slot, 48)
                .expect("a reservation"),
            None
        );
        assert_eq!(survivor.executor.held_blocks(slot), 3);
        for round in 1..4 {
            exercise_resident_model(&mut survivor.executor, survivor_ordinal, vocab, round);
        }

        retire_resident_model(&port, survivor);
        let snapshot = fixture::model_resource_snapshot();
        assert_eq!(
            (snapshot.devices, snapshot.models),
            (0, 0),
            "order {first_to_go}: a device or model outlived both executors"
        );
        fixture.shutdown_checked();
    }
}

/// **The event-record bound counts live records, and executors that wait as they go never meet
/// it** (ADR-0036, amending ADR-0026's retention amendment).
///
/// Two executors share one typed session whose policy admits a single retained event record. Every
/// step waits each event it makes before it makes the next, and a successful wait retires the typed
/// front with its record, so both serve many interleaved steps and the session holds no record
/// between them. One event left live fills the bound: the next event-producing call is refused
/// with the bound's own refusal, before it reaches the backend, while neither executor's prompt
/// chunk or decode step meets it (neither mints a record), and waiting that event gives the credit
/// back. Retiring one executor leaves the other serving under the same bound.
///
/// This replaces the ADR-0026 witness that the two executors' steps filled the bound together and
/// that retiring one returned exactly its own records: waited records are no longer retained until
/// their producer retires, so there is nothing left for a retirement to return.
///
/// **Mutation.** Keep the waited record in the session (skip `forget_retired_event` in
/// `ExecutionFront::wait_event`): the second step is refused.
#[test]
fn the_event_record_bound_counts_live_records_and_waiting_executors_never_meet_it() {
    const DECODES_EACH: u64 = 64;
    let vocab = 8_u32;
    for first_to_go in [0_usize, 1] {
        let policy = EventRetentionPolicy::new(NonZeroUsize::new(1).expect("a nonzero allowance"));
        let (mut fixture, port, [mut a, mut b]) = two_resident_models(vocab, policy);
        let execution = fixture
            .host
            .as_ref()
            .expect("the fixture host is still owned")
            .execution();
        let slot = RequestSlotId::new(0);
        for step in 0..DECODES_EACH {
            a.executor.decode(slot, 7, step).expect("A decodes");
            b.executor.decode(slot, 7, step).expect("B decodes");
            assert_eq!(execution.retained_record_counts().session_events, 0);
        }

        // One live event fills the bound for both executors.
        let held = execution
            .copy_from_host(a.executor.input_allocation(), 0, &[1])
            .expect("a copy left live");
        // The bound's own refusal: the next event-producing call, refused before it reaches the
        // backend.
        let refusal = execution
            .copy_from_host(a.executor.input_allocation(), 0, &[2])
            .expect_err("the bound admitted a copy past the one live record");
        assert!(
            refusal.to_string().contains("copy_from_host"),
            "a full record bound answered {refusal:?}"
        );
        // **A prompt chunk is admitted while the bound is full**: a bound executor sends it as a
        // call of group 31 (`ModelStepExecutor::prefills_rows`), which mints no event record, as
        // its decode step word mints none (ADR-0038).
        for executor in [&mut a.executor, &mut b.executor] {
            executor
                .prefill(slot, &[7], 0, true)
                .expect("a prompt call needs no event record");
        }
        // And a decode is admitted while the bound is full, because it mints no record.
        for executor in [&mut a.executor, &mut b.executor] {
            executor
                .decode(slot, 7, 99)
                .expect("a step word needs no event record");
        }
        execution
            .wait_event(&held, u64::MAX)
            .expect("the live copy settles");

        let (retired, mut survivor) = if first_to_go == 0 { (a, b) } else { (b, a) };
        retire_resident_model(&port, retired);
        for step in 0..DECODES_EACH {
            survivor
                .executor
                .decode(slot, 7, 100 + step)
                .expect("the survivor keeps serving under the same bound");
        }
        assert_eq!(execution.retained_record_counts().session_events, 0);
        retire_resident_model(&port, survivor);
        drop((held, execution));
        fixture.shutdown_checked();
    }
}

// ---- ADR-0036: the host keeps a bounded number of event records over an indefinite run ---------

/// How many steps each long run takes.
const LONG_RUN_STEPS: u64 = 100_000;
/// The width of the batched long run, and the seats its workspace declares.
const LONG_RUN_WIDTH: u32 = 4;
/// The steps after which the record counts must have settled.
const LONG_RUN_WARM_UP: u64 = 16;
/// How often a long run samples the record counts after the warm-up.
const LONG_RUN_SAMPLE_EVERY: u64 = 1_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LongRunShape {
    /// One `decode` a step: an input copy, an execute and an output copy, each waited.
    Single,
    /// One `decode_batched` of [`LONG_RUN_WIDTH`] seats a step, then the `decode` of each seat
    /// taking its prepared row: one output copy a row, each waited.
    Batched,
}

/// A workspace of [`LONG_RUN_WIDTH`] seats and its bound executor over `execution`.
fn long_run_model(
    execution: &tenta_device::plugin::session::ExecutionFront,
    port: &tenta_device::plugin::session::ModelPort,
    vocab: u32,
) -> ResidentModel {
    seat_resident_model_with_seats(execution, port, vocab, LONG_RUN_WIDTH)
}

/// Runs `steps` steps of `shape` and returns the session's record counts after the warm-up,
/// asserting every later sample equals them and that the typed session and its transport hold no
/// terminal record: the counts stay constant however long the executor serves.
fn run_long(
    executor: &mut AdapterModelStepExecutor,
    execution: &tenta_device::plugin::session::ExecutionFront,
    shape: LongRunShape,
    steps: u64,
) -> tenta_device::plugin::session::SessionRecordCounts {
    let mut settled = None;
    for step in 0..steps {
        match shape {
            LongRunShape::Single => {
                executor
                    .decode(RequestSlotId::new(0), 7, step)
                    .unwrap_or_else(|refusal| panic!("step {step}: {refusal}"));
            }
            LongRunShape::Batched => {
                let batch: Vec<crate::execute::BatchedStep> = (0..LONG_RUN_WIDTH)
                    .map(|slot| crate::execute::BatchedStep {
                        slot: RequestSlotId::new(slot),
                        token: 7,
                        position: step,
                    })
                    .collect();
                let rows = executor
                    .decode_batched(&batch)
                    .unwrap_or_else(|refusal| panic!("batch {step}: {refusal}"));
                assert_eq!(rows, LONG_RUN_WIDTH as usize, "batch {step}");
                for seat in &batch {
                    executor
                        .decode(seat.slot, seat.token, seat.position)
                        .unwrap_or_else(|refusal| panic!("row {step}: {refusal}"));
                }
            }
        }
        let taken = step + 1;
        if taken == LONG_RUN_WARM_UP.min(steps) {
            let counts = execution.retained_record_counts();
            assert_eq!(
                counts.session_events, 0,
                "{shape:?}: waited session records"
            );
            assert_eq!(
                counts.transport.live, 0,
                "{shape:?}: live records between steps"
            );
            assert_eq!(
                counts.transport.pending, 0,
                "{shape:?}: pending reservations"
            );
            assert_eq!(counts.transport.terminal, 0, "{shape:?}: terminal records");
            settled = Some(counts);
        } else if taken > LONG_RUN_WARM_UP && taken % LONG_RUN_SAMPLE_EVERY == 0 {
            assert_eq!(
                Some(execution.retained_record_counts()),
                settled,
                "{shape:?}: the record counts moved at step {taken}"
            );
        }
    }
    settled.expect("the run passed its warm-up")
}

/// The in-process long run: the session and the in-process adapter it owns.
fn long_run_in_process(shape: LongRunShape, steps: u64) {
    let vocab = 8_u32;
    let lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let host = TrustedExecutionHost::from_owned(
        Box::new(
            InProcessAdapter::new(conforming_tables(), 1).expect("conforming tables are admitted"),
        ),
        1,
        long_run_policy(),
    )
    .expect("trusted fixture host");
    let port = host.model_port();
    let execution = host.execution();
    let mut resident = long_run_model(&execution, &port, vocab);
    let mut fixture = ConformingFixture {
        _lock: lock,
        host: Some(host),
        source: None,
    };
    let settled = run_long(&mut resident.executor, &execution, shape, steps);
    // **No execute, so no watermark, in either shape** (ADR-0038): a bound executor's decode is a
    // step word that mints no event, so there is nothing for the registry to watermark. Before
    // ADR-0038 the single-step shape ran `execute` and kept exactly one.
    assert_eq!(
        settled.transport.watermarks, 0,
        "{shape:?}: a step word mints no event, so there is no execute watermark"
    );
    retire_resident_model(&port, resident);
    drop(execution);
    fixture.shutdown_checked();
}

/// The session's own policy for a long run: a handful of live records, which a server that waits
/// as it goes never reaches.
fn long_run_policy() -> EventRetentionPolicy {
    EventRetentionPolicy::new(NonZeroUsize::new(4).expect("a nonzero allowance"))
}

/// The worker long run: the session and bridge client sampled as the run goes, and the worker's
/// own registry read from the adapter its exit retains. The endpoint is closed with the serving
/// resources live, so the worker's registry is read as it stood while serving rather than after a
/// teardown that would retire every producer and prune its records anyway.
///
/// Returns the client-side settled counts and the worker's counts at its exit.
fn long_run_worker(
    shape: LongRunShape,
    steps: u64,
) -> (
    tenta_device::plugin::session::SessionRecordCounts,
    tenta_device::plugin::session::EventRecordCounts,
) {
    let vocab = 8_u32;
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let (core_stream, worker_stream) = UnixStream::pair().expect("worker socket pair");
    let (counts_sender, counts_receiver) = mpsc::sync_channel(1);
    let (summary_sender, summary_receiver) = mpsc::sync_channel(1);
    let (ack_sender, ack_receiver) = mpsc::sync_channel(1);
    let worker = std::thread::spawn(move || {
        let mut original = tenta_device::plugin::bridge::WorkerServeBody::holding(
            tenta_device::plugin::bridge::WorkerAdapterInput::Construct,
            worker_stream,
            1,
        );
        original.construct(|| InProcessAdapter::new(conforming_tables(), 1));
        let exit = serve(std::pin::Pin::new(&mut original));
        let counts = match &exit {
            WorkerExit::PeerClosed { .. } => Ok(exit
                .original()
                .adapter()
                .expect("the original worker adapter")
                .event_record_counts()),
            WorkerExit::CleanShutdown { .. } => Err("clean shutdown".to_owned()),
            WorkerExit::Refused { .. } => {
                Err(format!("refused: {:?}", exit.original().dispatch_refusal()))
            }
            WorkerExit::Quarantined { .. } => Err(format!(
                "quarantined: {:?}",
                exit.original().dispatch_refusal()
            )),
        };
        if let Err(error) = counts_sender.send(counts) {
            let _closing = (exit, error);
            loop {
                std::thread::park();
            }
        }
        hold_worker_exit(exit, summary_sender, ack_receiver)
    });
    let host = TrustedExecutionHost::from_owned(
        Box::new(BridgeClient::new(core_stream, 1)),
        1,
        long_run_policy(),
    )
    .expect("trusted worker host");
    let port = host.model_port();
    let execution = host.execution();
    let mut resident = long_run_model(&execution, &port, vocab);
    let settled = run_long(&mut resident.executor, &execution, shape, steps);
    // Every owner of the endpoint goes, and the worker sees the peer close at a frame boundary.
    drop((resident, port, execution, host));
    let worker_counts = counts_receiver
        .recv_timeout(WORKER_EXIT_DEADLINE)
        .expect("the long-run worker retained its counts")
        .unwrap_or_else(|exit| panic!("the long-run worker ended by {exit}"));
    let summary = summary_receiver
        .recv_timeout(WORKER_EXIT_DEADLINE)
        .expect("the long-run worker retained its exit");
    assert_eq!(summary.class, WorkerExitClass::PeerClosed);
    ack_sender
        .send(WorkerExitAck)
        .expect("the long-run worker awaits acknowledgement");
    let deadline = Instant::now() + WORKER_EXIT_DEADLINE;
    while !worker.is_finished() {
        assert!(Instant::now() < deadline, "the long-run worker did not end");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        worker.join().expect("the long-run worker did not panic"),
        WorkerCompletion::Acknowledged
    );
    (settled, worker_counts)
}

/// **A hundred thousand steps through `AdapterModelStepExecutor` keep the host's event records
/// constant** (ADR-0036), in process and through a worker, one row and four rows a step.
///
/// ADR-0034 Stage 3 S2a measured the adapter path's resident memory growing 8.5–18 KB a token on
/// the card: the session and the event registry kept one record per waited event until its
/// producer retired, which never happens while an executor serves. After the warm-up every sample
/// of the session's records and of its transport's registry — live, pending, terminal, the
/// submit/dispatch index and the execute watermarks — equals the settled one; there is no terminal
/// record at all, and one execute watermark stands for every execute the single run made. Through
/// a worker, the worker's own registry is read at its exit and equals the one a
/// [`LONG_RUN_WARM_UP`]-step run leaves.
///
/// **Mutations** (each fails this test; see `evidence/TF-P02-029/stage3-s2c-2026-09-22.md`):
/// - rule 1 off, an execute's wait keeps its identity tombstone: the single runs' terminal count
///   is not zero;
/// - rule 2 off, a front-retiring wait keeps its terminal record: every run's terminal count is
///   not zero;
/// - the session keeps a waited record (`forget_retired_event` skipped): `session_events` is not
///   zero and the second step is refused by the record bound;
/// - the worker waits with the raw `WaitEvent` opcode: the worker's exit counts differ from the
///   warm-up run's.
#[test]
fn a_hundred_thousand_steps_keep_the_host_event_records_constant() {
    for shape in [LongRunShape::Single, LongRunShape::Batched] {
        long_run_in_process(shape, LONG_RUN_STEPS);
        let (warm, warm_worker) = long_run_worker(shape, LONG_RUN_WARM_UP);
        let (long, long_worker) = long_run_worker(shape, LONG_RUN_STEPS);
        assert_eq!(
            long, warm,
            "{shape:?}: the client-side counts depend on the run length"
        );
        assert_eq!(
            long_worker, warm_worker,
            "{shape:?}: the worker's registry grew with the run"
        );
        assert_eq!(
            long_worker.terminal, 0,
            "{shape:?}: worker terminal records"
        );
        assert_eq!(long_worker.live, 0, "{shape:?}: worker live records");
    }
}

// ---- ADR-0037: the serving-support words through the adapter --------------------------------------

/// **The prefix-store budget the composition names reaches the store, and zero refuses every park.**
///
/// The RAM tier's silent failure on the adapter path was a budget nobody set: the store answered
/// every park `false`. Here the budget crosses at construction. A budget of zero turns the store
/// off — the park is a miss and the room is zero — and a budget of two of the widest prefixes parks
/// and unparks one. A budget change while a prefix is parked is refused, and allowed once it is
/// dropped.
///
/// **Mutation.** `AdapterModelStepExecutor::new` not calling `set_prefix_store_budget`: the park at
/// zero lands (the fixture's own store has room) and the first assertion fails.
#[test]
fn a_prefix_budget_from_the_composition_reaches_the_store_and_zero_refuses_every_park() {
    let slot = RequestSlotId::new(1);
    let positions = 2 * fixture::FIXTURE_BLOCK_POSITIONS as usize;

    let (mut fixture, mut executor, _binding, _port, _workspace) =
        create_model_bound_parts_with(8, Behaviour::conforming(), &|options| {
            options.prefix_store_budget = Some(0);
        });
    assert!(
        !executor
            .park_prefix(slot, positions, 77)
            .expect("a miss, not an error"),
        "a store with a zero budget kept a prefix"
    );
    assert_eq!(executor.parked_prefix_capacity(), 0);
    fixture.shutdown();
    drop(fixture);

    let budget = 2 * fixture::FIXTURE_WIDEST_PARKED_PREFIX_BYTES;
    let (mut fixture, mut executor, _binding, _port, _workspace) =
        create_model_bound_parts_with(8, Behaviour::conforming(), &|options| {
            options.prefix_store_budget = Some(budget);
        });
    assert_eq!(executor.parked_prefix_capacity(), 2);
    assert!(
        executor
            .park_prefix(slot, positions, 77)
            .expect("the park answered"),
        "a store with room refused the park"
    );
    assert_eq!(
        executor
            .unpark_prefix(slot, 77)
            .expect("the unpark answered"),
        Some(positions),
        "the parked prefix did not come back"
    );
    assert!(
        executor.set_prefix_store_budget(0).is_err(),
        "the budget moved under a parked prefix"
    );
    assert!(executor.drop_parked_prefix(77).expect("a drop"));
    executor
        .set_prefix_store_budget(0)
        .expect("an empty store takes a new budget");
    assert!(
        !executor
            .park_prefix(slot, positions, 78)
            .expect("a miss, not an error"),
        "the budget set after construction did not reach the store"
    );
    fixture.shutdown();
}

/// **A budget with no workspace to give it to is refused at construction, and the options come
/// back whole.**
#[test]
fn a_prefix_budget_without_a_model_binding_is_refused_at_construction() {
    let (mut fixture, resources) = create_conforming_adapter_and_handles(8);
    let mut options = executor_options(resources, 8);
    options.prefix_store_budget = Some(4096);
    let refused = AdapterModelStepExecutor::new(options).expect_err("a budget with no binding");
    assert_eq!(
        refused.refusal(),
        &tenta_device::plugin::PluginRefusal::MalformedBuffer {
            function: tenta_device::plugin::GroupFunction::SetPrefixStoreBudget
        }
    );
    let options = refused.into_options();
    assert_eq!(options.prefix_store_budget, Some(4096));
    drop(options);
    fixture.shutdown();
}

/// **The placement ledger is answered only when it agrees with the pool, and refused by value when
/// it does not.**
///
/// The conforming fixture's ledger is its own and its cache is the pool `get_seat_capacity`
/// reports. The misbehaving fixture answers a ledger that admits on its own — every derived figure
/// follows — but whose cache is one byte more than the pool: the adapter refuses it, naming both.
///
/// **Mutation.** Drop the `ledger.cache != pool.cache_bytes` comparison from
/// `AdapterModelStepExecutor::placement_ledger`: the misbehaving ledger is answered.
#[test]
fn a_placement_ledger_that_disagrees_with_the_pool_is_refused_by_value() {
    let (mut fixture, executor, _binding) = create_model_bound_executor(8);
    let ledger = executor.placement_ledger().expect("a ledger");
    assert_eq!(ledger, fixture::fixture_placement_ledger());
    assert_eq!(
        Some(ledger.cache),
        executor.placement_report().map(|report| report.cache_bytes),
        "the conforming ledger's cache is the pool"
    );
    fixture.shutdown();
    drop(fixture);

    let (mut fixture, executor, _binding, _port, _workspace) = create_model_bound_parts_with(
        8,
        Behaviour {
            ledger_disagrees_with_pool: true,
            ..Behaviour::conforming()
        },
        &|_| {},
    );
    let pool = executor
        .placement_report()
        .map(|report| report.cache_bytes)
        .expect("a pool");
    match executor.placement_ledger() {
        Err(crate::error::ServingRefusal::ExecutorRefused { reason, .. }) => {
            assert!(
                reason.contains(&(pool + 1).to_string()) && reason.contains(&pool.to_string()),
                "the refusal names both figures: {reason}"
            );
        }
        other => panic!("a ledger that disagrees with the pool was answered: {other:?}"),
    }
    fixture.shutdown();
}

/// **The occupancy a bound executor reports is the backend's word for the seat that last ran.**
///
/// Unknown before any step; the fixture's device time for a three-token prefill, then for a
/// one-token decode; a decode claimed from a batched step's row reports the whole batch's time,
/// which the backend gives every seat the batch moved; and unknown again once that seat is released.
/// The fixture's figures are exact nanoseconds no host clock produces, so an executor that reports
/// its own wall time fails by value.
///
/// **Mutation.** `last_device_occupancy` answering `self.last_occupancy` for a bound executor; not
/// setting `last_slot` on the prepared-row path (the decode reports the one-token figure of slot 1):
/// each fails.
#[test]
fn a_bound_executor_reports_the_backends_occupancy_unknown_until_a_step() {
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    let first = RequestSlotId::new(0);
    let second = RequestSlotId::new(1);
    assert_eq!(executor.last_device_occupancy(), None, "before any step");

    assert_eq!(executor.reserve_seat(second, 16).expect("an answer"), None);
    executor
        .prefill(second, &[1, 2, 3], 0, true)
        .expect("a prefill");
    assert_eq!(
        executor.last_device_occupancy(),
        Some(Duration::from_nanos(fixture::fixture_step_occupancy(3)))
    );
    executor.decode(second, 7, 3).expect("a decode");
    assert_eq!(
        executor.last_device_occupancy(),
        Some(Duration::from_nanos(fixture::fixture_step_occupancy(1)))
    );

    let steps = [
        crate::execute::BatchedStep {
            slot: first,
            token: 11,
            position: 0,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: 22,
            position: 4,
        },
    ];
    assert_eq!(executor.decode_batched(&steps).expect("a batch"), 2);
    executor
        .decode(first, 11, 0)
        .expect("seat 0's prepared row");
    assert_eq!(
        executor.last_device_occupancy(),
        Some(Duration::from_nanos(fixture::fixture_step_occupancy(2))),
        "the batch's device time"
    );
    assert_eq!(
        executor.backend_step_occupancy().expect("the word"),
        executor.last_device_occupancy()
    );

    executor.release_seat(first).expect("seat 0 released");
    assert_eq!(
        executor.last_device_occupancy(),
        None,
        "a released seat has run no step for whoever takes it next"
    );
    fixture.shutdown();
}

/// **A backend that never declares group 16 leaves the executor reporting wall time.**
///
/// `last_device_occupancy` asks the backend's own `last_step_occupancy` only when it can — a
/// plugin whose tables never offer `ServingSupport` refuses that ask with `CAPABILITY_WITHOUT_GROUP`,
/// and the documented fallback for exactly that refusal is the wall time the executor always kept,
/// not `None`. The fixture's step occupancy is an exact, impossible-from-a-host-clock nanosecond
/// figure, so a `Duration` that is *not* that figure is what proves the wall clock, and not the
/// backend, answered.
///
/// **Mutation.** Answering `None` instead of `self.last_occupancy` for `CAPABILITY_WITHOUT_GROUP`
/// (or `CAPABILITY_WITHOUT_FUNCTION`): the `Some` assertion below fails.
#[test]
fn an_executor_without_group_16_falls_back_to_wall_time_occupancy() {
    let mut tables = conforming_tables();
    tables.serving_support = OptionalApiTable::absent(ServingSupportApi::empty());
    let (mut fixture, mut executor, _binding, _port, _workspace) =
        create_model_bound_parts_with_tables(8, Behaviour::conforming(), tables, &|_| {});
    let second = RequestSlotId::new(1);
    assert_eq!(executor.last_device_occupancy(), None, "before any step");

    assert_eq!(executor.reserve_seat(second, 16).expect("an answer"), None);
    executor
        .prefill(second, &[1, 2, 3], 0, true)
        .expect("a prefill");
    let occupancy = executor
        .last_device_occupancy()
        .expect("the wall time stands in for a backend that never declared the group");
    assert_ne!(
        occupancy,
        Duration::from_nanos(fixture::fixture_step_occupancy(3)),
        "the backend's exact figure would mean the fallback asked a backend that has no group 16"
    );
    assert!(matches!(
        executor.backend_step_occupancy(),
        Err(crate::error::ServingRefusal::ExecutorRefused { .. })
    ));
    fixture.shutdown();
}

/// A `last_step_occupancy` that group 16 offers, and that refuses every call it is asked, with a
/// status the fallback's `CAPABILITY_WITHOUT_*` match does not name.
extern "C" fn occupancy_call_always_errors(
    _seat: *const SeatContextRepr,
    _out: *mut u64,
) -> Status {
    Status::INVALID
}

/// **When the backend offers group 16 and its `last_step_occupancy` call itself errors, the
/// executor reports unknown occupancy, not the wall time.**
///
/// Only the two `CAPABILITY_WITHOUT_*` refusals — a backend that never offered the word at all —
/// fall back to the wall clock. Every other refusal answers `None`: a backend that offers the word
/// and then fails to give it back is not a backend the wall clock may silently stand in for.
///
/// **Mutation.** Widening the fallback's `matches!` to cover every refusal, or replacing the
/// `Err(_) => None` arm with the same fallback: the `None` assertion below fails.
#[test]
fn an_executor_reports_unknown_occupancy_when_the_backends_own_call_errors() {
    let mut tables = conforming_tables();
    tables.serving_support.table.last_step_occupancy = Some(occupancy_call_always_errors);
    let (mut fixture, mut executor, _binding, _port, _workspace) =
        create_model_bound_parts_with_tables(8, Behaviour::conforming(), tables, &|_| {});
    let second = RequestSlotId::new(1);
    assert_eq!(executor.reserve_seat(second, 16).expect("an answer"), None);
    executor
        .prefill(second, &[1, 2, 3], 0, true)
        .expect("a prefill");
    assert_eq!(
        executor.last_device_occupancy(),
        None,
        "a backend that offers the word and then fails to answer it is not the wall clock's cue"
    );
    assert!(matches!(
        executor.backend_step_occupancy(),
        Err(crate::error::ServingRefusal::ExecutorRefused { .. })
    ));
    fixture.shutdown();
}

// ---- ADR-0034 Stage 3, S4: the events the composition root prints ------------------------------

/// Collects every [`ExecutorEvent`] the executor reports, for a witness that asserts them by value.
#[derive(Clone, Default)]
struct RecordedEvents(std::rc::Rc<std::cell::RefCell<Vec<crate::execute::ExecutorEvent>>>);

impl RecordedEvents {
    fn observer(&self) -> crate::execute::ExecutorObserver {
        let recorded = self.0.clone();
        std::rc::Rc::new(move |event: &crate::execute::ExecutorEvent| {
            recorded.borrow_mut().push(event.clone());
        })
    }

    fn taken(&self) -> Vec<crate::execute::ExecutorEvent> {
        std::mem::take(&mut self.0.borrow_mut())
    }
}

/// **Every event the adapter executor reports, by value.**
///
/// The direct path prints five lines and four `.campaign` probes parse them; the adapter executor
/// is a library type and prints nothing, so it hands the same facts to an observer and the binary
/// writes the one spelling (ADR-0034 Stage 3, S4). This is the values half — that each event
/// happens, once, with the figures the backend answered.
///
/// **Mutation.** Reporting `recycles_blocks` from a compiled `true` rather than from the pool;
/// discarding `truncate_seat`'s recovered count; not reporting a short reservation; reporting the
/// batch's slots as its regions when the two differ; reporting `seat: 0` for every truncation: each
/// fails here.
#[test]
fn the_executor_reports_every_event_by_value() {
    use crate::execute::ExecutorEvent;
    let events = RecordedEvents::default();
    let installed = events.clone();
    let (mut fixture, mut executor, _binding, port, workspace) = create_model_bound_parts_with(
        8,
        Behaviour::conforming(),
        &move |options: &mut AdapterModelStepExecutorOptions| {
            options.observer = Some(installed.observer());
        },
    );
    // Said once, when the executor is built, and read off the pool the backend reports.
    assert_eq!(
        events.taken(),
        vec![ExecutorEvent::RecyclesBlocks { recycles: true }],
        "the executor did not say whether its backend's cache gives blocks back"
    );

    let first = RequestSlotId::new(0);
    let second = RequestSlotId::new(1);
    // A reservation the pool grants says nothing; one it cannot says how short it was.
    let whole_pool = (fixture::FIXTURE_POOL_BLOCKS * fixture::FIXTURE_BLOCK_POSITIONS) as usize;
    assert_eq!(
        executor
            .reserve_seat(first, whole_pool)
            .expect("a reservation"),
        None
    );
    assert!(
        events.taken().is_empty(),
        "a granted reservation said something"
    );
    let positions = whole_pool + fixture::FIXTURE_BLOCK_POSITIONS as usize;
    let short = executor
        .reserve_seat(second, positions)
        .expect("a reservation that comes up short is an answer, not an error")
        .expect("the pool is already spent");
    assert_eq!(
        events.taken(),
        vec![ExecutorEvent::PoolShort {
            slot: second.get(),
            positions,
            wanted_blocks: short.0,
            room_blocks: short.1,
        }],
        "the short reservation was not reported with the backend's own two figures"
    );

    // A truncation that recovers blocks says how many; one that recovers none says nothing.
    executor.truncate_seat(first, 0).expect("a truncation");
    let returned = events.taken();
    assert_eq!(returned.len(), 1, "{returned:?}");
    let Some(ExecutorEvent::BlocksReturned {
        seat,
        kept_positions,
        blocks,
    }) = returned.first()
    else {
        panic!("the truncation reported {returned:?}");
    };
    assert_eq!((*seat, *kept_positions), (first.get(), 0));
    assert!(*blocks > 0, "a truncation reported no blocks back");
    executor
        .truncate_seat(first, 0)
        .expect("a second truncation");
    assert!(
        events.taken().is_empty(),
        "a truncation that recovered nothing was reported as if it had"
    );

    // **And the same on a seat that is not seat zero** (CRITIC-PROTOCOL §3). The only truncation
    // this file used to witness was slot zero's, and it asserted `0 == 0`: a `seat` field compiled
    // to a constant zero — or read off the last slot touched, or off the batch's first step — was
    // reported as the truth about every other seat and nothing said so. The pool is whole again
    // after the truncation above, so the second seat can take a real reservation of its own.
    let second_positions = (4 * fixture::FIXTURE_BLOCK_POSITIONS) as usize;
    assert_eq!(
        executor
            .reserve_seat(second, second_positions)
            .expect("a reservation the whole pool grants"),
        None
    );
    let _ = events.taken();
    executor
        .truncate_seat(second, 0)
        .expect("a truncation on the second seat");
    assert_eq!(
        events.taken(),
        vec![ExecutorEvent::BlocksReturned {
            seat: second.get(),
            kept_positions: 0,
            blocks: 4,
        }],
        "the second seat's truncation was not reported as the second seat's"
    );

    // A batched dispatch says how wide it was, which slots it carried and which regions the
    // backend was handed for them.
    let steps = [
        crate::execute::BatchedStep {
            slot: first,
            token: 5,
            position: 0,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: 6,
            position: 0,
        },
    ];
    assert_eq!(
        executor.decode_batched(&steps).expect("a batched dispatch"),
        2
    );
    assert_eq!(
        events.taken(),
        vec![ExecutorEvent::BatchedDecodeDispatched {
            width: 2,
            slots: vec![first.get(), second.get()],
            regions: vec![first.get(), second.get()],
        }],
        "the batched dispatch was not reported with both lists"
    );

    // A refused offer says so, because the serving core takes it as "nothing prepared".
    release_bound_workspace(&port, fixture.source(), 0, &workspace);
    let after = [
        crate::execute::BatchedStep {
            slot: first,
            token: 9,
            position: 1,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: 10,
            position: 1,
        },
    ];
    executor
        .decode_batched(&after)
        .expect_err("a batch on a released workspace is refused");
    let refused = events.taken();
    assert!(
        matches!(
            refused.first(),
            Some(ExecutorEvent::BatchedOfferRefused { width: 2, .. })
        ),
        "the refused offer was not reported: {refused:?}"
    );
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **The per-step trace has a producer, and this is it** (ADR-0034 Stage 3, S6; the S6/S7
/// review's fourth finding).
///
/// `tenta --diagnostics gate-trace` asks the executor to report every decode step's wall clock and the device
/// time inside it; `tenta`'s observer keeps the series and `tenta gate` prints it. Nothing held
/// the emission: deleting the `ExecutorEvent::DecodeStepTimed` report from
/// `AdapterModelStepExecutor::decode` left every suite green, and a traced run would then have
/// printed a trace with no steps in it — a diagnostic that says nothing while looking like it
/// says nothing happened.
///
/// Both halves, because either alone would be a lie: an executor nobody asked to trace reports
/// nothing and pays for no clock, and one that was asked reports exactly one event per step, with
/// the call's own wall clock and the occupancy the backend answered for that step.
///
/// **Mutation.** Delete the report from `decode` (the whole `if row.is_ok()` block), or report it
/// for a step that refused, or leave `traces_steps` compiled to `false`: each fails a half below.
#[test]
fn a_traced_decode_step_reports_its_wall_clock_and_device_time() {
    use crate::execute::ExecutorEvent;
    let events = RecordedEvents::default();
    let installed = events.clone();
    let (mut fixture, executor, _binding, port, workspace) = create_model_bound_parts_with(
        8,
        Behaviour::conforming(),
        &move |options: &mut AdapterModelStepExecutorOptions| {
            options.observer = Some(installed.observer());
        },
    );
    let timed = |recorded: Vec<ExecutorEvent>| -> Vec<(Duration, Option<Duration>)> {
        recorded
            .into_iter()
            .filter_map(|event| match event {
                ExecutorEvent::DecodeStepTimed { call, occupancy } => Some((call, occupancy)),
                _ => None,
            })
            .collect()
    };
    let slot = RequestSlotId::new(0);
    let mut executor = executor;
    let _ = events.taken();

    // **The control.** The default is off, so an ordinary served step takes no clock it would not
    // otherwise take and reports nothing.
    executor.decode(slot, 11, 5).expect("an untraced step");
    assert!(
        timed(events.taken()).is_empty(),
        "a step nobody asked to trace reported one"
    );

    // **Asked to trace, every step reports once**, which is what `--diagnostics gate-trace` switches on.
    let mut executor = executor.tracing_steps(true);
    for (token, position) in [(12_u32, 6_u64), (13, 7)] {
        executor
            .decode(slot, token, position)
            .expect("a traced step");
        let occupancy = executor.last_device_occupancy();
        let reported = timed(events.taken());
        assert_eq!(
            reported.len(),
            1,
            "a traced step reported {} events rather than one",
            reported.len()
        );
        let (call, said) = reported[0];
        assert!(
            call > Duration::ZERO,
            "a traced step reported no wall clock at all"
        );
        // The device half is the backend's own answer for that step, not a second measurement of
        // the call: `call - occupancy` is the host time inside the step, which is the quantity the
        // trace exists to show, and it is nothing if the two are the same number twice.
        assert_eq!(
            said, occupancy,
            "the trace reported an occupancy the backend never answered"
        );
        assert!(
            said.is_some(),
            "this backend reports a step's device time and the trace dropped it"
        );
    }

    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **`recycles_blocks` is read off the pool, not compiled in.**
///
/// An executor over a backend it cannot ask for a pool says its cache gives no blocks back, which
/// is what `ModelEngine::recycles_blocks` answers by default and what lets a probe tell "there is
/// no pool" from "the pool did not recycle". Its own test, because the fixture's behaviour lock is
/// held for the life of a fixture and two of them cannot be open at once.
///
/// **Mutation.** Reporting a compiled `true`: this fails, while
/// `the_executor_reports_every_event_by_value` — whose backend does have a pool — does not.
#[test]
fn an_executor_with_no_pool_says_its_cache_gives_nothing_back() {
    use crate::execute::ExecutorEvent;
    let events = RecordedEvents::default();
    let (mut fixture, resources) = create_conforming_adapter_and_handles(8);
    let mut options = executor_options(resources, 8);
    options.observer = Some(events.observer());
    let built = AdapterModelStepExecutor::new(options).expect("an unbound executor");
    assert_eq!(built.pool_blocks(), None, "an unbound executor has no pool");
    assert_eq!(
        events.taken(),
        vec![ExecutorEvent::RecyclesBlocks { recycles: false }],
        "an executor with no pool to ask said its cache gives blocks back"
    );
    drop(built);
    fixture.shutdown();
}

/// **A batch narrower than the floor is not dispatched on this path either.**
///
/// `BATCHED_DECODE_FLOOR` lives in `execute.rs` since design r3 Q6 so that one definition serves
/// both executors; before the move the adapter had none, and a batch of one went to the card as a
/// padded batch costing more than the serial step it replaced.
///
/// **Mutation.** Deleting the floor check from `decode_batched`: the single step then dispatches
/// and this fails.
#[test]
fn a_batch_below_the_floor_is_not_dispatched() {
    assert_eq!(
        crate::execute::BATCHED_DECODE_FLOOR,
        2,
        "the floor both executors read"
    );
    let events = RecordedEvents::default();
    let installed = events.clone();
    let (mut fixture, mut executor, _binding, port, workspace) = create_model_bound_parts_with(
        8,
        Behaviour::conforming(),
        &move |options: &mut AdapterModelStepExecutorOptions| {
            options.observer = Some(installed.observer());
        },
    );
    let _ = events.taken();
    let one = [crate::execute::BatchedStep {
        slot: RequestSlotId::new(0),
        token: 5,
        position: 0,
    }];
    assert_eq!(
        executor.decode_batched(&one).expect("a narrow offer"),
        0,
        "a batch of one was dispatched"
    );
    assert!(
        events.taken().is_empty(),
        "a batch below the floor reported a dispatch"
    );
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **A step refused while the backend's pool holds no free block is the pool, not an internal
/// refusal** (ADR-0034 Stage 3 disposition Q8), on each of the three arms that map one.
///
/// `429` with a `Retry-After`, because it fits when a request in flight finishes; `500` tells the
/// client its request was wrong, which the card's first small-pool run answered. The condition is
/// the backend's own `free`, read after the refusal, and nothing about the step is invented: the
/// two figures are zero, which [`crate::error::ServingRefusal::KvPoolExhausted`]'s own rendering
/// says is "the backend did not say".
///
/// **At the production call sites, not through a seam.** The mapping used to be driven only through
/// a `#[cfg(test)]` wrapper, so replacing all three `self.step_refusal(...)` calls with the
/// pre-S4 `ExecutorRefused` left the suite green. The fixture now answers `BUSY` to one named ABI
/// function ([`Behaviour::refusing`]), which is a certain refusal and so does not fence the
/// adapter — a fenced adapter could not be asked what its pool holds, which is what made this
/// unreachable before.
///
/// **Mutation.** Replacing the `step_refusal` of the prompt call (`prefill_rows_call`) or of the
/// decode word with `ExecutorRefused`: the `429` below becomes a `500` and this fails. Mapping every refusal rather than only the one over
/// a dry pool: the control fails.
#[test]
fn a_refused_prefill_and_decode_over_a_dry_pool_are_the_pool_running_dry() {
    use crate::execute::ExecutorEvent;
    let events = RecordedEvents::default();
    let installed = events.clone();
    let (mut fixture, mut executor, _binding, port, workspace) = create_model_bound_parts_with(
        8,
        Behaviour::refusing(tenta_device::plugin::groups::GroupFunction::Execute),
        &move |options: &mut AdapterModelStepExecutorOptions| {
            options.observer = Some(installed.observer());
        },
    );
    let slot = RequestSlotId::new(0);
    // **The fixture refuses with `INVALID`, not its default `BUSY`**: since the audits of 2026-11-18 an ordinary `BUSY` of
    // a step or a prompt word is "not now" whatever the pool holds (`pool_room_short`), so the refusal that is the
    // backend's own unless the pool is dry is any other status. A bound executor's prompt chunk crosses group 31
    // (`ModelStepExecutor::prefills_rows`), so the function refused for the prefill arm is that one.
    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::PrefillRows,
        Status::INVALID,
    );

    // **The control: the pool has room**, so a refused step is this backend's own and keeps its
    // words. The same refused `execute`, over the same fixture, differing only in the pool.
    let refusal = ModelStepExecutor::prefill(&mut executor, slot, &[3, 5], 0, true)
        .expect_err("the backend refuses every prompt call");
    assert!(
        matches!(
            refusal,
            crate::error::ServingRefusal::ExecutorRefused { .. }
        ),
        "a refusal over a pool with room was read as the pool: {refusal}"
    );
    assert_eq!(refusal.http_status(), 500);
    let _ = events.taken();

    // **Every block spent, and the same refusal is the pool running dry** — on both arms.
    let whole_pool = (fixture::FIXTURE_POOL_BLOCKS * fixture::FIXTURE_BLOCK_POSITIONS) as usize;
    assert_eq!(
        executor
            .reserve_seat(slot, whole_pool)
            .expect("a reservation"),
        None
    );
    let _ = events.taken();
    // One arm at a time, and the events read between them: a refusal taken before the assertion of
    // the arm before it would let one arm's event stand for both.
    let dry =
        |arm: &'static str, refusal: &crate::error::ServingRefusal, said: Vec<ExecutorEvent>| {
            assert_eq!(
                *refusal,
                crate::error::ServingRefusal::KvPoolExhausted {
                    wanted_blocks: 0,
                    room_blocks: 0
                },
                "{arm} over a dry pool was not the pool running dry"
            );
            assert_eq!(refusal.http_status(), 429, "{arm}");
            assert_eq!(refusal.retry_after_seconds(), Some(1), "{arm}");
            assert!(
                said.contains(&ExecutorEvent::KvPoolRanDry {
                    subject: arm,
                    wanted_blocks: 0,
                    room_blocks: 0,
                }),
                "{arm}: the pool running dry was not named where it was mapped: {said:?}"
            );
        };
    let refusal = ModelStepExecutor::prefill(&mut executor, slot, &[3, 5], 0, true)
        .expect_err("a refused prefill");
    dry("a prompt chunk", &refusal, events.taken());
    // **The decode arm names the step word now** (ADR-0038): a bound executor's decode goes through
    // group 17, so the function the fixture refuses is that one. `refuse_only` moves the flag and
    // leaves the loaded model standing, which `configure` would not. The subject the refusal
    // carries is unchanged, because it names the step and not the word that carried it.
    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::StepRows,
        Status::INVALID,
    );
    let refusal =
        ModelStepExecutor::decode(&mut executor, slot, 7, 2).expect_err("a refused decode");
    dry("plugin adapter execute on decode", &refusal, events.taken());
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **The batched arm's refusal over a dry pool is the pool too**, and it says both things: the
/// offer was refused, and why.
///
/// Its own test because [`Behaviour::refusing`] names one function and this one is the step word,
/// which the fixture refuses before it reads a step (ADR-0038; before it, `decode_batched`).
///
/// **Mutation.** Replacing the `step_refusal` on the batched arm with `ExecutorRefused`: the `429`
/// below becomes a `500` and this fails.
#[test]
fn a_refused_batch_over_a_dry_pool_is_the_pool_running_dry() {
    use crate::execute::ExecutorEvent;
    let events = RecordedEvents::default();
    let installed = events.clone();
    let (mut fixture, mut executor, _binding, port, workspace) = create_model_bound_parts_with(
        8,
        Behaviour::refusing(tenta_device::plugin::groups::GroupFunction::StepRows),
        &move |options: &mut AdapterModelStepExecutorOptions| {
            options.observer = Some(installed.observer());
        },
    );
    let first = RequestSlotId::new(0);
    let second = RequestSlotId::new(1);
    let steps = [
        crate::execute::BatchedStep {
            slot: first,
            token: 5,
            position: 0,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: 6,
            position: 0,
        },
    ];

    // **The fixture refuses with `INVALID`, not its default `BUSY`**: since the audits of 2026-11-18 an ordinary `BUSY` of
    // a step or a prompt word is "not now" whatever the pool holds (`pool_room_short`), so the refusal that is the
    // backend's own unless the pool is dry is any other status.
    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::StepRows,
        Status::INVALID,
    );
    // The control: a pool with room keeps the backend's own words.
    let refusal = executor
        .decode_batched(&steps)
        .expect_err("the backend refuses every batched decode");
    assert!(
        matches!(
            refusal,
            crate::error::ServingRefusal::ExecutorRefused { .. }
        ),
        "a refusal over a pool with room was read as the pool: {refusal}"
    );
    assert_eq!(refusal.http_status(), 500);
    let _ = events.taken();

    let whole_pool = (fixture::FIXTURE_POOL_BLOCKS * fixture::FIXTURE_BLOCK_POSITIONS) as usize;
    assert_eq!(
        executor
            .reserve_seat(first, whole_pool)
            .expect("a reservation"),
        None
    );
    let _ = events.taken();
    let refusal = executor
        .decode_batched(&steps)
        .expect_err("a refused batched decode");
    assert_eq!(
        refusal,
        crate::error::ServingRefusal::KvPoolExhausted {
            wanted_blocks: 0,
            room_blocks: 0
        }
    );
    assert_eq!(refusal.http_status(), 429);
    assert_eq!(refusal.retry_after_seconds(), Some(1));
    let said = events.taken();
    assert!(
        said.iter()
            .any(|event| matches!(event, ExecutorEvent::BatchedOfferRefused { width: 2, .. })),
        "the refused offer was not reported: {said:?}"
    );
    assert!(
        said.contains(&ExecutorEvent::KvPoolRanDry {
            subject: "dispatching a batched decode",
            wanted_blocks: 0,
            room_blocks: 0,
        }),
        "the pool running dry was not named where it was mapped: {said:?}"
    );
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **All three arms read the pool the same way: now, not from before the refused step.**
///
/// The batched arm dropped the kept capacity pair itself before mapping its refusal while the
/// prefill and decode arms read whatever was kept, so a `free == 0` read before a seat gave its
/// blocks back turned an unrelated refusal on those two arms into pool exhaustion and a `429`. The
/// pool is emptied, its figure is read and kept, and the blocks are then given back through a
/// second front on the same session — which is what another executor over the same card does — so
/// the executor's kept figure is stale by exactly one truncation.
///
/// **Mutation.** Taking the `forget_capacity()` out of `pool_ran_dry`: the stale `free == 0` is
/// read, the refusal below becomes a `429` and this fails.
#[test]
fn a_refusal_over_a_pool_that_has_room_again_is_not_the_pool() {
    let (mut fixture, mut executor, binding, port, workspace) = create_model_bound_parts_with(
        8,
        // The decode arm's word since ADR-0038.
        Behaviour::refusing(tenta_device::plugin::groups::GroupFunction::StepRows),
        &|_| {},
    );
    let slot = RequestSlotId::new(0);
    let whole_pool = (fixture::FIXTURE_POOL_BLOCKS * fixture::FIXTURE_BLOCK_POSITIONS) as usize;
    assert_eq!(
        executor
            .reserve_seat(slot, whole_pool)
            .expect("a reservation"),
        None
    );
    // Read and kept: every later figure this executor answers comes from this pair until something
    // drops it.
    assert_eq!(
        executor.placement_report().map(|report| report.free),
        Some(0),
        "the pool was not spent"
    );
    // Given back without this executor knowing.
    let seat = binding.seat_context(test_security_envelope(), slot);
    let recovered = fixture
        .execution()
        .truncate_seat(&seat, 0)
        .expect("the seat gives its blocks back");
    assert_eq!(recovered, fixture::FIXTURE_POOL_BLOCKS);

    // **The fixture refuses with `INVALID`, not its default `BUSY`**: since the audits of 2026-11-18 an ordinary `BUSY` of
    // a step or a prompt word is "not now" whatever the pool holds (`pool_room_short`), so the refusal that is the
    // backend's own unless the pool is dry is any other status.
    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::StepRows,
        Status::INVALID,
    );
    let refusal = ModelStepExecutor::decode(&mut executor, slot, 7, 2).expect_err("a refused step");
    assert!(
        matches!(
            refusal,
            crate::error::ServingRefusal::ExecutorRefused { .. }
        ),
        "a refusal over a pool that has room again was read as the pool: {refusal}"
    );
    assert_eq!(refusal.http_status(), 500);
    // **and the same step refused `BUSY` is "not now" though the pool has room** (ADR-0023, `pool_room_short`): the
    // pool's wait, never the client's error
    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::StepRows,
        Status::BUSY,
    );
    let refusal = ModelStepExecutor::decode(&mut executor, slot, 7, 2).expect_err("a refused step");
    assert!(
        matches!(
            refusal,
            crate::error::ServingRefusal::KvPoolExhausted { .. }
        ),
        "an ordinary BUSY of a step was not the pool's wait: {refusal}"
    );
    assert_eq!(refusal.http_status(), 429);
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **A step that waits for the device's own moves is said as room on its way, never as a pool run dry** (AMD's served
/// run of 2026-11-24: every wait of a staged request for its own sink printed `kv_pool_exhausted wanted_blocks=0
/// room_blocks=0`, 284 lines in a run that answered every request). The refusal the step answers is the pool's wait
/// either way; the event carries the figures the record names. A record that names no move, or a shortage of records,
/// is the pool's as before.
///
/// **Mutation.** Say the pool ran dry whatever the record names, say room on its way for a record of zero figures or
/// for a shortage of records, or swap the two figures: each fails.
#[test]
fn a_step_waiting_for_the_devices_moves_is_said_as_room_on_its_way() {
    use crate::execute::ExecutorEvent;
    use tenta_device::plugin::repr::RefusalReasonRepr;
    let events = RecordedEvents::default();
    let installed = events.clone();
    let (mut fixture, mut executor, _binding, port, workspace) = create_model_bound_parts_with(
        8,
        Behaviour::refusing(tenta_device::plugin::groups::GroupFunction::StepRows),
        &move |options: &mut AdapterModelStepExecutorOptions| {
            options.observer = Some(installed.observer());
        },
    );
    let slot = RequestSlotId::new(0);
    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::StepRows,
        Status::BUSY,
    );
    // the record is the test's own: the fixture's refusal writes none over it
    fixture::force_refusal_without_record(true);
    let sentence = |tail: &str| {
        format!(
            "the step waits: pool_room_short: seat 0's step needs 64 blocks and the card and its store give 0 now{tail}"
        )
    };
    let mut step_as = |code: u32, record: &str| {
        fixture::set_last_refusal(Some((code, record)));
        let _ = events.taken();
        let refusal =
            ModelStepExecutor::decode(&mut executor, slot, 7, 2).expect_err("a refused step");
        assert!(
            matches!(
                refusal,
                crate::error::ServingRefusal::KvPoolExhausted { .. }
            ),
            "{record}: {refusal}"
        );
        events.taken()
    };
    let dry = |said: &[ExecutorEvent]| {
        said.iter()
            .any(|event| matches!(event, ExecutorEvent::KvPoolRanDry { .. }))
    };
    let on_its_way = |said: &[ExecutorEvent]| {
        said.iter().find_map(|event| match event {
            ExecutorEvent::KvRoomOnItsWay {
                landing_blocks,
                sinking_slots,
            } => Some((*landing_blocks, *sinking_slots)),
            _ => None,
        })
    };
    // a sink in flight, then a spill landing beside a shortfall it covers in part
    let said = step_as(
        RefusalReasonRepr::MEMORY,
        &sentence(" sinking=64 landing=0 bytes_short=0"),
    );
    assert_eq!((on_its_way(&said), dry(&said)), (Some((0, 64)), false));
    let said = step_as(
        RefusalReasonRepr::MEMORY,
        &sentence(" sinking=0 landing=12 bytes_short=157286400"),
    );
    assert_eq!((on_its_way(&said), dry(&said)), (Some((12, 0)), false));
    // no move in flight, and a shortage of records: the pool's, as before
    for record in [
        sentence(" sinking=0 landing=0 bytes_short=0"),
        sentence(" bytes_short=157286400"),
        "records-short bytes=4096 need=shadow landing=12".to_owned(),
    ] {
        let said = step_as(RefusalReasonRepr::MEMORY, &record);
        assert_eq!((on_its_way(&said), dry(&said)), (None, true), "{record}");
    }
    // a wait on another step of the device (the contract's whole sentences, code OTHER) is said as that
    let waits_on = |said: &[ExecutorEvent]| {
        said.iter().find_map(|event| match event {
            ExecutorEvent::StepWaitsOnAStep { on } => Some(*on),
            _ => None,
        })
    };
    for name in [
        "a-transfer-in-flight",
        "a-step-in-flight",
        "a-verify-waits-for-its-commit",
        "a-chained-round-in-flight",
    ] {
        let said = step_as(
            RefusalReasonRepr::OTHER,
            &format!("a step is in flight: {name}"),
        );
        assert_eq!((waits_on(&said), dry(&said)), (Some(name), false), "{name}");
    }
    // a step's admission refused for the pool's one staged request (the contract's sentence of 2026-11-24) is said as
    // a wait on it, never as a pool run dry
    let said = step_as(
        RefusalReasonRepr::OTHER,
        "staged-request: the staged request holds the room",
    );
    assert_eq!(
        (waits_on(&said), dry(&said)),
        (Some("the-staged-request"), false)
    );
    // never a prefix, and never another record: the pool's line, as before
    for record in [
        "a step is in flight: a-transfer-in-flight and more",
        "a step is in flight:",
        "seat-ids: every id of the range is acquired",
        "staged-request: the staged request holds the room and more",
    ] {
        let said = step_as(RefusalReasonRepr::OTHER, record);
        assert_eq!((waits_on(&said), dry(&said)), (None, true), "{record}");
    }
    // the code first: a memory record is never a wait on a step, whatever its text
    let said = step_as(
        RefusalReasonRepr::MEMORY,
        "a step is in flight: a-transfer-in-flight",
    );
    assert_eq!((waits_on(&said), dry(&said)), (None, true));
    fixture::force_refusal_without_record(false);
    fixture::set_last_refusal(None);
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **A step cut short after it began is never the pool's wait, and its seat's next word says why** (NVIDIA's body
/// refusals of 2026-11-22 and 2026-11-24: `PARTIAL`, every seat the refused run named reads position 0). Over a pool
/// that IS dry (the reading that used to answer `KvPoolExhausted`, which a backend whose `BUSY` moves nothing closes
/// as a step that committed nothing): a `PARTIAL` whose record is a shortage (`MEMORY`) or one of the acquire
/// contract's waits that last as long as a request (`OTHER`: a slot of a pool, the staged request, the whole
/// sentence) is [`ServingRefusal::StepCutForRoom`] (`429`, the pool's hint), said as `StepCutForRoom` and never as a
/// pool run dry; any other record, or none, is the backend's refusal in its own words; and the seat the word named
/// is given up: its next word answers the cut again, for room where the cut was, until it is released.
///
/// **Mutation.** Read a `PARTIAL` through `pool_ran_dry` (every row answers `KvPoolExhausted`); read a wait on a
/// step, a prefix of a sentence or no record as room; leave the cut word's seat unpoisoned (the seat steps on);
/// answer the poisoned seat's next word as the backend's own error: each fails.
#[test]
fn a_step_cut_short_after_it_began_is_never_the_pools_wait() {
    use crate::error::ServingRefusal;
    use crate::execute::ExecutorEvent;
    use tenta_device::plugin::repr::RefusalReasonRepr;
    let events = RecordedEvents::default();
    let installed = events.clone();
    let (mut fixture, mut executor, _binding, port, workspace) = create_model_bound_parts_with(
        8,
        Behaviour::refusing(tenta_device::plugin::groups::GroupFunction::StepRows),
        &move |options: &mut AdapterModelStepExecutorOptions| {
            options.observer = Some(installed.observer());
        },
    );
    let slot = RequestSlotId::new(0);
    let whole_pool = (fixture::FIXTURE_POOL_BLOCKS * fixture::FIXTURE_BLOCK_POSITIONS) as usize;
    // the record is the test's own: the fixture's refusal writes none over it
    fixture::force_refusal_without_record(true);
    let mut cut_as = |record: Option<(u32, &str)>| {
        fixture::refuse_only(None);
        let _ = executor.release_seat(slot);
        assert_eq!(
            executor
                .reserve_seat(slot, whole_pool)
                .expect("a reservation"),
            None
        );
        assert_eq!(
            executor.placement_report().map(|report| report.free),
            Some(0),
            "the pool was not spent"
        );
        fixture::refuse_only_with(
            tenta_device::plugin::groups::GroupFunction::StepRows,
            Status::PARTIAL,
        );
        fixture::set_last_refusal(record);
        let _ = events.taken();
        let refusal =
            ModelStepExecutor::decode(&mut executor, slot, 7, 2).expect_err("a step cut short");
        let said = events.taken();
        // the seat the word named is given up: its next word answers the cut, whatever the backend would now say
        fixture::refuse_only(None);
        let next = ModelStepExecutor::decode(&mut executor, slot, 7, 2)
            .expect_err("a cut word's seat stepped on");
        (refusal, said, next)
    };
    let dry = |said: &[ExecutorEvent]| {
        said.iter()
            .any(|event| matches!(event, ExecutorEvent::KvPoolRanDry { .. }))
    };
    let cut = |said: &[ExecutorEvent]| {
        said.iter()
            .any(|event| matches!(event, ExecutorEvent::StepCutForRoom { .. }))
    };
    for (code, record) in [
        (
            RefusalReasonRepr::MEMORY,
            "pool_room_short: a step's blocks bytes_short=4096",
        ),
        (
            RefusalReasonRepr::MEMORY,
            "records-short bytes=4096 need=state",
        ),
        (
            RefusalReasonRepr::OTHER,
            "state-pages: every slot of the pool is held by an acquired seat",
        ),
        (
            RefusalReasonRepr::OTHER,
            "staged-request: the staged request holds the room",
        ),
    ] {
        let (refusal, said, next) = cut_as(Some((code, record)));
        assert!(
            matches!(refusal, ServingRefusal::StepCutForRoom { .. }),
            "{record}: {refusal:?}"
        );
        assert_eq!(
            (refusal.http_status(), refusal.retry_after_seconds()),
            (429, Some(1)),
            "{record}"
        );
        assert!(refusal.to_string().contains(record), "{refusal}");
        assert_eq!(
            (cut(&said), dry(&said)),
            (true, false),
            "{record}: {said:?}"
        );
        assert!(
            matches!(next, ServingRefusal::StepCutForRoom { .. }),
            "{record}: the given-up seat's next word was {next:?}"
        );
    }
    // a wait on a step, a prefix of a sentence, a foreign record and none: the backend's own refusal, and still
    // never the pool's wait though the pool is dry
    for record in [
        Some((
            RefusalReasonRepr::OTHER,
            "a step is in flight: a-transfer-in-flight",
        )),
        Some((
            RefusalReasonRepr::OTHER,
            "staged-request: the staged request holds the room and more",
        )),
        Some((
            RefusalReasonRepr::OTHER,
            "busy-after-effect=busy: a step's seats moved before the refusal",
        )),
        None,
    ] {
        let (refusal, said, next) = cut_as(record);
        assert!(
            matches!(refusal, ServingRefusal::ExecutorRefused { .. }),
            "{record:?}: {refusal:?}"
        );
        assert_eq!(refusal.http_status(), 500, "{record:?}");
        assert_eq!(
            (cut(&said), dry(&said)),
            (false, false),
            "{record:?}: {said:?}"
        );
        assert!(
            matches!(next, ServingRefusal::ExecutorRefused { .. }),
            "{record:?}: the given-up seat's next word was {next:?}"
        );
    }
    // **a batched prefill cut short for room says it to each seat it named too** (group 31)
    fixture::refuse_only(None);
    executor.release_seat(slot).expect("released");
    assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::PrefillRows,
        Status::PARTIAL,
    );
    fixture::set_last_refusal(Some((
        RefusalReasonRepr::MEMORY,
        "pool_room_short: a prompt's blocks bytes_short=4096",
    )));
    let chunk = crate::execute::PrefillChunk {
        slot,
        first_position: 0,
        tokens: vec![1, 2, 3],
        decides: true,
        prompt_end: 3,
    };
    let cut_prompt = executor
        .prepare_prefill_batch(&[chunk])
        .expect_err("the cut call");
    assert!(
        matches!(cut_prompt, ServingRefusal::StepCutForRoom { .. }),
        "{cut_prompt:?}"
    );
    fixture::refuse_only(None);
    let next = executor
        .prefill(slot, &[1, 2, 3], 0, true)
        .expect_err("a cut call's seat stepped on");
    assert!(
        matches!(next, ServingRefusal::StepCutForRoom { .. }),
        "the given-up seat's next word was {next:?}"
    );
    // released and reserved again, the seat steps
    executor.release_seat(slot).expect("released");
    assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    assert!(ModelStepExecutor::decode(&mut executor, slot, 7, 0).is_ok());
    fixture::force_refusal_without_record(false);
    fixture::set_last_refusal(None);
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **A batched word cut short gives up every seat it named, and a refusal before any effect gives up none** (the
/// refused offer is "nothing prepared" to the serving core, so each seat then steps on its own: over a cut it must
/// not). Two seats in one batched decode: cut short for room, each seat's own next step answers the cut for room
/// until it is released; refused `BUSY`, each steps.
///
/// **Mutation.** Give up the seats of the lone step alone (the batched arms skipped), or give seats up for any
/// refusal the word answered: each fails.
#[test]
fn a_batched_word_cut_short_gives_up_every_seat_it_named() {
    use crate::error::ServingRefusal;
    use tenta_device::plugin::repr::RefusalReasonRepr;
    let (mut fixture, mut executor, _binding, port, workspace) = create_model_bound_parts_with(
        8,
        Behaviour::refusing(tenta_device::plugin::groups::GroupFunction::StepRows),
        &|_| {},
    );
    let seats = [0, 1].map(RequestSlotId::new);
    let steps = seats.map(|slot| crate::execute::BatchedStep {
        slot,
        token: 5,
        position: 0,
    });
    for slot in seats {
        assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    }
    // refused before any effect: nobody is given up
    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::StepRows,
        Status::BUSY,
    );
    assert!(executor.decode_batched(&steps).is_err());
    fixture::refuse_only(None);
    for slot in seats {
        assert!(
            ModelStepExecutor::decode(&mut executor, slot, 5, 0).is_ok(),
            "a refusal before any effect gave a seat up"
        );
    }
    // cut short for room: both are, and say so
    fixture::force_refusal_without_record(true);
    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::StepRows,
        Status::PARTIAL,
    );
    fixture::set_last_refusal(Some((
        RefusalReasonRepr::MEMORY,
        "pool_room_short: a step's blocks bytes_short=4096",
    )));
    let later = seats.map(|slot| crate::execute::BatchedStep {
        slot,
        token: 6,
        position: 1,
    });
    let cut = executor.decode_batched(&later).expect_err("the cut batch");
    assert!(
        matches!(cut, ServingRefusal::StepCutForRoom { .. }),
        "{cut:?}"
    );
    fixture::refuse_only(None);
    for slot in seats {
        let next = ModelStepExecutor::decode(&mut executor, slot, 6, 1)
            .expect_err("a cut batch's seat stepped on");
        assert!(
            matches!(next, ServingRefusal::StepCutForRoom { .. }),
            "seat {}: {next:?}",
            slot.get()
        );
        executor.release_seat(slot).expect("released");
    }
    fixture::force_refusal_without_record(false);
    fixture::set_last_refusal(None);
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **A batch answered for a subset pairs each row's slot with that row's region.**
///
/// The two lists of `BatchedDecodeDispatched` are read pairwise by index. `slots` carried the rows
/// that came back and `regions` carried every step submitted, so the moment a backend answered for
/// a subset — which the presence bytes exist to allow — the lists were different lengths and every
/// row after the absent one was printed against an earlier step's region.
///
/// **Mutation.** Building `regions` from every encoded step again: the lists come back `1` and `2`
/// long and this fails.
#[test]
fn a_partly_answered_batch_reports_one_region_per_row() {
    use crate::execute::ExecutorEvent;
    let events = RecordedEvents::default();
    let installed = events.clone();
    let (mut fixture, mut executor, _binding, port, workspace) = create_model_bound_parts_with(
        8,
        Behaviour::conforming(),
        &move |options: &mut AdapterModelStepExecutorOptions| {
            options.observer = Some(installed.observer());
        },
    );
    let first = RequestSlotId::new(0);
    let second = RequestSlotId::new(1);
    let _ = events.taken();
    // The first step is the one the backend has no row for, so a list built from every submitted
    // step would pair the second step's row with the first step's region.
    let steps = [
        crate::execute::BatchedStep {
            slot: first,
            token: fixture::FIXTURE_ABSENT_STEP_TOKEN,
            position: 3,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: 6,
            position: 3,
        },
    ];
    assert_eq!(
        executor.decode_batched(&steps).expect("a batched dispatch"),
        1,
        "the fixture answered for both steps"
    );
    assert_eq!(
        events.taken(),
        vec![ExecutorEvent::BatchedDecodeDispatched {
            width: 1,
            slots: vec![second.get()],
            regions: vec![second.get()],
        }],
        "the partly answered batch was not reported one region per row"
    );
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

// ---- ADR-0038: the step word, and what it must not weaken ------------------------------------

/// **The step word answers exactly the row the batched road answers, for the same step.**
///
/// The whole argument for ADR-0038 is that the new road reaches the *same* answer with fewer calls.
/// A word that answered something else would be a second semantics wearing the first one's name,
/// and no benchmark would show it: the rows are opaque to everything above this layer.
///
/// **Mutation caught.** `LoadedModel::step_rows` dispatching the batched road for a batch of one
/// (the fixture's batched row and its step row would still agree, but the AMD backend's would not
/// — its own `step_rows_and_decode_batched_answer_one_row_alike` is where that half lives); the
/// fixture's `step_rows` folding a different slot, token or position into the row.
#[test]
fn a_step_word_answers_the_row_the_batched_road_answers() {
    let vocab = 32_u32;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(vocab);
    let slot = RequestSlotId::new(1);

    let single = executor.decode(slot, 5, 3).expect("a single decode");
    assert_eq!(bits_of(&single), bits_of(&expected_row(vocab, 1, 5, 3)));

    // The same triple through a batch, claimed by the decode the batch prepared it for.
    let steps = [
        crate::execute::BatchedStep {
            slot: RequestSlotId::new(0),
            token: 9,
            position: 3,
        },
        crate::execute::BatchedStep {
            slot,
            token: 5,
            position: 3,
        },
    ];
    assert_eq!(executor.decode_batched(&steps).expect("a batch"), 2);
    let batched = executor.decode(slot, 5, 3).expect("the prepared row");
    assert_eq!(
        bits_of(&batched),
        bits_of(&single),
        "the step word and the batched road answered different rows for one step"
    );
    fixture.shutdown();
}

/// **A backend that does not offer the step group is served through the older road.**
///
/// The discovery is one-shot and it is discovery, not a compatibility table: the refusal that sets
/// it — the group undeclared — is made by the host before any effect, so the step that meets it
/// takes the older road in the same call and answers a row.
///
/// The row is the proof: the older road runs `execute`, whose conforming-fixture answer is the byte
/// transform of the step payload, and the step word's answer is the batched row. They are different
/// values, so this test cannot pass by taking the road it is asserting is not taken.
///
/// **Mutation caught.** Widening the fallback to any refusal (a dry pool would silently take the
/// older road instead of refusing); removing the fallback (this refuses instead of answering).
#[test]
fn an_executor_whose_backend_withholds_the_step_group_serves_through_the_older_road() {
    use tenta_device::plugin::api::{ModelStepRowsApi, OptionalApiTable};
    let vocab = 32_u32;
    let row_bytes = (vocab as usize) * 4;
    let mut tables = conforming_tables();
    tables.model_step_rows = OptionalApiTable::absent(ModelStepRowsApi::empty());
    let (mut fixture, mut executor, _binding, port, workspace) =
        create_model_bound_parts_with_tables(vocab, Behaviour::conforming(), tables, &|_| {});
    let slot = RequestSlotId::new(1);

    let row = executor
        .decode(slot, 5, 3)
        .expect("a decode on the older road");
    let older = expected_row_bits(&crate::execute::seat_step_payload(&[5], 3, slot), row_bytes);
    assert_eq!(bits_of(&row), older, "the older road's row");
    assert_ne!(
        older,
        bits_of(&expected_row(vocab, 1, 5, 3)),
        "the two roads answer the same row, so this test proves nothing"
    );
    // And it stays on the older road: the discovery is made once.
    let again = executor.decode(slot, 6, 4).expect("a second decode");
    assert_eq!(
        bits_of(&again),
        expected_row_bits(&crate::execute::seat_step_payload(&[6], 4, slot), row_bytes)
    );
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **A refusal that did not reach the function table decides nothing about the word.**
///
/// The executor discovers ADR-0038's word once, from the refusal that says the backend has no such
/// word, and takes the older road for the rest of its life if it is absent. Until this was
/// corrected, **any** refusal of the first `step_rows` call also wrote that latch — to
/// "offered" — so a refusal raised before the function table was consulted pinned the executor to a
/// word the backend may not have, and every later decode refused instead of falling back.
///
/// In the in-process adapter `admit_seat_call` asks `PluginTables::require` first, so the ordering
/// masked it there; across a socket `BridgeClient::step_rows` admits the seat, the steps, the
/// destinations and the frame cap entirely on the client, where there is no table to consult, and
/// nothing masks it. The rule is now independent of that ordering, which is what this reads.
///
/// **What it asserts is the latch itself**, because on a backend that offers the word the answers
/// are identical either way: the difference only becomes visible on a backend that does *not* offer
/// it, and by then the wrong latch has already been taken. The two fallback witnesses above cover
/// the other half — a backend without the group discovers that and serves through the older road,
/// in process and across a socket.
///
/// **Mutation caught.** Restoring `self.step_rows_offered = Some(true)` in the refusal arm of
/// `AdapterModelStepExecutor::step_rows`: the discovery is then `Some(true)` after a refusal that
/// never reached the table.
#[test]
fn a_refusal_that_did_not_reach_the_table_leaves_the_step_word_undiscovered() {
    use tenta_device::plugin::groups::GroupFunction;
    let vocab = 8_u32;
    let slot = RequestSlotId::new(0);
    let (mut fixture, mut executor, _binding, port, workspace) =
        create_model_bound_parts_with(vocab, Behaviour::conforming(), &|_| {});
    assert_eq!(
        executor.step_rows_discovery(),
        None,
        "nothing is discovered before the first step"
    );

    // A refusal that is not one of the three "this backend has no such word" codes (and not `BUSY`, which since the
    // audits of 2026-11-18 is the pool's wait and carries no subject of the step's).
    fixture::refuse_only_with(GroupFunction::StepRows, Status::INVALID);
    let refusal = executor
        .decode(slot, 5, 0)
        .expect_err("the refused word is refused");
    assert!(
        refusal
            .to_string()
            .contains("plugin adapter execute on decode"),
        "refused under the wrong subject: {refusal}"
    );
    assert_eq!(
        executor.step_rows_discovery(),
        None,
        "a refusal that never reached the function table decided whether the word is offered"
    );

    // With the refusal lifted the word answers, and *that* is what decides the latch.
    fixture::refuse_only(None);
    let row = executor
        .decode(slot, 5, 0)
        .expect("the word answers once the refusal is lifted");
    assert_eq!(bits_of(&row), bits_of(&expected_row(vocab, 0, 5, 0)));
    assert_eq!(
        executor.step_rows_discovery(),
        Some(true),
        "an answer that reached the table is what decides it"
    );
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **Destinations that are not one row per step, all of one width, are refused by the HOST, before
/// the backend is reached.**
///
/// A backend handed any of them would write a row past the end of a caller's storage or into
/// another row's words, and the caller would be handed a row it never computed. The conforming
/// fixture refuses the same shapes for its own reasons, so a test that asked only whether the call
/// failed would pass with the host's whole rule deleted — which is why every case below names the
/// refusal it expects. `MALFORMED_BUFFER` is the host's own; `PLUGIN_REFUSED` is the backend
/// answering, and the last case is there to prove the two are distinguishable at all.
///
/// The fixture's batched log is the second half of the witness: it grows by one entry for every
/// step word that reaches the backend, and a refusal made by the host leaves it exactly as it was.
///
/// **Mutation caught.** Dropping `admit_row_destinations` from the in-process arm, or any one of
/// its three comparisons: the refusal becomes `PLUGIN_REFUSED` and the log grows or not, but the
/// code no longer matches.
#[test]
fn a_step_word_refuses_destinations_that_are_not_one_row_each() {
    let vocab = 8_u32;
    let (mut fixture, executor, binding) = create_model_bound_executor(vocab);
    let execution = fixture.execution();
    let seat = binding.seat_context(test_security_envelope(), RequestSlotId::new(0));
    let step = tenta_device::plugin::repr::BatchedStepRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::BatchedStepRepr>(),
        slot: 0,
        token: 5,
        position: 0,
    };
    let second = tenta_device::plugin::repr::BatchedStepRepr { slot: 1, ..step };
    let words = vocab as usize;
    let dispatched = || fixture::batched_steps().len();
    let before = dispatched();

    // The host's rule, one bound at a time. Each is refused `MALFORMED_BUFFER` — the host's own
    // refusal — and none of them reaches the backend.
    let mut only = vec![0.0_f32; words];
    let mut one: [&mut [f32]; 1] = [&mut only];
    let mut two_marks = [0_u8; 2];
    let too_few = execution.step_rows(
        executor.executable(),
        &seat,
        &[step, second],
        &mut one,
        &mut two_marks,
    );

    let mut a = vec![0.0_f32; words];
    let mut b = vec![0.0_f32; words];
    let mut pair: [&mut [f32]; 2] = [&mut a, &mut b];
    let mut one_mark = [0_u8; 1];
    let too_many = execution.step_rows(
        executor.executable(),
        &seat,
        &[step],
        &mut pair,
        &mut one_mark,
    );

    let mut nothing: Vec<f32> = Vec::new();
    let mut empty: [&mut [f32]; 1] = [&mut nothing];
    let mut empty_mark = [0_u8; 1];
    let no_words = execution.step_rows(
        executor.executable(),
        &seat,
        &[step],
        &mut empty,
        &mut empty_mark,
    );

    let mut wide = vec![0.0_f32; words];
    let mut short = vec![0.0_f32; words - 1];
    let mut ragged: [&mut [f32]; 2] = [&mut wide, &mut short];
    let mut marks = [0_u8; 2];
    let uneven = execution.step_rows(
        executor.executable(),
        &seat,
        &[step, second],
        &mut ragged,
        &mut marks,
    );

    for (answer, why) in [
        (too_few, "one destination for two steps"),
        (too_many, "two destinations for one step"),
        (no_words, "a destination with no words"),
        (uneven, "two destinations of different widths"),
    ] {
        let refusal = answer.expect_err(why);
        assert_eq!(
            refusal,
            tenta_device::plugin::PluginRefusal::MalformedBuffer {
                function: tenta_device::plugin::GroupFunction::StepRows,
            },
            "{why} was not refused by the host"
        );
        assert_eq!(refusal.code(), RefusalCode::MALFORMED_BUFFER, "{why}");
    }
    assert_eq!(
        dispatched(),
        before,
        "a destination the host refuses still reached the backend"
    );

    // The width the host cannot judge: uniform, one per step, and not this model's vocabulary. The
    // host admits it and the backend refuses it — a different refusal, which is what makes the four
    // above evidence about the host and not about the fixture.
    let mut narrow = vec![0.0_f32; words - 1];
    let mut narrow_rows: [&mut [f32]; 1] = [&mut narrow];
    let mut narrow_mark = [0_u8; 1];
    let backend = execution
        .step_rows(
            executor.executable(),
            &seat,
            &[step],
            &mut narrow_rows,
            &mut narrow_mark,
        )
        .expect_err("a destination narrower than the vocabulary");
    assert_eq!(
        backend.code(),
        RefusalCode::PLUGIN_REFUSED,
        "the backend's own width refusal is indistinguishable from the host's"
    );
    assert_eq!(
        dispatched(),
        before,
        "the backend logged a step it refused on its width"
    );

    // The same call with one destination per step, all of one width, is admitted.
    let mut a = vec![0.0_f32; words];
    let mut b = vec![0.0_f32; words];
    let mut good: [&mut [f32]; 2] = [&mut a, &mut b];
    let mut good_marks = [0_u8; 2];
    assert_eq!(
        execution
            .step_rows(
                executor.executable(),
                &seat,
                &[step, second],
                &mut good,
                &mut good_marks
            )
            .expect("well-formed destinations are admitted"),
        2
    );
    assert_eq!(good_marks, [1, 1]);
    assert_eq!(bits_of(&a), bits_of(&expected_row(vocab, 0, 5, 0)));
    assert_eq!(bits_of(&b), bits_of(&expected_row(vocab, 1, 5, 0)));
    assert_eq!(
        dispatched(),
        before + 1,
        "the admitted step word did not reach the backend"
    );
    drop(execution);
    std::mem::forget((executor, binding));
    fixture.shutdown();
}

/// **A row the plugin wrote short is refused, and leaves no word of the row before it readable.**
///
/// ADR-0038's word writes into storage the caller owns, and since the row-recycling change of
/// 2026-09-23 that storage is normally a buffer a previous step filled — so a backend that stops
/// short of the width would hand a request the **tail of another step's logits**, and a logit is a
/// number whose every bit pattern is legal, so nothing downstream could tell. The host writes one
/// recognisable word at the end of every destination instead of zero-filling the whole of it; see
/// `ROW_TAIL_GUARD_BITS`, which carries the argument and its limits.
///
/// This drives exactly that: a whole row is answered and handed back, the fixture is then told to
/// write one word fewer, and the step that fills the recycled buffer is refused rather than
/// answered. The buffer it used is checked too — it goes back to the pool with nothing of the
/// earlier row left in it.
///
/// **Mutations caught.** Dropping the guard store before the call, or the `row_tail_unwritten`
/// check after it, and the short row is answered — with the last word of the row before it in it.
/// Dropping the `row.fill(0.0)` inside `row_tail_unwritten` and the refusal still happens, but the
/// pool keeps a buffer holding part of an earlier row.
#[test]
fn a_step_word_that_writes_a_short_row_is_refused_and_leaves_nothing_stale() {
    let vocab = 8_u32;
    let words = vocab as usize;
    let slot = RequestSlotId::new(0);
    let (mut fixture, mut executor, _binding, port, workspace) =
        create_model_bound_parts_with(vocab, Behaviour::conforming(), &|_| {});

    // One whole row, handed back so that it is the buffer the next step is given.
    let whole = executor.decode(slot, 5, 0).expect("a whole row");
    assert_eq!(bits_of(&whole), bits_of(&expected_row(vocab, 0, 5, 0)));
    let stale = whole[words - 1].to_bits();
    let address = whole.as_ptr() as usize;
    executor.recycle_row(whole);
    assert_eq!(
        executor.spare_rows().len(),
        1,
        "the row handed back is the buffer the next step fills"
    );

    fixture::write_short_rows_only(true);
    let refusal = executor
        .decode(slot, 6, 1)
        .expect_err("a row the backend stopped short of is refused");
    assert!(
        refusal
            .to_string()
            .contains("left the end of the row it declared written"),
        "refused for the wrong reason: {refusal}"
    );

    // Nothing of the earlier row survives: the caller was answered no row at all, and the buffer
    // that carried it is back in the pool with every word defined and none of them the old one.
    let spare = executor.spare_rows();
    assert_eq!(spare.len(), 1, "the buffer went back to the pool");
    assert_eq!(
        spare[0].as_ptr() as usize,
        address,
        "and it is the same buffer, so this reads the words that were at risk"
    );
    assert!(
        spare[0].iter().all(|word| word.to_bits() == 0),
        "a buffer a short row touched went back holding {:?}, of which the last word was {stale:#x}",
        bits_of(&spare[0])
    );

    fixture::write_short_rows_only(false);
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **One step word whose second step is absent**, into destinations the caller filled with a
/// sentinel first (ADR-0038).
///
/// Answers the two destinations as they stood after the call and the presence bytes. What it is for
/// is the half of hosting equivalence a fully present batch cannot show: in process the backend is
/// handed the caller's own storage and writes nothing for an absent step, while across a socket the
/// worker fills destinations of its own, so an absent row comes back as the zeros the worker
/// allocated. Whether the client copies those in is the difference, and it is measured at
/// `BackendAdapter`.
fn a_partial_step_word(
    execution: &tenta_device::plugin::session::ExecutionFront,
    executable: &tenta_device::plugin::session::ExecutableFront,
    seat: &SeatContextRepr,
    vocab: u32,
) -> (Vec<f32>, Vec<f32>, [u8; 2]) {
    let words = vocab as usize;
    let sentinel = f32::from_bits(0xDEAD_BEEF);
    let step = tenta_device::plugin::repr::BatchedStepRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::BatchedStepRepr>(),
        slot: 0,
        token: 5,
        position: 0,
    };
    let absent = tenta_device::plugin::repr::BatchedStepRepr {
        slot: 1,
        token: fixture::FIXTURE_ABSENT_STEP_TOKEN,
        ..step
    };
    let mut first = vec![sentinel; words];
    let mut second = vec![sentinel; words];
    let mut marks = [7_u8; 2];
    {
        let mut rows: [&mut [f32]; 2] = [&mut first, &mut second];
        assert_eq!(
            execution
                .step_rows(executable, seat, &[step, absent], &mut rows, &mut marks)
                .expect("a step word with one present step"),
            1,
            "a batch with one present step answered another count"
        );
    }
    (first, second, marks)
}

/// **A decoded row handed back is the very storage the next step is written into.**
///
/// The saving ADR-0034 Stage 3 slice H3 exists for, at the layer that pays it. Before the
/// hand-back, a row left the executor for good and every step took a fresh `vec![0.0; vocabulary]`
/// from the allocator — 149 µs a dispatch of eight `qwen38-27b` rows
/// (`evidence/TF-P02-029/stage3-h2-2026-09-23.md` §6). The witness is the address, not a counter:
/// the same allocation coming back is the whole claim.
///
/// **Mutations caught.** `AdapterModelStepExecutor::recycle_row` dropping the row, or
/// `PreparedRows::give_back` not stashing it, or `row_buffer` ignoring the pool: the second step
/// then fills a different allocation, and the third — the control — is the one that says the
/// assertion can fail.
#[test]
fn a_decoded_row_handed_back_is_the_buffer_the_next_step_fills() {
    let vocab = 8_u32;
    let slot = RequestSlotId::new(0);
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(vocab);

    let first = executor.decode(slot, 5, 0).expect("a first row");
    executor.recycle_row(first);
    // **The address is read out of the pool before the step runs**, not out of the row that went
    // in: comparing a freed allocation's address with a fresh one is a comparison an allocator can
    // satisfy by accident, and at a vocabulary of eight words it usually does.
    assert_eq!(
        executor.spare_rows().len(),
        1,
        "the row handed back is the buffer the next step fills"
    );
    let pooled = executor.spare_rows()[0].as_ptr() as usize;

    let second = executor.decode(slot, 6, 1).expect("a second row");
    assert_eq!(
        second.as_ptr() as usize,
        pooled,
        "the second step did not fill the buffer it was handed back"
    );
    assert!(
        executor.spare_rows().is_empty(),
        "the buffer was taken out of the pool, or two steps could be handed one row"
    );
    assert_eq!(
        bits_of(&second),
        bits_of(&expected_row(vocab, 0, 6, 1)),
        "and it holds this step's own row, not the one that buffer carried before"
    );

    // The control: with nothing in the pool the step allocates, so the pool is what decides it.
    let third = executor.decode(slot, 7, 2).expect("a third row");
    assert_eq!(
        bits_of(&third),
        bits_of(&expected_row(vocab, 0, 7, 2)),
        "a step with an empty pool still answers its own row"
    );
    fixture.shutdown();
}

/// **A batched dispatch fills the buffers the batch before it handed back**, and keeps no more of
/// them than the widest batch it ever prepared.
///
/// The single-seat arm and the batched arm take their destinations from one pool, and it is the
/// batched one the eight-client headline is decided on: eight rows a dispatch, each of them a
/// vocabulary wide.
///
/// **Mutations caught.** `recycle_row` dropping the row; `PreparedRows::stash` raising its bound
/// past `widest_held`, which the second half reads.
#[test]
fn a_batched_dispatch_fills_the_buffers_the_batch_before_it_handed_back() {
    let vocab = 8_u32;
    let first_slot = RequestSlotId::new(0);
    let second_slot = RequestSlotId::new(1);
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(vocab);
    let batch = |token: u32, position: u64| {
        vec![
            BatchedStep {
                slot: first_slot,
                token,
                position,
            },
            BatchedStep {
                slot: second_slot,
                token,
                position,
            },
        ]
    };

    assert_eq!(
        executor
            .decode_batched(&batch(5, 0))
            .expect("a first batch"),
        2
    );
    let a = executor.decode(first_slot, 5, 0).expect("the first row");
    let b = executor.decode(second_slot, 5, 0).expect("the second row");
    let mut addresses = vec![a.as_ptr() as usize, b.as_ptr() as usize];
    addresses.sort_unstable();
    executor.recycle_row(a);
    executor.recycle_row(b);

    assert_eq!(
        executor
            .decode_batched(&batch(6, 1))
            .expect("a second batch"),
        2
    );
    let a = executor
        .decode(first_slot, 6, 1)
        .expect("the first row again");
    let b = executor
        .decode(second_slot, 6, 1)
        .expect("the second row again");
    let mut again = vec![a.as_ptr() as usize, b.as_ptr() as usize];
    again.sort_unstable();
    assert_eq!(
        again, addresses,
        "the second dispatch filled two fresh allocations instead of the two handed back"
    );
    assert_eq!(bits_of(&a), bits_of(&expected_row(vocab, 0, 6, 1)));
    assert_eq!(bits_of(&b), bits_of(&expected_row(vocab, 1, 6, 1)));

    // **The pool does not grow.** The widest batch this executor ever prepared is two, so handing
    // back more than that keeps two and drops the rest.
    executor.recycle_row(a);
    executor.recycle_row(b);
    for _ in 0..8 {
        executor.recycle_row(vec![0.0_f32; vocab as usize]);
    }
    assert_eq!(
        executor.spare_rows().len(),
        2,
        "the pool grew past the widest batch it ever prepared"
    );
    fixture.shutdown();
}

/// **Both hosting modes answer the same rows through the step word, and the same refusals.**
///
/// ADR-0012 measures hosting equivalence at `BackendAdapter`, and ADR-0038 puts a caller's own
/// storage on one side of the word — which is a pointer in process and a frame across one. The
/// mechanisms differ; the answers must not. A row that crossed a socket and a row written straight
/// into the caller's vector are compared word for word, and a malformed set of destinations is
/// refused on both sides.
///
/// **Mutation caught.** The bridge client copying the reply's rows into the wrong destinations, or
/// dropping `admit_row_destinations` so the worker is asked a shape the in-process arm refuses.
#[test]
fn the_step_word_answers_the_same_rows_in_both_hosting_modes() {
    let vocab = 8_u32;
    let words = vocab as usize;
    let slot = RequestSlotId::new(1);

    let sentinel = f32::from_bits(0xDEAD_BEEF);
    let (in_process, in_process_partial) = {
        let (mut fixture, mut executor, binding) = create_model_bound_executor(vocab);
        let row = executor.decode(slot, 5, 3).expect("an in-process decode");
        let execution = fixture.execution();
        let seat = binding.seat_context(test_security_envelope(), RequestSlotId::new(0));
        let partial = a_partial_step_word(&execution, executor.executable(), &seat, vocab);
        drop(execution);
        std::mem::forget((executor, binding));
        fixture.shutdown();
        (row, partial)
    };
    assert_eq!(in_process_partial.2, [1, 0], "the fixture marked the batch");
    assert_eq!(
        bits_of(&in_process_partial.0),
        bits_of(&expected_row(vocab, 0, 5, 0)),
        "the present step's row in process"
    );
    assert_eq!(
        bits_of(&in_process_partial.1),
        bits_of(&vec![sentinel; words]),
        "an absent step's destination was written in process"
    );

    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let (core_stream, worker_stream) = UnixStream::pair().expect("worker socket pair");
    let (summary_sender, summary_receiver) = mpsc::sync_channel(1);
    let (ack_sender, ack_receiver) = mpsc::sync_channel(1);
    let worker = std::thread::spawn(move || {
        let mut original = tenta_device::plugin::bridge::WorkerServeBody::holding(
            tenta_device::plugin::bridge::WorkerAdapterInput::Construct,
            worker_stream,
            1,
        );
        original.construct(|| InProcessAdapter::new(conforming_tables(), 1));
        let exit = serve(std::pin::Pin::new(&mut original));
        hold_worker_exit(exit, summary_sender, ack_receiver)
    });
    let host = TrustedExecutionHost::from_owned(
        Box::new(BridgeClient::new(core_stream, 1)),
        1,
        serving_event_retention_policy(),
    )
    .expect("trusted worker host");
    let port = host.model_port();
    let execution = host.execution();
    let mut resident = seat_resident_model_with_seats(&execution, &port, vocab, 2);
    let across = resident
        .executor
        .decode(slot, 5, 3)
        .expect("a worker-hosted decode");
    assert_eq!(
        bits_of(&across),
        bits_of(&in_process),
        "the two hosting modes answered different rows for one step"
    );
    assert_eq!(bits_of(&across), bits_of(&expected_row(vocab, 1, 5, 3)));

    let seat = resident
        .binding
        .seat_context(test_security_envelope(), RequestSlotId::new(0));

    // And a batch whose second step is absent: the same rows, the same presence bytes, and the
    // caller's own bytes left where nothing was written — across the socket exactly as in process.
    let across_partial =
        a_partial_step_word(&execution, resident.executor.executable(), &seat, vocab);
    assert_eq!(
        across_partial.2, in_process_partial.2,
        "the two hosting modes marked the batch differently"
    );
    assert_eq!(
        bits_of(&across_partial.0),
        bits_of(&in_process_partial.0),
        "the two hosting modes answered different rows for the present step"
    );
    assert_eq!(
        bits_of(&across_partial.1),
        bits_of(&in_process_partial.1),
        "the worker arm wrote an absent step's destination the in-process arm leaves alone"
    );

    // The same refusal on both sides: two destinations of different widths.
    let step = tenta_device::plugin::repr::BatchedStepRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::BatchedStepRepr>(),
        slot: 0,
        token: 5,
        position: 0,
    };
    let second = tenta_device::plugin::repr::BatchedStepRepr { slot: 1, ..step };
    let mut wide = vec![0.0_f32; words];
    let mut short = vec![0.0_f32; words - 1];
    let mut ragged: [&mut [f32]; 2] = [&mut wide, &mut short];
    let mut marks = [0_u8; 2];
    assert!(
        execution
            .step_rows(
                resident.executor.executable(),
                &seat,
                &[step, second],
                &mut ragged,
                &mut marks
            )
            .is_err(),
        "the worker arm admitted destinations of different widths"
    );

    drop((resident, port, execution, host));
    let summary = summary_receiver
        .recv_timeout(WORKER_EXIT_DEADLINE)
        .expect("the worker retained its exit");
    assert_eq!(
        summary.class,
        WorkerExitClass::PeerClosed,
        "the worker ended by {summary:?}"
    );
    ack_sender
        .send(WorkerExitAck)
        .expect("the worker awaits acknowledgement");
    let deadline = Instant::now() + WORKER_EXIT_DEADLINE;
    while !worker.is_finished() {
        assert!(Instant::now() < deadline, "the worker did not end");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        worker.join().expect("the worker did not panic"),
        WorkerCompletion::Acknowledged
    );
}

/// **A worker-hosted backend that does not offer the step group is served through the older road.**
///
/// The in-process arm's fallback is witnessed by
/// `an_executor_whose_backend_withholds_the_step_group_serves_through_the_older_road`. This is the
/// other half, and it is not the same code: across a socket the refusal is a code and a status that
/// the client maps back into a typed refusal, and a mapping that produced any other variant would
/// make the executor refuse the step instead of taking the road that works.
#[test]
fn a_worker_hosted_backend_without_the_step_group_serves_through_the_older_road() {
    use tenta_device::plugin::api::{ModelStepRowsApi, OptionalApiTable};
    let vocab = 32_u32;
    let row_bytes = (vocab as usize) * 4;
    let slot = RequestSlotId::new(1);
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let (core_stream, worker_stream) = UnixStream::pair().expect("worker socket pair");
    let (summary_sender, summary_receiver) = mpsc::sync_channel(1);
    let (ack_sender, ack_receiver) = mpsc::sync_channel(1);
    let worker = std::thread::spawn(move || {
        let mut tables = conforming_tables();
        tables.model_step_rows = OptionalApiTable::absent(ModelStepRowsApi::empty());
        let mut original = tenta_device::plugin::bridge::WorkerServeBody::holding(
            tenta_device::plugin::bridge::WorkerAdapterInput::Construct,
            worker_stream,
            1,
        );
        original.construct(|| InProcessAdapter::new(tables, 1));
        let exit = serve(std::pin::Pin::new(&mut original));
        hold_worker_exit(exit, summary_sender, ack_receiver)
    });
    let host = TrustedExecutionHost::from_owned(
        Box::new(BridgeClient::new(core_stream, 1)),
        1,
        serving_event_retention_policy(),
    )
    .expect("trusted worker host");
    let port = host.model_port();
    let execution = host.execution();
    let mut resident = seat_resident_model_with_seats(&execution, &port, vocab, 2);

    let row = resident
        .executor
        .decode(slot, 5, 3)
        .expect("a worker-hosted decode on the older road");
    let older = expected_row_bits(&crate::execute::seat_step_payload(&[5], 3, slot), row_bytes);
    assert_eq!(bits_of(&row), older, "the older road's row");
    assert_ne!(
        older,
        bits_of(&expected_row(vocab, 1, 5, 3)),
        "the two roads answer the same row, so this test proves nothing"
    );
    // And it stays there: the discovery is made once.
    let again = resident
        .executor
        .decode(slot, 6, 4)
        .expect("a second decode");
    assert_eq!(
        bits_of(&again),
        expected_row_bits(&crate::execute::seat_step_payload(&[6], 4, slot), row_bytes)
    );

    drop((resident, port, execution, host));
    let summary = summary_receiver
        .recv_timeout(WORKER_EXIT_DEADLINE)
        .expect("the worker retained its exit");
    assert_eq!(
        summary.class,
        WorkerExitClass::PeerClosed,
        "the worker ended by {summary:?}"
    );
    ack_sender
        .send(WorkerExitAck)
        .expect("the worker awaits acknowledgement");
    let deadline = Instant::now() + WORKER_EXIT_DEADLINE;
    while !worker.is_finished() {
        assert!(Instant::now() < deadline, "the worker did not end");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        worker.join().expect("the worker did not panic"),
        WorkerCompletion::Acknowledged
    );
}

/// What the fixture's encode word answers for `tokens` (ADR-0043): its hidden-state words, the
/// fixture model's 64 of them, divided by their Euclidean length — computed here in `f64`, not by
/// the normalization under test.
fn expected_pooled(ordinal: u32, tokens: &[u32]) -> Vec<f32> {
    let words: Vec<f64> = (0..64)
        .map(|index| f64::from(fixture::fixture_encode_word(ordinal, tokens, index)))
        .collect();
    let length = words.iter().map(|word| word * word).sum::<f64>().sqrt();
    words.iter().map(|word| (word / length) as f32).collect()
}

/// What the fixture's mean-pooling output answers for `tokens` (ABI 19): its words at
/// `FIXTURE_MEAN_INDEX_BASE`, divided by their Euclidean length in `f64`.
fn expected_mean_pooled(ordinal: u32, tokens: &[u32]) -> Vec<f32> {
    let words: Vec<f64> = (0..64)
        .map(|index| {
            f64::from(fixture::fixture_encode_word(
                ordinal,
                tokens,
                fixture::FIXTURE_MEAN_INDEX_BASE + index,
            ))
        })
        .collect();
    let length = words.iter().map(|word| word * word).sum::<f64>().sqrt();
    words.iter().map(|word| (word / length) as f32).collect()
}

/// The score the fixture's selected logits make for `tokens`: `1 / (1 + e^(no − yes))`, written out
/// here rather than taken from the scoring function under test.
fn expected_score(ordinal: u32, tokens: &[u32], yes: u32, no: u32) -> f32 {
    let logit = |id: u32| {
        f64::from(fixture::fixture_encode_word(
            ordinal,
            tokens,
            fixture::FIXTURE_SELECTED_INDEX_BASE + u64::from(id),
        ))
    };
    (1.0 / (1.0 + (logit(no) - logit(yes)).exp())) as f32
}

/// **The encoder port reaches the plugin's encode word and answers its words, in both hosting
/// modes** (ADR-0043, TF-P02-079).
///
/// The in-process arm and the worker arm each load the fixture model, bind an executor to it and
/// put an `ExecutorEncoderModel` over that executor: the pooled vector is the fixture's hidden-state
/// words normalized, the score is the two-way softmax of the two logits it selected, and the two
/// arms answer the same bits. A seat holding a position is refused `BUSY` — the word's seat is
/// scratch — and the port moves on to the next seat it was lent (TF-P02-079 review M2).
///
/// **Mutation caught.** Normalizing on the device side or not at all; scoring `σ(no − yes)`;
/// selecting the ids in the other order; a bridge that drops or reorders a destination; an
/// executor that encodes on a seat other than the one it names; a held seat refused as anything
/// but the retryable `BUSY`, or a port that gives up on the first held seat.
#[test]
fn an_executor_encoder_answers_the_encode_word_in_both_hosting_modes() {
    use crate::encoder_model::ExecutorEncoderModel;
    use crate::ports::EncoderModel;

    let vocab = 8_u32;
    let tokens = [3_u32, 1, 4, 1, 5];
    let (yes, no) = (9_u32, 2_u32);
    let scratch = RequestSlotId::new(0);

    let answer = |executor: SharedExecutor| {
        let versions = executor.borrow().versions();
        let mut pooling =
            ExecutorEncoderModel::pooling(Rc::clone(&executor), scratch, 64, versions.clone());
        let pooled = pooling.encode_and_pool(&tokens).expect("the pooled vector");
        // ABI 19: the mean-pooling output, which the fixture declares and answers.
        let mut meaning =
            ExecutorEncoderModel::mean_pooling(Rc::clone(&executor), scratch, 64, versions.clone());
        let mean = meaning
            .encode_and_pool(&tokens)
            .expect("the mean-pooled vector");
        assert_eq!(
            bits_of(&mean),
            bits_of(&expected_mean_pooled(0, &tokens)),
            "the mean-pooled vector is the fixture's mean output, normalized"
        );
        let mut scoring = ExecutorEncoderModel::yes_no(executor, scratch, yes, no, versions);
        let score = scoring.score(&tokens).expect("the cross-encoder score");
        (pooled, score)
    };

    let in_process = {
        let (mut fixture, executor, binding) = create_model_bound_executor(vocab);
        let shared: SharedExecutor = Rc::new(RefCell::new(executor));
        let answered = answer(Rc::clone(&shared));
        // **Several inputs go through one call of the word** (varlen, TF-P02-079 step 5) and
        // answer what each answers alone, in order.
        {
            let versions = shared.borrow().versions();
            let other = [2_u32, 7, 1];
            let mut pooling =
                ExecutorEncoderModel::pooling(Rc::clone(&shared), scratch, 64, versions.clone());
            let many = pooling
                .encode_and_pool_many(&[&tokens, &other])
                .expect("two pooled vectors");
            assert_eq!(many.len(), 2);
            assert_eq!(bits_of(&many[0]), bits_of(&answered.0));
            assert_eq!(
                bits_of(&many[1]),
                bits_of(&pooling.encode_and_pool(&other).expect("one pooled vector"))
            );
            let mut scoring =
                ExecutorEncoderModel::yes_no(Rc::clone(&shared), scratch, yes, no, versions);
            let scores = scoring.score_many(&[&tokens, &other]).expect("two scores");
            assert_eq!(scores[0].to_bits(), answered.1.to_bits());
            assert_eq!(
                scores[1].to_bits(),
                scoring.score(&other).expect("one score").to_bits()
            );
        }
        {
            use crate::encoder_model::ScoreRow;
            let versions = shared.borrow().versions();
            let weights: Vec<f32> = (0..64)
                .map(|index| ((index * 5 % 13) as f32 - 6.0) / 4.0)
                .collect();
            let temperature = 2.0_f64;
            let expected = |document: &[u32]| -> f32 {
                let dot: f64 = (0..64)
                    .map(|index| {
                        f64::from(weights[index as usize])
                            * f64::from(fixture::fixture_encode_word(
                                0,
                                document,
                                fixture::FIXTURE_MEAN_INDEX_BASE + index,
                            ))
                    })
                    .sum();
                (dot / temperature) as f32
            };
            let row = ScoreRow::new(weights.clone(), temperature).expect("a score row");
            let mut scoring =
                ExecutorEncoderModel::score_row(Rc::clone(&shared), scratch, row, versions);
            let other = [2_u32, 7, 1];
            let (first, second) = (expected(&tokens), expected(&other));
            assert_ne!(
                first.to_bits(),
                second.to_bits(),
                "the two documents score differently, so their order is visible"
            );
            let scores = scoring
                .score_many(&[&tokens, &other])
                .expect("two score-row logits");
            assert_eq!(
                bits_of(&scores),
                bits_of(&[first, second]),
                "each document's score, in the documents' order"
            );
            assert_eq!(
                scoring.score(&other).expect("one logit").to_bits(),
                second.to_bits()
            );
        }
        // **A listwise reranker reads the state at each marker as the last position of the prompt
        // cut after it** (TF-P02-079 slice 4): the port asks the word for each prefix and scores
        // each document's projection against the query's. The expected scores are worked here from
        // the fixture's raw words of each prefix, not by the projector under test.
        {
            use crate::encoder_model::ListwiseProjector;
            let versions = shared.borrow().versions();
            let first: Vec<f32> = (0..3 * 64)
                .map(|index| ((index * 7 % 11) as f32 - 5.0) / 8.0)
                .collect();
            let second = vec![1.0, -0.5, 0.25, 0.0, 1.0, 2.0];
            let projector = ListwiseProjector::new(64, 3, 2, first.clone(), second.clone())
                .expect("a projector");
            let mut listwise =
                ExecutorEncoderModel::listwise(Rc::clone(&shared), scratch, projector, versions);
            let prompt = [3_u32, 1, 4, 1, 5, 2, 6, 7];
            let markers = [2_usize, 5, 7];
            let project = |prefix: &[u32]| -> Vec<f64> {
                let words: Vec<f64> = (0..64)
                    .map(|index| f64::from(fixture::fixture_encode_word(0, prefix, index)))
                    .collect();
                let inner: Vec<f64> = first
                    .chunks(64)
                    .map(|row| {
                        row.iter()
                            .zip(&words)
                            .map(|(w, x)| f64::from(*w) * x)
                            .sum::<f64>()
                            .max(0.0)
                    })
                    .collect();
                second
                    .chunks(3)
                    .map(|row| row.iter().zip(&inner).map(|(w, x)| f64::from(*w) * x).sum())
                    .collect()
            };
            let query = project(&prompt[..=7]);
            let expected: Vec<f32> = [2_usize, 5]
                .iter()
                .map(|marker| {
                    let document = project(&prompt[..=*marker]);
                    let dot: f64 = document.iter().zip(&query).map(|(a, b)| a * b).sum();
                    let norm = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>().sqrt();
                    (dot / (norm(&document) * norm(&query))) as f32
                })
                .collect();
            let scores = listwise
                .score_listwise(&prompt, &markers)
                .expect("two listwise scores");
            assert_eq!(bits_of(&scores), bits_of(&expected), "the listwise scores");
            assert!(
                listwise.score_listwise(&prompt, &[2, 8]).is_err(),
                "a marker past the prompt"
            );
            assert!(
                listwise.score_listwise(&prompt, &[7]).is_err(),
                "a query with no document"
            );
        }
        // A seat that holds a position is some request's, and the encode word refuses it.
        let busy = RequestSlotId::new(1);
        shared
            .borrow_mut()
            .decode(busy, 5, 0)
            .expect("a decode on the other seat");
        let mut destination = vec![0.0_f32; 64];
        let mut outputs: [&mut [f32]; 1] = [&mut destination];
        let refused = shared.borrow_mut().encode(
            busy,
            &[tenta_device::plugin::repr::EncodeInput {
                tokens: &tokens,
                output: tenta_device::plugin::repr::EncodeOutput::Hidden,
            }],
            &mut outputs,
        );
        // `BUSY`, read by the executor as a held seat (TF-P02-079 review M2).
        assert_eq!(
            refused,
            Err(crate::ServingRefusal::EncoderSeatHeld { slot: 1 }),
            "the encode word ran on a seat holding a position, or refused it as something else"
        );
        // The port skips a held seat for the next one it was lent, and answers what it answers
        // on that one; lent only the held seat, it refuses with the same retryable refusal.
        let versions = shared.borrow().versions();
        let mut skipping =
            ExecutorEncoderModel::pooling(Rc::clone(&shared), busy, 64, versions.clone());
        skipping.on_seats(&[busy, scratch]);
        assert_eq!(
            bits_of(&skipping.encode_and_pool(&tokens).expect("the next seat")),
            bits_of(&expected_pooled(0, &tokens)),
            "the port answered over the free seat"
        );
        let mut stuck = ExecutorEncoderModel::pooling(Rc::clone(&shared), busy, 64, versions);
        assert_eq!(
            stuck.encode_and_pool(&tokens),
            Err(crate::ServingRefusal::EncoderSeatHeld { slot: 1 })
        );
        std::mem::forget((shared, binding));
        fixture.shutdown();
        answered
    };
    assert_eq!(
        bits_of(&in_process.0),
        bits_of(&expected_pooled(0, &tokens)),
        "the pooled vector in process"
    );
    let length: f64 = in_process
        .0
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt();
    assert!(
        (length - 1.0).abs() < 1e-6,
        "a pooled vector of length {length}"
    );
    assert_eq!(
        in_process.1.to_bits(),
        expected_score(0, &tokens, yes, no).to_bits(),
        "the score in process"
    );

    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let (core_stream, worker_stream) = UnixStream::pair().expect("worker socket pair");
    let (summary_sender, summary_receiver) = mpsc::sync_channel(1);
    let (ack_sender, ack_receiver) = mpsc::sync_channel(1);
    let worker = std::thread::spawn(move || {
        let mut original = tenta_device::plugin::bridge::WorkerServeBody::holding(
            tenta_device::plugin::bridge::WorkerAdapterInput::Construct,
            worker_stream,
            1,
        );
        original.construct(|| InProcessAdapter::new(conforming_tables(), 1));
        let exit = serve(std::pin::Pin::new(&mut original));
        hold_worker_exit(exit, summary_sender, ack_receiver)
    });
    let host = TrustedExecutionHost::from_owned(
        Box::new(BridgeClient::new(core_stream, 1)),
        1,
        serving_event_retention_policy(),
    )
    .expect("trusted worker host");
    let port = host.model_port();
    let execution = host.execution();
    let resident = seat_resident_model_with_seats(&execution, &port, vocab, 2);
    let ResidentModel {
        executor,
        binding,
        load,
        workspace,
        model,
        source,
        row: _,
    } = resident;
    // **The client refuses an answer that could not cross a frame before it sends anything**
    // (ADR-0012; slice 2 review M2), as a malformed request, and the channel is still whole
    // afterwards: the next encode answers. Without the client's check the request crosses, the
    // worker answers the frame-length defect and the channel is retired, so the encodes below fail.
    let widest = (tenta_device::plugin::bridge::MAX_FRAME_PAYLOAD - 4 - 8 - 8 - 8) / 4;
    let scratch_seat = binding.seat_context(test_security_envelope(), scratch);
    let mut too_wide = vec![0.0_f32; widest + 1];
    let mut too_wide_outputs: [&mut [f32]; 1] = [&mut too_wide];
    let refused = execution.encode(
        executor.executable(),
        &scratch_seat,
        &[tenta_device::plugin::repr::EncodeInput {
            tokens: &tokens,
            output: tenta_device::plugin::repr::EncodeOutput::Hidden,
        }],
        &mut too_wide_outputs,
    );
    assert_eq!(
        refused,
        Err(tenta_device::plugin::PluginRefusal::MalformedBuffer {
            function: tenta_device::plugin::groups::GroupFunction::Encode,
        }),
        "the client sent an encode whose answer cannot cross a frame"
    );
    drop(too_wide);
    let shared: SharedExecutor = Rc::new(RefCell::new(executor));
    let across = answer(Rc::clone(&shared));
    assert_eq!(
        bits_of(&across.0),
        bits_of(&in_process.0),
        "the two hosting modes pooled different vectors"
    );
    assert_eq!(
        across.1.to_bits(),
        in_process.1.to_bits(),
        "the two hosting modes scored differently"
    );
    // **The held seat is the same retryable `BUSY` across the worker**, an ordinary refusal that
    // leaves the channel whole: the port moves on to the free seat and answers what it answered in
    // process (TF-P02-079 review M2).
    let busy = RequestSlotId::new(1);
    shared
        .borrow_mut()
        .decode(busy, 5, 0)
        .expect("a decode on the other seat across the worker");
    let versions = shared.borrow().versions();
    let mut skipping = ExecutorEncoderModel::pooling(Rc::clone(&shared), busy, 64, versions);
    let direct = {
        let mut destination = vec![0.0_f32; 64];
        let mut outputs: [&mut [f32]; 1] = [&mut destination];
        shared.borrow_mut().encode(
            busy,
            &[tenta_device::plugin::repr::EncodeInput {
                tokens: &tokens,
                output: tenta_device::plugin::repr::EncodeOutput::Hidden,
            }],
            &mut outputs,
        )
    };
    assert_eq!(
        direct,
        Err(crate::ServingRefusal::EncoderSeatHeld { slot: 1 }),
        "the worker refused a held seat as something other than the retryable BUSY"
    );
    skipping.on_seats(&[busy, scratch]);
    assert_eq!(
        bits_of(
            &skipping
                .encode_and_pool(&tokens)
                .expect("the next seat across the worker")
        ),
        bits_of(&in_process.0),
        "the port answered over the free seat across the worker"
    );
    drop(skipping);

    drop((
        shared, binding, load, workspace, model, source, port, execution, host,
    ));
    let summary = summary_receiver
        .recv_timeout(WORKER_EXIT_DEADLINE)
        .expect("the worker retained its exit");
    assert_eq!(
        summary.class,
        WorkerExitClass::PeerClosed,
        "the worker ended by {summary:?}"
    );
    ack_sender
        .send(WorkerExitAck)
        .expect("the worker awaits acknowledgement");
    let deadline = Instant::now() + WORKER_EXIT_DEADLINE;
    while !worker.is_finished() {
        assert!(Instant::now() < deadline, "the worker did not end");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        worker.join().expect("the worker did not panic"),
        WorkerCompletion::Acknowledged
    );
}

/// **A backend that keeps state in the seat it was lent for an encode is caught by the host**
/// (ADR-0043; slice 2 review M4). The fixture here answers every word correctly and then leaves the
/// seat holding a block. Nothing in the answer shows it; the host reads the seat back after the
/// call, refuses the answer and fences the adapter, so the seat's leftover can belong to no request.
///
/// Mutation caught: removing the host's read-back after `encode` answers `Ok` here.
#[test]
fn an_encode_that_leaves_the_seat_holding_positions_is_refused_and_fenced() {
    let vocab = 8_u32;
    let (mut fixture, mut executor, binding, port, workspace) = create_model_bound_parts_with(
        vocab,
        Behaviour {
            encode_leaves_positions: true,
            ..Behaviour::conforming()
        },
        &|_| {},
    );
    let tokens = [3_u32, 1, 4];
    let mut destination = vec![0.0_f32; 64];
    let mut outputs: [&mut [f32]; 1] = [&mut destination];
    let answered = executor.encode(
        RequestSlotId::new(0),
        &[tenta_device::plugin::repr::EncodeInput {
            tokens: &tokens,
            output: tenta_device::plugin::repr::EncodeOutput::Hidden,
        }],
        &mut outputs,
    );
    assert!(
        answered.is_err(),
        "an encode that left its seat holding a block was answered"
    );
    let again = executor.encode(
        RequestSlotId::new(0),
        &[tenta_device::plugin::repr::EncodeInput {
            tokens: &tokens,
            output: tenta_device::plugin::repr::EncodeOutput::Hidden,
        }],
        &mut outputs,
    );
    assert!(again.is_err(), "the adapter was not fenced");
    std::mem::forget((executor, binding, port, workspace));
    fixture.shutdown();
}

/// **An encode the plugin refuses carries the plugin's reason to the client** (ABI 42, group 39): the
/// non-generating forward answered `INVALID`, the fixture recorded why, and the refusal's sentence
/// (the HTTP error body and the server log line are this text) ends `(reason <code>: <detail>)`.
/// A detail past the 256-byte bound is cut by the record, and control characters in it are shown as
/// spaces.
///
/// **Mutation.** Drop the `explained` call from `plugin_step_refusal`: the sentence is the bare
/// status and the first assertion fails; attach the record whatever the status or the refusal's
/// origin: the third assertion fails.
#[test]
fn an_encode_refusal_carries_the_plugins_reason_trimmed_to_its_bound() {
    use tenta_device::plugin::groups::GroupFunction;
    let vocab = 8_u32;
    let (mut fixture, mut executor, binding, port, workspace) = create_model_bound_parts_with(
        vocab,
        Behaviour {
            refuse_function: Some(GroupFunction::Encode),
            refuse_status: Some(Status::INVALID),
            ..Behaviour::conforming()
        },
        &|_| {},
    );
    let tokens = [3_u32, 1, 4];
    let mut destination = vec![0.0_f32; 64];
    let mut encode = |executor: &mut AdapterModelStepExecutor, output| {
        let mut outputs: [&mut [f32]; 1] = [&mut destination];
        executor
            .encode(
                RequestSlotId::new(0),
                &[tenta_device::plugin::repr::EncodeInput {
                    tokens: &tokens,
                    output,
                }],
                &mut outputs,
            )
            .expect_err("the plugin refused the encode")
            .to_string()
    };
    let refused = encode(
        &mut executor,
        tenta_device::plugin::repr::EncodeOutput::Hidden,
    );
    assert!(
        refused.contains("(reason other: the fixture refused encode)"),
        "{refused}"
    );
    std::mem::forget((executor, binding, port, workspace));
    fixture.shutdown();
}

/// **The reason is trimmed to its bound and shown without control characters**: a plugin that
/// refuses an encode `UNSUPPORTED` with a record of a thousand bytes and a line break reaches the
/// client as 256 bytes on one line.
#[test]
fn a_long_refusal_reason_reaches_the_client_within_its_bound_on_one_line() {
    let vocab = 8_u32;
    let (mut fixture, mut executor, binding, port, workspace) = create_model_bound_parts_with(
        vocab,
        Behaviour {
            encode_without_mean: true,
            ..Behaviour::conforming()
        },
        &|_| {},
    );
    fixture::set_last_refusal(Some((
        tenta_device::plugin::repr::RefusalReasonRepr::OTHER,
        &format!("line one\nline two {}", "x".repeat(1000)),
    )));
    let tokens = [3_u32, 1, 4];
    let mut destination = vec![0.0_f32; 64];
    let mut outputs: [&mut [f32]; 1] = [&mut destination];
    let refused = executor
        .encode(
            RequestSlotId::new(0),
            &[tenta_device::plugin::repr::EncodeInput {
                tokens: &tokens,
                output: tenta_device::plugin::repr::EncodeOutput::MeanHidden,
            }],
            &mut outputs,
        )
        .expect_err("the plugin refused the pooling")
        .to_string();
    let detail = refused
        .split("(reason other: ")
        .nth(1)
        .and_then(|rest| rest.strip_suffix(')'))
        .unwrap_or_else(|| panic!("{refused}"));
    assert!(detail.len() <= 256, "{} bytes", detail.len());
    assert!(!detail.contains('\n') && detail.starts_with("line one line two"));
    std::mem::forget((executor, binding, port, workspace));
    fixture.shutdown();
}

/// **The reason travels the whole road to the HTTP error body** (ABI 42): `/v1/embeddings` over an
/// executor encoder whose plugin refuses the encode `INVALID` answers an error whose body carries
/// `(reason other: ...)` once, within the 256-byte bound, and not the executor's own sentence.
///
/// **Mutation.** Drop the `explained` call from `plugin_step_refusal`: the body has no reason.
#[test]
fn an_embeddings_error_body_carries_the_plugins_reason_within_its_bound() {
    use crate::encoder_model::ExecutorEncoderModel;
    use tenta_device::plugin::groups::GroupFunction;
    let vocab = 8_u32;
    let (mut fixture, executor, binding, port, workspace) = create_model_bound_parts_with(
        vocab,
        Behaviour {
            refuse_function: Some(GroupFunction::Encode),
            refuse_status: Some(Status::INVALID),
            ..Behaviour::conforming()
        },
        &|_| {},
    );
    let shared: SharedExecutor = Rc::new(RefCell::new(executor));
    let versions = shared.borrow().versions();
    let mut encoder =
        ExecutorEncoderModel::pooling(Rc::clone(&shared), RequestSlotId::new(0), 64, versions);
    let mut world = crate::tests::World::new();
    let answer = crate::tests::post_over_http_through(
        &mut world,
        &mut encoder,
        "/v1/embeddings",
        &format!(
            "{{\"model\":\"{}\",\"input\":\"Ala ma kota\"}}",
            crate::tests::MODEL
        ),
    );
    assert!(!answer.starts_with("HTTP/1.1 200"), "answer: {answer}");
    let body = answer.split("\r\n\r\n").nth(1).unwrap_or_default();
    let detail = body
        .split("(reason other: ")
        .nth(1)
        .and_then(|rest| rest.split(')').next())
        .unwrap_or_else(|| panic!("no reason in the body: {answer}"));
    assert!(detail.len() <= 256, "{} bytes", detail.len());
    assert_eq!(detail, "the fixture refused encode");
    assert!(
        !body.contains("executor refused a non-generating"),
        "{body}"
    );
    assert_eq!(body.matches("(reason ").count(), 1, "{body}");
    drop(encoder);
    std::mem::forget((shared, binding, port, workspace));
    fixture.shutdown();
}

#[test]
fn a_gemma_executor_refuses_vocabulary_operations_before_cached_rows_or_seat_effects() {
    let (gemma_path, gemma) = crate::model::tests::tiny_gemma_model("adapter-gemma-no-head");
    let (generation_path, generation) = crate::model::tests::tiny_model("adapter-generation-head");
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    let first = RequestSlotId::new(0);
    let second = RequestSlotId::new(1);
    let steps = [
        BatchedStep {
            slot: first,
            token: 11,
            position: 5,
        },
        BatchedStep {
            slot: second,
            token: 22,
            position: 9,
        },
    ];
    assert_eq!(executor.decode_batched(&steps).unwrap(), 2);
    let held = [executor.held_blocks(first), executor.held_blocks(second)];
    let capacity = executor.seat_capacity().unwrap();
    let occupancy = executor.last_device_occupancy();
    let callbacks = fixture::batched_steps();
    let gemma = Rc::new(gemma);
    executor = executor.with_model(Rc::clone(&gemma));
    let expected = crate::ServingRefusal::ExecutorRefused {
        subject: "vocabulary-head operation",
        reason: "the admitted embedding model has no vocabulary head".into(),
    };
    assert_eq!(executor.decode(first, 11, 5), Err(expected.clone()));
    assert_eq!(
        executor.prefill(first, &[11, 22], 0, true),
        Err(expected.clone())
    );
    assert_eq!(executor.decode_batched(&steps), Err(expected.clone()));
    let mut canary = [f32::from_bits(0x7fc01234); 2];
    let inputs = [tenta_device::plugin::repr::EncodeInput {
        tokens: &[11, 22],
        output: tenta_device::plugin::repr::EncodeOutput::SelectedLogits(&[1, 2]),
    }];
    assert_eq!(
        executor.encode(first, &inputs, &mut [&mut canary]),
        Err(expected)
    );
    assert_eq!(canary.map(f32::to_bits), [0x7fc01234; 2]);
    assert_eq!(fixture::batched_steps(), callbacks);
    assert_eq!(
        [executor.held_blocks(first), executor.held_blocks(second)],
        held
    );
    assert_eq!(executor.seat_capacity().unwrap(), capacity);
    assert_eq!(executor.last_device_occupancy(), occupancy);
    executor = executor.with_model(Rc::new(generation));
    for step in steps {
        assert_eq!(
            bits_of(
                &executor
                    .decode(step.slot, step.token, step.position)
                    .unwrap()
            ),
            bits_of(&expected_row(8, step.slot.get(), step.token, step.position))
        );
    }
    assert_eq!(
        fixture::batched_steps(),
        callbacks,
        "the refused operation consumed a prepared row"
    );
    executor.release_seat(first).unwrap();
    executor.release_seat(second).unwrap();
    executor = executor.with_model(gemma);
    let tokens = [1, 2, 3];
    let mut destination = [0_f32; 64];
    assert_eq!(
        executor
            .encode(
                first,
                &[tenta_device::plugin::repr::EncodeInput {
                    tokens: &tokens,
                    output: tenta_device::plugin::repr::EncodeOutput::MeanHidden
                }],
                &mut [&mut destination]
            )
            .unwrap(),
        1
    );
    let expected: Vec<f32> = (0..64)
        .map(|index| {
            fixture::fixture_encode_word(0, &tokens, fixture::FIXTURE_MEAN_INDEX_BASE + index)
        })
        .collect();
    assert_eq!(bits_of(&destination), bits_of(&expected));
    drop(executor);
    fixture.shutdown();
    std::fs::remove_file(gemma_path).unwrap();
    std::fs::remove_file(generation_path).unwrap();
}

/// **A model that does not draft by prompt lookup verifies only beside a drafter** (`BackendRules::drafts_by_lookup`):
/// without one its rounds are plain ones.
#[test]
fn a_model_without_a_drafter_verifies_only_where_prompt_lookup_drafts() {
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    let mut rules = crate::concurrent::BackendRules::UNBATCHED;
    for by_lookup in [true, false] {
        rules.drafts_by_lookup = by_lookup;
        executor.set_pass_rules(&rules);
        assert_eq!(executor.verifies_rows(), by_lookup);
    }
    fixture.shutdown();
}

/// Two seats stepped through a two-token prompt, ready for a verify at position two.
#[cfg(test)]
fn two_prompted_seats(executor: &mut AdapterModelStepExecutor) -> [RequestSlotId; 2] {
    let seats = [RequestSlotId::new(0), RequestSlotId::new(1)];
    for slot in seats {
        assert_eq!(executor.reserve_seat(slot, 16).expect("an answer"), None);
        for (position, token) in [(0_u64, 11_u32), (1, 12)] {
            executor
                .decode(slot, token, position)
                .expect("a prompt step");
        }
    }
    seats
}

/// **Releasing a seat forgets what a batched verify left on it** (TF-P02-021 phase 2, review M2):
/// a drafted run waiting for its step and a plain step waiting for its commit. A seat taken again
/// steps at once instead of settling a verify the backend's release already ended.
///
/// **Mutation.** Drop `forget_verifies` from `release_seat`: the next step on either seat tries
/// to commit a verify the backend no longer holds and refuses.
#[test]
fn a_released_seat_forgets_the_verifies_a_batch_left_on_it() {
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    assert!(
        executor.verifies_rows(),
        "the conforming fixture declares group 22"
    );
    let [drafted, plain] = two_prompted_seats(&mut executor);
    let runs = [
        crate::execute::DraftRun {
            slot: drafted,
            position: 2,
            tokens: vec![21, 22, 23],
        },
        crate::execute::DraftRun {
            slot: plain,
            position: 2,
            tokens: vec![31],
        },
    ];
    assert_eq!(executor.prepare_verify_batch(&runs).expect("a pass"), 2);
    for slot in [drafted, plain] {
        executor.release_seat(slot).expect("released");
        assert_eq!(executor.reserve_seat(slot, 16).expect("an answer"), None);
        executor
            .decode(slot, 11, 0)
            .expect("a released seat steps again");
    }
    fixture.shutdown();
}

/// **A round's commits reach the backend together** (TF-P02-021, eight clients): each request
/// commits its walk on its own turn, and the executor keeps those commits until the next call that
/// reaches the backend, which sends them in one group 22 call before it moves anything. Sending
/// each at once cost one device submission a seat (a hybrid seat's commit replays on the card).
///
/// **Mutation.** Send each commit in `commit_verified` at once: the fixture logs two calls.
#[test]
fn a_rounds_commits_reach_the_backend_in_one_call() {
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    let [first, second] = two_prompted_seats(&mut executor);
    let runs = [
        crate::execute::DraftRun {
            slot: first,
            position: 2,
            tokens: vec![21, 22, 23],
        },
        crate::execute::DraftRun {
            slot: second,
            position: 2,
            tokens: vec![31, 32],
        },
    ];
    assert_eq!(executor.prepare_verify_batch(&runs).expect("a pass"), 2);
    let before = fixture::committed_batches().len();
    assert_eq!(executor.verify_run(&runs[0]).expect("held rows").len(), 3);
    executor.commit_verified(first, 2).expect("kept two");
    assert_eq!(executor.verify_run(&runs[1]).expect("held rows").len(), 2);
    executor.commit_verified(second, 1).expect("kept one");
    assert_eq!(
        fixture::committed_batches().len(),
        before,
        "a commit was sent before the next call that reaches the backend"
    );
    // The next step reaches the backend: both commits go first, in one call.
    executor
        .decode(first, 22, 4)
        .expect("the seat stands at four");
    assert_eq!(
        fixture::committed_batches()[before..],
        [vec![(first.get(), 2), (second.get(), 1)]]
    );
    executor
        .decode(second, 31, 3)
        .expect("the seat stands at three");
    fixture.shutdown();
}

/// **A run whose first token a batched verify already stepped as a plain run** (review M1): the
/// plain step is kept as it ran — a run of one is never committed to nothing — its row is the
/// run's first, the rest is verified from the next position, and the request's commit keeps one
/// position fewer of the rest. The seat then holds exactly the kept positions.
///
/// **Mutation.** Commit the plain step to nothing in `verify_run` and the fixture refuses it.
#[test]
fn a_plain_step_of_a_batch_becomes_the_first_row_of_its_own_run() {
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    let [drafted, plain] = two_prompted_seats(&mut executor);
    let runs = [
        crate::execute::DraftRun {
            slot: drafted,
            position: 2,
            tokens: vec![21, 22, 23],
        },
        crate::execute::DraftRun {
            slot: plain,
            position: 2,
            tokens: vec![31],
        },
    ];
    assert_eq!(executor.prepare_verify_batch(&runs).expect("a pass"), 2);
    let run = crate::execute::DraftRun {
        slot: plain,
        position: 2,
        tokens: vec![31, 41, 42],
    };
    let rows = executor.verify_run(&run).expect("the run verifies");
    assert_eq!(rows.len(), 3);
    executor.commit_verified(plain, 2).expect("kept two");
    // Two kept: the seat holds four positions, and a verify starts exactly there.
    let next = crate::execute::DraftRun {
        slot: plain,
        position: 4,
        tokens: vec![42, 43],
    };
    executor.verify_run(&next).expect("the seat stands at four");
    executor.commit_verified(plain, 0).expect("kept none");
    executor.release_seat(plain).expect("released");
    let drafted_rows = executor
        .verify_run(&runs[0])
        .expect("the prepared run is taken");
    assert_eq!(drafted_rows.len(), 3);
    executor.commit_verified(drafted, 0).expect("kept none");
    executor
        .decode(drafted, 21, 2)
        .expect("the seat stands at two");
    fixture.shutdown();
}

/// **A lone verify the backend answers `BUSY` is the seat's ordinary steps, never a client's error** (AMD, 2026-11-16: a
/// shadow the backend could not take this round turned into a 400): the pass answers no row, the request's commit has
/// nothing left, and the seat stands where it stood, so its next step and next verify are answered as before.
///
/// **Mutation.** Let the `BUSY` pass through `verify_run` as an error, or leave the commit owed: this fails.
#[test]
fn a_busy_lone_verify_is_the_seats_ordinary_steps() {
    use tenta_device::plugin::Status;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    let [seat, _] = two_prompted_seats(&mut executor);
    let run = crate::execute::DraftRun {
        slot: seat,
        position: 2,
        tokens: vec![21, 22, 23],
    };
    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::VerifyRows,
        Status::BUSY,
    );
    let rows = executor
        .verify_run(&run)
        .expect("a busy verify is no error");
    fixture::refuse_only(None);
    assert!(rows.is_empty(), "a busy verify answers no row");
    executor
        .commit_verified(seat, 2)
        .expect("nothing is owed after a busy verify");
    // the seat stands where it stood: its ordinary step and its next verify are answered
    executor
        .decode(seat, 21, 2)
        .expect("the seat stands at two");
    let next = crate::execute::DraftRun {
        slot: seat,
        position: 3,
        tokens: vec![22, 23],
    };
    assert_eq!(executor.verify_run(&next).expect("a verify").len(), 2);
    executor.commit_verified(seat, 0).expect("kept none");
    fixture.shutdown();
}

/// **A verify given up before its first step leaves no note on the adapter** (the review of 18293af49: the adapter's
/// `verify_abandoned` is what keeps a retried verify's commit from being swallowed, and no test reached it; the flow's
/// test runs over a scripted executor with a note of its own): a lone verify answered `BUSY` notes the seat as
/// committed ahead by its own steps; the flow gives the verify up before any step ran; the next verify of the seat is a
/// real one, and its commit reaches the backend, so the seat is no longer verify-pending and steps again.
///
/// **Mutation.** Leave the note (the adapter's `verify_abandoned` doing nothing): the retried verify's commit returns
/// early, the seat stays verify-pending and the step below is refused.
#[test]
fn a_verify_given_up_before_its_first_step_leaves_no_note_on_the_adapter() {
    use tenta_device::plugin::Status;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    let [seat, _] = two_prompted_seats(&mut executor);
    let run = crate::execute::DraftRun {
        slot: seat,
        position: 2,
        tokens: vec![21, 22, 23],
    };
    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::VerifyRows,
        Status::BUSY,
    );
    let rows = executor
        .verify_run(&run)
        .expect("a busy verify is no error");
    fixture::refuse_only(None);
    assert!(rows.is_empty(), "a busy verify answers no row");
    // the walk's first step was refused with no effect too: the flow gives the verify up
    executor.verify_abandoned(seat);
    // asked again, the verify is a real one and its commit is the backend's
    assert_eq!(executor.verify_run(&run).expect("a verify").len(), 3);
    executor.commit_verified(seat, 0).expect("kept none");
    executor
        .decode(seat, 21, 2)
        .expect("the seat's verify was committed: it stands at two and steps");
    fixture.shutdown();
}

/// **What a refusal was short of is that refusal's alone** (the review of 3700aa228: the adapter's cells were written on
/// a `BUSY` step's road and never cleared, so a later refusal that named nothing read an earlier one's bytes and asked
/// the device for them): a step refused `BUSY` with no reason record names no bytes; and a step refused with another
/// status leaves neither a room refusal nor bytes behind for the next read.
///
/// **Mutation.** Leave the cells standing across refusals (drop the clear at the top of `plugin_step_refusal`): the
/// second read still answers the first refusal's.
#[test]
fn what_a_refusal_was_short_of_is_that_refusals_alone() {
    use tenta_device::plugin::Status;
    let (mut fixture, mut executor, _binding, port, workspace) = create_model_bound_parts_with(
        8,
        Behaviour::refusing(tenta_device::plugin::groups::GroupFunction::StepRows),
        &|_| {},
    );
    let slot = RequestSlotId::new(0);
    // an ordinary BUSY of the step word: the pool's wait; the fixture writes no reason record, so no bytes are named
    let refusal = ModelStepExecutor::decode(&mut executor, slot, 7, 2).expect_err("a refused step");
    assert!(
        matches!(
            refusal,
            crate::error::ServingRefusal::KvPoolExhausted { .. }
        ),
        "{refusal}"
    );
    assert_eq!(
        ModelStepExecutor::busy_short(&executor),
        None,
        "a refusal that names no bytes answered some"
    );
    // a refusal that is not for room clears what stood: it is not a room refusal and names nothing
    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::StepRows,
        Status::INVALID,
    );
    let refusal = ModelStepExecutor::decode(&mut executor, slot, 7, 2).expect_err("a refused step");
    assert!(
        matches!(
            refusal,
            crate::error::ServingRefusal::ExecutorRefused { .. }
        ),
        "{refusal}"
    );
    assert!(
        !ModelStepExecutor::busy_was_for_room(&executor),
        "a refusal that was not for room was read as one"
    );
    assert_eq!(ModelStepExecutor::busy_short(&executor), None);
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **A shortfall's bytes are turned into blocks by the plan's block bytes, or not at all** (the coordinator's ruling of
/// 2026-11-19: the divisor fell back to the placement's mapped cache bytes over its blocks, which under one byte budget
/// count state pages and rings beside the blocks, and to a capacity field every engine with recurrent state answers
/// zero): the fixture's placement answers a cache of blocks times its own block figure, and the executor reads
/// neither; told the plan's figure it answers that, told none it answers none.
///
/// **Mutation.** Fall back to `cache_bytes / blocks` or to `prefix_bytes_per_block`: the executor told nothing answers
/// the fixture's figure.
#[test]
fn a_block_costs_what_the_plan_said_or_is_unknown() {
    let (mut fixture, executor, binding, port, workspace) =
        create_model_bound_parts_with(8, Behaviour::conforming(), &|_| {});
    assert_eq!(
        ModelStepExecutor::kv_block_bytes(&executor),
        None,
        "a block's bytes were read off the placement with no plan figure"
    );
    let executor = executor.with_kv_block_bytes(Some(12_345));
    assert_eq!(ModelStepExecutor::kv_block_bytes(&executor), Some(12_345));
    let executor = executor.with_kv_block_bytes(Some(0));
    assert_eq!(ModelStepExecutor::kv_block_bytes(&executor), None);
    std::mem::forget((executor, binding, port, workspace));
    fixture.shutdown();
}

/// **A prefix's spill is counted in the table's block, which the device's own word names first** (ADR-0049 amendment of
/// 2026-12-12): the fixture's seat capacity states a store block of 16 positions, so 64 positions spill four blocks
/// whatever block the composition hands the executor; a sliced group's table block (`with_table_block_positions`) is
/// the count only where the device states none (a tensor group, which holds no prefix store).
///
/// **Mutation.** Let the composition's block override the device's stated one, or count a spill in the capabilities'
/// block past the device's word: the count moves off four.
#[test]
fn a_prefix_spill_is_counted_in_the_tables_block() {
    let (mut fixture, executor, binding, port, workspace) =
        create_model_bound_parts_with(8, Behaviour::conforming(), &|_| {});
    let positions = 4 * tenta_device::plugin::fixture::FIXTURE_BLOCK_POSITIONS as usize;
    assert_eq!(
        ModelStepExecutor::prefix_spill_room(&executor, 0, positions),
        4
    );
    let executor = executor.with_table_block_positions(Some(32));
    assert_eq!(
        ModelStepExecutor::prefix_spill_room(&executor, 0, positions),
        4,
        "the device's stated block gave way to the composition's"
    );
    std::mem::forget((executor, binding, port, workspace));
    fixture.shutdown();
}

/// **A refused seat acquire's record is read only as its own sentence** (the review of 6c96e1b6e: the adapter took the
/// device's last record, whatever it said, for what a seating was short of): `records-short bytes=<N> need=state` is
/// the state pages' and `need=ring` the drafter ring's, each answered as the bytes of records; the same sentence asked
/// about with the other need, a record that is not `records-short` (a step's `bytes_short=`, another word's text) and
/// no record at all each leave the amount unknown.
///
/// **Mutation.** Take any `records-short` record whatever its need, or any record naming bytes: an assertion fails.
#[test]
fn a_refused_seat_acquires_record_is_read_only_as_its_own_sentence() {
    use crate::execute::BusyShort;
    use tenta_device::plugin::repr::RefusalReasonRepr;
    let (mut fixture, executor, binding, port, workspace) =
        create_model_bound_parts_with(8, Behaviour::conforming(), &|_| {});
    let read = |need: &str| ModelStepExecutor::seat_short(&executor, need);
    let records = |bytes: u64| {
        Some(BusyShort {
            bytes,
            records: true,
            // a seating asks about a state page or a ring, never a verify lane (allocated at the seal)
            lane: false,
        })
    };
    // no record: unknown
    fixture::set_last_refusal(None);
    assert_eq!(read("state"), None);
    // a state page's sentence is the state pages' alone
    fixture::set_last_refusal(Some((
        RefusalReasonRepr::MEMORY,
        "records-short bytes=41943040 need=state",
    )));
    assert_eq!(read("state"), records(41_943_040));
    assert_eq!(
        read("ring"),
        None,
        "a state page's bytes were read for a ring"
    );
    // a ring's sentence is the ring's alone
    fixture::set_last_refusal(Some((
        RefusalReasonRepr::MEMORY,
        "records-short bytes=143654912 need=ring",
    )));
    assert_eq!(read("ring"), records(143_654_912));
    assert_eq!(
        read("state"),
        None,
        "a ring's bytes were read for a state page"
    );
    // a need this road does not ask about, a step's block shortfall and another word's text: unknown
    for stale in [
        "records-short bytes=4096 need=shadow",
        "the card has no room for it: bytes_short=1073741824",
        "the fixture refused encode",
        "records-short bytes=0 need=state",
    ] {
        fixture::set_last_refusal(Some((RefusalReasonRepr::MEMORY, stale)));
        assert_eq!(read("state"), None, "{stale}");
        assert_eq!(read("ring"), None, "{stale}");
    }
    fixture::set_last_refusal(None);
    std::mem::forget((executor, binding, port, workspace));
    fixture.shutdown();
}

/// **One draft token after a batched plain step is never verified as a run of one** (re-check
/// MEDIUM): the run `[t, d]` answers the plain step's row alone, a rejected `d` commits nothing
/// more, and the seat stands right after `t`. A run of one would have folded `d` for good and its
/// commit of nothing would be refused.
///
/// **Mutation.** Verify a one-token rest in `verify_run`: the commit below is refused.
#[test]
fn one_draft_token_after_a_batched_plain_step_is_left_to_the_walk() {
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    let [drafted, plain] = two_prompted_seats(&mut executor);
    let runs = [
        crate::execute::DraftRun {
            slot: drafted,
            position: 2,
            tokens: vec![21, 22, 23],
        },
        crate::execute::DraftRun {
            slot: plain,
            position: 2,
            tokens: vec![31],
        },
    ];
    assert_eq!(executor.prepare_verify_batch(&runs).expect("a pass"), 2);
    let run = crate::execute::DraftRun {
        slot: plain,
        position: 2,
        tokens: vec![31, 41],
    };
    let rows = executor.verify_run(&run).expect("the run answers");
    assert_eq!(rows.len(), 1, "only the plain step's row");
    executor
        .commit_verified(plain, 1)
        .expect("the draft token was rejected and nothing more is kept");
    let next = crate::execute::DraftRun {
        slot: plain,
        position: 3,
        tokens: vec![42, 43],
    };
    executor
        .verify_run(&next)
        .expect("the seat stands at three");
    executor.commit_verified(plain, 0).expect("kept none");
    fixture.shutdown();
}

/// Three seats stepped through a two-token prompt, each promised room for a whole run past it.
#[cfg(test)]
fn three_prompted_seats(executor: &mut AdapterModelStepExecutor) -> [RequestSlotId; 3] {
    let seats = [0, 1, 2].map(RequestSlotId::new);
    for slot in seats {
        assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
        for (position, token) in [(0_u64, 11_u32), (1, 12)] {
            executor
                .decode(slot, token, position)
                .expect("a prompt step");
        }
    }
    seats
}

/// A run of `length` tokens on `slot` from position two, each token its own.
#[cfg(test)]
fn run_of(slot: RequestSlotId, length: u32, base: u32) -> crate::execute::DraftRun {
    crate::execute::DraftRun {
        slot,
        position: 2,
        tokens: (0..length).map(|step| base + step).collect(),
    }
}

/// **A verify round wider than one call is cut into two and answers every run's rows**
/// (TF-P02-026, 128 clients, ADR-0057): sixty-six rows over three seats, more than the sixty-four
/// one verify call carries, are verified in two calls — the fixture refuses a call past sixty-four
/// rows — and every row each run's step takes is the row the fixture answers for that seat, token
/// and position, whichever call carried it. The round's commits still reach the backend in one
/// call.
///
/// **Mutation.** Dispatch the round as one call in `prepare_verify_batch` (drop the cut): the
/// fixture refuses the sixty-six rows and nothing is prepared.
#[test]
fn a_verify_round_wider_than_one_call_is_verified_in_two() {
    let vocab = 8;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(vocab, 3);
    let seats = three_prompted_seats(&mut executor);
    let runs = [
        run_of(seats[0], 32, 100),
        run_of(seats[1], 32, 200),
        run_of(seats[2], 2, 300),
    ];
    assert_eq!(
        crate::execute::verify_calls(&runs, crate::execute::SPECULATION_PASS_DEFAULT_ROWS),
        vec![0..2, 2..3]
    );
    assert_eq!(executor.prepare_verify_batch(&runs).expect("a round"), 3);
    let before = fixture::committed_batches().len();
    for run in &runs {
        let rows = executor.verify_run(run).expect("the round's rows");
        assert_eq!(rows.len(), run.tokens.len());
        for ((row, token), position) in rows.iter().zip(&run.tokens).zip(run.position..) {
            assert_eq!(
                bits_of(row),
                bits_of(&expected_row(vocab, run.slot.get(), *token, position)),
                "slot {} position {position}",
                run.slot.get()
            );
        }
        executor.commit_verified(run.slot, 1).expect("kept one");
    }
    executor
        .decode(seats[0], 101, 3)
        .expect("the seat stands at three");
    assert_eq!(
        fixture::committed_batches()[before..],
        [vec![(0, 1), (1, 1), (2, 1)]]
    );
    fixture.shutdown();
}

/// **A refused later call keeps the earlier call's rows** (TF-P02-026, ADR-0057): the second call
/// is refused before it moves anything, the first call's two runs are held for the steps that ask
/// and taken without another dispatch, and the refused call's seat steps on its own afterwards,
/// neither waiting for a verify nor ahead of its request.
///
/// **Mutation.** Count the refused call's runs as prepared (`prepared = call.end`): the round
/// answers three and the third seat's run is held with no rows.
#[test]
fn a_refused_second_verify_call_keeps_the_first_calls_rows() {
    let vocab = 8;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(vocab, 3);
    let seats = three_prompted_seats(&mut executor);
    let mut refused = run_of(seats[2], 2, 300);
    refused.tokens[0] = fixture::FIXTURE_ABSENT_STEP_TOKEN;
    let runs = [
        run_of(seats[0], 32, 100),
        run_of(seats[1], 32, 200),
        refused,
    ];
    assert_eq!(
        executor.prepare_verify_batch(&runs).expect("a round"),
        2,
        "only the first call's runs are prepared"
    );
    for run in &runs[..2] {
        let rows = executor.verify_run(run).expect("the held rows");
        assert_eq!(rows.len(), 32);
        assert_eq!(
            bits_of(&rows[31]),
            bits_of(&expected_row(vocab, run.slot.get(), run.tokens[31], 33))
        );
        executor.commit_verified(run.slot, 4).expect("kept four");
    }
    executor
        .decode(seats[2], 13, 2)
        .expect("the refused call's seat steps on its own");
    executor
        .decode(seats[0], 104, 6)
        .expect("the first call's seat stands where its commit left it");
    fixture.shutdown();
}

// ---- prompt chunks of several seats in one call (ABI 30 group 31, ADR-0058) ---------------------

/// **A batched prefill runs every seat's chunk in one call, and each seat's own prefill takes the
/// row that call computed for it** — the row the ordinary prefill of that chunk answers, bit for
/// bit — with no second dispatch; a chunk that does not decide answers no row.
///
/// **Mutation.** Hand a prepared row to the slot without comparing its chunk (drop the tokens or
/// position test in `take_prepared_prefill`): the mismatching step below is answered and this
/// fails; or dispatch the chunk again on its own seat's prefill: the fixture's call log shows a
/// second call and this fails.
#[test]
fn a_batched_prefill_hands_each_seat_the_row_its_own_prefill_answers() {
    let vocab = 8;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(vocab, 3);
    let seats = [0, 1, 2].map(RequestSlotId::new);
    for slot in seats {
        assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    }
    assert!(
        executor.prefills_rows(),
        "the conforming fixture declares group 31"
    );
    let chunks = [
        crate::execute::PrefillChunk {
            slot: seats[0],
            first_position: 0,
            tokens: vec![1, 2, 3],
            decides: true,
            prompt_end: 3,
        },
        crate::execute::PrefillChunk {
            slot: seats[1],
            first_position: 0,
            tokens: vec![4, 5],
            decides: false,
            prompt_end: 2,
        },
        crate::execute::PrefillChunk {
            slot: seats[2],
            first_position: 0,
            tokens: vec![6, 7, 8, 9],
            decides: true,
            prompt_end: 4,
        },
    ];
    let before = fixture::prefill_batches().len();
    assert_eq!(executor.prepare_prefill_batch(&chunks).expect("a call"), 3);
    assert_eq!(
        fixture::prefill_batches()[before..],
        [vec![(0, 0, 3, true), (1, 0, 2, false), (2, 0, 4, true)]]
    );
    let row = executor
        .prefill(seats[0], &[1, 2, 3], 0, true)
        .expect("the held chunk")
        .expect("a deciding row");
    assert_eq!(
        bits_of(&row),
        bits_of(&fixture::fixture_prefill_row(
            0,
            0,
            &[1, 2, 3],
            0,
            vocab as usize
        ))
    );
    assert!(
        executor
            .prefill(seats[1], &[4, 5], 0, false)
            .expect("the held chunk")
            .is_none()
    );
    assert_eq!(
        fixture::prefill_batches().len(),
        before + 1,
        "a held chunk was dispatched again"
    );
    // The ordinary road (a call of that one chunk) answers the same bits for the same chunk.
    let ordinary = executor
        .prefill(seats[0], &[1, 2, 3], 0, true)
        .expect("an ordinary chunk")
        .expect("a deciding row");
    assert_eq!(bits_of(&ordinary), bits_of(&row));
    assert_eq!(
        fixture::prefill_batches()[before + 1..],
        [vec![(0, 0, 3, true)]]
    );
    // A held chunk the request does not ask for is a seat ahead of its request: refused, and the
    // seat steps no more until it is released.
    let refused = executor.prefill(seats[2], &[6, 7, 8, 0], 0, true);
    assert!(refused.is_err(), "{refused:?}");
    assert!(executor.prefill(seats[2], &[6, 7, 8, 0], 0, true).is_err());
    executor.release_seat(seats[2]).expect("released");
    assert_eq!(
        executor.reserve_seat(seats[2], 64).expect("an answer"),
        None
    );
    assert!(executor.prefill(seats[2], &[6, 7, 8, 9], 0, true).is_ok());
    fixture.shutdown();
}

/// **A mixed call carries a decode step as a one-token deciding chunk beside a prompt chunk, and
/// the seat's own decode takes the row the call computed for it** (TF-P02-128, ADR-0062 C1): the
/// row that one-token chunk answers, bit for bit, with no second dispatch; the prompt chunk is held
/// for its own prefill as an ordinary batched prefill holds it. A held row is handed only to the
/// step it was computed for.
///
/// **Mutation.** Hold the riding row in `prepared_prefill` instead of `prepared`: the decode
/// dispatches a step of its own, whose row is the step's and not the chunk's, and this fails.
#[test]
fn a_mixed_prefill_hands_the_riding_step_the_row_of_its_one_token_chunk() {
    let vocab = 8;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(vocab, 2);
    let seats = [0, 1].map(RequestSlotId::new);
    for slot in seats {
        assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    }
    let chunks = [crate::execute::PrefillChunk {
        slot: seats[0],
        first_position: 0,
        tokens: vec![1, 2, 3],
        decides: true,
        prompt_end: 3,
    }];
    let steps = [crate::execute::MixedStep {
        step: crate::execute::BatchedStep {
            slot: seats[1],
            token: 7,
            position: 3,
        },
        decode_row: true,
    }];
    let before = fixture::prefill_batches().len();
    assert_eq!(
        executor
            .prepare_mixed_prefill_batch(&chunks, &steps)
            .expect("a call"),
        2
    );
    assert_eq!(
        fixture::prefill_batches()[before..],
        [vec![(0, 0, 3, true), (1, 3, 1, true)]]
    );
    let row = executor.decode(seats[1], 7, 3).expect("the held row");
    assert_eq!(
        bits_of(&row),
        bits_of(&fixture::fixture_prefill_row(1, 3, &[7], 0, vocab as usize)),
        "the riding step was not answered by its one-token chunk's row"
    );
    let prompt = executor
        .prefill(seats[0], &[1, 2, 3], 0, true)
        .expect("the held chunk")
        .expect("a deciding row");
    assert_eq!(
        bits_of(&prompt),
        bits_of(&fixture::fixture_prefill_row(
            0,
            0,
            &[1, 2, 3],
            0,
            vocab as usize
        ))
    );
    assert_eq!(
        fixture::prefill_batches().len(),
        before + 1,
        "a held row or chunk was dispatched again"
    );
    // nothing is held any more: a second mixed call runs
    assert_eq!(
        executor
            .prepare_mixed_prefill_batch(
                &[crate::execute::PrefillChunk {
                    slot: seats[0],
                    first_position: 3,
                    tokens: vec![4],
                    decides: false,
                    prompt_end: 4,
                }],
                &[crate::execute::MixedStep {
                    step: crate::execute::BatchedStep {
                        slot: seats[1],
                        token: 5,
                        position: 4,
                    },
                    decode_row: true,
                }],
            )
            .expect("a second call"),
        2
    );
    fixture.shutdown();
}

/// The mixed call of the greedy-rider witnesses: a prompt chunk on seat 0 beside the riding steps of seats 1 and 2.
fn greedy_rider_call() -> (
    [crate::execute::PrefillChunk; 1],
    [crate::execute::MixedStep; 2],
) {
    let step = |slot: u32, token: u32| crate::execute::MixedStep {
        step: crate::execute::BatchedStep {
            slot: RequestSlotId::new(slot),
            token,
            position: 3,
        },
        decode_row: true,
    };
    (
        [crate::execute::PrefillChunk {
            slot: RequestSlotId::new(0),
            first_position: 0,
            tokens: vec![1, 2, 3],
            decides: true,
            prompt_end: 3,
        }],
        [step(1, 7), step(2, 5)],
    )
}

/// **A riding step of a seat marked for the argmax is answered with the device's pick** (ABI 32 group 33, the ADR-0062
/// amendment of 2026-12-05): the call crosses as `prefill_greedy` flagged on that step alone, the marked seat's decode
/// takes a pick equal to the scan of the row its one-token chunk answers, the unmarked rider takes that row itself,
/// the prompt chunk keeps its row, and nothing is dispatched twice.
///
/// **Mutation.** Flag no rider, every rider, or the prompt chunk; or hold a flagged rider's slot a row: the word's
/// flags, a pick or a row fails.
#[test]
fn a_greedy_rider_of_a_mixed_call_is_answered_with_its_device_pick() {
    use crate::execute::DecodedRow;
    use tenta_device::plugin::groups::GroupFunction;
    use tenta_device::plugin::repr::GreedyPickRepr;
    let vocab = 8;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(vocab, 3);
    let seats = [0, 1, 2].map(RequestSlotId::new);
    for slot in seats {
        assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    }
    executor.select_row_argmax(seats[1], true);
    let (chunks, steps) = greedy_rider_call();
    let (batches, greedy) = (
        fixture::prefill_batches().len(),
        fixture::greedy_calls().len(),
    );
    assert_eq!(
        executor
            .prepare_mixed_prefill_batch(&chunks, &steps)
            .expect("a call"),
        3
    );
    assert_eq!(
        fixture::greedy_calls()[greedy..],
        [(GroupFunction::PrefillGreedy, vec![0, 1, 0])],
        "the marked rider alone is flagged"
    );
    let want = GreedyPickRepr::of_row(&fixture::fixture_prefill_row(1, 3, &[7], 0, vocab as usize));
    match executor
        .decode_greedy(seats[1], 7, 3)
        .expect("the marked rider's step")
    {
        DecodedRow::Pick(pick) => {
            assert_eq!(
                (pick.token, pick.candidates, pick.value.to_bits()),
                (want.token, want.candidates, want.value)
            );
        }
        DecodedRow::Row(_) => panic!("a marked rider was answered a row"),
        DecodedRow::Sampled(_) => panic!("a greedy rider was answered a sampled pick"),
    }
    let row = executor
        .decode(seats[2], 5, 3)
        .expect("the unmarked rider's row");
    assert_eq!(
        bits_of(&row),
        bits_of(&fixture::fixture_prefill_row(2, 3, &[5], 0, vocab as usize))
    );
    let prompt = executor
        .prefill(seats[0], &[1, 2, 3], 0, true)
        .expect("the held chunk")
        .expect("a deciding row");
    assert_eq!(
        bits_of(&prompt),
        bits_of(&fixture::fixture_prefill_row(
            0,
            0,
            &[1, 2, 3],
            0,
            vocab as usize
        ))
    );
    assert_eq!(
        fixture::prefill_batches().len(),
        batches + 1,
        "a held row, pick or chunk was dispatched again"
    );
    assert_eq!(executor.greedy_discovery(), Some(true));
    fixture.shutdown();
}

/// **A backend without group 33 answers a marked rider its row**: the flagged word is refused before it runs, the
/// group is latched off and the same call crosses as `prefill_rows`, once.
///
/// **Mutation.** Leave the refusal to the caller instead of latching and calling again: the mixed call fails.
#[test]
fn a_backend_without_greedy_rows_answers_a_marked_rider_its_row() {
    use crate::execute::DecodedRow;
    use tenta_device::plugin::api::{GreedyRowsApi, OptionalApiTable};
    let vocab = 8;
    let mut tables = conforming_tables();
    tables.greedy_rows = OptionalApiTable::absent(GreedyRowsApi::empty());
    let (mut fixture, mut executor, _binding, port, workspace) =
        create_model_bound_parts_seated(vocab, Behaviour::conforming(), tables, 3, &|_| {});
    let seats = [0, 1, 2].map(RequestSlotId::new);
    for slot in seats {
        assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    }
    executor.select_row_argmax(seats[1], true);
    let (chunks, steps) = greedy_rider_call();
    let batches = fixture::prefill_batches().len();
    assert_eq!(
        executor
            .prepare_mixed_prefill_batch(&chunks, &steps)
            .expect("a call"),
        3
    );
    assert_eq!(
        fixture::prefill_batches().len(),
        batches + 1,
        "one call ran"
    );
    match executor
        .decode_greedy(seats[1], 7, 3)
        .expect("the marked rider's step")
    {
        DecodedRow::Row(row) => assert_eq!(
            bits_of(&row),
            bits_of(&fixture::fixture_prefill_row(1, 3, &[7], 0, vocab as usize))
        ),
        DecodedRow::Pick(_) => panic!("a backend without the group answered a pick"),
        DecodedRow::Sampled(_) => panic!("a greedy rider was answered a sampled pick"),
    }
    assert_eq!(executor.greedy_discovery(), Some(false));
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **A malformed pick refuses the mixed call** and holds nothing: the session fences a record that breaks
/// `GreedyPickRepr::admit` (ABI 32), the call is refused and the riding seat's step is refused after it.
/// A witness of the session's fence on the mixed road; the host holds no record of a refused call.
#[test]
fn a_malformed_rider_pick_refuses_the_mixed_call() {
    let vocab = 8;
    let mut behaviour = Behaviour::conforming();
    behaviour.greedy_answers_a_broken_record = true;
    let (mut fixture, mut executor, _binding, port, workspace) =
        create_model_bound_parts_seated(vocab, behaviour, conforming_tables(), 3, &|_| {});
    let seats = [0, 1, 2].map(RequestSlotId::new);
    for slot in seats {
        assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    }
    executor.select_row_argmax(seats[1], true);
    let (chunks, steps) = greedy_rider_call();
    let refusal = executor
        .prepare_mixed_prefill_batch(&chunks, &steps)
        .expect_err("a broken record is refused");
    assert!(
        refusal.to_string().contains("pick") || refusal.to_string().contains("greedy"),
        "refused for another reason: {refusal}"
    );
    assert!(
        executor.decode_greedy(seats[1], 7, 3).is_err(),
        "a broken pick was held"
    );
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **Several marked riders take their own picks, in order** (the ADR-0062 amendment of 2026-12-05): beside a prompt
/// chunk, riders on seats 1 and 3 are marked and the rider on seat 2 between them is not; each marked rider takes the
/// scan of its own one-token row and the unmarked one its row.
///
/// **Mutation.** Hold the picks in another order (the records reversed, or every marked rider given the first record):
/// a pick fails.
#[test]
fn several_greedy_riders_take_their_own_picks_in_order() {
    use crate::execute::DecodedRow;
    use tenta_device::plugin::repr::GreedyPickRepr;
    let vocab = 8;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(vocab, 4);
    let seats = [0, 1, 2, 3].map(RequestSlotId::new);
    for slot in seats {
        assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    }
    executor.select_row_argmax(seats[1], true);
    executor.select_row_argmax(seats[3], true);
    let step = |slot: u32, token: u32| crate::execute::MixedStep {
        step: crate::execute::BatchedStep {
            slot: RequestSlotId::new(slot),
            token,
            position: 3,
        },
        decode_row: true,
    };
    let (chunks, _) = greedy_rider_call();
    let steps = [step(1, 7), step(2, 5), step(3, 2)];
    let want = |slot: u32, token: u32| {
        GreedyPickRepr::of_row(&fixture::fixture_prefill_row(
            slot,
            3,
            &[token],
            0,
            vocab as usize,
        ))
    };
    let (first, last) = (want(1, 7), want(3, 2));
    assert_ne!(
        (first.token, first.value),
        (last.token, last.value),
        "the two marked riders' picks must differ for the order to be seen"
    );
    let greedy = fixture::greedy_calls().len();
    assert_eq!(
        executor
            .prepare_mixed_prefill_batch(&chunks, &steps)
            .expect("a call"),
        4
    );
    assert_eq!(
        fixture::greedy_calls()[greedy..],
        [(
            tenta_device::plugin::groups::GroupFunction::PrefillGreedy,
            vec![0, 1, 0, 1]
        )]
    );
    for (slot, token, want) in [(1, 7, first), (3, 2, last)] {
        match executor
            .decode_greedy(RequestSlotId::new(slot), token, 3)
            .expect("a marked rider's step")
        {
            DecodedRow::Pick(pick) => assert_eq!(
                (pick.token, pick.candidates, pick.value.to_bits()),
                (want.token, want.candidates, want.value),
                "seat {slot}'s pick"
            ),
            DecodedRow::Row(_) | DecodedRow::Sampled(_) => panic!("seat {slot} took no pick"),
        }
    }
    let row = executor
        .decode(seats[2], 5, 3)
        .expect("the unmarked rider's row");
    assert_eq!(
        bits_of(&row),
        bits_of(&fixture::fixture_prefill_row(2, 3, &[5], 0, vocab as usize))
    );
    fixture.shutdown();
}

/// **A rider's pick past the served vocabulary refuses the mixed call and poisons its seats** (the ADR-0062 amendment
/// of 2026-12-05): a prompt chunk that does not decide beside a marked rider carries no row, so the session bounds the
/// pick by nothing; the host's own bound refuses it, and the rider's step is refused after it.
///
/// **Mutation.** Drop the vocabulary check on the records in `prefill_rows_call`: the call answers and the pick past the
/// vocabulary is held.
#[test]
fn a_rider_pick_past_the_vocabulary_refuses_the_mixed_call() {
    let vocab = 8;
    let mut behaviour = Behaviour::conforming();
    behaviour.greedy_answers_past_the_vocabulary = true;
    let (mut fixture, mut executor, _binding, port, workspace) =
        create_model_bound_parts_seated(vocab, behaviour, conforming_tables(), 3, &|_| {});
    let seats = [0, 1].map(RequestSlotId::new);
    for slot in seats {
        assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    }
    executor.select_row_argmax(seats[1], true);
    let chunks = [crate::execute::PrefillChunk {
        slot: seats[0],
        first_position: 0,
        tokens: vec![1, 2, 3],
        decides: false,
        prompt_end: 64,
    }];
    let steps = [crate::execute::MixedStep {
        step: crate::execute::BatchedStep {
            slot: seats[1],
            token: 7,
            position: 3,
        },
        decode_row: true,
    }];
    let refusal = executor
        .prepare_mixed_prefill_batch(&chunks, &steps)
        .expect_err("a pick past the vocabulary is refused");
    assert!(
        refusal.to_string().contains("malformed pick"),
        "refused for another reason: {refusal}"
    );
    assert!(
        executor.decode_greedy(seats[1], 7, 3).is_err(),
        "the rider's seat steps on"
    );
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **Consecutive chunks of one prompt cross as one entry of a packed call, beside another seat's**, and each is held for the
/// seat's own prefill in turn: the last one's row is the row the whole entry answers, and nothing is dispatched again. A
/// chunk that does not begin where the one before it ends is refused, and so is one without tokens or past the last position,
/// which the joined entry would hide: nothing is dispatched and nothing held.
///
/// **Mutations caught.** The chunks not admitted before they are joined: an empty one counts as prepared. The entry's decision read from its first chunk: it answers no row. The entry held as one chunk: the
/// seat's first prefill finds another.
#[test]
fn chunks_of_one_prompt_cross_as_one_entry_and_are_taken_one_by_one() {
    let vocab = 8;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(vocab, 2);
    let seats = [0, 1].map(RequestSlotId::new);
    for slot in seats {
        assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    }
    let chunk = |slot, first_position, tokens: &[u32], decides| crate::execute::PrefillChunk {
        slot,
        first_position,
        tokens: tokens.to_vec(),
        decides,
        prompt_end: 5,
    };
    let before = fixture::prefill_batches().len();
    let apart = [
        chunk(seats[0], 0, &[1, 2], false),
        chunk(seats[0], 3, &[4, 5], true),
    ];
    assert!(executor.prepare_prefill_batch(&apart).is_err());
    let empty = [
        chunk(seats[0], 0, &[], false),
        chunk(seats[0], 0, &[1, 2, 3, 4, 5], true),
    ];
    assert!(executor.prepare_prefill_batch(&empty).is_err());
    let past = [
        chunk(seats[0], u64::MAX, &[1, 2], false),
        chunk(seats[0], 1, &[3, 4, 5, 6], true),
    ];
    assert!(executor.prepare_prefill_batch(&past).is_err());
    assert_eq!(fixture::prefill_batches().len(), before);
    let run = [
        chunk(seats[0], 0, &[1, 2], false),
        chunk(seats[0], 2, &[3, 4], false),
        chunk(seats[0], 4, &[5], true),
        chunk(seats[1], 0, &[6, 7], false),
    ];
    assert_eq!(executor.prepare_prefill_batch(&run).expect("a call"), 4);
    assert_eq!(
        fixture::prefill_batches()[before..],
        [vec![(0, 0, 5, true), (1, 0, 2, false)]]
    );
    for (first, tokens) in [(0, &[1, 2][..]), (2, &[3, 4])] {
        let held = executor.prefill(seats[0], tokens, first, false);
        assert!(held.expect("the held chunk").is_none());
    }
    let row = executor.prefill(seats[0], &[5], 4, true);
    let row = row.expect("the held chunk").expect("a deciding row");
    let whole = fixture::fixture_prefill_row(0, 0, &[1, 2, 3, 4, 5], 0, vocab as usize);
    assert_eq!(bits_of(&row), bits_of(&whole));
    let second = executor.prefill(seats[1], &[6, 7], 0, false);
    assert!(second.expect("the other seat's chunk").is_none());
    assert_eq!(
        fixture::prefill_batches().len(),
        before + 1,
        "dispatched again"
    );
    fixture.shutdown();
}

/// **A call naming a seat twice, or a seat still holding a chunk, is refused before it crosses**,
/// and holds nothing.
///
/// **Mutation.** Drop the held-chunk test in `prefill_rows_call`: the second call crosses and
/// replaces a chunk the device already wrote, and this fails.
#[test]
fn a_batched_prefill_over_a_held_chunk_or_a_seat_twice_is_refused() {
    let vocab = 8;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(vocab, 2);
    let seats = [0, 1].map(RequestSlotId::new);
    for slot in seats {
        assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    }
    let chunk = |slot: RequestSlotId, tokens: Vec<u32>| crate::execute::PrefillChunk {
        slot,
        first_position: 0,
        tokens,
        decides: false,
        // a chunk of a prompt that runs on past it
        prompt_end: 64,
    };
    let before = fixture::prefill_batches().len();
    assert!(
        executor
            .prepare_prefill_batch(&[chunk(seats[0], vec![1]), chunk(seats[0], vec![2])])
            .is_err()
    );
    assert_eq!(
        executor
            .prepare_prefill_batch(&[chunk(seats[0], vec![1, 2])])
            .expect("one chunk"),
        1
    );
    assert!(
        executor
            .prepare_prefill_batch(&[chunk(seats[0], vec![3]), chunk(seats[1], vec![4])])
            .is_err()
    );
    assert_eq!(fixture::prefill_batches().len(), before + 1);
    fixture.shutdown();
}

/// **A release or a truncation drops the chunk a batched prefill held for the seat**: the seat's
/// next call over the same slot is admitted, which it is not while a held chunk remains.
///
/// **Mutation.** Delete `self.drop_prepared_prefill(slot)` from `release_seat` or from
/// `truncate_seat`: the second call below is refused as a seat still holding a prepared chunk, and
/// the matching half of this fails.
#[test]
fn a_release_or_a_truncation_drops_the_chunk_a_batched_prefill_held() {
    let vocab = 8;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(vocab, 2);
    let seats = [0, 1].map(RequestSlotId::new);
    for slot in seats {
        assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    }
    let chunk = |slot: RequestSlotId| crate::execute::PrefillChunk {
        slot,
        first_position: 0,
        tokens: vec![1, 2, 3],
        decides: true,
        prompt_end: 3,
    };
    assert_eq!(
        executor
            .prepare_prefill_batch(&[chunk(seats[0]), chunk(seats[1])])
            .expect("a call"),
        2
    );
    executor.release_seat(seats[0]).expect("released");
    assert_eq!(
        executor.reserve_seat(seats[0], 64).expect("an answer"),
        None
    );
    assert_eq!(
        executor
            .prepare_prefill_batch(&[chunk(seats[0])])
            .expect("a released seat holds no chunk"),
        1
    );
    // A truncation to nothing ends whatever the seat held and keeps its promise; the request
    // reserves again as any opening does.
    executor.truncate_seat(seats[1], 0).expect("truncated");
    assert_eq!(
        executor.reserve_seat(seats[1], 64).expect("an answer"),
        None
    );
    assert_eq!(
        executor
            .prepare_prefill_batch(&[chunk(seats[1])])
            .expect("a truncated seat holds no chunk"),
        1
    );
    fixture.shutdown();
}

/// **Where group 31 is offered, every prompt chunk crosses it and `execute` carries decode steps
/// only** (`ModelStepExecutor::prefills_rows`, the coordinator's rule of 2026-12-03): a chunk no
/// batched call prepared, one token long or longer, deciding or not, and the lone fallback of a
/// batched offer refused `BUSY`, is a `prefill_rows` call of that one chunk; its row is the one the
/// batched road answers for the same chunk, bit for bit. A backend reads a one-token `execute` word
/// as a decode step, so a prompt's last token is never computed as one.
///
/// **Mutation.** Send a lone chunk as the step word again (drop the group 31 branch of
/// `prefill_one`): the chunks below reach no `prefill_rows` call and, with `execute` refused, every
/// lone chunk fails; this fails.
#[test]
fn every_prompt_chunk_crosses_group_31_where_it_is_offered() {
    use tenta_device::plugin::Status;
    let vocab = 8;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(vocab, 2);
    let seats = [0, 1].map(RequestSlotId::new);
    for slot in seats {
        assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    }
    assert!(
        executor.prefills_rows(),
        "the conforming fixture declares group 31"
    );
    // `execute` refused for the whole test: a prompt chunk that reached it would fail
    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::Execute,
        Status::INVALID,
    );
    let before = fixture::prefill_batches().len();
    assert!(
        executor
            .prefill(seats[0], &[1, 2, 3, 4], 0, false)
            .expect("a lone chunk that decides nothing")
            .is_none()
    );
    let tail = executor
        .prefill(seats[0], &[5], 4, true)
        .expect("a prompt's one-token tail")
        .expect("a deciding row");
    assert_eq!(
        fixture::prefill_batches()[before..],
        [vec![(0, 0, 4, false)], vec![(0, 4, 1, true)]]
    );
    // the same tail prepared by a batched call answers the same bits
    executor
        .truncate_seat(seats[0], 4)
        .expect("back to the prompt's tail");
    let tail_chunk = crate::execute::PrefillChunk {
        slot: seats[0],
        first_position: 4,
        tokens: vec![5],
        decides: true,
        prompt_end: 5,
    };
    assert_eq!(
        executor
            .prepare_prefill_batch(std::slice::from_ref(&tail_chunk))
            .expect("a call"),
        1
    );
    let batched = executor
        .prefill(seats[0], &[5], 4, true)
        .expect("the held tail")
        .expect("a deciding row");
    assert_eq!(bits_of(&batched), bits_of(&tail));
    // a batched offer answered `BUSY` once: the seat's own chunk is a call of one chunk, unpoisoned
    executor
        .truncate_seat(seats[0], 4)
        .expect("back to the prompt's tail");
    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::PrefillRows,
        Status::BUSY,
    );
    assert!(
        executor
            .prepare_prefill_batch(std::slice::from_ref(&tail_chunk))
            .is_err()
    );
    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::Execute,
        Status::INVALID,
    );
    let calls = fixture::prefill_batches().len();
    let fallback = executor
        .prefill(seats[0], &[5], 4, true)
        .expect("the fallback")
        .expect("a deciding row");
    assert_eq!(bits_of(&fallback), bits_of(&tail));
    assert_eq!(fixture::prefill_batches()[calls..], [vec![(0, 4, 1, true)]]);
    fixture::refuse_only(None);
    // a lone chunk past its seat's promise is refused, as a batched one is: the backend holds a
    // prompt chunk to the blocks its seat was promised, and the refusal names a prompt chunk
    let past = executor
        .prefill(seats[0], &[6; 64], 5, false)
        .expect_err("a chunk past the promise was admitted");
    assert!(past.to_string().contains("a prompt chunk"), "{past}");
    // a truncation to nothing keeps the seat's promise, as AMD's block table and NVIDIA's seat
    // table keep it (the host's open truncates to what it reuses after its reserve): a chunk
    // within the promise is admitted without a fresh reserve
    executor
        .truncate_seat(seats[0], 0)
        .expect("truncated to nothing");
    executor
        .prefill(seats[0], &[1, 2, 3], 0, false)
        .expect("a chunk within the promise a truncation kept");
    // a release (`reserve_seat` to zero) drops it: the same chunk without a fresh reserve is refused
    executor.release_seat(seats[0]).expect("released");
    assert!(
        executor.prefill(seats[0], &[1, 2, 3], 0, false).is_err(),
        "a chunk was admitted on a released seat's promise"
    );
    fixture.shutdown();
}

/// **A batched prefill that failed after it began to run abandons every seat it named, and one
/// that refused before any effect abandons none** (ADR-0058 amendment, `Status::PARTIAL`): the
/// partial answer poisons each named seat until it is released and reserved again, while a `BUSY`
/// refusal leaves every seat to write its own chunk.
///
/// **Mutation.** Read `PARTIAL` as an ordinary refusal in `prefill_rows_call`: the first seat
/// below is prefilled on over a state nothing can describe and this fails; or poison on every
/// refusal: the `BUSY` half's own prefill is refused and this fails; or skip the device's probe
/// after a `PARTIAL` (`device_lost_now`): the call the device was lost in answers 400 and this fails.
#[test]
fn a_partial_batched_prefill_abandons_its_seats_and_a_refused_one_does_not() {
    use tenta_device::plugin::Status;
    let vocab = 8;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(vocab, 2);
    let seats = [0, 1].map(RequestSlotId::new);
    for slot in seats {
        assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    }
    let chunk = |slot: RequestSlotId| crate::execute::PrefillChunk {
        slot,
        first_position: 0,
        tokens: vec![1, 2, 3],
        decides: true,
        prompt_end: 3,
    };
    let both = [chunk(seats[0]), chunk(seats[1])];

    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::PrefillRows,
        Status::BUSY,
    );
    assert!(executor.prepare_prefill_batch(&both).is_err());
    // the seat's own chunk crosses the same group, so it waits out the same `BUSY`, unpoisoned
    assert!(executor.prefill(seats[0], &[1, 2, 3], 0, true).is_err());
    fixture::refuse_only(None);
    assert!(
        executor.prefill(seats[0], &[1, 2, 3], 0, true).is_ok(),
        "a refusal before any effect left the seat to its own prefill"
    );

    fixture::refuse_only_with(
        tenta_device::plugin::groups::GroupFunction::PrefillRows,
        Status::PARTIAL,
    );
    let partial = executor
        .prepare_prefill_batch(&[chunk(seats[1])])
        .expect_err("the partial call");
    // **and the seat's next word names the backend's refusal, not only the poisoned seat** (AMD, 2026-11-16)
    let next = executor
        .prefill(seats[1], &[1, 2, 3], 0, true)
        .expect_err("a partial call's seat stepped on");
    assert!(
        next.to_string().contains(&partial.to_string()),
        "the poisoned seat's refusal names the partial call's: {next}"
    );
    executor.release_seat(seats[1]).expect("released");
    assert_eq!(
        executor.reserve_seat(seats[1], 64).expect("an answer"),
        None
    );
    fixture::refuse_only(None);
    assert!(executor.prefill(seats[1], &[1, 2, 3], 0, true).is_ok());
    // **a call the device was lost in is the loss** (the 3090's F4 check, 2026-11-16: a tensor group fenced inside a
    // prefill answered `PARTIAL` and its request was told 400): the call and the seat's next word answer the device's loss
    executor.release_seat(seats[0]).expect("released");
    assert_eq!(
        executor.reserve_seat(seats[0], 64).expect("an answer"),
        None
    );
    fixture::refuse_and_lose_with(
        tenta_device::plugin::groups::GroupFunction::PrefillRows,
        Status::PARTIAL,
    );
    let lost = executor
        .prepare_prefill_batch(&[chunk(seats[0])])
        .expect_err("the call the device was lost in");
    assert!(
        matches!(lost, crate::error::ServingRefusal::DeviceLost { .. }),
        "the partial call the device was lost in is the loss: {lost:?}"
    );
    let next = executor
        .prefill(seats[0], &[1, 2, 3], 0, true)
        .expect_err("a lost call's seat stepped on");
    assert!(
        matches!(next, crate::error::ServingRefusal::DeviceLost { .. }),
        "its seat's next word is the loss too: {next:?}"
    );
    fixture::refuse_only(None);
    fixture.shutdown();
}

/// **Every word that steps a seat tells a device lost inside it as the loss**, not as its own request's fault (the review
/// of the 3090's threads, 2026-12-28: a packed prompt call asked the device after a `PARTIAL`, a lone prompt's chunk run and
/// a decode did not, so their requests were told 500 and the loss was found by a later word). The word cut short, and
/// the next word on its seat, answer [`crate::error::ServingRefusal::DeviceLost`]; with the device standing they answer
/// the backend's own refusal.
///
/// **Mutation.** Ask the device in the packed call alone, or give the seats up as a word's fault: each fails.
#[test]
fn a_word_the_device_was_lost_in_is_the_loss_on_every_road() {
    use crate::error::ServingRefusal;
    use crate::execute::{BatchedStep, PrefillChunk};
    use tenta_device::plugin::Status;
    use tenta_device::plugin::groups::GroupFunction;
    type Road = fn(&mut AdapterModelStepExecutor, [RequestSlotId; 2]) -> ServingRefusal;
    let roads: [(&str, GroupFunction, Road); 3] = [
        (
            "a chunk run",
            GroupFunction::PrefillChunkRun,
            |executor, [slot, _]| {
                assert!(executor.runs_chunk_runs(), "the fixture runs no chunk run");
                let chunk = |from: u64, decides| PrefillChunk {
                    slot,
                    first_position: from,
                    tokens: vec![1; fixture::FIXTURE_BLOCK_POSITIONS as usize],
                    decides,
                    prompt_end: 2 * fixture::FIXTURE_BLOCK_POSITIONS,
                };
                let run = [
                    chunk(0, false),
                    chunk(fixture::FIXTURE_BLOCK_POSITIONS, true),
                ];
                executor.prepare_chunk_run(&run, &[]).expect_err("the run")
            },
        ),
        (
            "a lone step",
            GroupFunction::StepRows,
            |executor, [slot, _]| {
                ModelStepExecutor::decode(executor, slot, 5, 0).expect_err("the step")
            },
        ),
        (
            "a batched step",
            GroupFunction::StepRows,
            |executor, seats| {
                let steps = seats.map(|slot| BatchedStep {
                    slot,
                    token: 5,
                    position: 0,
                });
                executor.decode_batched(&steps).expect_err("the batch")
            },
        ),
    ];
    for (road, function, word) in roads {
        for lost in [false, true] {
            let (mut fixture, mut executor, _binding) =
                create_model_bound_executor_with_seats(8, 2);
            let seats = [0, 1].map(RequestSlotId::new);
            for slot in seats {
                assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
            }
            if lost {
                fixture::refuse_and_lose_with(function, Status::PARTIAL);
            } else {
                fixture::refuse_only_with(function, Status::PARTIAL);
            }
            let told = word(&mut executor, seats);
            let next = ModelStepExecutor::decode(&mut executor, seats[0], 5, 0)
                .expect_err("a cut word's seat stepped on");
            for (which, refusal) in [("the word", &told), ("its seat's next word", &next)] {
                assert_eq!(
                    matches!(refusal, ServingRefusal::DeviceLost { .. }),
                    lost,
                    "{road}, {which}, device lost {lost}: {refusal:?}"
                );
            }
            fixture::refuse_only(None);
            fixture.shutdown();
        }
    }
}

/// **A seat marked for the argmax is answered with the device's pick in a batch that answers the
/// other seats their rows** (ADR-0063): the pick equals the scan of the row the plain word answers,
/// the unmarked seat's row is unchanged, and the pick is taken once.
///
/// **Mutation caught.** Flagging every step, or none: the unmarked seat then gets a pick (and reads
/// a row it never received) or the marked seat gets a row, and one of the two assertions fails.
#[test]
fn a_marked_seat_is_answered_with_its_pick_and_an_unmarked_one_with_its_row() {
    use crate::execute::DecodedRow;
    use tenta_device::plugin::repr::GreedyPickRepr;
    let vocab = 8_u32;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(vocab);
    let (first, second) = (RequestSlotId::new(0), RequestSlotId::new(1));
    executor.reserve_seat(first, 64).expect("seat 0 reserved");
    executor.select_row_argmax(second, true);
    let steps = [
        crate::execute::BatchedStep {
            slot: first,
            token: 11,
            position: 5,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: 22,
            position: 9,
        },
    ];
    assert_eq!(executor.decode_batched(&steps).expect("the batch"), 2);
    assert_eq!(
        executor.decode(first, 11, 5).expect("seat 0 row"),
        expected_row(vocab, 0, 11, 5),
        "the unmarked seat's row"
    );
    let row = expected_row(vocab, 1, 22, 9);
    let want = GreedyPickRepr::of_row(&row);
    match executor
        .decode_greedy(second, 22, 9)
        .expect("the marked seat's step")
    {
        DecodedRow::Sampled(_) => panic!("a greedy step was answered a sampled pick"),
        DecodedRow::Pick(pick) => {
            assert_eq!(pick.token, want.token);
            assert_eq!(pick.candidates, want.candidates);
            assert_eq!(pick.value.to_bits(), want.value);
        }
        DecodedRow::Row(_) => panic!("a marked seat was answered a row"),
    }
    assert_eq!(executor.greedy_discovery(), Some(true));
    fixture.shutdown();
}

/// **A greedy seat's steps answer the same picks chained as unchained** (ABI 44 group 41): the
/// chained executor keeps one step in flight behind the one it collects, every pick equals the
/// unchained executor's, a step the chain did not assume (another token) is cut back and answered
/// as the ordinary road answers it, and a word that is not a decode (here the release) settles the
/// step in flight.
///
/// **Mutation caught.** Taking a chained step whose token is not the one the core fed returns the
/// wrong pick (the mismatch leg); never settling leaves the chain live after the release.
#[test]
fn a_chained_greedy_seat_answers_the_picks_of_the_unchained_road() {
    use crate::execute::DecodedRow;
    let vocab = 8_u32;
    let slot = RequestSlotId::new(1);
    let mut picks = Vec::new();
    for chained in [false, true] {
        let (mut fixture, mut executor, _binding) = create_model_bound_executor(vocab);
        executor.set_chained_greedy(chained);
        executor.set_rewinds(true);
        executor.reserve_seat(slot, 64).expect("seat reserved");
        executor.select_row_argmax(slot, true);
        let mut token = 3_u32;
        let mut run = Vec::new();
        for position in 5_u64..25 {
            let pick = match executor
                .decode_greedy(slot, token, position)
                .expect("a greedy step")
            {
                DecodedRow::Sampled(_) => panic!("a greedy step was answered a sampled pick"),
                DecodedRow::Pick(pick) => pick,
                DecodedRow::Row(_) => panic!("a marked seat was answered a row"),
            };
            run.push((pick.token, pick.candidates, pick.value.to_bits()));
            token = pick.token;
            if chained {
                assert_eq!(
                    executor.chain_in_flight(),
                    Some(position + 1),
                    "the next step is already in flight"
                );
            }
        }
        // a step the chain did not assume: another token at the next position
        let other = (token + 1) % vocab;
        let want =
            tenta_device::plugin::repr::GreedyPickRepr::of_row(&expected_row(vocab, 1, other, 25));
        match executor
            .decode_greedy(slot, other, 25)
            .expect("the step the chain did not assume")
        {
            DecodedRow::Sampled(_) => panic!("a greedy step was answered a sampled pick"),
            DecodedRow::Pick(pick) => assert_eq!(pick.token, want.token),
            DecodedRow::Row(_) => panic!("a marked seat was answered a row"),
        }
        run.push((want.token, want.candidates, want.value));
        executor.release_seat(slot).expect("released");
        assert_eq!(
            executor.chain_in_flight(),
            None,
            "the release settled the chain"
        );
        if chained {
            assert_eq!(executor.chained_discovery(), Some(true));
        } else {
            assert_eq!(executor.chained_discovery(), None);
        }
        picks.push(run);
        fixture.shutdown();
    }
    assert_eq!(
        picks[0], picks[1],
        "chained picks equal the unchained road's"
    );
}

/// **Greedy seats batched through the chain answer the picks of the unchained road, through a
/// seat leaving the round, a seat joining it and a round of one** (ABI 44 group 41): every round's
/// picks equal the unchained executor's, whichever seats the round holds.
///
/// **Mutation caught.** Feeding a seat the pick of another seat (chain entries paired by position
/// instead of by seat) or keeping an orphan's step in the next round fails the equality.
#[test]
fn batched_greedy_seats_ride_the_chain_through_leaving_joining_and_a_lone_round() {
    use crate::execute::{BatchedStep, DecodedRow};
    let vocab = 8_u32;
    let slots = [
        RequestSlotId::new(0),
        RequestSlotId::new(1),
        RequestSlotId::new(2),
    ];
    let mut runs: Vec<Vec<(u32, u32, u32)>> = Vec::new();
    for chained in [false, true] {
        let (mut fixture, mut executor, _binding) =
            create_model_bound_executor_with_seats(vocab, 4);
        executor.set_chained_greedy(chained);
        executor.set_rewinds(true);
        for slot in slots {
            executor.reserve_seat(slot, 64).expect("seat reserved");
            executor.select_row_argmax(slot, true);
        }
        // seat -> (next token, next position)
        let mut state: Vec<Option<(u32, u64)>> = vec![Some((2, 4)), Some((5, 9)), None];
        let mut run = Vec::new();
        for round in 0..18_u32 {
            // seat 1 leaves at round 6; seat 2 joins at round 9 (a fresh prompt end)
            if round == 6 {
                state[1] = None;
            }
            if round == 9 {
                state[2] = Some((7, 12));
            }
            let steps: Vec<BatchedStep> = slots
                .iter()
                .zip(&state)
                .filter_map(|(slot, held)| {
                    held.map(|(token, position)| BatchedStep {
                        slot: *slot,
                        token,
                        position,
                    })
                })
                .collect();
            if steps.len() > 1 {
                executor.decode_batched(&steps).expect("the batch");
            }
            if chained && steps.len() > 1 {
                assert!(
                    executor.chain_in_flight().is_some(),
                    "round {round}: the round after is already in flight"
                );
            }
            for step in &steps {
                let pick = match executor
                    .decode_greedy(step.slot, step.token, step.position)
                    .expect("a greedy step")
                {
                    DecodedRow::Sampled(_) => panic!("a greedy step was answered a sampled pick"),
                    DecodedRow::Pick(pick) => pick,
                    DecodedRow::Row(_) => panic!("a marked seat was answered a row"),
                };
                run.push((step.slot.get(), pick.token, pick.value.to_bits()));
                state[step.slot.get() as usize] = Some((pick.token, step.position + 1));
            }
        }
        for slot in slots {
            executor.release_seat(slot).expect("released");
        }
        assert_eq!(
            executor.chain_in_flight(),
            None,
            "the release settled the chain"
        );
        if chained {
            assert_eq!(executor.chained_discovery(), Some(true));
        }
        runs.push(run);
        fixture.shutdown();
    }
    assert_eq!(
        runs[0], runs[1],
        "chained rounds answer the unchained road's picks"
    );
}

/// **Greedy and sampled seats chain as one round and answer the unchained road's picks** (ABI 70, chained sampled
/// picks): one greedy seat and two seats drawing on the device under other temperatures, bounds, seeds and offsets ride
/// the chain in batched rounds, through a sampled seat leaving and a lone sampled round, then with every chained enqueue
/// declined for a stretch (the round runs the unchained road) and resumed. Every pick equals the unchained executor's,
/// each sampled pick is `SampledPickRepr::of_row` of the row under the seat's own parameters, and the chain rode the
/// mixed rounds and the lone sampled round.
///
/// **Mutation caught.** Giving a chained sampled step its parameters at the position before its own, or collecting a
/// mixed round's sampled records in the greedy destination's order, moves a pick and fails the equality; answering a
/// sampled seat's chained step greedy fails the `of_row` check.
#[test]
fn greedy_and_sampled_seats_chain_as_one_round_and_answer_the_unchained_picks() {
    use crate::execute::{BatchedStep, DecodedRow, SampledSeat};
    use tenta_device::plugin::repr::{GreedyPickRepr, SampledPickRepr};
    use tenta_request_runtime::sample::DeviceDraw;
    let vocab = 8_u32;
    let slots = [
        RequestSlotId::new(0),
        RequestSlotId::new(1),
        RequestSlotId::new(2),
    ];
    let draws = [
        None,
        Some(SampledSeat {
            draw: DeviceDraw {
                temperature: 0.8,
                top_p: 0.95,
                top_k: 0,
                soft_cap: 0.0,
                seed: 7,
            },
            offset: 0,
        }),
        Some(SampledSeat {
            draw: DeviceDraw {
                temperature: 1.3,
                top_p: 1.0,
                top_k: 5,
                soft_cap: 0.0,
                seed: 11,
            },
            offset: 3,
        }),
    ];
    let mut runs: Vec<Vec<(u32, u32, u32)>> = Vec::new();
    for chained in [false, true] {
        let (mut fixture, mut executor, _binding) =
            create_model_bound_executor_with_seats(vocab, 4);
        executor.set_chained_greedy(chained);
        executor.set_rewinds(true);
        for (slot, drawing) in slots.iter().zip(&draws) {
            executor.reserve_seat(*slot, 64).expect("seat reserved");
            match drawing {
                Some(drawing) => executor.select_sampled_picks(*slot, Some(*drawing)),
                None => executor.select_row_argmax(*slot, true),
            }
        }
        let mut state: Vec<Option<(u32, u64)>> = vec![Some((2, 4)), Some((5, 9)), Some((1, 6))];
        let mut run = Vec::new();
        let mut lone_chained = false;
        for round in 0..20_u32 {
            // seat 2 leaves at round 5, seat 0 sits out rounds 7 and 8 (a lone sampled round), and every chained
            // enqueue is declined in rounds 11 to 13
            if round == 5 {
                state[2] = None;
            }
            if round == 11 {
                fixture::chained_enqueue_is_busy(true);
            }
            if round == 14 {
                fixture::chained_enqueue_is_busy(false);
            }
            let steps: Vec<BatchedStep> = slots
                .iter()
                .zip(&state)
                .filter(|(slot, _)| !((7..9).contains(&round) && slot.get() == 0))
                .filter_map(|(slot, held)| {
                    held.map(|(token, position)| BatchedStep {
                        slot: *slot,
                        token,
                        position,
                    })
                })
                .collect();
            if steps.len() > 1 {
                executor.decode_batched(&steps).expect("the batch");
                if chained && !(11..14).contains(&round) {
                    assert!(
                        executor.chain_in_flight().is_some(),
                        "round {round}: the round after is already in flight"
                    );
                }
            }
            for step in &steps {
                let row = expected_row(vocab, step.slot.get(), step.token, step.position);
                let token = match draws[step.slot.get() as usize] {
                    Some(drawing) => {
                        let pick = match executor
                            .decode_sampled(step.slot, step.token, step.position)
                            .expect("a sampled step")
                        {
                            DecodedRow::Sampled(pick) => pick,
                            other => panic!("a drawing seat was answered {other:?}"),
                        };
                        let params = drawing.params(step.position);
                        let want = SampledPickRepr::of_row(&row, &params);
                        assert_eq!(
                            (pick.token, pick.candidates, pick.draws, pick.counter),
                            (want.token, want.candidates, want.draws, params.position),
                            "round {round} slot {}",
                            step.slot.get()
                        );
                        run.push((step.slot.get(), pick.token, pick.draws));
                        pick.token
                    }
                    None => {
                        let pick = match executor
                            .decode_greedy(step.slot, step.token, step.position)
                            .expect("a greedy step")
                        {
                            DecodedRow::Pick(pick) => pick,
                            other => panic!("a marked seat was answered {other:?}"),
                        };
                        assert_eq!(pick.token, GreedyPickRepr::of_row(&row).token);
                        run.push((step.slot.get(), pick.token, pick.value.to_bits()));
                        pick.token
                    }
                };
                if chained && steps.len() == 1 {
                    lone_chained |= executor.chain_in_flight().is_some();
                }
                state[step.slot.get() as usize] = Some((token, step.position + 1));
            }
        }
        for slot in slots {
            executor.release_seat(slot).expect("released");
        }
        assert_eq!(
            executor.chain_in_flight(),
            None,
            "the release settled the chain"
        );
        if chained {
            assert_eq!(executor.chained_sampled_discovery(), Some(true));
            assert!(lone_chained, "the lone sampled round rode the chain");
        } else {
            assert_eq!(executor.chained_sampled_discovery(), None);
        }
        runs.push(run);
        fixture.shutdown();
    }
    assert_eq!(
        runs[0], runs[1],
        "chained rounds of both kinds answer the unchained road's picks"
    );
}

/// **Seats that rewind keep a chained round a prompt chunk settles and answer the picks of the unchained road, greedy
/// and sampled with a seed** (ADR-0062 amendment of 2026-12-05 on the chained pick kept beside a prompt chunk): two
/// greedy seats and one seat drawing on the device ride the chain in batched rounds while another seat's prompt is
/// written a chunk every third round, which settles the round in flight. The three seats' steps are adopted (held, not
/// cut back), the drawn one like the greedy ones, and answered from their picks by the next round, which enqueues the
/// round after behind them. Twice, right after a chunk, a greedy seat takes a step the chain did not assume (another
/// token at its position), once in a batch and once as its own word: its adopted step is dropped and the seat cut back.
/// Every pick, value and draw equals the unchained road's, and no position of the other two seats is stepped twice.
///
/// **Mutation caught.** Answering a step from the adopted pick of another token (a dropped pick taken, in the batch's
/// `still_held` or the seat's own `take_pick`) changes that seat's picks and fails the equality; settling beside the
/// chunk by cutting back leaves nothing held after the chunk.
#[test]
fn seats_that_rewind_keep_a_round_a_prompt_chunk_settles_and_answer_the_unchained_picks() {
    use crate::execute::{BatchedStep, DecodedRow, SampledSeat};
    use tenta_request_runtime::sample::DeviceDraw;
    let vocab = 8_u32;
    let slots = [
        RequestSlotId::new(0),
        RequestSlotId::new(1),
        RequestSlotId::new(2),
    ];
    let prompt = RequestSlotId::new(3);
    let drawing = SampledSeat {
        draw: DeviceDraw {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 0,
            soft_cap: 0.0,
            seed: 7,
        },
        offset: 0,
    };
    let mut runs: Vec<Vec<(u32, u32, u32)>> = Vec::new();
    for chained in [false, true] {
        let (mut fixture, mut executor, _binding) =
            create_model_bound_executor_with_seats(vocab, 5);
        executor.set_chained_greedy(chained);
        executor.set_rewinds(true);
        for slot in slots {
            executor.reserve_seat(slot, 64).expect("seat reserved");
        }
        executor.select_row_argmax(slots[0], true);
        executor.select_sampled_picks(slots[1], Some(drawing));
        executor.select_row_argmax(slots[2], true);
        executor.reserve_seat(prompt, 64).expect("seat reserved");
        let mut state: Vec<(u32, u64)> = vec![(2, 4), (5, 9), (1, 6)];
        let mut prompt_at = 0_u64;
        let mut run = Vec::new();
        for round in 0..18_u32 {
            let chunk = round % 3 == 2;
            if chunk {
                executor
                    .prefill(prompt, &[1, 2], prompt_at, false)
                    .expect("another seat's prompt chunk");
                prompt_at += 2;
                if chained {
                    assert_eq!(executor.chain_in_flight(), None, "the chunk settled it");
                    assert!(
                        slots.iter().all(|slot| executor.holds_prepared_pick(*slot)),
                        "round {round}: a seat's step was not adopted"
                    );
                }
            }
            // right after the chunks of rounds 11 and 14, seat 0 takes a step the chain did not assume; round 14's
            // steps are each seat's own word, with no batch offered first
            if round == 11 || round == 14 {
                state[0].0 = (state[0].0 + 1) % vocab;
            }
            let steps: Vec<BatchedStep> = slots
                .iter()
                .zip(&state)
                .map(|(slot, (token, position))| BatchedStep {
                    slot: *slot,
                    token: *token,
                    position: *position,
                })
                .collect();
            if round != 14 {
                executor
                    .decode_batched(&steps)
                    .unwrap_or_else(|error| panic!("chained {chained} round {round}: {error:?}"));
            }
            for step in &steps {
                let token = if step.slot == slots[1] {
                    let pick = match executor
                        .decode_sampled(step.slot, step.token, step.position)
                        .expect("a sampled step")
                    {
                        DecodedRow::Sampled(pick) => pick,
                        other => panic!("a drawing seat was answered {other:?}"),
                    };
                    run.push((step.slot.get(), pick.token, pick.draws));
                    pick.token
                } else {
                    let pick = match executor
                        .decode_greedy(step.slot, step.token, step.position)
                        .expect("a greedy step")
                    {
                        DecodedRow::Pick(pick) => pick,
                        other => panic!("a marked seat was answered {other:?}"),
                    };
                    run.push((step.slot.get(), pick.token, pick.value.to_bits()));
                    pick.token
                };
                state[step.slot.get() as usize] = (token, step.position + 1);
            }
        }
        if chained {
            for seat in &slots[1..] {
                let positions: Vec<u64> = fixture::batched_steps()
                    .iter()
                    .flatten()
                    .filter(|(at, _, _)| *at == seat.get())
                    .map(|(_, _, position)| *position)
                    .collect();
                let mut unique = positions.clone();
                unique.sort_unstable();
                unique.dedup();
                assert_eq!(
                    unique.len(),
                    positions.len(),
                    "an adopted step of seat {seat:?} was run again: {positions:?}"
                );
            }
        }
        for slot in slots {
            executor.release_seat(slot).expect("released");
        }
        executor.release_seat(prompt).expect("released");
        assert_eq!(executor.chain_in_flight(), None);
        runs.push(run);
        fixture.shutdown();
    }
    assert_eq!(
        runs[0], runs[1],
        "chained rounds beside a prompt answer the unchained road's picks"
    );
}

/// The seeded draw of the drawing seat in [`adopted_beside_a_chunk`].
fn adopted_drawing() -> crate::execute::SampledSeat {
    crate::execute::SampledSeat {
        draw: tenta_request_runtime::sample::DeviceDraw {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 0,
            soft_cap: 0.0,
            seed: 7,
        },
        offset: 0,
    }
}

/// Takes every step of `steps` through its seat's own word and checks each pick against the oracle: seat 1 draws
/// ([`adopted_drawing`]), the others take the argmax. Answers the next steps.
fn take_round_checked(
    executor: &mut AdapterModelStepExecutor,
    vocab: u32,
    steps: &[BatchedStep],
) -> Vec<BatchedStep> {
    use crate::execute::DecodedRow;
    use tenta_device::plugin::repr::{GreedyPickRepr, SampledPickRepr};
    steps
        .iter()
        .map(|step| {
            let row = expected_row(vocab, step.slot.get(), step.token, step.position);
            let token = if step.slot.get() == 1 {
                let pick = match executor
                    .decode_sampled(step.slot, step.token, step.position)
                    .expect("a sampled step")
                {
                    DecodedRow::Sampled(pick) => pick,
                    other => panic!("a drawing seat was answered {other:?}"),
                };
                let want = SampledPickRepr::of_row(&row, &adopted_drawing().params(step.position));
                assert_eq!(
                    (pick.token, pick.draws),
                    (want.token, want.draws),
                    "{step:?}"
                );
                pick.token
            } else {
                let pick = match executor
                    .decode_greedy(step.slot, step.token, step.position)
                    .expect("a greedy step")
                {
                    DecodedRow::Pick(pick) => pick,
                    other => panic!("a marked seat was answered {other:?}"),
                };
                assert_eq!(pick.token, GreedyPickRepr::of_row(&row).token, "{step:?}");
                pick.token
            };
            BatchedStep {
                slot: step.slot,
                token,
                position: step.position + 1,
            }
        })
        .collect()
}

/// **Seats that rewind holding adopted steps** (ADR-0062 amendment of 2026-12-05, the chained pick kept beside a
/// prompt chunk): seats 0 and 2 take the argmax, seat 1 draws with a seed, and all three ride the chain over two
/// batched rounds; then seat 3's prompt chunk settles the round in flight, so all three hold their adopted steps, the
/// drawn one like the greedy ones. Answers the fixture, the executor and the three seats' next steps.
fn adopted_beside_a_chunk(
    vocab: u32,
) -> (
    ConformingFixture,
    AdapterModelStepExecutor,
    Vec<BatchedStep>,
) {
    let (fixture, mut executor, _binding) = create_model_bound_executor_with_seats(vocab, 5);
    executor.set_chained_greedy(true);
    executor.set_rewinds(true);
    let slots = [0, 1, 2, 3].map(RequestSlotId::new);
    for slot in slots {
        executor.reserve_seat(slot, 64).expect("seat reserved");
    }
    executor.select_row_argmax(slots[0], true);
    executor.select_sampled_picks(slots[1], Some(adopted_drawing()));
    executor.select_row_argmax(slots[2], true);
    let mut steps: Vec<BatchedStep> = [(2, 4), (5, 9), (1, 6)]
        .iter()
        .zip(slots)
        .map(|((token, position), slot)| BatchedStep {
            slot,
            token: *token,
            position: *position,
        })
        .collect();
    for _ in 0..2 {
        executor.decode_batched(&steps).expect("a chained round");
        steps = take_round_checked(&mut executor, vocab, &steps);
    }
    assert!(executor.chain_in_flight().is_some(), "the chain is live");
    executor
        .prefill(slots[3], &[1, 2], 0, false)
        .expect("another seat's prompt chunk");
    assert!(
        slots[..3]
            .iter()
            .all(|slot| executor.holds_prepared_pick(*slot)),
        "the three seats' steps were adopted beside the chunk"
    );
    (fixture, executor, steps)
}

/// **A round whose fresh ticket is refused `BUSY` beside adopted steps runs no batch over them** (ADR-0062 amendment of
/// 2026-12-05 on the chained pick kept beside a prompt chunk, decision 4): the drawing seat takes a step the chain did not
/// assume (another token), so it needs a ticket of its own, which is refused, and the round is not chained; the other
/// adopted steps are still held for the steps that ask for them, nothing is dispatched, and each seat takes its step on
/// its own word. Every pick is the oracle's.
///
/// **Mutation caught.** Skipping `still_held` after a declined chain on seats that rewind: a plain batch is
/// dispatched over the adopted seats' positions.
#[test]
fn a_refused_fresh_ticket_beside_adopted_steps_runs_no_batch_over_them() {
    let vocab = 8_u32;
    let (mut fixture, mut executor, mut steps) = adopted_beside_a_chunk(vocab);
    steps[1].token = (steps[1].token + 1) % vocab;
    let dispatched = fixture::batched_steps().len();
    fixture::chained_enqueue_is_busy(true);
    let prepared = executor
        .decode_batched(&steps)
        .expect("a round refused BUSY is not a failure");
    fixture::chained_enqueue_is_busy(false);
    assert_eq!(
        fixture::batched_steps().len(),
        dispatched,
        "a batch was dispatched over the adopted steps: {:?}",
        fixture::batched_steps().last()
    );
    assert_eq!(
        prepared, 2,
        "the two adopted steps are what the round holds"
    );
    let steps = take_round_checked(&mut executor, vocab, &steps);
    executor.decode_batched(&steps).expect("the next round");
    take_round_checked(&mut executor, vocab, &steps);
    for slot in 0..4 {
        executor
            .release_seat(RequestSlotId::new(slot))
            .expect("released");
    }
    fixture.shutdown();
}

/// **A seat holding an adopted step is parked where its request stands** (the same amendment, decision 5): a swap
/// parks a seat that rewinds through its positions rounded up to a block; the park cuts the adopted step back first, lands,
/// and the seat holds no adopted step after it.
///
/// **Mutation caught.** Parking without the cut (`park_prefix` reads the adopted step as a seat that cannot rewind
/// would): the rounded count is not the step's position and the park answers no room, so the swap is refused.
#[test]
fn a_park_of_a_seat_holding_an_adopted_step_lands_where_its_request_stands() {
    let vocab = 8_u32;
    let (mut fixture, mut executor, steps) = adopted_beside_a_chunk(vocab);
    let seat = steps[0];
    let block = fixture::FIXTURE_BLOCK_POSITIONS as usize;
    let rounded = (seat.position as usize).div_ceil(block) * block;
    assert_ne!(
        rounded as u64, seat.position,
        "the witness needs a count past the step"
    );
    assert!(
        executor
            .park_prefix(seat.slot, rounded, 91)
            .expect("the park answered"),
        "the park of a seat holding an adopted step was refused"
    );
    assert!(!executor.holds_prepared_pick(seat.slot));
    for slot in 0..4 {
        executor
            .release_seat(RequestSlotId::new(slot))
            .expect("released");
    }
    fixture.shutdown();
}

/// **A word that takes the in-flight round in finds every seat that rewinds where its request stands** (the same
/// amendment, decision 3): a mixed pass's preparation cuts back every adopted step, and the seats' next steps then run on
/// the device and answer the oracle's picks. (A word on one seat alone keeps the others':
/// [`a_seat_given_back_unused_keeps_the_others_round`].)
///
/// **Mutation caught.** `absorb_in_flight` never cutting: the adopted steps are still held after the word.
#[test]
fn a_word_that_takes_the_round_in_cuts_adopted_steps_back() {
    let vocab = 8_u32;
    let (mut fixture, mut executor, steps) = adopted_beside_a_chunk(vocab);
    let taken = executor
        .prepare_mixed_prefill_batch(&[], &[])
        .expect("a mixed pass of no chunk");
    assert_eq!(taken, 0);
    for step in &steps {
        assert!(!executor.holds_prepared_pick(step.slot), "{step:?}");
    }
    executor.decode_batched(&steps).expect("the next round");
    take_round_checked(&mut executor, vocab, &steps);
    for slot in 0..4 {
        executor
            .release_seat(RequestSlotId::new(slot))
            .expect("released");
    }
    fixture.shutdown();
}

/// **A promise given back cuts the seat's own adopted step back** (the same amendment, decision 3): `reserve_seat` to
/// zero (a request's end) leaves the seat where its request stood, and another seat's adopted step stays.
///
/// **Mutation caught.** `reserve_seat` to zero without its cut: the adopted step is still held.
#[test]
fn a_promise_given_back_cuts_its_seats_adopted_step_back() {
    let vocab = 8_u32;
    let (mut fixture, mut executor, steps) = adopted_beside_a_chunk(vocab);
    executor
        .reserve_seat(steps[0].slot, 0)
        .expect("the promise given back");
    assert!(!executor.holds_prepared_pick(steps[0].slot));
    assert!(
        executor.holds_prepared_pick(steps[2].slot),
        "another seat's adopted step stays"
    );
    for slot in 0..4 {
        executor
            .release_seat(RequestSlotId::new(slot))
            .expect("released");
    }
    fixture.shutdown();
}

/// **A model whose engine draws no chained sampled pick is asked once** (ABI 70, the review of 569b117d2): the
/// fixture answers a sampled round `BUSY` with the record `CHAINED_PICKS_ABSENT`, the host latches the model, every
/// later sampled round runs unchained without asking, and the picks are the unchained road's; a greedy round still
/// chains.
#[test]
fn a_model_that_draws_no_chained_sampled_pick_is_asked_once_and_answers_the_unchained_picks() {
    use crate::execute::{BatchedStep, DecodedRow, SampledSeat};
    use tenta_device::plugin::repr::{GreedyPickRepr, SampledPickRepr};
    use tenta_request_runtime::sample::DeviceDraw;
    let vocab = 8_u32;
    let slots = [RequestSlotId::new(0), RequestSlotId::new(1)];
    let drawing = SampledSeat {
        draw: DeviceDraw {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 0,
            soft_cap: 0.0,
            seed: 7,
        },
        offset: 0,
    };
    let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(vocab, 4);
    fixture::chained_picks_absent(true);
    executor.set_chained_greedy(true);
    executor.set_rewinds(true);
    executor.reserve_seat(slots[0], 64).expect("seat reserved");
    executor.select_row_argmax(slots[0], true);
    executor.reserve_seat(slots[1], 64).expect("seat reserved");
    executor.select_sampled_picks(slots[1], Some(drawing));
    let mut state: Vec<Option<(u32, u64)>> = vec![Some((2, 4)), Some((5, 9))];
    let mut greedy_chained = false;
    for round in 0..12_u32 {
        // the sampled seat leaves at round 8: the greedy seat's lone rounds chain
        if round == 8 {
            state[1] = None;
        }
        let steps: Vec<BatchedStep> = slots
            .iter()
            .zip(&state)
            .filter_map(|(slot, held)| {
                held.map(|(token, position)| BatchedStep {
                    slot: *slot,
                    token,
                    position,
                })
            })
            .collect();
        if steps.len() > 1 {
            executor.decode_batched(&steps).expect("the batch");
            assert_eq!(
                executor.chain_in_flight(),
                None,
                "round {round}: a sampled round of this model runs unchained"
            );
        }
        for step in &steps {
            let row = expected_row(vocab, step.slot.get(), step.token, step.position);
            let token = if step.slot.get() == 1 {
                let pick = match executor
                    .decode_sampled(step.slot, step.token, step.position)
                    .expect("a sampled step")
                {
                    DecodedRow::Sampled(pick) => pick,
                    other => panic!("a drawing seat was answered {other:?}"),
                };
                let want = SampledPickRepr::of_row(&row, &drawing.params(step.position));
                assert_eq!(
                    (pick.token, pick.draws),
                    (want.token, want.draws),
                    "round {round}"
                );
                pick.token
            } else {
                let pick = match executor
                    .decode_greedy(step.slot, step.token, step.position)
                    .expect("a greedy step")
                {
                    DecodedRow::Pick(pick) => pick,
                    other => panic!("a marked seat was answered {other:?}"),
                };
                assert_eq!(
                    pick.token,
                    GreedyPickRepr::of_row(&row).token,
                    "round {round}"
                );
                if steps.len() == 1 {
                    greedy_chained |= executor.chain_in_flight().is_some();
                }
                pick.token
            };
            state[step.slot.get() as usize] = Some((token, step.position + 1));
        }
    }
    assert_eq!(executor.chained_sampled_discovery(), Some(false));
    assert_eq!(
        fixture::chained_picks_absent_answers(),
        1,
        "the model was asked one sampled round, then never again"
    );
    assert!(greedy_chained, "a greedy round of the model still chains");
    for slot in slots {
        executor.release_seat(slot).expect("released");
    }
    fixture::chained_picks_absent(false);
    fixture.shutdown();
}

/// **The chain's decisions a set of greedy rounds takes are today's** (ADR-0069 step 6, the review of S6-0: `chain_ready`
/// and `planner::chain_rides` live only in the adapter, which the scripted worlds never reach). Three greedy seats through
/// the chained adapter, a seat leaving at round 6 (rounds 6 to 8 a lone seat, whose step reads its pick on the device) and
/// one joining at round 9: after every batch and every step, where the chain stands (`chain_in_flight`), and every pick,
/// pinned as one digest; the chain rode both batched and lone rounds.
///
/// **Mutation (run).** Drop the one-seat device pick (`reads_picks` answering `width > 1` alone): the lone rounds 6 to 8
/// stop riding the chain, their chain positions read `None`, and the digest moves.
#[test]
fn the_chains_decisions_a_set_of_greedy_rounds_takes_are_todays() {
    use crate::execute::{BatchedStep, DecodedRow};
    let vocab = 8_u32;
    let slots = [
        RequestSlotId::new(0),
        RequestSlotId::new(1),
        RequestSlotId::new(2),
    ];
    let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(vocab, 4);
    executor.set_chained_greedy(true);
    executor.set_rewinds(true);
    for slot in slots {
        executor.reserve_seat(slot, 64).expect("seat reserved");
        executor.select_row_argmax(slot, true);
    }
    let mut state: Vec<Option<(u32, u64)>> = vec![Some((2, 4)), Some((5, 9)), None];
    let mut words = Vec::new();
    for round in 0..18_u32 {
        if round == 6 {
            state[1] = None;
        }
        if round == 9 {
            state[2] = Some((7, 12));
        }
        let steps: Vec<BatchedStep> = slots
            .iter()
            .zip(&state)
            .filter_map(|(slot, held)| {
                held.map(|(token, position)| BatchedStep {
                    slot: *slot,
                    token,
                    position,
                })
            })
            .collect();
        if steps.len() > 1 {
            executor.decode_batched(&steps).expect("the batch");
            words.push(format!(
                "round {round} batch={} chain={:?}",
                steps.len(),
                executor.chain_in_flight()
            ));
        }
        for step in &steps {
            let pick = match executor
                .decode_greedy(step.slot, step.token, step.position)
                .expect("a greedy step")
            {
                DecodedRow::Pick(pick) => pick,
                _ => panic!("a marked seat was answered no pick"),
            };
            words.push(format!(
                "round {round} slot={} pick={} chain={:?}",
                step.slot.get(),
                pick.token,
                executor.chain_in_flight()
            ));
            state[step.slot.get() as usize] = Some((pick.token, step.position + 1));
        }
    }
    for slot in slots {
        executor.release_seat(slot).expect("released");
    }
    fixture.shutdown();
    let words = words.join("\n");
    assert!(
        words.contains("batch=2 chain=Some") && words.contains("round 7 slot=0"),
        "the chain rode no batch, or no lone round ran: {words}"
    );
    let digest = words.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    // pinned 2026-11-21 on main at 8c6d718a9
    assert_eq!(
        digest, 3_018_013_829_179_955_221,
        "the chain's decisions moved: {words}"
    );
}

/// **A round whose next steps ride a prompt's call chains nothing ahead; any other chains as it did** (ADR-0062 amendment
/// of 2026-12-06): two greedy seats through the chained adapter for six rounds, on seats that rewind and on seats that
/// cannot. Told that the next steps ride from the first round, no batch and no step leaves a chained step in flight;
/// told from the third round, as when a prompt arrives while the chain runs, the first two rounds chain and every one
/// after the word leaves none in flight; never told, every round chains. The picks are the same on all three roads.
///
/// **Mutation (run).** Drop `NextCall::Rides` from `chain_rides` (or never hand the call from the executor): the
/// riding rounds chain and the second assertion fails.
#[test]
fn a_round_whose_next_steps_ride_a_prompts_call_chains_nothing_ahead() {
    use crate::execute::{BatchedStep, DecodedRow};
    let vocab = 8_u32;
    let slots = [RequestSlotId::new(0), RequestSlotId::new(1)];
    // every round's chain positions after its batch and after each step, and every pick
    let run = |rewinds: bool, ride_from: Option<usize>| {
        let (mut fixture, mut executor, _binding) =
            create_model_bound_executor_with_seats(vocab, 4);
        executor.set_chained_greedy(true);
        executor.set_rewinds(rewinds);
        for slot in slots {
            executor.reserve_seat(slot, 64).expect("seat reserved");
            executor.select_row_argmax(slot, true);
            executor.open_request(slot, false);
        }
        let mut state = [(2_u32, 4_u64), (5, 9)];
        let (mut chained, mut picks) = (Vec::new(), Vec::new());
        for round in 0..6 {
            executor.note_next_call(if ride_from.is_some_and(|from| round >= from) {
                tenta_schedule::planner::NextCall::Rides
            } else {
                tenta_schedule::planner::NextCall::Decode
            });
            let steps: Vec<BatchedStep> = slots
                .iter()
                .zip(&state)
                .map(|(slot, (token, position))| BatchedStep {
                    slot: *slot,
                    token: *token,
                    position: *position,
                })
                .collect();
            executor.decode_batched(&steps).expect("the batch");
            let mut seen = vec![executor.chain_in_flight()];
            for (at, step) in steps.iter().enumerate() {
                let DecodedRow::Pick(pick) = executor
                    .decode_greedy(step.slot, step.token, step.position)
                    .expect("a greedy step")
                else {
                    panic!("a marked seat was answered no pick");
                };
                seen.push(executor.chain_in_flight());
                picks.push(pick.token);
                state[at] = (pick.token, step.position + 1);
            }
            chained.push(seen);
        }
        for slot in slots {
            executor.release_seat(slot).expect("released");
        }
        fixture.shutdown();
        (chained, picks)
    };
    let chains = |rounds: &[Vec<Option<u64>>]| rounds.iter().flatten().any(Option::is_some);
    for rewinds in [false, true] {
        let (plain, plain_picks) = run(rewinds, None);
        assert!(
            plain.iter().all(|round| round.iter().any(Option::is_some)),
            "a round whose next steps do not ride chained nothing (rewinds {rewinds}): {plain:?}"
        );
        let (riding, riding_picks) = run(rewinds, Some(0));
        assert!(
            !chains(&riding),
            "a round whose next steps ride chained (rewinds {rewinds}): {riding:?}"
        );
        let (arriving, arriving_picks) = run(rewinds, Some(2));
        assert!(
            chains(&arriving[..2]) && !chains(&arriving[2..]),
            "the word turned on while the chain ran did not stop it (rewinds {rewinds}): {arriving:?}"
        );
        assert_eq!(
            riding_picks, plain_picks,
            "a pick moved (rewinds {rewinds})"
        );
        assert_eq!(
            arriving_picks, plain_picks,
            "a pick moved where the word came mid-chain (rewinds {rewinds})"
        );
    }
}

/// The token a step on a marked seat answers, its sampled pick where the seat `draws`.
fn picked_token(
    executor: &mut AdapterModelStepExecutor,
    step: &crate::execute::BatchedStep,
    draws: bool,
) -> u32 {
    use crate::execute::DecodedRow;
    let answered = if draws {
        executor.decode_sampled(step.slot, step.token, step.position)
    } else {
        executor.decode_greedy(step.slot, step.token, step.position)
    };
    match answered.expect("a step") {
        DecodedRow::Pick(pick) if !draws => pick.token,
        DecodedRow::Sampled(pick) if draws => pick.token,
        other => panic!("a marked seat was answered {other:?}"),
    }
}

/// **A round a prompt's call follows chains nothing ahead where the chained step would be cut back, and lands what it
/// chains where it is kept** (ADR-0062 amendments of 2026-12-06 and 2026-12-07): two greedy seats through the chained
/// adapter for six rounds, each round told that a prompt's call the seats do not ride comes next (`NextCall::Prompt`, a
/// driver that does not mix, a prompt waiting). On seats that rewind under a plan that orders a lone decode row (role
/// 23, the Apple GPU), where a prompt's chunk cuts every chained step back, no batch and no step leaves a chained step
/// in flight and none is adopted; on seats that rewind under any other plan, and on seats that cannot rewind, where the
/// chained step is kept beside the chunk, every round chains its step after and lands it before the round ends: no
/// step is left in flight for the prompt's call to wait on, and every seat holds the step adopted. Told a decode round
/// comes next, every round leaves its step in flight. **No chain starts before a prompt's call** (the same ADR's amendment
/// of 2026-12-24): where every round is followed by one, no step runs ahead, so a round answers after its own pass; the
/// kept rounds here go on with a chain that a round followed by a decode round began. The picks are the same on every road.
///
/// **Mutation (run).** Read `NextCall::Prompt` as `NextCall::Decode` in `chain_rides` (or hand `kept_beside_a_prompt` as
/// `true`): the lone-row rounds chain and the first assertion fails. Read it as `NextCall::Rides` (or hand
/// `kept_beside_a_prompt` as `false`): the kept rounds stop chaining, adopt nothing, and the second fails. Drop the
/// landing (`land_before_a_prompt` doing nothing): the kept rounds leave their steps in flight and the second fails.
/// Land before the round's picks are held (inside `chain_round`): holding them drops the adopted steps and the second
/// fails. Let a chain start before a prompt's call (no such return in `chain_round`): the rounds that only prompts follow
/// hold their next step adopted and the third fails.
#[test]
fn a_round_a_prompts_call_follows_chains_only_where_its_step_is_kept() {
    use crate::execute::BatchedStep;
    use tenta_schedule::planner::NextCall;
    let vocab = 8_u32;
    let slots = [RequestSlotId::new(0), RequestSlotId::new(1)];
    // every round's chain positions after its batch and after each step, whether every seat holds an adopted step
    // after the round, and every pick
    let run = |rewinds: bool, lone_row: bool, draws: bool, first: NextCall, next: NextCall| {
        let (mut fixture, mut executor, _binding) =
            create_model_bound_executor_with_seats(vocab, 4);
        executor.set_chained_greedy(true);
        executor.set_rewinds(rewinds);
        executor.set_lone_row_ordered(lone_row);
        for slot in slots {
            executor.reserve_seat(slot, 64).expect("seat reserved");
            if draws && slot == slots[1] {
                executor.select_sampled_picks(slot, Some(adopted_drawing()));
            } else {
                executor.select_row_argmax(slot, true);
            }
            executor.open_request(slot, false);
        }
        let mut state = [(2_u32, 4_u64), (5, 9)];
        let (mut chained, mut adopted, mut picks) = (Vec::new(), Vec::new(), Vec::new());
        for round in 0..6 {
            executor.note_next_call(if round == 0 { first } else { next });
            let steps: Vec<BatchedStep> = slots
                .iter()
                .zip(&state)
                .map(|(slot, (token, position))| BatchedStep {
                    slot: *slot,
                    token: *token,
                    position: *position,
                })
                .collect();
            executor.decode_batched(&steps).expect("the batch");
            let mut seen = vec![executor.chain_in_flight()];
            for (at, step) in steps.iter().enumerate() {
                let token = picked_token(&mut executor, step, draws && at == 1);
                seen.push(executor.chain_in_flight());
                picks.push(token);
                state[at] = (token, step.position + 1);
            }
            chained.push(seen);
            adopted.push(slots.iter().all(|slot| executor.holds_adopted(*slot)));
        }
        for slot in slots {
            executor.release_seat(slot).expect("released");
        }
        fixture.shutdown();
        (chained, adopted, picks)
    };
    let chains = |rounds: &[Vec<Option<u64>>]| rounds.iter().flatten().any(Option::is_some);
    let every_round_chains =
        |rounds: &[Vec<Option<u64>>]| rounds.iter().all(|round| round.iter().any(Option::is_some));
    let (_, _, plain_picks) = run(true, true, false, NextCall::Decode, NextCall::Decode);
    let (cut, cut_adopted, cut_picks) = run(true, true, false, NextCall::Prompt, NextCall::Prompt);
    assert!(
        !chains(&cut) && !cut_adopted.iter().any(|held| *held),
        "a round a prompt's call follows chained on a lone-row plan: {cut:?}, adopted {cut_adopted:?}"
    );
    assert_eq!(cut_picks, plain_picks, "a pick moved on the lone-row plan");
    for (rewinds, lone_row, draws) in [
        (true, false, false),
        (true, false, true),
        (false, true, false),
        (false, false, false),
        (false, false, true),
    ] {
        let (decode, _, decode_picks) =
            run(rewinds, lone_row, draws, NextCall::Decode, NextCall::Decode);
        let (kept, kept_adopted, kept_picks) =
            run(rewinds, lone_row, draws, NextCall::Decode, NextCall::Prompt);
        assert!(
            every_round_chains(&decode)
                && !chains(&kept[1..])
                && kept_adopted[1..].iter().all(|held| *held),
            "a round whose chained step is kept beside a prompt did not land it adopted (rewinds {rewinds}, lone row \
             {lone_row}, draws {draws}): {kept:?}, adopted {kept_adopted:?}, against {decode:?}"
        );
        assert_eq!(
            kept_picks, decode_picks,
            "a pick moved (rewinds {rewinds}, lone row {lone_row}, draws {draws})"
        );
        let (beside, beside_adopted, beside_picks) =
            run(rewinds, lone_row, draws, NextCall::Prompt, NextCall::Prompt);
        assert!(
            !chains(&beside) && !beside_adopted.iter().any(|held| *held),
            "a chain started before a prompt's call (rewinds {rewinds}, lone row {lone_row}, draws {draws}): {beside:?}, adopted \
             {beside_adopted:?}"
        );
        assert_eq!(
            beside_picks, decode_picks,
            "a pick moved beside prompts (rewinds {rewinds}, lone row {lone_row}, draws {draws})"
        );
    }
}

/// **A seat that joins beside adopted steps before a prompt's call runs in their pass** (ADR-0062 amendment of
/// 2026-12-07, the fold): two greedy seats ride the chain with a prompt's call after every round but the first, so each lands
/// its step after adopted; a third seat joins at the fourth round. That round runs the joiner's step and the others'
/// next steps in one call: the joiner is answered, the others hold their next steps adopted, nothing is in flight.
/// Three decode rounds follow (`NextCall::Decode`, the joiner catching up). On seats that rewind and on seats that
/// cannot, with greedy seats alone and with the joiner and one of the others drawing, every pick is the unchained road's.
///
/// **Mutation (run).** Run the joiner's step at the others' position (`ahead` of one for every row): its picks move and
/// the last assertion fails. Adopt the folded picks before the round's own are held (no `landed`, adopted at once):
/// holding them drops the adopted steps and the second assertion fails.
#[test]
fn a_seat_joining_beside_adopted_steps_runs_in_their_pass() {
    use crate::execute::BatchedStep;
    use tenta_schedule::planner::NextCall;
    let vocab = 8_u32;
    let slots = [
        RequestSlotId::new(0),
        RequestSlotId::new(1),
        RequestSlotId::new(2),
    ];
    let run = |chain: bool, rewinds: bool, draws: bool| {
        let (mut fixture, mut executor, _binding) =
            create_model_bound_executor_with_seats(vocab, 4);
        executor.set_chained_greedy(chain);
        executor.set_rewinds(rewinds);
        for slot in slots {
            executor.reserve_seat(slot, 64).expect("seat reserved");
            if draws && slot != slots[0] {
                executor.select_sampled_picks(slot, Some(adopted_drawing()));
            } else {
                executor.select_row_argmax(slot, true);
            }
        }
        let mut state = [(2_u32, 4_u64), (5, 9), (7, 20)];
        let (mut picks, mut after_fold) = (Vec::new(), None);
        executor.open_request(slots[0], false);
        executor.open_request(slots[1], false);
        for round in 0..9 {
            if round == 3 {
                executor.open_request(slots[2], false);
            }
            executor.note_next_call(if (1..6).contains(&round) {
                NextCall::Prompt
            } else {
                NextCall::Decode
            });
            let width = if round < 3 { 2 } else { 3 };
            let steps: Vec<BatchedStep> = slots[..width]
                .iter()
                .zip(&state)
                .map(|(slot, (token, position))| BatchedStep {
                    slot: *slot,
                    token: *token,
                    position: *position,
                })
                .collect();
            executor.decode_batched(&steps).expect("the batch");
            for (at, step) in steps.iter().enumerate() {
                let token = picked_token(&mut executor, step, draws && at != 0);
                picks.push(token);
                state[at] = (token, step.position + 1);
            }
            if round == 3 {
                after_fold = Some((
                    executor.chain_in_flight(),
                    slots.map(|slot| executor.holds_adopted(slot)),
                ));
            }
        }
        for slot in slots {
            executor.release_seat(slot).expect("released");
        }
        fixture.shutdown();
        (picks, after_fold)
    };
    for (rewinds, draws) in [(true, false), (true, true), (false, false), (false, true)] {
        let (plain, _) = run(false, rewinds, draws);
        let (folded, after_fold) = run(true, rewinds, draws);
        assert_eq!(
            after_fold,
            Some((None, [true, true, false])),
            "the fold round did not land the others' steps adopted beside the joiner (rewinds {rewinds}, draws {draws})"
        );
        assert_eq!(
            folded, plain,
            "a pick moved (rewinds {rewinds}, draws {draws})"
        );
    }
}

/// **A promise given back keeps the round's other steps** (ADR-0062 amendment of 2026-12-07): two greedy seats ride
/// the chain on seats that rewind; after the third round the second seat's request ends and its promise goes
/// (`reserve_seat` to zero) while the round after is in flight. The first seat then holds its step adopted, nothing is in
/// flight, and its picks over six more rounds are the unchained road's.
///
/// Greedy seats, and seats that draw: a sampled pick is kept as a greedy one.
///
/// **Mutation (run).** Settle the round with `CutBack` at a promise given back: the first seat holds nothing adopted
/// and the first assertion fails.
#[test]
fn a_promise_given_back_keeps_the_rounds_other_steps() {
    use crate::execute::BatchedStep;
    let vocab = 8_u32;
    let slots = [RequestSlotId::new(0), RequestSlotId::new(1)];
    let run = |chain: bool, draws: bool| {
        let (mut fixture, mut executor, _binding) =
            create_model_bound_executor_with_seats(vocab, 4);
        executor.set_chained_greedy(chain);
        executor.set_rewinds(true);
        for slot in slots {
            executor.reserve_seat(slot, 64).expect("seat reserved");
            if draws {
                executor.select_sampled_picks(slot, Some(adopted_drawing()));
            } else {
                executor.select_row_argmax(slot, true);
            }
            executor.open_request(slot, false);
        }
        // (the fixture's rows are hashed bits: from these starts no drawn step meets a row without a number)
        let mut state = if draws {
            [(3_u32, 8_u64), (1, 5)]
        } else {
            [(2, 4), (5, 9)]
        };
        let (mut picks, mut after_end) = (Vec::new(), None);
        for round in 0..9 {
            let width = if round < 3 { 2 } else { 1 };
            let steps: Vec<BatchedStep> = slots[..width]
                .iter()
                .zip(&state)
                .map(|(slot, (token, position))| BatchedStep {
                    slot: *slot,
                    token: *token,
                    position: *position,
                })
                .collect();
            executor.decode_batched(&steps).expect("the batch");
            for (at, step) in steps.iter().enumerate() {
                let token = picked_token(&mut executor, step, draws);
                picks.push(token);
                state[at] = (token, step.position + 1);
            }
            if round == 2 {
                executor
                    .reserve_seat(slots[1], 0)
                    .expect("the promise given back");
                after_end = Some((executor.chain_in_flight(), executor.holds_adopted(slots[0])));
            }
        }
        for slot in slots {
            executor.release_seat(slot).expect("released");
        }
        fixture.shutdown();
        (picks, after_end)
    };
    for draws in [false, true] {
        let (plain, _) = run(false, draws);
        let (chained, after_end) = run(true, draws);
        assert_eq!(
            after_end,
            Some((None, true)),
            "a promise given back did not keep the other seat's step adopted (draws {draws})"
        );
        assert_eq!(chained, plain, "a pick moved (draws {draws})");
    }
}

/// **A round that a growing promise follows takes the round in flight and starts none behind it, so no pass is thrown
/// away** (ADR-0062 amendment of 2026-12-25, on a promise that grows): three seats that rewind ride the chain, greedy
/// ones, with one that draws, and under a plan that orders a lone decode row. Behind each round told `NextCall::Grows` a
/// seat's promise is topped up. No step is in flight then, every pick is the unchained road's, and the device ran one
/// pass a round and the one ahead of the last: the tickets count them. The third seat joins in such a round: it runs its
/// own ticket, and under the lone-row plan the whole round runs the ordinary road, the one case that throws a pass away.
///
/// **Mutation (run).** Read `NextCall::Grows` as `NextCall::Decode` in `chain_rides`: a step is in flight at the top-up,
/// and every one costs a ticket more. Hand `ChainRide::Off` for `ChainRide::Lands`: the round in flight is cut back, a
/// ticket more again.
#[test]
fn a_round_a_growing_promise_follows_throws_no_pass_away() {
    use crate::execute::{BatchedStep, DecodedRow, SampledSeat};
    use tenta_schedule::planner::NextCall::{Decode, Grows};
    let vocab = 8_u32;
    let slots = [0, 1, 2].map(RequestSlotId::new);
    let drawing = SampledSeat {
        draw: tenta_request_runtime::sample::DeviceDraw {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 0,
            soft_cap: 0.0,
            seed: 7,
        },
        offset: 0,
    };
    // two top-ups apart, two behind one another, and the round the third seat joins in
    let calls = [
        Decode, Decode, Grows, Decode, Decode, Grows, Grows, Decode, Decode, Grows, Decode, Decode,
    ];
    let joins = 9;
    let run = |chain: bool, draws: bool, lone_row: bool| {
        let (mut fixture, mut executor, _binding) =
            create_model_bound_executor_with_seats(vocab, 4);
        executor.set_chained_greedy(chain);
        executor.set_rewinds(true);
        executor.set_lone_row_ordered(lone_row);
        for slot in slots {
            executor.reserve_seat(slot, 64).expect("seat reserved");
            if draws && slot == slots[1] {
                executor.select_sampled_picks(slot, Some(drawing));
            } else {
                executor.select_row_argmax(slot, true);
            }
        }
        let mut state = [(2_u32, 4_u64), (5, 9), (1, 6)];
        let (mut picks, mut tickets, mut promised) = (Vec::new(), Vec::new(), 64);
        for (round, next) in calls.into_iter().enumerate() {
            executor.note_next_call(next);
            let steps: Vec<BatchedStep> = slots[..if round < joins { 2 } else { 3 }]
                .iter()
                .zip(&state)
                .map(|(slot, (token, position))| BatchedStep {
                    slot: *slot,
                    token: *token,
                    position: *position,
                })
                .collect();
            executor.decode_batched(&steps).expect("the batch");
            for (at, step) in steps.iter().enumerate() {
                let answered = if draws && at == 1 {
                    executor.decode_sampled(step.slot, step.token, step.position)
                } else {
                    executor.decode_greedy(step.slot, step.token, step.position)
                };
                let token = match answered.expect("a step") {
                    DecodedRow::Pick(pick) => pick.token,
                    DecodedRow::Sampled(pick) => pick.token,
                    other => panic!("a marked seat was answered {other:?}"),
                };
                picks.push(token);
                state[at] = (token, step.position + 1);
            }
            tickets.extend(executor.chain_ticket_for_test());
            if next == Grows {
                assert_eq!(executor.chain_in_flight(), None, "round {round}");
                promised += 16;
                let grown = executor.reserve_seat(slots[0], promised).expect("asked");
                assert_eq!(grown, None, "round {round}: the promise did not grow");
            }
        }
        let cut = executor.cut_backs_for_test();
        for slot in slots {
            executor.release_seat(slot).expect("released");
        }
        fixture.shutdown();
        let ran = tickets.last().map_or(0, |last| last - tickets[0] + 2);
        (picks, ran, cut)
    };
    // twelve rounds, the second of two top-ups in a row unchained, and the pass ahead of the last round; the third seat's own
    // ticket, or, under the lone-row plan, both seats' steps of that round cut back and the round run unchained
    for (draws, lone_row, passes, cut_backs) in [
        (false, false, 12 - 1 + 1 + 1, 0),
        (true, false, 12 - 1 + 1 + 1, 0),
        (false, true, 12 - 1 + 1, 2),
    ] {
        let what = format!("draws {draws}, lone row {lone_row}");
        let (plain, _, _) = run(false, draws, lone_row);
        let (chained, ran, cut) = run(true, draws, lone_row);
        assert_eq!(chained, plain, "a pick moved ({what})");
        assert_eq!(ran, passes, "passes run under a ticket ({what})");
        assert_eq!(cut, cut_backs, "seats cut back ({what})");
    }
}

/// **A seat given back unused keeps the round of the others**: two greedy seats ride the chain on seats that rewind, and
/// between two rounds a request takes a third seat, finds no room and gives it back, by each of the three words that do so. Both
/// decoding seats then hold their steps adopted, nothing is in flight, and every pick is the unchained road's.
///
/// **Mutation caught:** a word on one seat that settles the round with `CutBack`, or cuts every adopted step back (neither
/// decoding seat holds a step, and the device runs the round again).
#[test]
fn a_seat_given_back_unused_keeps_the_others_round() {
    use crate::execute::{BatchedStep, DecodedRow};
    let slots = [RequestSlotId::new(0), RequestSlotId::new(1)];
    let third = RequestSlotId::new(2);
    let run = |chain: bool| {
        let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(8, 4);
        executor.set_chained_greedy(chain);
        executor.set_rewinds(true);
        for slot in slots {
            executor.reserve_seat(slot, 64).expect("seat reserved");
            executor.select_row_argmax(slot, true);
            executor.open_request(slot, false);
        }
        let mut state = [(2_u32, 4_u64), (5, 9)];
        let (mut picks, mut kept) = (Vec::new(), Vec::new());
        for round in 0..9 {
            let steps: Vec<BatchedStep> = { slots.iter().zip(&state) }
                .map(|(slot, (token, position))| BatchedStep {
                    slot: *slot,
                    token: *token,
                    position: *position,
                })
                .collect();
            executor.decode_batched(&steps).expect("the batch");
            for (at, step) in steps.iter().enumerate() {
                let DecodedRow::Pick(pick) = executor
                    .decode_greedy(step.slot, step.token, step.position)
                    .expect("a greedy step")
                else {
                    panic!("a marked seat was answered no pick");
                };
                picks.push(pick.token);
                state[at] = (pick.token, step.position + 1);
            }
            // (what the backend answers for a seat nobody opened is not asked here)
            let _answer = match round {
                2 => executor.truncate_seat(third, 0),
                4 => executor.release_seat(third),
                6 => executor.retire_seat(third),
                _ => continue,
            };
            let held = slots.map(|slot| executor.holds_adopted(slot));
            kept.push((round, executor.chain_in_flight(), held));
        }
        for slot in slots {
            executor.release_seat(slot).expect("released");
        }
        fixture.shutdown();
        (picks, kept)
    };
    let (plain, _) = run(false);
    let (chained, kept) = run(true);
    assert_eq!(
        kept,
        [2, 4, 6].map(|round| (round, None, [true, true])),
        "a word on the third seat gave up the round of the others"
    );
    assert_eq!(chained, plain, "a pick moved");
}

/// **A pick prepared for a step that then reads the row fails closed.**
#[test]
fn a_pick_is_never_read_as_a_row() {
    let vocab = 8_u32;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(vocab);
    let (first, second) = (RequestSlotId::new(0), RequestSlotId::new(1));
    executor.reserve_seat(first, 64).expect("seat 0 reserved");
    executor.select_row_argmax(second, true);
    let steps = [
        crate::execute::BatchedStep {
            slot: first,
            token: 11,
            position: 5,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: 22,
            position: 9,
        },
    ];
    assert_eq!(executor.decode_batched(&steps).expect("the batch"), 2);
    let refusal = executor
        .decode(second, 22, 9)
        .expect_err("a pick read as a row");
    assert!(
        refusal.to_string().contains("device pick"),
        "refused for another reason: {refusal}"
    );
    fixture.shutdown();
}

/// A backend without group 33 answers a marked seat its row, and the executor remembers that.
#[test]
fn a_backend_without_the_greedy_group_answers_a_marked_seat_its_row() {
    use crate::execute::DecodedRow;
    let vocab = 8_u32;
    let (first, second) = (RequestSlotId::new(0), RequestSlotId::new(1));
    let steps = [
        crate::execute::BatchedStep {
            slot: first,
            token: 11,
            position: 5,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: 22,
            position: 9,
        },
    ];
    use tenta_device::plugin::api::{GreedyRowsApi, OptionalApiTable};
    let mut tables = conforming_tables();
    tables.greedy_rows = OptionalApiTable::absent(GreedyRowsApi::empty());
    let (mut fixture, mut executor, _binding, port, workspace) =
        create_model_bound_parts_with_tables(vocab, Behaviour::conforming(), tables, &|_| {});
    executor.reserve_seat(first, 64).expect("seat 0 reserved");
    executor.select_row_argmax(second, true);
    assert_eq!(executor.decode_batched(&steps).expect("the batch"), 2);
    match executor
        .decode_greedy(second, 22, 9)
        .expect("the marked seat's step")
    {
        DecodedRow::Sampled(_) => panic!("a greedy step was answered a sampled pick"),
        DecodedRow::Row(row) => assert_eq!(row, expected_row(vocab, 1, 22, 9)),
        DecodedRow::Pick(_) => panic!("a backend without the group answered a pick"),
    }
    assert_eq!(executor.greedy_discovery(), Some(false));
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **A malformed pick refuses the batch** instead of being held.
#[test]
fn a_malformed_pick_refuses_the_batch() {
    let vocab = 8_u32;
    let mut behaviour = Behaviour::conforming();
    behaviour.greedy_answers_a_broken_record = true;
    let (mut fixture, mut executor, _binding, port, workspace) =
        create_model_bound_parts_with(vocab, behaviour, &|_| {});
    let (first, second) = (RequestSlotId::new(0), RequestSlotId::new(1));
    executor.reserve_seat(first, 64).expect("seat 0 reserved");
    executor.select_row_argmax(second, true);
    let steps = [
        crate::execute::BatchedStep {
            slot: first,
            token: 11,
            position: 5,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: 22,
            position: 9,
        },
    ];
    let refusal = executor
        .decode_batched(&steps)
        .expect_err("a broken record is refused");
    assert!(
        refusal.to_string().contains("pick") || refusal.to_string().contains("greedy"),
        "refused for another reason: {refusal}"
    );
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **A single seat marked for the argmax is answered with the device's pick by the plain decode**, not only in a
/// batch of two: the pick equals the scan of the row the plain word answers, and an unmarked seat is answered its row.
///
/// **Mutation caught.** Taking the pick road for an unmarked seat, or not taking it for the marked one: the row
/// assertion or the pick assertion fails.
#[test]
fn a_single_marked_seat_is_answered_with_its_pick_by_the_plain_decode() {
    use crate::execute::DecodedRow;
    use tenta_device::plugin::repr::GreedyPickRepr;
    let vocab = 8_u32;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(vocab);
    let (first, second) = (RequestSlotId::new(0), RequestSlotId::new(1));
    executor.reserve_seat(first, 64).expect("seat 0 reserved");
    executor.select_row_argmax(second, true);
    match executor
        .decode_greedy(first, 11, 5)
        .expect("the unmarked seat's step")
    {
        DecodedRow::Sampled(_) => panic!("a greedy step was answered a sampled pick"),
        DecodedRow::Row(row) => assert_eq!(row, expected_row(vocab, 0, 11, 5)),
        DecodedRow::Pick(_) => panic!("an unmarked seat was answered a pick"),
    }
    let want = GreedyPickRepr::of_row(&expected_row(vocab, 1, 22, 9));
    match executor
        .decode_greedy(second, 22, 9)
        .expect("the marked seat's step")
    {
        DecodedRow::Sampled(_) => panic!("a greedy step was answered a sampled pick"),
        DecodedRow::Pick(pick) => {
            assert_eq!(pick.token, want.token);
            assert_eq!(pick.candidates, want.candidates);
            assert_eq!(pick.value.to_bits(), want.value);
        }
        DecodedRow::Row(_) => panic!("a marked seat was answered a row"),
    }
    assert_eq!(executor.greedy_discovery(), Some(true));
    fixture.shutdown();
}

/// A backend without group 33 answers a single marked seat its row, and the executor remembers that.
#[test]
fn a_backend_without_the_greedy_group_answers_a_single_marked_seat_its_row() {
    use crate::execute::DecodedRow;
    let vocab = 8_u32;
    let second = RequestSlotId::new(1);
    use tenta_device::plugin::api::{GreedyRowsApi, OptionalApiTable};
    let mut tables = conforming_tables();
    tables.greedy_rows = OptionalApiTable::absent(GreedyRowsApi::empty());
    let (mut fixture, mut executor, _binding, port, workspace) =
        create_model_bound_parts_with_tables(vocab, Behaviour::conforming(), tables, &|_| {});
    executor.select_row_argmax(second, true);
    match executor
        .decode_greedy(second, 22, 9)
        .expect("the marked seat's step")
    {
        DecodedRow::Sampled(_) => panic!("a greedy step was answered a sampled pick"),
        DecodedRow::Row(row) => assert_eq!(row, expected_row(vocab, 1, 22, 9)),
        DecodedRow::Pick(_) => panic!("a backend without the group answered a pick"),
    }
    assert_eq!(executor.greedy_discovery(), Some(false));
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **A malformed pick refuses a single marked seat's step** instead of being delivered.
#[test]
fn a_malformed_pick_refuses_a_single_marked_seat() {
    let vocab = 8_u32;
    let mut behaviour = Behaviour::conforming();
    behaviour.greedy_answers_a_broken_record = true;
    let (mut fixture, mut executor, _binding, port, workspace) =
        create_model_bound_parts_with(vocab, behaviour, &|_| {});
    let second = RequestSlotId::new(1);
    executor.select_row_argmax(second, true);
    let refusal = executor
        .decode_greedy(second, 22, 9)
        .expect_err("a broken record is refused");
    assert!(
        refusal.to_string().contains("pick") || refusal.to_string().contains("greedy"),
        "refused for another reason: {refusal}"
    );
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **A verify run that meets a pick answers no row and keeps the pick** (ADR-0063, the rule since d44ce2a4a; it
/// refused by name and dropped the pick before): a plain batched step answered a marked seat with its pick; a walk
/// that then starts from that step needs its row, and there is none. The adapter sends no word and answers no row for
/// the run, the pick stays held, nothing is verify-pending on the backend (a seat word of the seat is not refused),
/// the seat's next ordinary step at that token and position takes the batch's pick, and no row of another seat is
/// touched. The caller steps the walk's tokens one at a time, as after a lone verify the backend answered `BUSY`.
///
/// **Mutation.** Refuse the run or drop the pick in `verify_run_decoded`'s arm: the run is an `Err`, or the seat's
/// step no longer holds a pick to take.
#[test]
fn a_verify_run_that_meets_a_pick_answers_no_row_and_keeps_the_pick() {
    use crate::execute::DecodedRow;
    use tenta_device::plugin::repr::GreedyPickRepr;
    let vocab = 8_u32;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(vocab);
    let (first, second) = (RequestSlotId::new(0), RequestSlotId::new(1));
    executor.reserve_seat(first, 64).expect("seat 0 reserved");
    executor.select_row_argmax(second, true);
    let steps = [
        crate::execute::BatchedStep {
            slot: first,
            token: 11,
            position: 5,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: 22,
            position: 9,
        },
    ];
    assert_eq!(executor.decode_batched(&steps).expect("the batch"), 2);
    assert!(
        executor.holds_prepared_pick(second),
        "the batch prepared the marked seat's pick"
    );
    let rows = executor
        .verify_run(&crate::execute::DraftRun {
            slot: second,
            position: 9,
            tokens: vec![22, 23, 24],
        })
        .expect("a verify run over a pick is answered, not refused");
    assert!(rows.is_empty(), "no row is answered for the run");
    assert!(
        executor.holds_prepared_pick(second),
        "the pick stays held for the seat's plain step"
    );
    // the seat's next ordinary step takes the batch's pick: no verify is pending on the backend
    let want = GreedyPickRepr::of_row(&expected_row(vocab, 1, 22, 9));
    match executor
        .decode_greedy(second, 22, 9)
        .expect("the seat's plain step, which the batch prepared")
    {
        DecodedRow::Pick(pick) => {
            assert_eq!(pick.token, want.token);
            assert_eq!(pick.candidates, want.candidates);
            assert_eq!(pick.value.to_bits(), want.value);
        }
        DecodedRow::Row(_) => panic!("a marked seat was answered a row"),
        DecodedRow::Sampled(_) => panic!("a greedy step was answered a sampled pick"),
    }
    assert!(
        !executor.holds_prepared_pick(second),
        "the step took the pick"
    );
    assert_eq!(
        executor.decode(first, 11, 5).expect("seat 0 row"),
        expected_row(vocab, 0, 11, 5),
        "the other seat's row is untouched"
    );
    fixture.shutdown();
}

/// **A verify run whose first token a plain batched decode already stepped takes that row and verifies the rest from
/// the next position** (the GB10's eight clients under `verify-width=8`, 2026-12-12: a plain round of three seats, then
/// each seat's own run verified from where it stood before that round, refused `INVALID` as a run that does not start
/// where its seat stands, a 400 inside three open streams). The batch's row is the run's first row, the backend is asked
/// the rest from the position the seat stands at, the commit keeps the run's positions, and the other seat's held row
/// is untouched.
///
/// **Mutation.** Take the held row only where a verify commit is owed (the arm before the fix): the run is verified
/// from the position before the batch's step and refused.
#[test]
fn a_verify_run_over_a_plain_batched_step_takes_its_row_and_verifies_the_rest() {
    let vocab = 8_u32;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(vocab);
    let (first, second) = (RequestSlotId::new(0), RequestSlotId::new(1));
    executor.reserve_seat(first, 64).expect("seat 0 reserved");
    executor.reserve_seat(second, 64).expect("seat 1 reserved");
    let steps = [
        crate::execute::BatchedStep {
            slot: first,
            token: 11,
            position: 5,
        },
        crate::execute::BatchedStep {
            slot: second,
            token: 22,
            position: 9,
        },
    ];
    assert_eq!(executor.decode_batched(&steps).expect("the batch"), 2);
    let rows = executor
        .verify_run(&crate::execute::DraftRun {
            slot: second,
            position: 9,
            tokens: vec![22, 23, 24],
        })
        .expect("a run over the batch's plain step is verified, not refused");
    assert_eq!(rows.len(), 3, "the batch's row and the rest's two");
    assert_eq!(
        rows[0],
        expected_row(vocab, 1, 22, 9),
        "the first row is the batch's"
    );
    assert_eq!(rows[1], expected_row(vocab, 1, 23, 10));
    assert_eq!(rows[2], expected_row(vocab, 1, 24, 11));
    executor.commit_verified(second, 3).expect("kept the run");
    executor
        .decode(second, 25, 12)
        .expect("the seat stands past the run");
    assert_eq!(
        executor.decode(first, 11, 5).expect("seat 0 row"),
        expected_row(vocab, 0, 11, 5),
        "the other seat's row is untouched"
    );
    fixture.shutdown();
}

/// **A drafted run of a seat the chain ran one step ahead takes that step, on seats that cannot rewind** (Qwen4-35B-A3B on one RTX
/// 3090, 2026-12-26): two greedy seats ride the chain, then a round of one plain run and one drafted run is offered while the chain
/// holds both seats' next step. No verify starts over them, neither seat is given up, and both take their picks; the walk's further
/// tokens are the seat's ordinary steps.
///
/// **Mutation caught.** Only the plain runs asked for what is held: the drafted seat's step is dropped untaken and its next word is
/// refused, which names why.
#[test]
fn a_drafted_run_takes_the_step_the_chain_ran_ahead() {
    use crate::execute::BatchedStep;
    let vocab = 8_u32;
    let slots = [RequestSlotId::new(0), RequestSlotId::new(1)];
    let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(vocab, 4);
    executor.set_chained_greedy(true);
    executor.set_rewinds(false);
    let mut state = [(2_u32, 4_u64), (5, 9)];
    for slot in slots {
        executor.reserve_seat(slot, 64).expect("seat reserved");
        executor.select_row_argmax(slot, true);
        executor.open_request(slot, false);
    }
    for _ in 0..3 {
        let steps: Vec<BatchedStep> = slots
            .iter()
            .zip(&state)
            .map(|(slot, (token, position))| BatchedStep {
                slot: *slot,
                token: *token,
                position: *position,
            })
            .collect();
        executor.decode_batched(&steps).expect("the batch");
        for (at, step) in steps.iter().enumerate() {
            state[at] = (picked_token(&mut executor, step, false), step.position + 1);
        }
    }
    assert!(executor.chain_in_flight().is_some());
    let runs = [
        crate::execute::DraftRun {
            slot: slots[0],
            position: state[0].1,
            tokens: vec![state[0].0],
        },
        crate::execute::DraftRun {
            slot: slots[1],
            position: state[1].1,
            tokens: vec![state[1].0, 1, 2],
        },
    ];
    assert_eq!(executor.prepare_verify_batch(&runs).expect("an offer"), 0);
    assert!(slots.iter().all(|slot| executor.holds_adopted(*slot)));
    for (slot, (token, position)) in slots.into_iter().zip(state) {
        let step = BatchedStep {
            slot,
            token,
            position,
        };
        let next = picked_token(&mut executor, &step, false);
        let after = BatchedStep {
            slot,
            token: next,
            position: position + 1,
        };
        let _ = picked_token(&mut executor, &after, false);
    }
    for slot in slots {
        executor.release_seat(slot).expect("released");
    }
    fixture.shutdown();
}

/// The two runs the verify-greedy witnesses below share: a drafted run on each of the two prompted seats.
fn greedy_verify_runs(seats: [RequestSlotId; 2]) -> [crate::execute::DraftRun; 2] {
    [
        crate::execute::DraftRun {
            slot: seats[0],
            position: 2,
            tokens: vec![21, 22, 23],
        },
        crate::execute::DraftRun {
            slot: seats[1],
            position: 2,
            tokens: vec![31, 32],
        },
    ]
}

/// **A marked seat's drafted run is answered with the pick of each of its rows, and an unmarked seat's with its rows, in
/// one verify call** (ABI 33 `verify_greedy`, ADR-0063): the picks equal the scan of the rows `verify_rows` answers for
/// the same run, the unmarked run's rows are those rows, and the walk reads both.
///
/// **Mutation caught.** Flag every run, or none: the unmarked run is answered picks, or the marked one rows.
#[test]
fn a_marked_seats_verify_run_is_answered_with_picks_that_equal_its_rows() {
    use crate::execute::DecodedRow;
    use tenta_device::plugin::repr::GreedyPickRepr;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    let seats = two_prompted_seats(&mut executor);
    let runs = greedy_verify_runs(seats);
    // the rows road first: no seat is marked
    assert_eq!(executor.prepare_verify_batch(&runs).expect("a pass"), 2);
    let plain: Vec<Vec<f32>> = runs
        .iter()
        .flat_map(|run| {
            let rows = executor.verify_run(run).expect("held rows");
            executor
                .commit_verified(run.slot, 0)
                .expect("committed to nothing");
            rows
        })
        .collect();
    assert_eq!(
        executor.verify_greedy_discovery(),
        None,
        "nothing was flagged"
    );
    // the same runs with the first seat marked
    executor.select_verify_picks(seats[0], true);
    assert_eq!(executor.prepare_verify_batch(&runs).expect("a pass"), 2);
    let first = executor.verify_run_greedy(&runs[0]).expect("held picks");
    let second = executor.verify_run_greedy(&runs[1]).expect("held rows");
    assert_eq!(executor.verify_greedy_discovery(), Some(true));
    assert_eq!(first.len(), 3);
    for (decoded, row) in first.iter().zip(&plain) {
        let want = GreedyPickRepr::of_row(row);
        match decoded {
            DecodedRow::Sampled(_) => panic!("a greedy step was answered a sampled pick"),
            DecodedRow::Pick(pick) => {
                assert_eq!(pick.token, want.token);
                assert_eq!(pick.candidates, want.candidates);
                assert_eq!(pick.value.to_bits(), want.value);
            }
            DecodedRow::Row(_) => panic!("a marked run was answered a row"),
        }
    }
    assert_eq!(second.len(), 2);
    for (decoded, row) in second.iter().zip(&plain[3..]) {
        match decoded {
            DecodedRow::Sampled(_) => panic!("a greedy step was answered a sampled pick"),
            DecodedRow::Row(held) => assert_eq!(held, row),
            DecodedRow::Pick(_) => panic!("an unmarked run was answered a pick"),
        }
    }
    // the rows-only reader refuses a prepared pick by name
    executor.commit_verified(seats[1], 0).expect("committed");
    executor.commit_verified(seats[0], 0).expect("committed");
    assert_eq!(executor.prepare_verify_batch(&runs).expect("a pass"), 2);
    let refusal = executor
        .verify_run(&runs[0])
        .expect_err("a pick read as rows");
    assert!(
        refusal.to_string().contains("device picks"),
        "refused for another reason: {refusal}"
    );
    fixture.shutdown();
}

/// **A marked seat that drafted nothing is answered with its pick beside a seat that drafts**, and its ordinary step takes
/// the pick: a backend whose prediction head drafts for many seats in one pass knows a seat's next token only from a pick.
///
/// **Mutation caught.** Flag only runs of two or more tokens: the step is answered a row.
#[test]
fn a_marked_seats_run_of_one_is_answered_with_its_pick() {
    use crate::execute::{DecodedRow, DraftRun};
    use tenta_device::plugin::repr::GreedyPickRepr;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(8);
    let seats = two_prompted_seats(&mut executor);
    let mut runs = greedy_verify_runs(seats);
    runs[0] = DraftRun {
        slot: seats[0],
        position: 2,
        tokens: vec![21],
    };
    executor.select_verify_picks(seats[0], true);
    assert_eq!(executor.prepare_verify_batch(&runs).expect("a pass"), 2);
    assert!(executor.holds_prepared_pick(seats[0]));
    let want = GreedyPickRepr::of_row(&expected_row(8, 0, 21, 2));
    match executor.decode_greedy(seats[0], 21, 2).expect("the step") {
        DecodedRow::Pick(pick) => assert_eq!(
            (pick.token, pick.candidates, pick.value.to_bits()),
            (want.token, want.candidates, want.value)
        ),
        _ => panic!("a marked run of one was answered another way"),
    }
    let drafted = executor.verify_run_greedy(&runs[1]).expect("held rows");
    assert!(drafted.iter().all(|row| matches!(row, DecodedRow::Row(_))));
    // the seat stands behind its one row and goes on
    executor
        .decode(seats[0], 22, 3)
        .expect("the seat's next step");
    fixture.shutdown();
}

/// **A backend that does not declare greedy-verify answers a marked seat's run its rows and the executor remembers it**
/// (rows path unchanged, nothing moved).
#[test]
fn a_backend_without_greedy_verify_answers_a_marked_run_its_rows() {
    use crate::execute::DecodedRow;
    use tenta_device::plugin::api::{GreedyRowsApi, OptionalApiTable};
    let mut tables = conforming_tables();
    tables.greedy_rows = OptionalApiTable::absent(GreedyRowsApi::empty());
    let (mut fixture, mut executor, _binding, port, workspace) =
        create_model_bound_parts_with_tables(8, Behaviour::conforming(), tables, &|_| {});
    let seats = two_prompted_seats(&mut executor);
    let runs = greedy_verify_runs(seats);
    executor.select_verify_picks(seats[0], true);
    assert_eq!(executor.prepare_verify_batch(&runs).expect("a pass"), 2);
    let rows = executor.verify_run_greedy(&runs[0]).expect("held rows");
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|row| matches!(row, DecodedRow::Row(_))));
    assert_eq!(executor.verify_greedy_discovery(), Some(false));
    std::mem::forget((port, workspace));
    fixture.shutdown();
}

/// **A backend that answers `verify_greedy` wrongly is refused by name**: a record the host cannot admit and a count that
/// is not the call's rows each refuse the whole call, and no row is held.
#[test]
fn a_hostile_verify_greedy_answer_is_refused() {
    for break_it in [
        (|behaviour: &mut Behaviour| behaviour.greedy_answers_a_broken_record = true)
            as fn(&mut Behaviour),
        |behaviour: &mut Behaviour| behaviour.greedy_answers_one_short = true,
    ] {
        let mut behaviour = Behaviour::conforming();
        break_it(&mut behaviour);
        let (mut fixture, mut executor, _binding, port, workspace) =
            create_model_bound_parts_with(8, behaviour, &|_| {});
        let seats = two_prompted_seats(&mut executor);
        let runs = greedy_verify_runs(seats);
        executor.select_verify_picks(seats[0], true);
        let refusal = executor
            .verify_run_greedy(&runs[0])
            .expect_err("a hostile answer is refused");
        let text = refusal.to_string();
        assert!(
            text.contains("verify") || text.contains("pick"),
            "refused for another reason: {text}"
        );
        std::mem::forget((port, workspace));
        fixture.shutdown();
    }
}

// ---- the ticketed plain round, collected lazily (ADR-0064 §6, step 1) -------------------------

/// A client that takes `after` fragments and then closes its connection.
struct LeavesAfterFragments {
    after: usize,
    sent: usize,
}

impl tenta_request_runtime::dispatch::OutputTransport for LeavesAfterFragments {
    fn send(
        &mut self,
        _delivery: &tenta_request_runtime::dispatch::Delivery,
    ) -> tenta_request_runtime::dispatch::DeliveryOutcome {
        self.sent += 1;
        tenta_request_runtime::dispatch::DeliveryOutcome::Delivered
    }

    fn peer_gone(&mut self) -> bool {
        self.sent >= self.after
    }
}

/// What one run of [`ticketed_round_run`] answered and what its executor told.
#[derive(Debug)]
struct TicketedRun {
    /// Every answered request, by request id: its committed tokens.
    answers: Vec<(u64, Vec<u32>)>,
    /// Every request that ended refused, by request id.
    failed: Vec<u64>,
    /// The refusals of batched offers the executor told, in order.
    refused_offers: Vec<String>,
    /// How many batched rounds the executor held rows of.
    batches: usize,
    /// How many step tickets of more than one step the fixture accepted.
    tickets: usize,
    /// Requests swapped out and brought back.
    swaps: (u64, u64),
}

/// How [`ticketed_round_run`] runs: the seats, the road, the leaving clients and the fixture.
struct TicketedCell<'a> {
    seats: u32,
    ticketed: bool,
    /// Seats whose client closes its connection after two fragments (a `peer_gone` cancel).
    leaving: &'a [u32],
    /// Whether the selection reads only the row's argmax, so the device's pick road (group 33)
    /// answers the batch; otherwise it suppresses a token and reads whole rows.
    argmax: bool,
    /// The status every batched step ticket fails with, or none.
    failing: Option<Status>,
}

/// **Runs greedy requests to the end through the concurrent driver** over the bound adapter
/// executor and the conforming fixture, as `cell` says.
fn ticketed_round_run(cell: &TicketedCell<'_>) -> TicketedRun {
    let vocab = 16_u32;
    let refused = Rc::new(RefCell::new(Vec::new()));
    let batches = Rc::new(std::cell::Cell::new(0_usize));
    let (mut fixture, mut executor, _binding, port, workspace) = {
        let refused = Rc::clone(&refused);
        let batches = Rc::clone(&batches);
        create_model_bound_parts_seated(
            vocab,
            Behaviour::conforming(),
            conforming_tables(),
            cell.seats,
            &move |options| {
                let refused = Rc::clone(&refused);
                let batches = Rc::clone(&batches);
                options.observer =
                    Some(Rc::new(
                        move |event: &crate::execute::ExecutorEvent| match event {
                            crate::execute::ExecutorEvent::BatchedOfferRefused {
                                error, ..
                            } => {
                                refused.borrow_mut().push(error.clone());
                            }
                            crate::execute::ExecutorEvent::BatchedDecodeDispatched { .. } => {
                                batches.set(batches.get() + 1);
                            }
                            _ => {}
                        },
                    ));
            },
        )
    };
    std::mem::forget((port, workspace));
    fixture::fail_batched_async_tickets_with(cell.failing);
    executor.set_async_steps(cell.ticketed);
    let concrete = Rc::new(RefCell::new(executor));
    let shared: SharedExecutor = Rc::clone(&concrete) as SharedExecutor;
    let quota = crate::quota::TenantQuota::of(
        1_024,
        60,
        cell.seats,
        1 << 20,
        crate::fixture::AUTHORIZATION_HORIZON_SECONDS,
    )
    .expect("a quota for every seat");
    let suppress = (!cell.argmax).then_some(vocab - 1);
    let mut driver =
        crate::tests::BatchingDriver::over_with(shared, quota, suppress).expect("a driver");
    for seat in 0..cell.seats {
        if cell.leaving.contains(&seat) {
            driver
                .seat_generation_over(Box::new(LeavesAfterFragments { after: 2, sent: 0 }))
                .expect("a leaving request is seated");
        } else {
            driver.seat_generation().expect("a request is seated");
        }
    }
    driver.run().expect("every request runs to its end");
    let mut answers: Vec<(u64, Vec<u32>)> = driver
        .serving
        .take_answers()
        .into_iter()
        .map(|answer| (answer.request().get(), answer.committed_tokens().to_vec()))
        .collect();
    answers.sort();
    let mut failed: Vec<u64> = driver
        .serving
        .take_failures()
        .into_iter()
        .map(|(request, _)| request.get())
        .collect();
    failed.sort_unstable();
    let counts = driver.serving.preemption_counts();
    drop(driver);
    drop(concrete);
    let tickets = fixture::batched_async_tickets();
    fixture.shutdown();
    let refused_offers = refused.borrow().clone();
    TicketedRun {
        answers,
        failed,
        refused_offers,
        batches: batches.get(),
        tickets,
        swaps: (counts.preempted, counts.resumed),
    }
}

/// The synchronous and the ticketed run of one cell, `failing` on the ticketed one alone.
fn both_roads(
    seats: u32,
    leaving: &[u32],
    argmax: bool,
    failing: Option<Status>,
) -> (TicketedRun, TicketedRun) {
    let synchronous = ticketed_round_run(&TicketedCell {
        seats,
        ticketed: false,
        leaving,
        argmax,
        failing: None,
    });
    let ticketed = ticketed_round_run(&TicketedCell {
        seats,
        ticketed: true,
        leaving,
        argmax,
        failing,
    });
    (synchronous, ticketed)
}

/// **A ticketed plain round answers every request exactly as the synchronous round does**
/// (ADR-0064 §6, step 1): 1, 8 and 32 seats, every answer's tokens equal, the same number of
/// batched rounds held, and no word refused — no batched offer refused at all, so no word met a
/// seat with a live ticket (`BUSY`) or found its round's rows missing. Every batched round went
/// through a ticket; with the device's pick road (group 33) the batch stays synchronous.
///
/// **Mutation.** Drop the `absorb_in_flight` call from `decode_step`: the claim finds no row, steps
/// the seat again on its own and the answers differ. (The settles other words make are
/// [`words_on_a_seat_of_a_ticketed_round_collect_it_first`]'s.)
#[test]
fn a_ticketed_plain_round_answers_as_the_synchronous_round_does() {
    for seats in [1_u32, 8, 32] {
        let (synchronous, ticketed) = both_roads(seats, &[], false, None);
        assert_eq!(
            ticketed.answers.len(),
            seats as usize,
            "{seats} seats: every request answered"
        );
        assert!(
            ticketed
                .answers
                .iter()
                .all(|(_, tokens)| !tokens.is_empty()),
            "{seats} seats: a request answered nothing: {:?}",
            ticketed.answers
        );
        assert_eq!(
            ticketed.answers, synchronous.answers,
            "{seats} seats: the ticketed round answered differently"
        );
        assert!(ticketed.failed.is_empty(), "{seats} seats: {ticketed:?}");
        assert!(
            ticketed.refused_offers.is_empty() && synchronous.refused_offers.is_empty(),
            "{seats} seats: a batched offer was refused: {:?} / {:?}",
            ticketed.refused_offers,
            synchronous.refused_offers
        );
        assert_eq!(
            ticketed.batches, synchronous.batches,
            "{seats} seats: the two roads held a different number of batched rounds"
        );
        assert_eq!(synchronous.tickets, 0, "the synchronous road took a ticket");
        assert_eq!(ticketed.swaps, synchronous.swaps);
        assert_eq!(
            ticketed.tickets, ticketed.batches,
            "{seats} seats: a batched round did not go through a ticket"
        );
        if seats > 1 {
            assert!(
                ticketed.batches > 0,
                "{seats} seats: no batched round ran, so this says nothing"
            );
        }
    }
    // The device's pick road stays synchronous, and answers the same.
    let (synchronous, ticketed) = both_roads(8, &[], true, None);
    assert_eq!(ticketed.answers, synchronous.answers);
    assert_eq!(ticketed.tickets, 0, "a pick batch went through a ticket");
    assert!(ticketed.refused_offers.is_empty(), "{ticketed:?}");
}

/// **A client that leaves while its seat is in a ticketed round is cancelled as in the
/// synchronous loop** (`peer_gone`): its release collects the round first, its blocks go back,
/// and every other request answers exactly what the synchronous run answers.
///
/// The driver cancels at the start of a turn, after the round's first claim took it in; a release
/// that meets the round still in flight is [`words_on_a_seat_of_a_ticketed_round_collect_it_first`].
#[test]
fn a_client_leaving_during_a_ticketed_round_is_cancelled_as_in_the_synchronous_loop() {
    for (seats, leaving) in [(8_u32, vec![2_u32, 5]), (32, vec![0, 7, 19, 31])] {
        let (synchronous, ticketed) = both_roads(seats, &leaving, false, None);
        assert_eq!(
            ticketed.failed.len(),
            leaving.len(),
            "{seats} seats: the leaving clients were cancelled: {ticketed:?}"
        );
        assert_eq!(ticketed.failed, synchronous.failed);
        assert_eq!(
            ticketed.answers, synchronous.answers,
            "{seats} seats: a request beside a cancelled one answered differently"
        );
        assert_eq!(ticketed.batches, synchronous.batches);
        assert!(ticketed.tickets > 0, "{seats} seats: no round was ticketed");
        assert!(
            ticketed.refused_offers.is_empty(),
            "{seats} seats: {:?}",
            ticketed.refused_offers
        );
    }
}

/// **A batched ticket that fails at its collect is "nothing prepared"**: each seat of the round
/// steps on its own, as after a refused synchronous batch, and every answer is the synchronous
/// run's. The refusal is told as a refused batched offer and is never the error of the word whose
/// settle met it, and no refusal is a `BUSY`.
///
/// **Mutation.** Propagate the collect's refusal out of `absorb_in_flight` into the claim: the
/// seats' requests fail and this fails.
#[test]
fn a_failed_ticket_leaves_nothing_prepared_and_each_seat_steps_on_its_own() {
    let (synchronous, ticketed) = both_roads(8, &[], false, Some(Status::CANCELLED));
    assert_eq!(ticketed.answers, synchronous.answers);
    assert!(ticketed.failed.is_empty(), "{ticketed:?}");
    assert!(ticketed.tickets > 0, "no batched ticket was taken");
    assert_eq!(
        ticketed.refused_offers.len(),
        ticketed.tickets,
        "every failed ticket is told once"
    );
    assert!(
        ticketed
            .refused_offers
            .iter()
            .all(|error| !error.contains("BUSY")),
        "{:?}",
        ticketed.refused_offers
    );
    assert_eq!(ticketed.batches, 0, "a failed ticket held rows");
}

/// **Every other word on a seat of a ticketed round collects the round first**, so none meets a
/// live ticket: a figure read (`held_blocks`, through `flush_commits`) collects it, and a release
/// takes its rows in before it drops the released seat's, so the next request on that slot naming
/// the same step is stepped afresh while the other seat is handed its row with no dispatch.
///
/// **Mutation.** Drop the `settle_in_flight` call from `flush_commits`: the ticket is still live
/// after the read. Drop the `absorb_in_flight` call from `release_seat`: the released seat's row is
/// held after the release and handed to the next request on the slot without a step.
#[test]
fn words_on_a_seat_of_a_ticketed_round_collect_it_first() {
    let vocab = 8_u32;
    let (mut fixture, mut executor, _binding) = create_model_bound_executor(vocab);
    executor.set_async_steps(true);
    let slot = RequestSlotId::new(0);
    let other = RequestSlotId::new(1);
    let round = [
        crate::execute::BatchedStep {
            slot,
            token: 11,
            position: 5,
        },
        crate::execute::BatchedStep {
            slot: other,
            token: 22,
            position: 9,
        },
    ];
    assert_eq!(executor.decode_batched(&round).expect("a round"), 2);
    assert_eq!(
        fixture::batched_async_tickets(),
        1,
        "the round took a ticket"
    );
    assert_eq!(fixture::live_async_tickets(), 1, "the round is in flight");
    let _ = executor.held_blocks(other);
    assert_eq!(
        fixture::live_async_tickets(),
        0,
        "a figure read met the round's live ticket"
    );
    executor.release_seat(slot).expect("the seat is released");
    let before = fixture::batched_steps().len();
    let answered = executor.decode(slot, 11, 5).expect("an ordinary step");
    assert_eq!(
        fixture::batched_steps().len(),
        before + 1,
        "a released seat's row from the ticketed round was handed to the next request"
    );
    assert_eq!(bits_of(&answered), bits_of(&expected_row(vocab, 0, 11, 5)));
    let before = fixture::batched_steps().len();
    let held = executor.decode(other, 22, 9).expect("the held row");
    assert_eq!(
        fixture::batched_steps().len(),
        before,
        "the other seat's row was stepped again"
    );
    assert_eq!(bits_of(&held), bits_of(&expected_row(vocab, 1, 22, 9)));
    fixture.shutdown();
}

/// ABI 44 chained greedy steps on seats that cannot rewind: the host adopts the step in flight.
mod chained_non_rewinding;

/// ABI 44 chained greedy steps of a model whose steps read side rows (ABI 78): every call given its tokens.
mod chained_side_rows;

/// ABI 49 group 43 seat images through the adapter: export, import, a miss and a dry pool.
mod seat_images;

/// The round clock restarts where a request is seated after the loop had no live seat.
mod round_clock;

/// **A capped draw is the device's where its picks apply the cap, and the host's from the row where they do not**
/// (ABI 71, `sampled-soft-cap`; ADR-0016 amendment of 2026-12-02, decision 8): over a fixture that declares the
/// predicate, a seat drawing under a soft-cap is answered the device's sampled pick, `SampledPickRepr::of_row` of the
/// row under the capped parameters; over one that declares it absent (and refuses a capped record), the same seat is
/// answered its row, which the request's program draws from by the same definition, and nothing is refused. The two
/// roads answer the same tokens, and the cap moves some of them.
///
/// **Mutation caught.** Handing a capped draw to a device that declares no cap refuses the step; dropping the cap from
/// the device draw's record (`device_draw_params`) moves the device road's picks off `of_row` of the capped parameters.
#[test]
fn a_capped_draw_is_the_devices_where_its_picks_cap_and_the_hosts_from_the_row_elsewhere() {
    use crate::execute::{DecodedRow, SampledSeat};
    use tenta_device::plugin::repr::SampledPickRepr;
    use tenta_request_runtime::sample::DeviceDraw;
    let vocab = 16_u32;
    let slot = RequestSlotId::new(0);
    let drawing_of = |seed: u64| SampledSeat {
        draw: DeviceDraw {
            temperature: 1.0,
            top_p: 0.9,
            top_k: 0,
            soft_cap: 0.5,
            seed,
        },
        offset: 2,
    };
    // the expectation's parameters name the cap themselves, so a road that drops it cannot move them
    let capped_of =
        |drawing: SampledSeat, position: u64| tenta_device::plugin::repr::SamplingParamsRepr {
            soft_cap: 0.5,
            ..drawing.params(position)
        };
    // the fixture's rows are arbitrary bytes, some of them a NaN or an infinity (a row with no token): the walk takes
    // a seed and a start whose capped draws meet finite rows only, so no one seed's luck holds the test
    let walk = |drawing: SampledSeat, start: u32| -> Option<Vec<u32>> {
        let mut token = start;
        let mut tokens = Vec::new();
        for position in 0..24_u64 {
            let row = expected_row(vocab, slot.get(), token, position);
            if !row.iter().all(|value| value.is_finite()) {
                return None;
            }
            token = SampledPickRepr::of_row(&row, &capped_of(drawing, position)).token;
            tokens.push(token);
        }
        Some(tokens)
    };
    let (drawing, start) = (23..23 + 256_u64)
        .flat_map(|seed| (0..vocab).map(move |start| (seed, start)))
        .map(|(seed, start)| (drawing_of(seed), start))
        .find(|(drawing, start)| walk(*drawing, *start).is_some())
        .expect("a seed and a start whose walk meets finite rows");
    let capped = |position: u64| capped_of(drawing, position);
    let mut roads: Vec<Vec<u32>> = Vec::new();
    let mut moved = 0;
    for absent in [false, true] {
        let mut behaviour = Behaviour::conforming();
        behaviour.soft_cap_absent = absent;
        let (mut fixture, mut executor, _binding, port, workspace) =
            create_model_bound_parts_seated(vocab, behaviour, conforming_tables(), 4, &|_| {});
        executor.reserve_seat(slot, 64).expect("seat reserved");
        executor.select_sampled_picks(slot, Some(drawing));
        let mut tokens = Vec::new();
        let mut token = start;
        for position in 0..24_u64 {
            let row = expected_row(vocab, slot.get(), token, position);
            let want = SampledPickRepr::of_row(&row, &capped(position));
            let plain = SampledPickRepr::of_row(
                &row,
                &tenta_device::plugin::repr::SamplingParamsRepr {
                    soft_cap: 0.0,
                    ..drawing.params(position)
                },
            );
            let answered = executor
                .decode_sampled(slot, token, position)
                .expect("a capped step is never refused");
            let drawn = match (absent, answered) {
                (false, DecodedRow::Sampled(pick)) => pick.token,
                (true, DecodedRow::Row(values)) => {
                    assert_eq!(values, row, "position {position}: the row crossed as it is");
                    crate::sampling::device_definition_pick(
                        &values,
                        drawing.draw,
                        position.wrapping_add(drawing.offset),
                    )
                    .token
                }
                (absent, other) => panic!("declared absent {absent}: answered {other:?}"),
            };
            assert_eq!(drawn, want.token, "absent {absent}, position {position}");
            if want.token != plain.token {
                moved += 1;
            }
            tokens.push(drawn);
            token = drawn;
        }
        roads.push(tokens);
        std::mem::forget((port, workspace));
        fixture.shutdown();
    }
    assert_eq!(
        roads[0], roads[1],
        "both roads draw the capped row's tokens"
    );
    assert_eq!(Some(roads[0].clone()), walk(drawing, start));
    assert!(moved > 0, "the cap moved no pick");
}

/// An executor's rounds on a clock of the test's own: each opens where the one before it ended.
struct RoundClock {
    executor: AdapterModelStepExecutor,
    now: Instant,
    seats: usize,
}

impl RoundClock {
    /// `count` rounds of `rows` rows, `milliseconds` each; a round of more rows than seats verifies.
    fn run(&mut self, count: usize, rows: usize, milliseconds: u64) {
        for _ in 0..count {
            self.executor
                .record_cost(rows > self.seats, self.seats, rows, self.now);
            self.now += Duration::from_millis(milliseconds);
        }
    }

    /// A chained round of `milliseconds` in which the answers of steps of `landed` seats each were taken.
    fn run_chained(&mut self, milliseconds: u64, landed: &[usize]) {
        self.executor.chain_the_next_dispatch();
        for seats in landed {
            self.executor.a_step_landed(self.now, *seats);
        }
        self.run(1, self.seats, milliseconds);
    }

    /// The drafted tokens a round of the seats would take now, each seat keeping four drafts in five.
    fn drafts(&mut self) -> usize {
        // (the round last opened is priced when the next one opens)
        self.executor
            .record_cost(false, self.seats, self.seats, self.now);
        self.executor.restart_round_clock();
        if self.seats == 1 {
            return crate::execute::adaptive_draft_length(
                15,
                Some((8.0, 2.0)),
                self.executor.verify_row_cost(1),
                self.executor.verify_fixed_cost(1),
                (1, 0),
                false,
            );
        }
        let prices = self.executor.round_prices(self.seats);
        prices.map_or(0, |prices| {
            crate::execute::round_draft_lengths(
                &vec![0.8; self.seats],
                15,
                64,
                &prices,
                (true, 0),
                1.0,
            )
            .iter()
            .sum()
        })
    }
}

/// **The plain steps around copies pay for the turn, not the plain price** (2026-12-26, Gemma 4 12B on one R9700): eight seats step
/// plain in 17 ms on the chain; the step before a round of copies waits for the one the chain ran ahead (34 ms) and the one behind
/// opens it anew (27 ms). The turn costs 27 ms, one step before it was measured, a share a round where four rounds follow one turn,
/// and nothing behind another round of copies. A seat that cannot rewind keeps the step ahead.
///
/// **Mutations caught:** either plain step left out; the step before the copies counted in the plain price; the turn charged behind
/// another round of copies, or whole to each of several; a kept step charged; no guess before the first turn.
#[test]
fn the_plain_steps_around_copies_pay_for_the_turn() {
    // (a step before the copies of 24 ms is near enough to a step behind another to be taken for one)
    let turns = [
        (true, 1, 34, 27.0),
        (true, 4, 34, 6.75),
        (false, 1, 34, 10.0),
        (true, 1, 24, 17.0),
    ];
    for (rewinds, streak, before, turn) in turns {
        let (mut fixture, mut executor, _execution) = create_conforming_executor(16);
        executor.set_rewinds(rewinds);
        let mut rounds = RoundClock {
            executor,
            now: Instant::now(),
            seats: 8,
        };
        let turn_of = |rounds: &RoundClock| rounds.executor.copy_turn_seconds(8) * 1e3;
        let mut position = 0;
        rounds.run(6, 8, 17);
        // (a seat that cannot rewind keeps the step ahead: its round holds two)
        let landed: &[usize] = if rewinds { &[8] } else { &[8, 8] };
        rounds.run_chained(before, landed);
        let guessed = if rewinds { 17.0 } else { 0.0 };
        assert!((turn_of(&rounds) - guessed).abs() < 1e-6);
        for _ in 0..12 {
            for _ in 0..streak {
                position += 1;
                rounds
                    .executor
                    .verifies_copy(RequestSlotId::new(0), position, 7);
                rounds.run(1, 15, 40);
                assert!(turn_of(&rounds).abs() < 1e-6, "behind copies");
            }
            rounds.run(1, 8, 27);
            rounds.run(4, 8, 17);
            rounds.run_chained(before, landed);
        }
        let measured = turn_of(&rounds);
        assert!((measured - turn).abs() < turn * 0.12, "{measured} {turn}");
        let prices = rounds.executor.copy_prices(8).expect("a plain step");
        assert!((prices.plain - 0.017).abs() < 1e-6, "{}", prices.plain);
        assert!((prices.verify[0].seconds - 0.04).abs() < 1e-6);
        fixture.shutdown();
    }
}

/// **A plain price is one step's, not one dispatch's** (2026-12-27, NemoChonk Nano on one GB10): sixteen seats step plain in 60 ms.
/// Where the chain ends, a round waits for the step queued behind its own (120 ms for two), and the next dispatch is answered
/// from that one in 1 ms and runs none. A seat fresh from its prompt that steps beside the fifteen on the chain makes one step
/// with them, and one that steps while the fifteen are answered from the step before leaves its time to the next round.
///
/// **Mutations caught:** a dispatch taken for a step (the price falls to 1 ms or rises to 120); the time or the seats of an
/// answered round dropped; two tickets of one round's seats taken for two steps.
#[test]
fn a_plain_price_is_one_steps_and_not_one_dispatchs() {
    let (mut fixture, executor, _execution) = create_conforming_executor(16);
    let mut rounds = RoundClock {
        executor,
        now: Instant::now(),
        seats: 16,
    };
    let priced = |rounds: &RoundClock| {
        let price = rounds.executor.copy_prices(16).expect("a plain step").plain;
        price * 1e3
    };
    for _ in 0..4 {
        rounds.run_chained(60, &[16]);
    }
    for turn in 0..40 {
        for (milliseconds, landed) in [
            (120, &[16, 16][..]),
            (1, &[]),
            (59, &[16]),
            (60, &[1, 15]),
            (120, &[16, 16]),
            (9, &[1]),
            (51, &[16]),
            (60, &[16]),
        ] {
            rounds.run_chained(milliseconds, landed);
            let price = priced(&rounds);
            assert!((price - 60.0).abs() < 1.5, "turn {turn}: {price}");
        }
    }
    fixture.shutdown();
}

/// **Copies whose seats draw have a price of their own** (2026-12-26, Gemma 4 12B on one R9700): rounds of 25 ms where every seat
/// takes the likeliest token say nothing of the 186 ms one takes where a seat draws, and that one says nothing of them.
///
/// **Mutations caught:** one price for both; a round booked by the seats of the round planned behind it.
#[test]
fn copies_whose_seats_draw_have_a_price_of_their_own() {
    let (mut fixture, executor, _execution) = create_conforming_executor(16);
    let mut rounds = RoundClock {
        executor,
        now: Instant::now(),
        seats: 8,
    };
    let seats: Vec<RequestSlotId> = (0..8).map(RequestSlotId::new).collect();
    let mut position = 0;
    let mut copies = |rounds: &mut RoundClock, draws: bool, milliseconds: u64| {
        for slot in &seats {
            rounds.executor.select_row_argmax(*slot, !draws);
        }
        rounds.executor.plans_round_of(&seats);
        position += 1;
        rounds.executor.verifies_copy(seats[0], position, 7);
        rounds.run(1, 15, milliseconds);
        let prices = rounds.executor.copy_prices(8).expect("a plain step");
        prices.verify[0].seconds * 1e3
    };
    rounds.run(6, 8, 17);
    for _ in 0..12 {
        copies(&mut rounds, false, 25);
    }
    // (a round is priced when the one behind it opens)
    let guess = copies(&mut rounds, true, 186);
    assert!((guess - 17.0 * 1.15).abs() < 1e-6, "{guess}");
    let drawn = copies(&mut rounds, true, 186);
    assert!((drawn - 186.0).abs() < 1e-6, "{drawn}");
    let taken = copies(&mut rounds, false, 25);
    assert!((taken - 25.0).abs() < 1e-6, "{taken}");
    fixture.shutdown();
}

/// **A copied row is guessed at what a seat adds to the measured plain steps where that is more than its share**: four seats step in
/// 10 ms and eight in 18, so a row is 2 ms and not 0.79 (2026-12-26, one GB10: 32 seats in 101 ms, eight in 46, and rounds of
/// copies at 157 to 247 where the share said 125 to 145). Steps that take the same at both leave the share.
///
/// **Mutations caught:** the share alone; the step of more than half as many seats taken for the narrow one.
#[test]
fn a_copied_row_is_guessed_by_what_a_seat_adds_to_the_plain_step() {
    for (narrow, wide, row) in [(10, 18, 2.0), (17, 17, 17.0 * 0.35 / 8.0)] {
        let (mut fixture, executor, _execution) = create_conforming_executor(16);
        let mut rounds = RoundClock {
            executor,
            now: Instant::now(),
            seats: 4,
        };
        rounds.run(6, 4, narrow);
        rounds.seats = 7;
        rounds.run(6, 7, wide);
        rounds.seats = 8;
        rounds.run(6, 8, wide);
        rounds.run(1, 8, wide);
        let prices = rounds.executor.copy_prices(8).expect("a plain step");
        let slope = prices.verify[0].slope.expect("a guess") * 1e3;
        assert!((slope - row).abs() < 0.05, "{slope} {row}");
        fixture.shutdown();
    }
}

/// **A crowd that ends one by one pays a dear round of copies once, not once at each number of seats** (2026-12-26, Gemma 4 12B on
/// one R9700, T = 0.7: a round took 186 ms where the guess was 25). Seven seats are priced from what eight measured, in proportion
/// to their own plain step; the price is asked again after the usual wait; greedy rounds and a seat alone borrow nothing.
///
/// **Mutations caught:** nothing borrowed; the price borrowed by greedy rounds or by a seat alone; the steps passed over never
/// counted; a kind due to be asked again priced from its neighbour.
#[test]
fn a_number_of_seats_never_measured_borrows_the_nearest_price_of_copies() {
    let (mut fixture, executor, _execution) = create_conforming_executor(16);
    let mut rounds = RoundClock {
        executor,
        now: Instant::now(),
        seats: 8,
    };
    let slots: Vec<RequestSlotId> = (0..8).map(RequestSlotId::new).collect();
    let price = |rounds: &mut RoundClock, seats: usize, draws: bool| {
        for slot in &slots {
            rounds.executor.select_row_argmax(*slot, !draws);
        }
        rounds.executor.plans_round_of(&slots[..seats]);
        let prices = rounds.executor.copy_prices(seats).expect("a plain step");
        prices.verify_seconds(7, 1).expect("a price") * 1e3
    };
    for seats in [1, 7, 8] {
        rounds.seats = seats;
        rounds.run(6, seats, 17);
    }
    let guess = price(&mut rounds, 7, true);
    let alone = price(&mut rounds, 1, true);
    assert!(guess < 30.0, "{guess}");
    let greedy = price(&mut rounds, 7, false);
    let _drawn = price(&mut rounds, 8, true);
    rounds.executor.verifies_copy(RequestSlotId::new(0), 1, 7);
    rounds.run(1, 15, 186);
    rounds.run(1, 8, 17);
    assert!((price(&mut rounds, 7, true) - 186.0).abs() < 8.0);
    assert!((price(&mut rounds, 7, false) - greedy).abs() < 1e-6);
    assert!((price(&mut rounds, 1, true) - alone).abs() < 1e-6);
    // (the wait of a dear price runs at any number of seats that borrows it)
    let _drawn = price(&mut rounds, 7, true);
    for _ in 0..32 {
        rounds.executor.passed_copies_over(7);
    }
    assert!((price(&mut rounds, 7, true) - guess).abs() < 1e-6);
    fixture.shutdown();
}

/// **A round of copies that has answered prices the one chosen behind it** (2026-12-26, Gemma 4 12B on one R9700, T = 0.7: a round
/// is recorded only when the next opens, so each dear first one was run twice, 179 and 181 ms). A round still out prices nothing;
/// recorded, it is not counted again; and what it took over the guess is the copied rows' as well.
///
/// **Mutations caught:** the round in hand left out, or read before it answered; the slope of the guess kept as it was.
#[test]
fn a_round_of_copies_in_hand_prices_the_next() {
    let (mut fixture, executor, _execution) = create_conforming_executor(16);
    let mut rounds = RoundClock {
        executor,
        now: Instant::now() - Duration::from_millis(6 * 17 + 186),
        seats: 8,
    };
    let price = |rounds: &RoundClock, copied: usize| {
        let prices = rounds.executor.copy_prices(8).expect("a plain step");
        prices.verify_seconds(copied, 1).expect("a price") * 1e3
    };
    rounds.run(6, 8, 17);
    let (few, many) = (price(&rounds, 7), price(&rounds, 56));
    rounds.executor.verifies_copy(RequestSlotId::new(0), 1, 7);
    rounds.run(1, 15, 186);
    assert!((price(&rounds, 7) - few).abs() < 1e-6, "still out");
    rounds.executor.answers_the_round(15);
    // (the test's own time since is in the round, as a host's is)
    let seen = price(&rounds, 7);
    assert!(seen >= 185.9, "{seen}");
    let grown = price(&rounds, 56) / seen;
    assert!((grown - many / few).abs() < 0.05, "{grown}");
    rounds.run(1, 8, 17);
    assert!((price(&rounds, 7) - 186.0).abs() < 1e-3);
    fixture.shutdown();
}

/// **Rounds that alternate with copies do not raise the plain price of a request alone**: a steady 15 ms, then single plain steps of
/// 29 ms, each behind a round that verified.
///
/// **Mutation.** Do not note the kind of the round before: the price climbs to 24 ms.
#[test]
fn a_single_plain_step_between_drafts_leaves_the_plain_price() {
    let (mut fixture, executor, _execution) = create_conforming_executor(16);
    let mut rounds = RoundClock {
        executor,
        now: Instant::now(),
        seats: 1,
    };
    rounds.run(12, 1, 15);
    for _ in 0..20 {
        rounds.run(2, 3, 21);
        rounds.run(1, 1, 29);
    }
    rounds.run(1, 3, 21);
    let prices = rounds
        .executor
        .copy_prices(1)
        .expect("a measured plain step");
    assert!((0.0149..0.0152).contains(&prices.plain), "{}", prices.plain);
    fixture.shutdown();
}

/// **One plain round that opened the chain does not open the drafts of a crowd** (2026-12-26): six seats of Qwen4-35B-A3B on one
/// RTX 3090, plain steps of 13 ms in a run and one of 41 behind the prompts, verify rounds of 31 that then ran for seconds.
/// Where nothing else was measured near, the gate steps plain once more, and a refresh is two plain rounds.
///
/// **Mutations caught:** the round of 41 ms recorded beside followed ones; its own count read before a followed count near it; the
/// price it left not called stale; a broken chain counted, or a dearer load never; a refresh over after its first round; a refresh that never ends while seats come and go.
#[test]
fn a_plain_round_that_opened_the_chain_prices_no_crowd() {
    let (mut fixture, executor, _execution) = create_conforming_executor(16);
    let mut rounds = RoundClock {
        executor,
        now: Instant::now(),
        seats: 6,
    };
    let plain = |rounds: &RoundClock, seats| {
        let prices = rounds.executor.copy_prices(seats);
        (prices.expect("a plain step").plain * 1e3).round() as u64
    };
    // a server whose first plain round stood behind the prompts: the price is asked for again at once
    rounds.run(1, 6, 41);
    assert!(rounds.executor.plain_price_stale(6), "it is open");
    rounds.run(1, 15, 31);
    assert_eq!(plain(&rounds, 6), 41, "all that is known");
    rounds.run(8, 15, 31);
    assert!(rounds.executor.plain_price_stale(6));
    rounds.run(1, 6, 41);
    assert!(rounds.executor.plain_price_stale(6), "the first of two");
    rounds.run(1, 6, 13);
    assert!(!rounds.executor.plain_price_stale(6), "the second is open");
    rounds.run(1, 15, 31);
    assert_eq!(plain(&rounds, 6), 13);

    // dear single rounds change nothing, here or at the count beside it
    for _ in 0..5 {
        rounds.run(3, 15, 31);
        rounds.run(1, 6, 30);
    }
    rounds.seats = 7;
    rounds.run(1, 7, 30);
    rounds.run(3, 16, 31);
    assert_eq!((plain(&rounds, 6), plain(&rounds, 7)), (13, 13));

    // nor does a chain that broke among plain rounds, though a round stands before it; a load that stays dear counts
    rounds.seats = 6;
    rounds.run(1, 6, 30);
    for _ in 0..4 {
        rounds.run(3, 6, 13);
        rounds.run(1, 6, 26);
    }
    rounds.run(1, 6, 13);
    assert_eq!(plain(&rounds, 6), 13);
    // (the third is open)
    rounds.run(3, 6, 26);
    assert_eq!(plain(&rounds, 6), 26, "the cost doubled and stays");
    rounds.run(4, 6, 13);
    assert_eq!(plain(&rounds, 6), 13, "and fell again");
    rounds.seats = 7;

    // a refresh is due after 64 verify rounds, and is two rounds though a seat leaves between them
    // (the last one is open)
    rounds.run(65, 16, 31);
    assert!(rounds.executor.plain_price_stale(7));
    rounds.run(1, 7, 30);
    assert!(rounds.executor.plain_price_stale(7));
    rounds.seats = 6;
    rounds.run(1, 6, 30);
    rounds.run(2, 15, 31);
    assert!(!rounds.executor.plain_price_stale(6));
    assert_eq!(plain(&rounds, 6), 13);
    fixture.shutdown();
}

/// **A single dear plain round neither opens a crowd's drafts nor ends those that pay** (2026-12-26), and the round that opens the
/// chain is followed by another once a number of seats, not each time clients come and go. A price from a run ages both ways: one
/// that is too high is measured after 64 verify rounds, one that is too low by the plain steps it brings.
///
/// **Mutations caught:** the single rounds recorded (six seats draft at 146 tokens a second where plain steps give 461); a known
/// price forgotten when the seats change; a refresh that keeps the old price, or one that never ends while clients come and go;
/// drafting that pays held plain at 1, 4 or 8 seats.
#[test]
fn single_plain_rounds_neither_open_drafts_that_lose_nor_end_those_that_pay() {
    // (seats, rows of a round that drafts, a plain step in a run, a single one, a verify round, whether drafts pay)
    for (seats, rows, plain, single, verify, pays) in [
        (1, 8, 10, 25, 31, true),
        (4, 28, 12, 28, 24, true),
        (8, 40, 20, 45, 48, true),
        (6, 30, 13, 30, 70, false),
        (6, 30, 13, 41, 70, false),
    ] {
        let (mut fixture, executor, _execution) = create_conforming_executor(16);
        let mut rounds = RoundClock {
            executor,
            now: Instant::now(),
            seats,
        };
        rounds.run(6, seats, plain);
        rounds.run(12, rows, verify);
        for _ in 0..8 {
            rounds.run(1, seats, single);
            rounds.run(4, rows, verify);
        }
        assert_eq!(rounds.drafts() > 0, pays, "{seats} seats, {single} ms");
        fixture.shutdown();
    }

    let (mut fixture, executor, _execution) = create_conforming_executor(16);
    let mut rounds = RoundClock {
        executor,
        now: Instant::now(),
        seats: 6,
    };
    rounds.run(2, 6, 13);
    rounds.run(1, 15, 31);
    for seats in [7, 6, 5, 6, 8, 7, 5, 6] {
        rounds.seats = seats;
        rounds.run(2, seats + 9, 31);
        assert!(!rounds.executor.plain_price_stale(seats), "{seats} seats");
    }
    let plain = |rounds: &RoundClock| rounds.executor.copy_prices(6).expect("a price").plain * 1e3;
    // the contexts grew: the low price brings plain steps, and they measure themselves
    rounds.run(20, 6, 19);
    assert!((18.0..19.1).contains(&plain(&rounds)), "{}", plain(&rounds));
    // they are short again: two plain rounds after 64 that verified
    // (the last one is open)
    rounds.run(65, 15, 31);
    assert!(rounds.executor.plain_price_stale(6));
    rounds.run(2, 6, 13);
    rounds.run(1, 15, 31);
    assert!((12.9..14.5).contains(&plain(&rounds)), "{}", plain(&rounds));
    // one plain round alone, at the price known, is no refresh and does not put the next one off
    rounds.run(65, 15, 31);
    rounds.run(1, 6, 13);
    rounds.run(1, 15, 31);
    assert!(rounds.executor.plain_price_stale(6));
    // a client that comes between the two rounds of a refresh does not start it again
    rounds.run(1, 6, 13);
    rounds.seats = 7;
    rounds.run(1, 7, 13);
    rounds.run(1, 16, 31);
    assert!(!rounds.executor.plain_price_stale(7));
    fixture.shutdown();
}

/// **A burst of slow rounds leaves the gate where it was, one seat or eight** (ADR-0062 amendment of 2026-12-26): the times
/// of Qwen4-35B-A3B on one RTX 3090 beside other work, rounds of 200 to 800 ms among those of 45, which left a request alone
/// at 12.7 plain steps a verify round and undrafted for four answers. Slow verify rounds, slow plain steps and both kinds by
/// turns; and rounds that stay dear are followed, and drafted again when they are cheap again.
///
/// **Mutations caught:** the stall recorded (the drafts go to none, or grow), a stall never believed, the price of the dear
/// time averaged into the first cheap rounds, the round gate's own price of eight seats left out of any of it.
#[test]
fn slow_rounds_of_a_loaded_host_leave_the_gate_where_it_was() {
    for (seats, rows, plain, verify) in [(1, 8, 10, 31), (8, 40, 20, 48)] {
        let (mut fixture, executor, _execution) = create_conforming_executor(16);
        let mut rounds = RoundClock {
            executor,
            now: Instant::now(),
            seats,
        };
        rounds.run(12, seats, plain);
        rounds.run(12, rows, verify);
        let before = rounds.drafts();
        assert!(before > 0, "{seats} seats draft at the load's own prices");

        rounds.run(3, rows, verify);
        rounds.run(6, rows, 260);
        assert_eq!(rounds.drafts(), before, "{seats} seats, slow verify rounds");
        rounds.run(6, seats, 260);
        assert_eq!(rounds.drafts(), before, "{seats} seats, slow plain steps");
        for _ in 0..6 {
            rounds.run(2, rows, 400);
            rounds.run(1, rows, verify);
            rounds.run(2, seats, 200);
            rounds.run(1, seats, plain);
        }
        assert_eq!(rounds.drafts(), before, "{seats} seats, both by turns");

        rounds.run(12, rows, 260);
        assert_eq!(rounds.drafts(), 0, "{seats} seats, dear for good");
        rounds.run(3, rows, verify);
        assert_eq!(rounds.drafts(), before, "{seats} seats, cheap again");
        fixture.shutdown();
    }
}

/// **The round that closes a chain is no plain price** (ADR-0062 amendment of 2026-12-26, note of 2026-12-28): thirty seats of
/// NemoChonk Nano on two R9700s step plain in 23 ms; where the chain ends one round takes 2 ms and the next 45. Twice in a row,
/// each right before a check, and as the first round of a new count of seats it leaves the price, and the check of the seats
/// beside, where they were. A load that is that much cheaper is believed at its second round.
///
/// **Mutations caught:** such a round taken at once (the check of 29 seats is priced at ten times its time), one confirmed by
/// the last such round though a check or a step of the load's own ran between them, the counts near a new one not asked, a
/// cheaper load never believed.
#[test]
fn a_round_that_closes_a_chain_prices_no_plain_step() {
    let (mut fixture, executor, _execution) = create_conforming_executor(16);
    let mut rounds = RoundClock {
        executor,
        now: Instant::now(),
        seats: 30,
    };
    let plain = |rounds: &RoundClock, seats: usize| {
        let prices = rounds.executor.copy_prices(seats).expect("a plain step");
        prices.plain * 1e3
    };
    let near = |found: f64, wanted: f64| (found - wanted).abs() < wanted * 0.1;
    rounds.seats = 29;
    rounds.run(6, 29, 22);
    rounds.seats = 30;
    rounds.run(1, 30, 2);
    rounds.run(1, 30, 45);
    assert!(near(plain(&rounds, 30), 22.0), "{}", plain(&rounds, 30));
    rounds.run(6, 30, 23);
    for _ in 0..2 {
        rounds.run(1, 30, 2);
        rounds.run(1, 30, 45);
        rounds.run(1, 30, 23);
        assert!(near(plain(&rounds, 30), 23.0), "{}", plain(&rounds, 30));
    }
    rounds.run(1, 60, 37);
    for _ in 0..3 {
        rounds.run(1, 30, 2);
        rounds.run(3, 60, 37);
        assert!(near(plain(&rounds, 30), 23.0), "{}", plain(&rounds, 30));
        let beside = rounds.executor.round_prices(29).expect("a check's price");
        let check = beside.verify[0].seconds * 1e3;
        assert!(near(check, 37.0 * 22.0 / 23.0), "{check}");
    }
    rounds.run(3, 30, 8);
    assert!(near(plain(&rounds, 30), 8.0), "{}", plain(&rounds, 30));
    fixture.shutdown();
}

/// **A round the host holds plain spends no probe** (2026-12-28): between the pieces of a burst's prompts no seat may draft.
/// Counted as probes that lost, the first four of those rounds took the wait from 16 plain rounds to 256. The probe stays due
/// for the first round that may draft, and one that verified nothing there is spent as before.
///
/// **Mutations caught:** a held round counted, or its share of the window taken; a round that was free to draft not counted.
#[test]
fn a_round_the_host_holds_plain_spends_no_probe() {
    let (mut fixture, mut executor, _execution) = create_conforming_executor(16);
    executor.reprobe();
    let mut rounds = RoundClock {
        executor,
        now: Instant::now(),
        seats: 8,
    };
    rounds.run(1, 8, 23);
    let after_one = rounds.executor.probe_waits_for_test();
    for _ in 0..40 {
        rounds.executor.note_probe_held();
        rounds.run(1, 8, 23);
        assert!(rounds.executor.round_probe_due());
    }
    assert_eq!(rounds.executor.probe_waits_for_test(), after_one);
    rounds.run(4, 8, 23);
    assert!(rounds.executor.probe_waits_for_test() > after_one);
    fixture.shutdown();
}

/// **A backend's row says up to how many requests a round's drafts end at the gap** (`BackendRules::drafts_end_at_gap`); a
/// larger round ends them as the gate chose, and so does every round without the row.
///
/// **Mutation.** The row not read: a round of nine ends at the gap too.
#[test]
fn a_backends_row_ends_the_drafts_of_small_rounds_at_the_gap() {
    let (mut fixture, mut executor, _execution) = create_conforming_executor(16);
    for (row, ends) in [(8, [true, false]), (0, [false; 2]), (usize::MAX, [true; 2])] {
        executor.set_pass_rules(&crate::concurrent::BackendRules {
            decode_gap: Some(std::time::Duration::from_millis(125)),
            drafts_end_at_gap: row,
            ..crate::concurrent::BackendRules::UNBATCHED
        });
        let told = [8, 9].map(|seats| executor.drafts_gap(seats));
        assert_eq!(told, ends.map(|ends| ends.then_some(0.125)), "{row}");
    }
    fixture.shutdown();
}

/// **The first check behind plain rounds is known to take longer** ([`ModelStepExecutor::cold_check_seconds`]): six requests
/// whose checks take 48 ms, and 78 behind plain rounds, where the drafter reads what it owes. Behind a check nothing is added.
///
/// **Mutations.** What it takes over its price not kept; asked of a check behind a check too.
#[test]
fn a_check_behind_plain_rounds_is_priced_with_what_the_drafter_owes() {
    let (mut fixture, executor, _execution) = create_conforming_executor(16);
    let mut rounds = RoundClock {
        executor,
        now: Instant::now(),
        seats: 6,
    };
    rounds.run(6, 6, 20);
    rounds.run(6, 12, 48);
    rounds.run(4, 6, 20);
    assert!(rounds.executor.cold_check_seconds() < 0.001);
    for _ in 0..2 {
        rounds.run(1, 12, 78);
        rounds.run(3, 12, 48);
        assert!(rounds.executor.cold_check_seconds() < 0.001);
        rounds.run(4, 6, 20);
        let owes = rounds.executor.cold_check_seconds();
        assert!((0.028..0.032).contains(&owes), "{owes}");
    }
    fixture.shutdown();
}
