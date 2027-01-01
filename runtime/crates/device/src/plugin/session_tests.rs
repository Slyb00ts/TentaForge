// =============================================================================
// File: session_tests.rs
// Description: Tests for typed session ownership, gate fencing, and child retirement.
// Example: a retired typed child refuses another operation without lower traffic.
// =============================================================================

// The fixtures of these tests are Unix sockets and processes: off Unix the tests that use them are not built, and what only they use is not either.
#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

use super::{EventRetentionPolicy, ExecutionFront, ExecutionResourceOwner, TrustedExecutionHost};
use crate::plugin::api::{
    AsyncStateResultRepr, BackendCreateInfo, BindInfoRepr, BlockRangeRepr, ExecuteInfoRepr,
    ExecuteResultRepr,
};
use crate::plugin::conformance::{self, ConformanceWorld};
use crate::plugin::error::{AsyncProtection, PluginRefusal};
use crate::plugin::fixture;
use crate::plugin::groups::GroupFunction;
use crate::plugin::hosting::InProcessAdapter;
use crate::plugin::registry::{AdapterRegistry, PluginDeclaration, PredicateSet};
use crate::plugin::repr::{
    ArtifactRepr, BackendHandle, DeviceHandle, EventHandle, ExecutableHandle, QueueHandle,
    SecurityEnvelope, SliceRepr, StateHandle, StoreHandle,
};
use crate::plugin::status::Status;
use crate::plugin::version::PLUGIN_ABI_VERSION;
use crate::plugin::{ffi, repr};
use std::io::{Read, Write};
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

static RETRY_WAIT_CALLS: AtomicUsize = AtomicUsize::new(0);
static CLEANUP_SEQUENCE: AtomicUsize = AtomicUsize::new(0);
static CLEANUP_WAIT_FIRST: AtomicUsize = AtomicUsize::new(0);
static CLEANUP_WAIT_RETRY: AtomicUsize = AtomicUsize::new(0);
static CLEANUP_UNLOAD: AtomicUsize = AtomicUsize::new(0);
static CLEANUP_FREE_FIRST: AtomicUsize = AtomicUsize::new(0);
static CLEANUP_FREE_SECOND: AtomicUsize = AtomicUsize::new(0);
static CLEANUP_CLOSE: AtomicUsize = AtomicUsize::new(0);
static CLEANUP_DESTROY: AtomicUsize = AtomicUsize::new(0);
static UNCERTAIN_WAIT_CALLS: AtomicUsize = AtomicUsize::new(0);
static UNCERTAIN_CREATE_CALLS: AtomicUsize = AtomicUsize::new(0);
static PARTIAL_FREE_CALLS: AtomicUsize = AtomicUsize::new(0);
static EXECUTE_CALLS: AtomicUsize = AtomicUsize::new(0);
static LOWER_TERMINAL_COPY_CALLS: AtomicUsize = AtomicUsize::new(0);
static BIND_CALLS: AtomicUsize = AtomicUsize::new(0);
static REUSE_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static DUPLICATE_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REUSE_EVENT_CALLS: AtomicUsize = AtomicUsize::new(0);
static PERMIT_DISPATCHES: AtomicUsize = AtomicUsize::new(0);
static PREFETCH_CALLS: AtomicUsize = AtomicUsize::new(0);
static PANIC_CREATE_CALLS: AtomicUsize = AtomicUsize::new(0);
static RETIRED_EVENT_WAIT_CALLS: AtomicUsize = AtomicUsize::new(0);
static REUSE_LEASES: [u64; 1] = [1];

fn test_event_policy() -> EventRetentionPolicy {
    test_event_policy_with_limit(128)
}

fn test_event_policy_with_limit(limit: usize) -> EventRetentionPolicy {
    EventRetentionPolicy::new(NonZeroUsize::new(limit).expect("positive test retention policy"))
}

struct ExecutionFixture {
    host: TrustedExecutionHost,
    owner: ExecutionResourceOwner,
}

fn execution_fixture(behaviour: fixture::Behaviour) -> ExecutionFixture {
    fixture::configure(behaviour);
    execution_fixture_with_tables(fixture::conforming_tables())
}

fn execution_fixture_with_tables(tables: super::api::PluginTables) -> ExecutionFixture {
    execution_fixture_with_policy(tables, test_event_policy())
}

fn execution_fixture_with_policy(
    tables: super::api::PluginTables,
    retention_policy: EventRetentionPolicy,
) -> ExecutionFixture {
    let adapter = InProcessAdapter::new(tables, 1).expect("the conforming fixture is admitted");
    let host = TrustedExecutionHost::from_owned(Box::new(adapter), 1, retention_policy)
        .expect("the trusted host has a valid generation");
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
    let input = super::ExecutionBufferBinding::new(
        &input_allocation,
        0,
        16,
        0,
        super::repr::ExecutionBufferRepr::ACCESS_READ,
    )
    .expect("input binding");
    let output = super::ExecutionBufferBinding::new(
        &output_allocation,
        0,
        16,
        1,
        super::repr::ExecutionBufferRepr::ACCESS_WRITE,
    )
    .expect("output binding");
    let bind_info = conformance::bind_info(&world);
    execution
        .bind(&executable, &bind_info, &[input, output])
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
    ExecutionFixture { host, owner }
}

fn execute_info(
    world: &ConformanceWorld,
    intent: u64,
) -> (
    ExecuteInfoRepr,
    Vec<super::repr::StateRepresentationRequirementRepr>,
    Vec<super::repr::ContentHashRepr>,
) {
    let preconditions = vec![conformance::requirement_for(2)];
    let contracts = vec![super::repr::ContentHashRepr::ZERO];
    let info = ExecuteInfoRepr {
        struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
        identity: conformance::identity_for(world, intent),
        exact_preconditions: SliceRepr::of(&preconditions),
        publication_contracts: SliceRepr::of(&contracts),
        inputs: SliceRepr::empty(),
        outputs: SliceRepr::empty(),
    };
    (info, preconditions, contracts)
}

#[test]
fn every_event_producer_refuses_before_its_second_callback_at_capacity() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let world = ConformanceWorld::fixed();

    REUSE_EVENT_CALLS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.queues_events.table.submit = Some(reuse_submit);
    fixture::configure(fixture::Behaviour::conforming());
    let fixture = execution_fixture_with_policy(tables, test_event_policy_with_limit(1));
    let queue = fixture
        .owner
        .execution()
        .create_queue(fixture.owner.device(), 0)
        .expect("queue");
    let first = fixture
        .owner
        .execution()
        .submit(&queue, &conformance::identity_for(&world, 1), &[])
        .expect("first submit");
    let before_second = fixture.owner.execution().session.events.borrow().len();
    let second =
        fixture
            .owner
            .execution()
            .submit(&queue, &conformance::identity_for(&world, 2), &[]);
    assert!(matches!(
        second,
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::Submit
        })
    ));
    assert_eq!(
        fixture.owner.execution().session.events.borrow().len(),
        before_second
    );
    assert!(!fixture.owner.execution().terminally_fenced());
    assert_eq!(REUSE_EVENT_CALLS.load(Ordering::SeqCst), 1);
    fixture
        .owner
        .execution()
        .wait_event(&first, 0)
        .expect("submit wait");
    fixture
        .owner
        .execution()
        .destroy_queue(&queue)
        .expect("queue retirement");
    let ExecutionFixture { host, owner } = fixture;
    owner.close().expect("owner cleanup");
    host.shutdown().expect("host shutdown");

    REUSE_EVENT_CALLS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.memory.table.copy_from_host = Some(reuse_copy_from_host);
    fixture::configure(fixture::Behaviour::conforming());
    let fixture = execution_fixture_with_policy(tables, test_event_policy_with_limit(1));
    let first = fixture
        .owner
        .execution()
        .copy_from_host(fixture.owner.input_allocation(), 0, &[1])
        .expect("first host copy");
    let before_second = fixture.owner.execution().session.events.borrow().len();
    let second =
        fixture
            .owner
            .execution()
            .copy_from_host(fixture.owner.input_allocation(), 0, &[2]);
    assert!(matches!(
        second,
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::CopyFromHost
        })
    ));
    assert_eq!(
        fixture.owner.execution().session.events.borrow().len(),
        before_second
    );
    assert!(!fixture.owner.execution().terminally_fenced());
    assert_eq!(REUSE_EVENT_CALLS.load(Ordering::SeqCst), 1);
    fixture
        .owner
        .execution()
        .wait_event(&first, 0)
        .expect("upload wait");
    let ExecutionFixture { host, owner } = fixture;
    owner.close().expect("owner cleanup");
    host.shutdown().expect("host shutdown");

    REUSE_EVENT_CALLS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.memory.table.copy_to_host = Some(reuse_copy_to_host);
    fixture::configure(fixture::Behaviour::conforming());
    let fixture = execution_fixture_with_policy(tables, test_event_policy_with_limit(1));
    let mut first_destination = [0_u8; 1];
    let first = fixture
        .owner
        .execution()
        .copy_to_host(fixture.owner.output_allocation(), 0, &mut first_destination)
        .expect("first host read");
    let before_second = fixture.owner.execution().session.events.borrow().len();
    let mut second_destination = [0_u8; 1];
    let second = fixture.owner.execution().copy_to_host(
        fixture.owner.output_allocation(),
        0,
        &mut second_destination,
    );
    assert!(matches!(
        second,
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::CopyToHost
        })
    ));
    assert_eq!(
        fixture.owner.execution().session.events.borrow().len(),
        before_second
    );
    assert!(!fixture.owner.execution().terminally_fenced());
    assert_eq!(REUSE_EVENT_CALLS.load(Ordering::SeqCst), 1);
    fixture
        .owner
        .execution()
        .wait_event(&first, 0)
        .expect("download wait");
    let ExecutionFixture { host, owner } = fixture;
    owner.close().expect("owner cleanup");
    host.shutdown().expect("host shutdown");

    REUSE_EVENT_CALLS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.state_tiering.table.prefetch_blocks = Some(reuse_prefetch);
    fixture::configure(fixture::Behaviour::conforming());
    let fixture = execution_fixture_with_policy(tables, test_event_policy_with_limit(1));
    let state = fixture
        .owner
        .execution()
        .materialize_state(fixture.owner.device(), conformance::requirement_for(1))
        .expect("state");
    let range = BlockRangeRepr {
        first_block: 0,
        block_count: 1,
        tier: 0,
        reserved: 0,
    };
    let first = fixture
        .owner
        .execution()
        .prefetch_blocks(&state, range)
        .expect("first prefetch");
    let before_second = fixture.owner.execution().session.events.borrow().len();
    let second = fixture.owner.execution().prefetch_blocks(&state, range);
    assert!(matches!(
        second,
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::PrefetchBlocks
        })
    ));
    assert_eq!(
        fixture.owner.execution().session.events.borrow().len(),
        before_second
    );
    assert!(!fixture.owner.execution().terminally_fenced());
    assert_eq!(REUSE_EVENT_CALLS.load(Ordering::SeqCst), 1);
    fixture
        .owner
        .execution()
        .wait_event(first.event(), 0)
        .expect("prefetch wait");
    fixture
        .owner
        .execution()
        .release_state(&state)
        .expect("state retirement");
    let ExecutionFixture { host, owner } = fixture;
    owner.close().expect("owner cleanup");
    host.shutdown().expect("host shutdown");

    REUSE_EVENT_CALLS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.executable.table.execute = Some(reuse_execute);
    fixture::configure(fixture::Behaviour::conforming());
    let fixture = execution_fixture_with_policy(tables, test_event_policy_with_limit(1));
    let (info, preconditions, contracts) = execute_info(&world, 1);
    let first = fixture
        .owner
        .execution()
        .execute(
            fixture.owner.executable(),
            &info,
            &preconditions,
            &contracts,
            &[],
            &super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers"),
        )
        .expect("first execute");
    let before_second = fixture.owner.execution().session.events.borrow().len();
    let (info, preconditions, contracts) = execute_info(&world, 2);
    let second = fixture.owner.execution().execute(
        fixture.owner.executable(),
        &info,
        &preconditions,
        &contracts,
        &[],
        &super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers"),
    );
    assert!(matches!(
        second,
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::Execute
        })
    ));
    assert_eq!(
        fixture.owner.execution().session.events.borrow().len(),
        before_second
    );
    assert!(!fixture.owner.execution().terminally_fenced());
    assert_eq!(REUSE_EVENT_CALLS.load(Ordering::SeqCst), 1);
    fixture
        .owner
        .execution()
        .wait_event(first.event(), 0)
        .expect("execute wait");
    let ExecutionFixture { host, owner } = fixture;
    owner.close().expect("owner cleanup");
    host.shutdown().expect("host shutdown");
}

#[test]
fn a_waited_event_returns_its_typed_event_credit() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    REUSE_EVENT_CALLS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.memory.table.copy_from_host = Some(reuse_copy_from_host);
    let fixture = execution_fixture_with_policy(tables, test_event_policy_with_limit(1));
    let extra = fixture
        .owner
        .execution()
        .alloc(fixture.owner.device(), 32)
        .expect("unbound allocation");
    let first = fixture
        .owner
        .execution()
        .copy_from_host(&extra, 0, &[1])
        .expect("first copy");
    fixture
        .owner
        .execution()
        .wait_event(&first, 0)
        .expect("copy wait");
    // ADR-0036: the wait retires the front and returns its credit; the allocation's retirement
    // used to be what reclaimed it.
    assert_eq!(fixture.owner.execution().session.events.borrow().len(), 0);
    fixture
        .owner
        .execution()
        .free(&extra)
        .expect("confirmed allocation retirement");
    assert_eq!(fixture.owner.execution().session.events.borrow().len(), 0);

    let replacement = fixture
        .owner
        .execution()
        .alloc(fixture.owner.device(), 32)
        .expect("replacement allocation");
    let second = fixture
        .owner
        .execution()
        .copy_from_host(&replacement, 0, &[2])
        .expect("credit was reclaimed");
    assert_eq!(REUSE_EVENT_CALLS.load(Ordering::SeqCst), 2);
    fixture
        .owner
        .execution()
        .wait_event(&second, 0)
        .expect("replacement wait");
    fixture
        .owner
        .execution()
        .free(&replacement)
        .expect("replacement allocation retirement");
    assert_eq!(fixture.owner.execution().session.events.borrow().len(), 0);
    let ExecutionFixture { host, owner } = fixture;
    owner.close().expect("owner cleanup");
    host.shutdown().expect("host shutdown");
}

extern "C" fn malformed_backend(
    _info: *const BackendCreateInfo,
    out: *mut BackendHandle,
) -> Status {
    super::ffi::write_out_within_call(GroupFunction::Create, out, BackendHandle::new(1, 2))
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn malformed_device(
    _backend: BackendHandle,
    _physical_device: u64,
    _security: *const SecurityEnvelope,
    out: *mut DeviceHandle,
) -> Status {
    super::ffi::write_out_within_call(GroupFunction::OpenDevice, out, DeviceHandle::new(1, 2))
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn malformed_allocation(_device: DeviceHandle, _bytes: u64, out: *mut u64) -> Status {
    super::ffi::write_out_within_call(GroupFunction::Alloc, out, 0)
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn malformed_queue(_device: DeviceHandle, _kind: u32, out: *mut QueueHandle) -> Status {
    super::ffi::write_out_within_call(GroupFunction::CreateQueue, out, QueueHandle::new(1, 2))
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn malformed_event(
    _queue: QueueHandle,
    _identity: *const super::repr::BackendSubmitIdentity,
    out: *mut EventHandle,
) -> Status {
    super::ffi::write_out_within_call(GroupFunction::Submit, out, EventHandle::new(1, 2))
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn malformed_executable(
    _device: DeviceHandle,
    _source: *const ArtifactRepr,
    out: *mut ExecutableHandle,
) -> Status {
    super::ffi::write_out_within_call(
        GroupFunction::CompileRegion,
        out,
        ExecutableHandle::new(1, 2),
    )
    .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn malformed_state(
    _device: DeviceHandle,
    _requirement: *const super::repr::StateRepresentationRequirementRepr,
    out: *mut StateHandle,
) -> Status {
    super::ffi::write_out_within_call(GroupFunction::MaterializeState, out, StateHandle::new(1, 2))
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn malformed_store(_device: DeviceHandle, _store: u64, out: *mut StoreHandle) -> Status {
    super::ffi::write_out_within_call(GroupFunction::OpenStore, out, StoreHandle::new(1, 2))
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn zero_output_execute(
    _executable: ExecutableHandle,
    info: *const ExecuteInfoRepr,
    out: *mut ExecuteResultRepr,
) -> Status {
    let Ok(info) = super::ffi::read_in_within_call(GroupFunction::Execute, info) else {
        return Status::INVALID;
    };
    let Ok(preconditions) =
        super::ffi::read_slice(GroupFunction::Execute, info.exact_preconditions)
    else {
        return Status::INVALID;
    };
    let result = ExecuteResultRepr {
        struct_size: std::mem::size_of::<ExecuteResultRepr>(),
        event: EventHandle::new(99, 1),
        observed_submission_intent: info.identity.submission_intent,
        observed_precondition_digest: conformance::precondition_digest(&preconditions),
        observed_security: info.identity.security,
        output_bytes_written: 0,
    };
    super::ffi::write_out_within_call(GroupFunction::Execute, out, result)
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn retry_wait_event(_event: EventHandle, _timeout: u64) -> Status {
    if RETRY_WAIT_CALLS.fetch_add(1, Ordering::SeqCst) == 0 {
        Status::BUSY
    } else {
        Status::OK
    }
}

extern "C" fn uncertain_wait_event(_event: EventHandle, _timeout: u64) -> Status {
    UNCERTAIN_WAIT_CALLS.fetch_add(1, Ordering::SeqCst);
    Status::DEVICE_LOST
}

extern "C" fn counted_create(info: *const BackendCreateInfo, out: *mut BackendHandle) -> Status {
    UNCERTAIN_CREATE_CALLS.fetch_add(1, Ordering::SeqCst);
    fixture::conforming_tables()
        .core
        .create
        .expect("create callback")(info, out)
}

extern "C" fn counted_execute(
    executable: ExecutableHandle,
    info: *const ExecuteInfoRepr,
    out: *mut ExecuteResultRepr,
) -> Status {
    EXECUTE_CALLS.fetch_add(1, Ordering::SeqCst);
    fixture::conforming_tables()
        .executable
        .table
        .execute
        .expect("execute callback")(executable, info, out)
}

extern "C" fn counted_bind(executable: ExecutableHandle, info: *const BindInfoRepr) -> Status {
    BIND_CALLS.fetch_add(1, Ordering::SeqCst);
    fixture::conforming_tables()
        .executable
        .table
        .bind
        .expect("bind callback")(executable, info)
}

extern "C" fn lower_terminal_copy(
    _device: DeviceHandle,
    _allocation: u64,
    _offset: u64,
    _source: SliceRepr<u8>,
    _out: *mut EventHandle,
) -> Status {
    LOWER_TERMINAL_COPY_CALLS.fetch_add(1, Ordering::SeqCst);
    Status::DEVICE_LOST
}

extern "C" fn reuse_alloc(_device: DeviceHandle, _bytes: u64, out: *mut u64) -> Status {
    let handle = match REUSE_ALLOC_CALLS.fetch_add(1, Ordering::SeqCst) {
        0 | 2 => 7001,
        1 => 7002,
        _ => 7003,
    };
    super::ffi::write_out_within_call(GroupFunction::Alloc, out, handle)
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn reuse_free(_device: DeviceHandle, _allocation: u64) -> Status {
    Status::OK
}

extern "C" fn duplicate_live_allocation(
    _device: DeviceHandle,
    _bytes: u64,
    out: *mut u64,
) -> Status {
    let allocation = match DUPLICATE_ALLOC_CALLS.fetch_add(1, Ordering::SeqCst) {
        0 => 8001,
        1 => 8002,
        _ => 8001,
    };
    super::ffi::write_out_within_call(GroupFunction::Alloc, out, allocation)
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn reuse_copy_from_host(
    _device: DeviceHandle,
    _allocation: u64,
    _offset: u64,
    _source: SliceRepr<u8>,
    out: *mut EventHandle,
) -> Status {
    REUSE_EVENT_CALLS.fetch_add(1, Ordering::SeqCst);
    super::ffi::write_out_within_call(GroupFunction::CopyFromHost, out, EventHandle::new(7100, 1))
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn reuse_copy_to_host(
    _device: DeviceHandle,
    _allocation: u64,
    _offset: u64,
    _destination: super::repr::MutSliceRepr<u8>,
    out: *mut EventHandle,
) -> Status {
    REUSE_EVENT_CALLS.fetch_add(1, Ordering::SeqCst);
    super::ffi::write_out_within_call(GroupFunction::CopyToHost, out, EventHandle::new(7100, 1))
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn reuse_create_queue(
    _device: DeviceHandle,
    _kind: u32,
    out: *mut QueueHandle,
) -> Status {
    super::ffi::write_out_within_call(GroupFunction::CreateQueue, out, QueueHandle::new(7200, 1))
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn reuse_destroy_queue(_queue: QueueHandle) -> Status {
    Status::OK
}

extern "C" fn reuse_submit(
    _queue: QueueHandle,
    _identity: *const super::repr::BackendSubmitIdentity,
    out: *mut EventHandle,
) -> Status {
    REUSE_EVENT_CALLS.fetch_add(1, Ordering::SeqCst);
    super::ffi::write_out_within_call(GroupFunction::Submit, out, EventHandle::new(7100, 1))
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn reuse_execute(
    _executable: ExecutableHandle,
    info: *const ExecuteInfoRepr,
    out: *mut ExecuteResultRepr,
) -> Status {
    REUSE_EVENT_CALLS.fetch_add(1, Ordering::SeqCst);
    let Ok(info) = super::ffi::read_in_within_call(GroupFunction::Execute, info) else {
        return Status::INVALID;
    };
    let Ok(preconditions) =
        super::ffi::read_slice(GroupFunction::Execute, info.exact_preconditions)
    else {
        return Status::INVALID;
    };
    let result = ExecuteResultRepr {
        struct_size: std::mem::size_of::<ExecuteResultRepr>(),
        event: EventHandle::new(7100, 1),
        observed_submission_intent: info.identity.submission_intent,
        observed_precondition_digest: conformance::precondition_digest(&preconditions),
        observed_security: info.identity.security,
        output_bytes_written: 0,
    };
    super::ffi::write_out_within_call(GroupFunction::Execute, out, result)
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn reuse_compile(
    _device: DeviceHandle,
    _source: *const ArtifactRepr,
    out: *mut ExecutableHandle,
) -> Status {
    super::ffi::write_out_within_call(
        GroupFunction::CompileRegion,
        out,
        ExecutableHandle::new(7300, 1),
    )
    .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn reuse_unload(_executable: ExecutableHandle) -> Status {
    Status::OK
}

extern "C" fn reuse_materialize(
    _device: DeviceHandle,
    _requirement: *const super::repr::StateRepresentationRequirementRepr,
    out: *mut StateHandle,
) -> Status {
    super::ffi::write_out_within_call(
        GroupFunction::MaterializeState,
        out,
        StateHandle::new(7400, 1),
    )
    .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn reuse_release_state(_state: StateHandle) -> Status {
    Status::OK
}

extern "C" fn reuse_prefetch(
    _state: StateHandle,
    _range: *const BlockRangeRepr,
    out: *mut AsyncStateResultRepr,
) -> Status {
    REUSE_EVENT_CALLS.fetch_add(1, Ordering::SeqCst);
    let result = AsyncStateResultRepr {
        struct_size: std::mem::size_of::<AsyncStateResultRepr>(),
        event: EventHandle::new(7100, 1),
        block_replica_leases: SliceRepr::of(&REUSE_LEASES),
        representation_generation_lease: 1,
    };
    super::ffi::write_out_within_call(GroupFunction::PrefetchBlocks, out, result)
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn malformed_prefetch(
    _state: StateHandle,
    _range: *const BlockRangeRepr,
    _out: *mut AsyncStateResultRepr,
) -> Status {
    PREFETCH_CALLS.fetch_add(1, Ordering::SeqCst);
    Status::OK
}

extern "C" fn uncertain_prefetch(
    _state: StateHandle,
    _range: *const BlockRangeRepr,
    _out: *mut AsyncStateResultRepr,
) -> Status {
    PREFETCH_CALLS.fetch_add(1, Ordering::SeqCst);
    Status::DEVICE_LOST
}

extern "C" fn retired_event_wait(event: EventHandle, timeout: u64) -> Status {
    RETIRED_EVENT_WAIT_CALLS.fetch_add(1, Ordering::SeqCst);
    fixture::conforming_tables()
        .queues_events
        .table
        .wait_event
        .expect("wait callback")(event, timeout)
}

extern "C" fn panic_create(_info: *const BackendCreateInfo, _out: *mut BackendHandle) -> Status {
    super::ffi::guard(|| {
        PANIC_CREATE_CALLS.fetch_add(1, Ordering::SeqCst);
        panic!("test create callback panic")
    })
}

struct ClosedCountingSocket {
    writes: Arc<AtomicUsize>,
}

impl Read for ClosedCountingSocket {
    fn read(&mut self, _buffer: &mut [u8]) -> std::io::Result<usize> {
        Ok(0)
    }
}

impl Write for ClosedCountingSocket {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        self.writes.fetch_add(1, Ordering::SeqCst);
        Ok(buffer.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

extern "C" fn partial_free(device: DeviceHandle, allocation: u64) -> Status {
    let call = PARTIAL_FREE_CALLS.fetch_add(1, Ordering::SeqCst);
    if call == 0 {
        record_cleanup(&CLEANUP_FREE_FIRST);
        fixture::conforming_tables()
            .memory
            .table
            .free
            .expect("free callback")(device, allocation)
    } else {
        record_cleanup(&CLEANUP_FREE_SECOND);
        if call == 1 {
            Status::BUSY
        } else {
            fixture::conforming_tables()
                .memory
                .table
                .free
                .expect("free callback")(device, allocation)
        }
    }
}

fn record_cleanup(step: &AtomicUsize) {
    step.store(
        CLEANUP_SEQUENCE.fetch_add(1, Ordering::SeqCst) + 1,
        Ordering::SeqCst,
    );
}

extern "C" fn traced_wait_event(_event: EventHandle, _timeout: u64) -> Status {
    if CLEANUP_SEQUENCE.load(Ordering::SeqCst) == 0 {
        record_cleanup(&CLEANUP_WAIT_FIRST);
        Status::BUSY
    } else {
        record_cleanup(&CLEANUP_WAIT_RETRY);
        Status::OK
    }
}

extern "C" fn traced_unload_region(executable: ExecutableHandle) -> Status {
    record_cleanup(&CLEANUP_UNLOAD);
    fixture::conforming_tables()
        .executable
        .table
        .unload_region
        .expect("unload callback")(executable)
}

extern "C" fn traced_free(device: DeviceHandle, allocation: u64) -> Status {
    let target = if CLEANUP_FREE_FIRST.load(Ordering::SeqCst) == 0 {
        &CLEANUP_FREE_FIRST
    } else {
        &CLEANUP_FREE_SECOND
    };
    record_cleanup(target);
    fixture::conforming_tables()
        .memory
        .table
        .free
        .expect("free callback")(device, allocation)
}

extern "C" fn traced_close_device(device: DeviceHandle) -> Status {
    record_cleanup(&CLEANUP_CLOSE);
    fixture::conforming_tables()
        .core
        .close_device
        .expect("close callback")(device)
}

extern "C" fn traced_destroy(backend: BackendHandle) -> Status {
    record_cleanup(&CLEANUP_DESTROY);
    fixture::conforming_tables()
        .core
        .destroy
        .expect("destroy callback")(backend)
}

#[derive(Clone, Copy)]
enum MalformedOutput {
    Backend,
    Device,
    Allocation,
    Queue,
    Event,
    Executable,
    State,
    Store,
}

fn execution() -> (TrustedExecutionHost, ExecutionFront) {
    let adapter = InProcessAdapter::new(fixture::conforming_tables(), 1)
        .expect("the conforming fixture is admitted");
    let host = TrustedExecutionHost::from_owned(Box::new(adapter), 1, test_event_policy())
        .expect("the trusted host has a valid generation");
    let execution = host.execution();
    (host, execution)
}

fn create_info() -> BackendCreateInfo {
    BackendCreateInfo {
        struct_size: std::mem::size_of::<BackendCreateInfo>(),
        abi_version: PLUGIN_ABI_VERSION,
        generation: 1,
        security: crate::plugin::repr::SecurityEnvelope {
            security_context: 11,
            tenant: 23,
        },
    }
}

#[test]
fn handles_from_distinct_sessions_are_foreign_before_dispatch() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (host_a, execution_a) = execution();
    let (host_b, execution_b) = execution();
    let backend_a = execution_a.create(create_info()).expect("backend A");
    execution_a.destroy(&backend_a).expect("destroy A before B");
    let backend_b = execution_b.create(create_info()).expect("backend B");

    assert!(matches!(
        execution_a.destroy(&backend_b),
        Err(PluginRefusal::MalformedBuffer {
            function: crate::plugin::groups::GroupFunction::Destroy
        })
    ));
    execution_b.destroy(&backend_b).expect("destroy B");
    host_a.shutdown().expect("shutdown A");
    host_b.shutdown().expect("shutdown B");
}

#[test]
fn two_registered_hosts_from_one_plugin_keep_distinct_typed_sessions() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let world = ConformanceWorld::fixed();
    let tables = fixture::conforming_tables();
    let predicates = PredicateSet::from_bits(world.expected_predicates).expect("known predicates");
    let declaration = PluginDeclaration::new(&tables, predicates, &[]);
    let mut registry = AdapterRegistry::new();
    let plugin = registry.register(&declaration).expect("registered plugin");
    let (execution_a, _model_a) = plugin
        .host(test_event_policy())
        .expect("first host")
        .split();
    let (execution_b, _model_b) = plugin
        .host(test_event_policy())
        .expect("second host")
        .split();
    let backend_a = execution_a.create(world.create_info(1)).expect("backend A");
    execution_a.destroy(&backend_a).expect("destroy A");
    let backend_b = execution_b.create(world.create_info(1)).expect("backend B");
    assert!(!Rc::ptr_eq(&execution_a.session, &execution_b.session));
    assert_eq!(execution_a.generation(), execution_b.generation());
    assert!(matches!(
        execution_a.destroy(&backend_b),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::Destroy
        })
    ));
    execution_b.destroy(&backend_b).expect("destroy B");
    assert!(execution_a.session.live_children.get() == 0);
    assert!(execution_b.session.live_children.get() == 0);
}

/// **A device says which card it was opened on**, each its own, and still does when it is closed.
///
/// **Mutation.** Record the first card, or another word of the call: a row fails.
#[test]
fn a_device_keeps_the_card_it_was_opened_on() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (host, execution) = execution();
    let world = ConformanceWorld::fixed();
    let backend = execution.create(create_info()).expect("backend");
    let cards = [4, 1, u64::MAX];
    let devices = cards.map(|card| {
        execution
            .open_device(&backend, card, world.security)
            .expect("device")
    });
    assert_eq!(
        devices.each_ref().map(|device| device.physical_device()),
        cards
    );
    for (device, card) in devices.iter().zip(cards) {
        execution.close_device(device).expect("close device");
        assert_eq!(device.physical_device(), card);
    }
    execution.destroy(&backend).expect("destroy backend");
    host.shutdown().expect("shutdown");
}

#[test]
fn retired_children_refuse_ordinary_operations() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (host, execution) = execution();
    let backend = execution.create(create_info()).expect("backend");
    let device = execution
        .open_device(
            &backend,
            7,
            crate::plugin::repr::SecurityEnvelope {
                security_context: 11,
                tenant: 23,
            },
        )
        .expect("device");
    execution.close_device(&device).expect("close device");
    assert!(matches!(
        execution.health(&device),
        Err(PluginRefusal::PluginRefused {
            function: crate::plugin::groups::GroupFunction::Health,
            status: Status::ALREADY_RELEASED
        })
    ));
    execution.destroy(&backend).expect("destroy backend");
    host.shutdown().expect("shutdown");
}

#[test]
fn shutdown_busy_preserves_alias_until_cleanup_then_fences_it() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (host, execution) = execution();
    let alias = execution.clone();
    let backend = execution.create(create_info()).expect("backend");
    assert!(matches!(
        host.shutdown(),
        Err(PluginRefusal::PluginRefused {
            function: crate::plugin::groups::GroupFunction::CloseDevice,
            status: Status::BUSY
        })
    ));
    execution.destroy(&backend).expect("destroy backend");
    host.shutdown().expect("shutdown after cleanup");
    assert!(alias.terminally_fenced());
    assert!(matches!(
        alias.create(create_info()),
        Err(PluginRefusal::StatePoisoned)
    ));
}

#[test]
fn typed_create_converts_a_plugin_panic_to_a_terminal_refusal() {
    let _lock = fixture::behaviour_lock();
    let host = {
        fixture::configure(fixture::Behaviour {
            panic_on_create: true,
            ..fixture::Behaviour::conforming()
        });
        let adapter = InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables");
        TrustedExecutionHost::from_owned(Box::new(adapter), 1, test_event_policy()).expect("host")
    };
    let execution = host.execution();
    // the call that fences is told to the host's observer, once, with its word and its refusal
    let told = Rc::new(std::cell::RefCell::new(Vec::new()));
    let seen = Rc::clone(&told);
    execution.on_first_fence(Box::new(move |function, refusal| {
        seen.borrow_mut()
            .push((function, refusal.map(ToString::to_string)));
    }));
    assert!(matches!(
        execution.create(create_info()),
        Err(PluginRefusal::PluginPanicked {
            function: GroupFunction::Create
        })
    ));
    assert!(execution.terminally_fenced());
    assert_eq!(
        *told.borrow(),
        vec![(
            GroupFunction::Create,
            Some(
                PluginRefusal::PluginPanicked {
                    function: GroupFunction::Create
                }
                .to_string()
            )
        )]
    );
    assert!(matches!(
        execution.create(create_info()),
        Err(PluginRefusal::StatePoisoned)
    ));
    assert_eq!(
        told.borrow().len(),
        1,
        "the terminal refusal was told as a fence"
    );
}

#[test]
fn callback_panic_fences_every_alias_without_a_second_callback() {
    let _lock = fixture::behaviour_lock();
    PANIC_CREATE_CALLS.store(0, Ordering::SeqCst);
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.core.create = Some(panic_create);
    let adapter = InProcessAdapter::new(tables, 1).expect("tables");
    let host =
        TrustedExecutionHost::from_owned(Box::new(adapter), 1, test_event_policy()).expect("host");
    let execution = host.execution();
    let alias = execution.clone();
    assert!(matches!(
        execution.create(create_info()),
        Err(PluginRefusal::PluginPanicked {
            function: GroupFunction::Create,
        })
    ));
    assert!(alias.terminally_fenced());
    assert!(matches!(
        alias.create(create_info()),
        Err(PluginRefusal::StatePoisoned)
    ));
    assert_eq!(PANIC_CREATE_CALLS.load(Ordering::SeqCst), 1);
}

#[test]
fn shutdown_failure_fences_aliases_without_followup_ipc() {
    let _lock = fixture::behaviour_lock();
    let writes = Arc::new(AtomicUsize::new(0));
    let client = crate::plugin::bridge::BridgeClient::new(
        ClosedCountingSocket {
            writes: Arc::clone(&writes),
        },
        1,
    );
    let host =
        TrustedExecutionHost::from_owned(Box::new(client), 1, test_event_policy()).expect("host");
    let alias = host.execution();
    assert!(matches!(
        host.shutdown(),
        Err(PluginRefusal::WorkerLost { incarnation: 1 })
    ));
    assert!(alias.terminally_fenced());
    assert!(matches!(
        alias.create(create_info()),
        Err(PluginRefusal::WorkerLost { incarnation: 1 })
    ));
    assert_eq!(writes.load(Ordering::SeqCst), 2);
}

#[test]
fn prefetch_exposes_a_typed_event_and_releases_state_after_wait() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (host, execution) = execution();
    let world = ConformanceWorld::fixed();
    let backend = execution.create(world.create_info(1)).expect("backend");
    let device = execution
        .open_device(&backend, world.physical_device, world.security)
        .expect("device");
    let state = execution
        .materialize_state(&device, conformance::requirement_for(1))
        .expect("state");
    let outcome = execution
        .prefetch_blocks(
            &state,
            crate::plugin::api::BlockRangeRepr {
                first_block: 0,
                block_count: 1,
                tier: 0,
                reserved: 0,
            },
        )
        .expect("the fixture returns a protected async state operation");
    execution
        .wait_event(outcome.event(), u64::MAX)
        .expect("the typed event can be settled");
    execution
        .release_state(&state)
        .expect("the state remains live until its event is settled");
    execution.close_device(&device).expect("device");
    execution.destroy(&backend).expect("backend");
    host.shutdown().expect("all typed children were retired");
}

#[test]
fn prefetch_malformed_and_uncertain_results_fence_before_any_followup_callback() {
    let _lock = fixture::behaviour_lock();
    for uncertain in [false, true] {
        PREFETCH_CALLS.store(0, Ordering::SeqCst);
        fixture::configure(fixture::Behaviour::conforming());
        let mut tables = fixture::conforming_tables();
        tables.state_tiering.table.prefetch_blocks = Some(if uncertain {
            uncertain_prefetch
        } else {
            malformed_prefetch
        });
        let fixture = execution_fixture_with_tables(tables);
        let execution = fixture.owner.execution().clone();
        let state = execution
            .materialize_state(fixture.owner.device(), conformance::requirement_for(1))
            .expect("state");
        let refusal = match execution.prefetch_blocks(
            &state,
            BlockRangeRepr {
                first_block: 0,
                block_count: 1,
                tier: 0,
                reserved: 0,
            },
        ) {
            Err(refusal) => refusal,
            Ok(_) => panic!("the malformed result must be refused"),
        };
        if uncertain {
            assert!(matches!(
                refusal,
                PluginRefusal::PluginRefused {
                    function: GroupFunction::PrefetchBlocks,
                    status: Status::DEVICE_LOST,
                }
            ));
        } else {
            assert!(matches!(
                refusal,
                PluginRefusal::AsyncStateWithoutProtection {
                    missing: AsyncProtection::Event,
                }
            ));
        }
        assert!(execution.terminally_fenced());
        assert_eq!(PREFETCH_CALLS.load(Ordering::SeqCst), 1);
        assert!(matches!(
            execution.create(create_info()),
            Err(PluginRefusal::StatePoisoned)
        ));
        assert_eq!(PREFETCH_CALLS.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn binding_keeps_each_actual_allocation_live_until_unload() {
    let _lock = fixture::behaviour_lock();
    let fixture = execution_fixture(fixture::Behaviour::conforming());
    let owner = fixture.owner;
    let input = super::ExecutionBufferBinding::new(
        owner.input_allocation(),
        0,
        16,
        0,
        super::repr::ExecutionBufferRepr::ACCESS_READ,
    )
    .expect("input binding");
    let output = super::ExecutionBufferBinding::new(
        owner.output_allocation(),
        0,
        16,
        1,
        super::repr::ExecutionBufferRepr::ACCESS_WRITE,
    )
    .expect("output binding");
    let mut foreign = conformance::bind_info(&ConformanceWorld::fixed());
    foreign.security = SecurityEnvelope {
        security_context: 12,
        tenant: 23,
    };
    assert!(matches!(
        owner
            .execution()
            .bind(owner.executable(), &foreign, &[input, output]),
        Err(PluginRefusal::SecurityContextAltered { .. })
            | Err(PluginRefusal::TenantAltered { .. })
    ));
    assert_eq!(
        owner.execution().free(owner.input_allocation()),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::Free,
            status: Status::BUSY,
        })
    );
    assert!(owner.execution().free(owner.output_allocation()).is_err());
    owner
        .execution()
        .unload_region(owner.executable())
        .expect("unload releases both binding dependencies");
    owner
        .execution()
        .free(owner.input_allocation())
        .expect("input is free after unload");
    owner
        .execution()
        .free(owner.output_allocation())
        .expect("output is free after unload");
    owner
        .execution()
        .close_device(owner.device())
        .expect("device");
    owner.execution().destroy(owner.backend()).expect("backend");
    fixture.host.shutdown().expect("host shutdown");
}

#[test]
fn owner_binding_rejects_same_device_allocations_outside_its_admitted_tokens() {
    let _lock = fixture::behaviour_lock();
    BIND_CALLS.store(0, Ordering::SeqCst);
    EXECUTE_CALLS.store(0, Ordering::SeqCst);
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.executable.table.bind = Some(counted_bind);
    tables.executable.table.execute = Some(counted_execute);
    let fixture = execution_fixture_with_tables(tables);
    let execution = fixture.owner.execution().clone();
    assert_eq!(BIND_CALLS.load(Ordering::SeqCst), 1);
    let world = ConformanceWorld::fixed();
    let extra_input = fixture
        .owner
        .execution()
        .alloc(fixture.owner.device(), 32)
        .expect("extra input allocation");
    let extra_output = fixture
        .owner
        .execution()
        .alloc(fixture.owner.device(), 32)
        .expect("extra output allocation");
    let input = super::ExecutionBufferBinding::new(
        &extra_input,
        0,
        16,
        0,
        super::repr::ExecutionBufferRepr::ACCESS_READ,
    )
    .expect("extra input binding");
    let output = super::ExecutionBufferBinding::new(
        &extra_output,
        0,
        16,
        1,
        super::repr::ExecutionBufferRepr::ACCESS_WRITE,
    )
    .expect("extra output binding");
    let bind_buffers = [input, output];
    let bind = fixture.owner.execution().bind(
        fixture.owner.executable(),
        &conformance::bind_info(&world),
        &bind_buffers,
    );
    let bind_refused = bind.is_err();
    let (info, preconditions, contracts) = execute_info(&world, 106);
    let buffers = super::ExecutionBuffersFront::new(&bind_buffers[..1], &bind_buffers[1..])
        .expect("extra buffers");
    let execute = fixture.owner.execution().execute(
        fixture.owner.executable(),
        &info,
        &preconditions,
        &contracts,
        &[],
        &buffers,
    );
    if let Ok(result) = &execute {
        fixture
            .owner
            .execution()
            .wait_event(result.event(), u64::MAX)
            .expect("unexpected accepted extra event can be settled for cleanup");
    }
    if bind_refused {
        fixture
            .owner
            .execution()
            .free(&extra_input)
            .expect("extra input cleanup");
        fixture
            .owner
            .execution()
            .free(&extra_output)
            .expect("extra output cleanup");
        fixture.owner.close().expect("admitted owner cleanup");
    } else {
        let retained = fixture
            .owner
            .close()
            .expect_err("unexpected accepted rebind leaves extra allocations live");
        execution
            .free(&extra_input)
            .expect("extra input cleanup after owner unload");
        execution
            .free(&extra_output)
            .expect("extra output cleanup after owner unload");
        retained
            .retry_close()
            .expect("owner retry completes after extra allocation cleanup");
    }
    fixture.host.shutdown().expect("shutdown");

    assert!(
        bind_refused,
        "a same-device allocation escaped the admitted owner binding"
    );
    assert!(
        execute.is_err(),
        "execute escaped the admitted owner binding"
    );
    assert_eq!(BIND_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(EXECUTE_CALLS.load(Ordering::SeqCst), 0);
}

#[test]
fn lower_duplicate_allocation_output_is_rejected_by_the_real_in_process_transport() {
    let _lock = fixture::behaviour_lock();
    DUPLICATE_ALLOC_CALLS.store(0, Ordering::SeqCst);
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.memory.table.alloc = Some(duplicate_live_allocation);
    let fixture = execution_fixture_with_tables(tables);
    let result = fixture.owner.execution().alloc(fixture.owner.device(), 32);

    assert!(matches!(
        result,
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::Alloc
        })
    ));
    assert_eq!(DUPLICATE_ALLOC_CALLS.load(Ordering::SeqCst), 3);
    assert!(fixture.owner.execution().terminally_fenced());
    assert!(matches!(
        fixture.owner.execution().create(create_info()),
        Err(PluginRefusal::StatePoisoned)
    ));
}

#[test]
fn typed_allocation_materialization_rejects_duplicate_key_while_gate_is_held() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let fixture = execution_fixture(fixture::Behaviour::conforming());
    let session = Rc::clone(&fixture.owner.execution().session);
    let key = super::EventAllocationKey {
        device: fixture.owner.input_allocation.device,
        allocation: fixture.owner.input_allocation.allocation,
    };
    assert!(session.allocation_is_live(key));

    let permit = session
        .enter(GroupFunction::Alloc)
        .expect("the typed allocation gate is available");
    let result = session.materialize_allocation_front(
        fixture.owner.input_allocation.device,
        fixture.owner.input_allocation.allocation,
        fixture.owner.input_allocation.bytes,
    );
    drop(permit);

    assert!(matches!(
        result,
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::Alloc
        })
    ));
    assert!(session.allocation_is_live(key));
    fixture.owner.close().expect("owner cleanup");
    fixture.host.shutdown().expect("host shutdown");
}

#[test]
fn owner_rejects_a_same_key_allocation_with_a_different_state_token() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let fixture = execution_fixture(fixture::Behaviour::conforming());
    let super::ExecutionResourceOwner {
        execution,
        backend,
        device,
        executable,
        input_allocation,
        output_allocation,
        ..
    } = fixture.owner;
    let duplicate = super::AllocationFront::new(
        Rc::clone(&input_allocation.session),
        input_allocation.device,
        input_allocation.allocation,
        input_allocation.bytes,
    );
    let error = match ExecutionResourceOwner::new(
        execution,
        backend,
        device,
        executable,
        duplicate,
        output_allocation,
    ) {
        Err(error) => error,
        Ok(_) => panic!("a coincident raw allocation must not replace its live token"),
    };

    assert!(matches!(
        error.refusal(),
        PluginRefusal::MalformedBuffer {
            function: GroupFunction::Execute
        }
    ));
    let (
        retained_execution,
        retained_backend,
        retained_device,
        retained_executable,
        retained_duplicate,
        retained_output,
    ) = error.into_parts();
    retained_duplicate.finish(&Ok::<(), PluginRefusal>(()));
    retained_execution
        .unload_region(&retained_executable)
        .expect("the original executable remains bound");
    retained_execution
        .free(&input_allocation)
        .expect("the original input token remains owned");
    retained_execution
        .free(&retained_output)
        .expect("the original output token remains owned");
    retained_execution
        .close_device(&retained_device)
        .expect("device");
    retained_execution
        .destroy(&retained_backend)
        .expect("backend");
    fixture.host.shutdown().expect("host shutdown");
}

#[test]
fn execute_rejects_a_same_key_allocation_with_a_different_state_token_before_callback() {
    let _lock = fixture::behaviour_lock();
    EXECUTE_CALLS.store(0, Ordering::SeqCst);
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.executable.table.execute = Some(counted_execute);
    let fixture = execution_fixture_with_tables(tables);
    let duplicate = super::AllocationFront::new(
        Rc::clone(&fixture.owner.input_allocation.session),
        fixture.owner.input_allocation.device,
        fixture.owner.input_allocation.allocation,
        fixture.owner.input_allocation.bytes,
    );
    let input = super::ExecutionBufferBinding::new(
        &duplicate,
        0,
        16,
        0,
        super::repr::ExecutionBufferRepr::ACCESS_READ,
    )
    .expect("input binding");
    let output = super::ExecutionBufferBinding::new(
        fixture.owner.output_allocation(),
        0,
        16,
        1,
        super::repr::ExecutionBufferRepr::ACCESS_WRITE,
    )
    .expect("output binding");
    let inputs = [input];
    let outputs = [output];
    let buffers = super::ExecutionBuffersFront::new(&inputs, &outputs).expect("execution buffers");
    let world = ConformanceWorld::fixed();
    let (info, preconditions, contracts) = execute_info(&world, 111);
    let result = fixture.owner.execution().execute(
        fixture.owner.executable(),
        &info,
        &preconditions,
        &contracts,
        &[],
        &buffers,
    );

    assert!(matches!(
        result,
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::Execute
        })
    ));
    assert_eq!(EXECUTE_CALLS.load(Ordering::SeqCst), 0);

    let exact_input = super::ExecutionBufferBinding::new(
        fixture.owner.input_allocation(),
        0,
        16,
        0,
        super::repr::ExecutionBufferRepr::ACCESS_READ,
    )
    .expect("exact input binding");
    let exact_output = super::ExecutionBufferBinding::new(
        fixture.owner.output_allocation(),
        0,
        16,
        1,
        super::repr::ExecutionBufferRepr::ACCESS_WRITE,
    )
    .expect("exact output binding");
    let exact_inputs = [exact_input];
    let exact_outputs = [exact_output];
    let exact_buffers =
        super::ExecutionBuffersFront::new(&exact_inputs, &exact_outputs).expect("exact buffers");
    let (exact_info, exact_preconditions, exact_contracts) = execute_info(&world, 112);
    let exact_result = fixture
        .owner
        .execution()
        .execute(
            fixture.owner.executable(),
            &exact_info,
            &exact_preconditions,
            &exact_contracts,
            &[],
            &exact_buffers,
        )
        .expect("exact allocation tokens are accepted");
    assert_eq!(EXECUTE_CALLS.load(Ordering::SeqCst), 1);
    fixture
        .owner
        .execution()
        .wait_event(exact_result.event(), u64::MAX)
        .expect("exact event cleanup");
    duplicate.finish(&Ok::<(), PluginRefusal>(()));
    fixture.owner.close().expect("owner cleanup");
    fixture.host.shutdown().expect("host shutdown");
}

#[test]
fn allocation_parent_reuse_gets_a_fresh_typed_event_record() {
    let _lock = fixture::behaviour_lock();
    REUSE_ALLOC_CALLS.store(0, Ordering::SeqCst);
    REUSE_EVENT_CALLS.store(0, Ordering::SeqCst);
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.memory.table.alloc = Some(reuse_alloc);
    tables.memory.table.free = Some(reuse_free);
    tables.memory.table.copy_from_host = Some(reuse_copy_from_host);
    let fixture = execution_fixture_with_tables(tables);
    let execution = fixture.owner.execution().clone();
    let first = execution
        .copy_from_host(fixture.owner.input_allocation(), 0, &[7])
        .expect("first copy event");
    execution
        .wait_event(&first, u64::MAX)
        .expect("first event settles");
    execution
        .unload_region(fixture.owner.executable())
        .expect("unbind before parent retirement");
    execution
        .free(fixture.owner.input_allocation())
        .expect("first allocation retires");
    execution
        .free(fixture.owner.output_allocation())
        .expect("second allocation retires");

    let reused = execution
        .alloc(fixture.owner.device(), 32)
        .expect("lower registry legally reuses the allocation value");
    let second = execution
        .copy_from_host(&reused, 0, &[9])
        .expect("second copy event");
    let second_wait = execution.wait_event(&second, u64::MAX);
    if second_wait.is_err() {
        execution
            .session
            .call(GroupFunction::WaitEvent, |adapter| {
                adapter.wait_event(EventHandle::new(7100, 1), 0)
            })
            .expect("lower event remains settleable for failed typed witness cleanup");
    }
    execution.free(&reused).expect("reused allocation cleanup");
    execution
        .close_device(fixture.owner.device())
        .expect("device");
    execution.destroy(fixture.owner.backend()).expect("backend");
    fixture.host.shutdown().expect("shutdown");

    assert!(
        second_wait.is_ok(),
        "a new allocation lifetime reused an old retired typed event"
    );
    assert_eq!(REUSE_EVENT_CALLS.load(Ordering::SeqCst), 2);
}

#[test]
fn queue_parent_reuse_gets_a_fresh_typed_event_record() {
    let _lock = fixture::behaviour_lock();
    REUSE_EVENT_CALLS.store(0, Ordering::SeqCst);
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.queues_events.table.create_queue = Some(reuse_create_queue);
    tables.queues_events.table.destroy_queue = Some(reuse_destroy_queue);
    tables.queues_events.table.submit = Some(reuse_submit);
    let fixture = execution_fixture_with_tables(tables);
    let execution = fixture.owner.execution().clone();
    let queue = execution
        .create_queue(fixture.owner.device(), 0)
        .expect("first queue");
    let world = ConformanceWorld::fixed();
    let first_identity = conformance::identity_for(&world, 107);
    let first = execution
        .submit(&queue, &first_identity, &[])
        .expect("first submit event");
    execution
        .wait_event(&first, u64::MAX)
        .expect("first submit settles");
    execution
        .destroy_queue(&queue)
        .expect("first queue retires");
    let reused_queue = execution
        .create_queue(fixture.owner.device(), 0)
        .expect("lower registry legally reuses the queue value");
    let second_identity = conformance::identity_for(&world, 108);
    let second = execution
        .submit(&reused_queue, &second_identity, &[])
        .expect("second submit event");
    let second_wait = execution.wait_event(&second, u64::MAX);
    if second_wait.is_err() {
        execution
            .session
            .call(GroupFunction::WaitEvent, |adapter| {
                adapter.wait_event(EventHandle::new(7100, 1), 0)
            })
            .expect("lower event remains settleable for failed typed witness cleanup");
    }
    execution
        .destroy_queue(&reused_queue)
        .expect("second queue retires");
    fixture.owner.close().expect("execution owner cleanup");
    fixture.host.shutdown().expect("shutdown");

    assert!(
        second_wait.is_ok(),
        "a new queue lifetime reused an old retired typed event"
    );
    assert_eq!(REUSE_EVENT_CALLS.load(Ordering::SeqCst), 2);
}

#[test]
fn executable_parent_reuse_gets_a_fresh_typed_event_record() {
    let _lock = fixture::behaviour_lock();
    REUSE_EVENT_CALLS.store(0, Ordering::SeqCst);
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.executable.table.compile_region = Some(reuse_compile);
    tables.executable.table.unload_region = Some(reuse_unload);
    tables.executable.table.execute = Some(reuse_execute);
    let fixture = execution_fixture_with_tables(tables);
    let execution = fixture.owner.execution().clone();
    let world = ConformanceWorld::fixed();
    let (first_info, first_preconditions, first_contracts) = execute_info(&world, 109);
    let buffers = super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers");
    let first = execution
        .execute(
            fixture.owner.executable(),
            &first_info,
            &first_preconditions,
            &first_contracts,
            &[],
            &buffers,
        )
        .expect("first execute event");
    execution
        .wait_event(first.event(), u64::MAX)
        .expect("first execute settles");
    execution
        .unload_region(fixture.owner.executable())
        .expect("first executable retires");
    let reused_executable = execution
        .compile_region(fixture.owner.device(), &ArtifactRepr::NULL)
        .expect("lower registry legally reuses the executable value");
    let input = super::ExecutionBufferBinding::new(
        fixture.owner.input_allocation(),
        0,
        16,
        0,
        super::repr::ExecutionBufferRepr::ACCESS_READ,
    )
    .expect("input binding");
    let output = super::ExecutionBufferBinding::new(
        fixture.owner.output_allocation(),
        0,
        16,
        1,
        super::repr::ExecutionBufferRepr::ACCESS_WRITE,
    )
    .expect("output binding");
    execution
        .bind(
            &reused_executable,
            &conformance::bind_info(&world),
            &[input, output],
        )
        .expect("same allocation lifetimes can bind the new executable");
    let (second_info, second_preconditions, second_contracts) = execute_info(&world, 110);
    let second = execution
        .execute(
            &reused_executable,
            &second_info,
            &second_preconditions,
            &second_contracts,
            &[],
            &buffers,
        )
        .expect("second execute event");
    let second_wait = execution.wait_event(second.event(), u64::MAX);
    if second_wait.is_err() {
        execution
            .session
            .call(GroupFunction::WaitEvent, |adapter| {
                adapter.wait_event(EventHandle::new(7100, 1), 0)
            })
            .expect("lower event remains settleable for failed typed witness cleanup");
    }
    execution
        .unload_region(&reused_executable)
        .expect("second executable retires");
    execution
        .free(fixture.owner.input_allocation())
        .expect("input cleanup");
    execution
        .free(fixture.owner.output_allocation())
        .expect("output cleanup");
    execution
        .close_device(fixture.owner.device())
        .expect("device");
    execution.destroy(fixture.owner.backend()).expect("backend");
    fixture.host.shutdown().expect("shutdown");

    assert!(
        second_wait.is_ok(),
        "a new executable lifetime reused an old retired typed event"
    );
    assert_eq!(REUSE_EVENT_CALLS.load(Ordering::SeqCst), 2);
}

#[test]
fn state_parent_reuse_gets_a_fresh_typed_event_record() {
    let _lock = fixture::behaviour_lock();
    REUSE_EVENT_CALLS.store(0, Ordering::SeqCst);
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.state.table.materialize_state = Some(reuse_materialize);
    tables.state.table.release_state = Some(reuse_release_state);
    tables.state_tiering.table.prefetch_blocks = Some(reuse_prefetch);
    let fixture = execution_fixture_with_tables(tables);
    let execution = fixture.owner.execution().clone();
    let first_state = execution
        .materialize_state(fixture.owner.device(), conformance::requirement_for(1))
        .expect("first state");
    let range = BlockRangeRepr {
        first_block: 0,
        block_count: 1,
        tier: 0,
        reserved: 0,
    };
    let first = execution
        .prefetch_blocks(&first_state, range)
        .expect("first prefetch event");
    execution
        .wait_event(first.event(), u64::MAX)
        .expect("first prefetch settles");
    execution
        .release_state(&first_state)
        .expect("first state retires");
    let second_state = execution
        .materialize_state(fixture.owner.device(), conformance::requirement_for(1))
        .expect("lower registry legally reuses the state value");
    let second = execution
        .prefetch_blocks(&second_state, range)
        .expect("second prefetch event");
    let second_wait = execution.wait_event(second.event(), u64::MAX);
    if second_wait.is_err() {
        execution
            .session
            .call(GroupFunction::WaitEvent, |adapter| {
                adapter.wait_event(EventHandle::new(7100, 1), 0)
            })
            .expect("lower event remains settleable for failed typed witness cleanup");
    }
    execution
        .release_state(&second_state)
        .expect("second state retires");
    fixture.owner.close().expect("execution owner cleanup");
    fixture.host.shutdown().expect("shutdown");

    assert!(
        second_wait.is_ok(),
        "a new state lifetime reused an old retired typed event"
    );
    assert_eq!(REUSE_EVENT_CALLS.load(Ordering::SeqCst), 2);
}

#[test]
fn repeated_submit_of_one_identity_shares_one_typed_event_lifecycle() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (host, execution) = execution();
    let world = ConformanceWorld::fixed();
    let backend = execution.create(world.create_info(1)).expect("backend");
    let device = execution
        .open_device(&backend, world.physical_device, world.security)
        .expect("device");
    let queue = execution.create_queue(&device, 0).expect("queue");
    let identity = conformance::identity_for(&world, 77);
    let first = execution
        .submit(&queue, &identity, &[])
        .expect("first submit");
    let second = execution
        .submit(&queue, &identity, &[])
        .expect("replay submit");
    execution.wait_event(&first, u64::MAX).expect("first wait");
    assert!(matches!(
        execution.wait_event(&second, u64::MAX),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::WaitEvent,
            status: Status::ALREADY_RELEASED,
        })
    ));
    execution.destroy_queue(&queue).expect("queue");
    execution.close_device(&device).expect("device");
    execution.destroy(&backend).expect("backend");
    host.shutdown().expect("host shutdown");
}

#[test]
fn execute_refuses_cached_identity_security_and_empty_output() {
    let _lock = fixture::behaviour_lock();
    let world = ConformanceWorld::fixed();
    let first = execution_fixture(fixture::Behaviour::conforming());
    let (info, preconditions, contracts) = execute_info(&world, 1);
    let result = first
        .owner
        .execution()
        .execute(
            first.owner.executable(),
            &info,
            &preconditions,
            &contracts,
            &[],
            &super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers"),
        )
        .expect("an execution without output buffers is a valid fixture call");
    first
        .owner
        .execution()
        .wait_event(result.event(), u64::MAX)
        .expect("event");
    first.owner.close().expect("owner cleanup");
    first.host.shutdown().expect("host shutdown");

    let cached = execution_fixture(fixture::Behaviour {
        cache_preconditions: true,
        ..fixture::Behaviour::conforming()
    });
    let (first_info, first_preconditions, first_contracts) = execute_info(&world, 1);
    let first_result = cached
        .owner
        .execution()
        .execute(
            cached.owner.executable(),
            &first_info,
            &first_preconditions,
            &first_contracts,
            &[],
            &super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers"),
        )
        .expect("first cached call");
    cached
        .owner
        .execution()
        .wait_event(first_result.event(), u64::MAX)
        .expect("first event");
    let (second_info, second_preconditions, second_contracts) = execute_info(&world, 2);
    assert!(matches!(
        cached.owner.execution().execute(
            cached.owner.executable(),
            &second_info,
            &second_preconditions,
            &second_contracts,
            &[],
            &super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers"),
        ),
        Err(PluginRefusal::PreconditionsCached { .. })
            | Err(PluginRefusal::PreconditionDigestCached(_))
    ));
    assert!(cached.owner.execution().terminally_fenced());

    let altered = execution_fixture(fixture::Behaviour {
        alter_security: true,
        ..fixture::Behaviour::conforming()
    });
    let (altered_info, altered_preconditions, altered_contracts) = execute_info(&world, 3);
    assert!(matches!(
        altered.owner.execution().execute(
            altered.owner.executable(),
            &altered_info,
            &altered_preconditions,
            &altered_contracts,
            &[],
            &super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers"),
        ),
        Err(PluginRefusal::SecurityContextAltered { .. })
            | Err(PluginRefusal::TenantAltered { .. })
    ));
    assert!(altered.owner.execution().terminally_fenced());
}

#[test]
fn malformed_successful_handle_outputs_fence_the_typed_session() {
    let _lock = fixture::behaviour_lock();
    let cases = [
        ("backend", MalformedOutput::Backend),
        ("device", MalformedOutput::Device),
        ("allocation", MalformedOutput::Allocation),
        ("queue", MalformedOutput::Queue),
        ("event", MalformedOutput::Event),
        ("executable", MalformedOutput::Executable),
        ("state", MalformedOutput::State),
        ("store", MalformedOutput::Store),
    ];
    for (label, output) in cases {
        fixture::configure(fixture::Behaviour::conforming());
        let mut tables = fixture::conforming_tables();
        match output {
            MalformedOutput::Backend => tables.core.create = Some(malformed_backend),
            MalformedOutput::Device => tables.core.open_device = Some(malformed_device),
            MalformedOutput::Allocation => tables.memory.table.alloc = Some(malformed_allocation),
            MalformedOutput::Queue => {
                tables.queues_events.table.create_queue = Some(malformed_queue)
            }
            MalformedOutput::Event => tables.queues_events.table.submit = Some(malformed_event),
            MalformedOutput::Executable => {
                tables.executable.table.compile_region = Some(malformed_executable)
            }
            MalformedOutput::State => tables.state.table.materialize_state = Some(malformed_state),
            MalformedOutput::Store => {
                tables.persistent_state.table.open_store = Some(malformed_store)
            }
        }
        let adapter = InProcessAdapter::new(tables, 1).expect("tables are admitted");
        let host = TrustedExecutionHost::from_owned(Box::new(adapter), 1, test_event_policy())
            .expect("host");
        let execution = host.execution();
        let world = ConformanceWorld::fixed();
        let backend = execution.create(world.create_info(1));
        let refusal = match output {
            MalformedOutput::Backend => backend.expect_err("malformed backend must refuse"),
            MalformedOutput::Device => execution
                .open_device(
                    &backend.expect("backend"),
                    world.physical_device,
                    world.security,
                )
                .expect_err("malformed device must refuse"),
            MalformedOutput::Allocation => {
                let backend = backend.expect("backend");
                let device = execution
                    .open_device(&backend, world.physical_device, world.security)
                    .expect("device");
                execution
                    .alloc(&device, 16)
                    .expect_err("malformed allocation must refuse")
            }
            MalformedOutput::Queue => {
                let backend = backend.expect("backend");
                let device = execution
                    .open_device(&backend, world.physical_device, world.security)
                    .expect("device");
                execution
                    .create_queue(&device, 0)
                    .expect_err("malformed queue must refuse")
            }
            MalformedOutput::Event => {
                let backend = backend.expect("backend");
                let device = execution
                    .open_device(&backend, world.physical_device, world.security)
                    .expect("device");
                let queue = execution.create_queue(&device, 0).expect("queue");
                execution
                    .submit(&queue, &conformance::identity_for(&world, 1), &[])
                    .expect_err("malformed event must refuse")
            }
            MalformedOutput::Executable => {
                let backend = backend.expect("backend");
                let device = execution
                    .open_device(&backend, world.physical_device, world.security)
                    .expect("device");
                execution
                    .compile_region(
                        &device,
                        &ArtifactRepr::from_hash(conformance::region_address()),
                    )
                    .expect_err("malformed executable must refuse")
            }
            MalformedOutput::State => {
                let backend = backend.expect("backend");
                let device = execution
                    .open_device(&backend, world.physical_device, world.security)
                    .expect("device");
                execution
                    .materialize_state(&device, conformance::requirement_for(1))
                    .expect_err("malformed state must refuse")
            }
            MalformedOutput::Store => {
                let backend = backend.expect("backend");
                let device = execution
                    .open_device(&backend, world.physical_device, world.security)
                    .expect("device");
                execution
                    .open_store(&device, 1)
                    .expect_err("malformed store must refuse")
            }
        };
        assert!(
            matches!(
                &refusal,
                PluginRefusal::MalformedBuffer { .. } | PluginRefusal::MissingOutput { .. }
            ),
            "{label}: {refusal:?}"
        );
        assert!(execution.terminally_fenced(), "{label} did not fence");
    }
}

#[test]
fn call_held_rejects_a_permit_from_another_session() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (_host_a, execution_a) = execution();
    let (_host_b, execution_b) = execution();
    let permit = execution_a
        .session
        .enter(GroupFunction::Health)
        .expect("first session owns its gate");
    assert!(matches!(
        execution_b
            .session
            .call_held(&permit, GroupFunction::Health, |_adapter| Ok::<
                (),
                PluginRefusal,
            >(())),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::Health,
            status: Status::BUSY,
        })
    ));
}

#[test]
fn one_gate_permit_allows_one_dispatch_only() {
    let _lock = fixture::behaviour_lock();
    PERMIT_DISPATCHES.store(0, Ordering::SeqCst);
    fixture::configure(fixture::Behaviour::conforming());
    let (_host, execution) = execution();
    let permit = execution
        .session
        .enter(GroupFunction::Health)
        .expect("the permit owns the gate");
    execution
        .session
        .call_held(&permit, GroupFunction::Health, |_adapter| {
            PERMIT_DISPATCHES.fetch_add(1, Ordering::SeqCst);
            Ok::<(), PluginRefusal>(())
        })
        .expect("the permit dispatches once");
    assert!(matches!(
        execution.session.call_held(
            &permit,
            GroupFunction::Health,
            |_adapter| -> Result<(), PluginRefusal> {
                panic!("a consumed permit dispatched twice")
            }
        ),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::Health,
            status: Status::BUSY,
        })
    ));
    drop(permit);
    assert_eq!(PERMIT_DISPATCHES.load(Ordering::SeqCst), 1);
}

#[test]
fn owner_rejects_retired_and_cleanup_pending_components_before_dispatch() {
    let _lock = fixture::behaviour_lock();
    for pending in [false, true] {
        let fixture = execution_fixture(fixture::Behaviour::conforming());
        let super::ExecutionResourceOwner {
            execution,
            backend,
            device,
            executable,
            input_allocation,
            output_allocation,
            ..
        } = fixture.owner;
        device.state.set(if pending {
            super::ChildState::CleanupPending
        } else {
            super::ChildState::Retired
        });
        let error = match ExecutionResourceOwner::new(
            execution,
            backend,
            device,
            executable,
            input_allocation,
            output_allocation,
        ) {
            Ok(_) => panic!("a non-live component entered the owner"),
            Err(error) => error,
        };
        assert!(matches!(
            error.refusal(),
            PluginRefusal::PluginRefused {
                function: GroupFunction::Execute,
                status: Status::ALREADY_RELEASED | Status::BUSY,
            } | PluginRefusal::MalformedBuffer {
                function: GroupFunction::Execute
            }
        ));
        let (
            retained_execution,
            retained_backend,
            retained_device,
            retained_executable,
            retained_input,
            retained_output,
        ) = error.into_parts();
        assert!(Rc::ptr_eq(
            &retained_execution.session,
            &retained_backend.session
        ));
        assert!(Rc::ptr_eq(
            &retained_execution.session,
            &retained_device.session
        ));
        assert!(Rc::ptr_eq(
            &retained_execution.session,
            &retained_executable.session
        ));
        assert!(Rc::ptr_eq(
            &retained_execution.session,
            &retained_input.session
        ));
        assert!(Rc::ptr_eq(
            &retained_execution.session,
            &retained_output.session
        ));
    }
}

#[test]
fn owner_construction_rejects_each_retired_component_and_terminal_execution() {
    let _lock = fixture::behaviour_lock();
    for pending in [false, true] {
        for component in 0..5 {
            let fixture = execution_fixture(fixture::Behaviour::conforming());
            let super::ExecutionResourceOwner {
                execution,
                backend,
                device,
                executable,
                input_allocation,
                output_allocation,
                ..
            } = fixture.owner;
            let state = if pending {
                super::ChildState::CleanupPending
            } else {
                super::ChildState::Retired
            };
            match component {
                0 => backend.state.set(state),
                1 => device.state.set(state),
                2 => executable.state.set(state),
                3 => input_allocation.state.set(state),
                4 => output_allocation.state.set(state),
                _ => unreachable!(),
            }
            let error = match ExecutionResourceOwner::new(
                execution,
                backend,
                device,
                executable,
                input_allocation,
                output_allocation,
            ) {
                Err(error) => error,
                Ok(_) => panic!("a retired owner component must not be admitted"),
            };
            assert!(matches!(
                error.refusal(),
                PluginRefusal::PluginRefused {
                    function: GroupFunction::Execute,
                    status: Status::ALREADY_RELEASED | Status::BUSY,
                } | PluginRefusal::MalformedBuffer {
                    function: GroupFunction::Execute
                }
            ));
            let _retained = error.into_parts();
        }
    }

    let fixture = execution_fixture(fixture::Behaviour::conforming());
    let super::ExecutionResourceOwner {
        execution,
        backend,
        device,
        executable,
        input_allocation,
        output_allocation,
        ..
    } = fixture.owner;
    execution.session.fence();
    let error = match ExecutionResourceOwner::new(
        execution,
        backend,
        device,
        executable,
        input_allocation,
        output_allocation,
    ) {
        Err(error) => error,
        Ok(_) => panic!("a fenced execution must not admit an owner"),
    };
    assert!(matches!(error.refusal(), PluginRefusal::StatePoisoned));
    let _retained = error.into_parts();
}

#[test]
fn execute_refuses_a_successful_callback_that_writes_no_declared_output() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.executable.table.execute = Some(zero_output_execute);
    let fixture = execution_fixture_with_tables(tables);
    let world = ConformanceWorld::fixed();
    let input = super::ExecutionBufferBinding::new(
        fixture.owner.input_allocation(),
        0,
        16,
        0,
        super::repr::ExecutionBufferRepr::ACCESS_READ,
    )
    .expect("input binding");
    let output = super::ExecutionBufferBinding::new(
        fixture.owner.output_allocation(),
        0,
        16,
        1,
        super::repr::ExecutionBufferRepr::ACCESS_WRITE,
    )
    .expect("output binding");
    let preconditions = [conformance::requirement_for(2)];
    let contracts = [super::repr::ContentHashRepr::ZERO];
    let inputs = [input.repr];
    let outputs = [output.repr];
    let info = ExecuteInfoRepr {
        struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
        identity: conformance::identity_for(&world, 88),
        exact_preconditions: SliceRepr::of(&preconditions),
        publication_contracts: SliceRepr::of(&contracts),
        inputs: SliceRepr::of(&inputs),
        outputs: SliceRepr::of(&outputs),
    };
    let input_bindings = [input];
    let output_bindings = [output];
    let buffers =
        super::ExecutionBuffersFront::new(&input_bindings, &output_bindings).expect("buffers");
    let outcome = fixture.owner.execution().execute(
        fixture.owner.executable(),
        &info,
        &preconditions,
        &contracts,
        &[],
        &buffers,
    );
    assert!(matches!(
        outcome,
        Err(PluginRefusal::ExecutionOutputUnaccounted {
            offered: 16,
            reported: 0,
        })
    ));
    assert!(fixture.owner.execution().terminally_fenced());
}

#[test]
fn owner_close_drains_an_event_created_after_owner_construction() {
    let _lock = fixture::behaviour_lock();
    let fixture = execution_fixture(fixture::Behaviour::conforming());
    let world = ConformanceWorld::fixed();
    let (info, preconditions, contracts) = execute_info(&world, 101);
    let buffers = super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers");
    let result = fixture
        .owner
        .execution()
        .execute(
            fixture.owner.executable(),
            &info,
            &preconditions,
            &contracts,
            &[],
            &buffers,
        )
        .expect("execute creates a pending event");
    drop(result);
    fixture
        .owner
        .close()
        .expect("owner close drains events before releasing resources");
    fixture.host.shutdown().expect("shutdown after event drain");
}

#[test]
fn owner_close_retains_resources_for_a_retryable_event_wait() {
    let _lock = fixture::behaviour_lock();
    RETRY_WAIT_CALLS.store(0, Ordering::SeqCst);
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.queues_events.table.wait_event = Some(retry_wait_event);
    let fixture = execution_fixture_with_tables(tables);
    let world = ConformanceWorld::fixed();
    let (info, preconditions, contracts) = execute_info(&world, 102);
    let buffers = super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers");
    let result = fixture
        .owner
        .execution()
        .execute(
            fixture.owner.executable(),
            &info,
            &preconditions,
            &contracts,
            &[],
            &buffers,
        )
        .expect("execute creates a pending event");
    drop(result);
    let retained = fixture
        .owner
        .close()
        .expect_err("a transient wait refusal retains the owner");
    assert!(matches!(
        retained.refusal(),
        PluginRefusal::PluginRefused {
            function: GroupFunction::WaitEvent,
            status: Status::BUSY,
        }
    ));
    retained
        .retry_close()
        .expect("the retained owner retries the event and cleanup");
    fixture.host.shutdown().expect("shutdown after retry");
    assert_eq!(RETRY_WAIT_CALLS.load(Ordering::SeqCst), 2);
}

#[test]
fn event_retirement_removes_only_its_own_record() {
    // ADR-0036: a successful wait retires the typed front and drops exactly that event's record,
    // by its key. It used to leave the record for the producer's retirement to prune, and this
    // test held the map borrowed across the wait to show the wait did not touch it at all.
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let fixture = execution_fixture(fixture::Behaviour::conforming());
    let execution = fixture.owner.execution().clone();
    let world = ConformanceWorld::fixed();
    let buffers = super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers");
    let mut events = Vec::new();
    for intent in 121..124 {
        let (info, preconditions, contracts) = execute_info(&world, intent);
        events.push(
            execution
                .execute(
                    fixture.owner.executable(),
                    &info,
                    &preconditions,
                    &contracts,
                    &[],
                    &buffers,
                )
                .expect("event"),
        );
    }
    assert_eq!(execution.session.events.borrow().len(), 3);
    execution
        .wait_event(events[1].event(), 0)
        .expect("event retirement");
    assert_eq!(events[1].event.state.get(), super::ChildState::Retired);
    let records = execution.session.events.borrow();
    assert_eq!(records.len(), 2);
    assert!(!records.contains_key(&events[1].event.handle));
    assert!(records.contains_key(&events[0].event.handle));
    assert!(records.contains_key(&events[2].event.handle));
    drop(records);
    // The retired front answers for itself; nothing reaches the adapter.
    assert!(matches!(
        execution.wait_event(events[1].event(), 0),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::WaitEvent,
            status: Status::ALREADY_RELEASED,
        })
    ));
    fixture.owner.close().expect("owner cleanup");
    fixture.host.shutdown().expect("host shutdown");
}

#[test]
fn owner_close_retries_then_releases_in_dependency_order() {
    let _lock = fixture::behaviour_lock();
    for counter in [
        &CLEANUP_SEQUENCE,
        &CLEANUP_WAIT_FIRST,
        &CLEANUP_WAIT_RETRY,
        &CLEANUP_UNLOAD,
        &CLEANUP_FREE_FIRST,
        &CLEANUP_FREE_SECOND,
        &CLEANUP_CLOSE,
        &CLEANUP_DESTROY,
    ] {
        counter.store(0, Ordering::SeqCst);
    }
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.queues_events.table.wait_event = Some(traced_wait_event);
    tables.executable.table.unload_region = Some(traced_unload_region);
    tables.memory.table.free = Some(traced_free);
    tables.core.close_device = Some(traced_close_device);
    tables.core.destroy = Some(traced_destroy);
    let fixture = execution_fixture_with_tables(tables);
    let world = ConformanceWorld::fixed();
    let (info, preconditions, contracts) = execute_info(&world, 103);
    let buffers = super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers");
    let result = fixture
        .owner
        .execution()
        .execute(
            fixture.owner.executable(),
            &info,
            &preconditions,
            &contracts,
            &[],
            &buffers,
        )
        .expect("execute creates a pending event");
    drop(result);

    let retained = fixture
        .owner
        .close()
        .expect_err("the first event wait is retryable");
    retained
        .retry_close()
        .expect("the second wait permits ordered cleanup");
    fixture
        .host
        .shutdown()
        .expect("shutdown after ordered cleanup");

    assert_eq!(CLEANUP_WAIT_FIRST.load(Ordering::SeqCst), 1);
    assert_eq!(CLEANUP_WAIT_RETRY.load(Ordering::SeqCst), 2);
    assert_eq!(CLEANUP_UNLOAD.load(Ordering::SeqCst), 3);
    assert_eq!(CLEANUP_FREE_FIRST.load(Ordering::SeqCst), 4);
    assert_eq!(CLEANUP_FREE_SECOND.load(Ordering::SeqCst), 5);
    assert_eq!(CLEANUP_CLOSE.load(Ordering::SeqCst), 6);
    assert_eq!(CLEANUP_DESTROY.load(Ordering::SeqCst), 7);
}

#[test]
fn owner_close_retries_after_partial_release_without_repeating_completed_steps() {
    let _lock = fixture::behaviour_lock();
    for counter in [
        &CLEANUP_SEQUENCE,
        &CLEANUP_FREE_FIRST,
        &CLEANUP_FREE_SECOND,
        &CLEANUP_UNLOAD,
        &CLEANUP_CLOSE,
        &CLEANUP_DESTROY,
    ] {
        counter.store(0, Ordering::SeqCst);
    }
    PARTIAL_FREE_CALLS.store(0, Ordering::SeqCst);
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.executable.table.unload_region = Some(traced_unload_region);
    tables.memory.table.free = Some(partial_free);
    tables.core.close_device = Some(traced_close_device);
    tables.core.destroy = Some(traced_destroy);
    let fixture = execution_fixture_with_tables(tables);
    let world = ConformanceWorld::fixed();
    let (info, preconditions, contracts) = execute_info(&world, 105);
    let buffers = super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers");
    let result = fixture
        .owner
        .execution()
        .execute(
            fixture.owner.executable(),
            &info,
            &preconditions,
            &contracts,
            &[],
            &buffers,
        )
        .expect("execute creates a pending event");
    drop(result);

    let retained = fixture
        .owner
        .close()
        .expect_err("the second release is retryable after the first release");
    assert!(matches!(
        retained.refusal(),
        PluginRefusal::PluginRefused {
            function: GroupFunction::Free,
            status: Status::BUSY,
        }
    ));
    retained
        .retry_close()
        .expect("retry completes only the unfinished release and tail cleanup");
    fixture
        .host
        .shutdown()
        .expect("shutdown after partial cleanup");

    assert_eq!(PARTIAL_FREE_CALLS.load(Ordering::SeqCst), 3);
    assert_eq!(CLEANUP_UNLOAD.load(Ordering::SeqCst), 1);
    assert_eq!(CLEANUP_FREE_FIRST.load(Ordering::SeqCst), 2);
    assert_eq!(CLEANUP_FREE_SECOND.load(Ordering::SeqCst), 4);
    assert_eq!(CLEANUP_CLOSE.load(Ordering::SeqCst), 5);
    assert_eq!(CLEANUP_DESTROY.load(Ordering::SeqCst), 6);
}

#[test]
fn uncertain_close_fences_owner_and_does_not_retry_or_dispatch() {
    let _lock = fixture::behaviour_lock();
    UNCERTAIN_WAIT_CALLS.store(0, Ordering::SeqCst);
    UNCERTAIN_CREATE_CALLS.store(0, Ordering::SeqCst);
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.queues_events.table.wait_event = Some(uncertain_wait_event);
    tables.core.create = Some(counted_create);
    let fixture = execution_fixture_with_tables(tables);
    let execution = fixture.owner.execution().clone();
    let world = ConformanceWorld::fixed();
    let (info, preconditions, contracts) = execute_info(&world, 104);
    let buffers = super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers");
    let result = execution
        .execute(
            fixture.owner.executable(),
            &info,
            &preconditions,
            &contracts,
            &[],
            &buffers,
        )
        .expect("execute creates a pending event");
    drop(result);

    let retained = fixture
        .owner
        .close()
        .expect_err("device loss makes cleanup uncertain");
    assert!(matches!(
        retained.refusal(),
        PluginRefusal::PluginRefused {
            function: GroupFunction::WaitEvent,
            status: Status::DEVICE_LOST,
        }
    ));
    assert!(execution.terminally_fenced());
    let retained = retained
        .retry_close()
        .expect_err("uncertain cleanup cannot be replayed");
    drop(retained);
    assert_eq!(UNCERTAIN_WAIT_CALLS.load(Ordering::SeqCst), 1);
    assert!(matches!(
        execution.create(create_info()),
        Err(PluginRefusal::StatePoisoned)
    ));
    assert_eq!(UNCERTAIN_WAIT_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(UNCERTAIN_CREATE_CALLS.load(Ordering::SeqCst), 1);
}

#[test]
fn nested_typed_call_is_refused_while_the_outer_call_holds_the_gate() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (host, execution) = execution();
    let backend = execution.create(create_info()).expect("backend");
    let device = execution
        .open_device(
            &backend,
            7,
            crate::plugin::repr::SecurityEnvelope {
                security_context: 11,
                tenant: 23,
            },
        )
        .expect("device");
    let outcome = execution.session.call(GroupFunction::Health, |_adapter| {
        execution.health(&device).map(|_| ())
    });
    assert!(matches!(
        outcome,
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::Health,
            status: Status::BUSY,
        })
    ));
    execution.close_device(&device).expect("device");
    execution.destroy(&backend).expect("backend");
    host.shutdown().expect("shutdown");
}

#[test]
fn repeated_execute_of_one_identity_shares_one_typed_event_lifecycle() {
    let _lock = fixture::behaviour_lock();
    EXECUTE_CALLS.store(0, Ordering::SeqCst);
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.executable.table.execute = Some(counted_execute);
    let fixture = execution_fixture_with_tables(tables);
    let world = ConformanceWorld::fixed();
    let (info, preconditions, contracts) = execute_info(&world, 77);
    let buffers = super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers");
    let first = fixture
        .owner
        .execution()
        .execute(
            fixture.owner.executable(),
            &info,
            &preconditions,
            &contracts,
            &[],
            &buffers,
        )
        .expect("first execute");
    let second = fixture
        .owner
        .execution()
        .execute(
            fixture.owner.executable(),
            &info,
            &preconditions,
            &contracts,
            &[],
            &buffers,
        )
        .expect("duplicate execute shares the live event");
    assert_eq!(EXECUTE_CALLS.load(Ordering::SeqCst), 1);
    fixture
        .owner
        .execution()
        .wait_event(second.event(), u64::MAX)
        .expect("the shared event settles once");
    drop(first);
    drop(second);
    fixture
        .owner
        .close()
        .expect("owner closes after the shared event settles");
    fixture.host.shutdown().expect("shutdown");
}

#[test]
fn same_lifetime_retired_event_refuses_without_lower_dispatch() {
    let _lock = fixture::behaviour_lock();
    RETIRED_EVENT_WAIT_CALLS.store(0, Ordering::SeqCst);
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.queues_events.table.wait_event = Some(retired_event_wait);
    let fixture = execution_fixture_with_tables(tables);
    let execution = fixture.owner.execution().clone();
    let world = ConformanceWorld::fixed();
    let (info, preconditions, contracts) = execute_info(&world, 111);
    let buffers = super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers");
    let result = execution
        .execute(
            fixture.owner.executable(),
            &info,
            &preconditions,
            &contracts,
            &[],
            &buffers,
        )
        .expect("execute event");
    let handle = result.event.handle;
    let metadata = {
        let events = execution.session.events.borrow();
        let record = events.get(&handle).expect("event record");
        super::EventMetadata {
            parent: record.parent,
            parent_token: Rc::clone(&record.parent_token),
            allocations: record.allocations.clone(),
            allocation_tokens: record.allocation_tokens.iter().map(Rc::clone).collect(),
            dedupe: record.dedupe.clone(),
        }
    };
    result.event.state.set(super::ChildState::Retired);
    let session = Rc::clone(&execution.session);
    assert!(matches!(
        session.call_validate(
            GroupFunction::Execute,
            |_adapter| Ok::<(), PluginRefusal>(()),
            |_| {
                super::EventFront::new(
                    Rc::clone(&session),
                    handle,
                    metadata,
                    GroupFunction::Execute,
                )
                .map(|_| ())
            },
        ),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::Execute,
        })
    ));
    assert!(execution.terminally_fenced());
    assert!(matches!(
        execution.create(create_info()),
        Err(PluginRefusal::StatePoisoned)
    ));
    assert_eq!(RETIRED_EVENT_WAIT_CALLS.load(Ordering::SeqCst), 0);
}

#[test]
fn waited_events_leave_no_record_for_their_producer_to_prune() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let fixture = execution_fixture(fixture::Behaviour::conforming());
    let execution = fixture.owner.execution().clone();
    let world = ConformanceWorld::fixed();
    let (first_info, first_preconditions, first_contracts) = execute_info(&world, 112);
    let buffers = super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers");
    let first = execution
        .execute(
            fixture.owner.executable(),
            &first_info,
            &first_preconditions,
            &first_contracts,
            &[],
            &buffers,
        )
        .expect("first event");
    let first_handle = first.event.handle;
    execution
        .wait_event(first.event(), u64::MAX)
        .expect("first event settles");
    // ADR-0036: the wait retired the front and dropped its record; the producer has none left.
    assert_eq!(execution.session.events.borrow().len(), 0);
    assert_eq!(first.event.state.get(), super::ChildState::Retired);

    execution
        .unload_region(fixture.owner.executable())
        .expect("retired producer prunes its event record");
    assert_eq!(execution.session.events.borrow().len(), 0);
    assert_eq!(first.event.state.get(), super::ChildState::Retired);

    let second_executable = execution
        .compile_region(fixture.owner.device(), &ArtifactRepr::NULL)
        .expect("second producer");
    let input = super::ExecutionBufferBinding::new(
        fixture.owner.input_allocation(),
        0,
        16,
        0,
        super::repr::ExecutionBufferRepr::ACCESS_READ,
    )
    .expect("input binding");
    let output = super::ExecutionBufferBinding::new(
        fixture.owner.output_allocation(),
        0,
        16,
        1,
        super::repr::ExecutionBufferRepr::ACCESS_WRITE,
    )
    .expect("output binding");
    execution
        .bind(
            &second_executable,
            &conformance::bind_info(&world),
            &[input, output],
        )
        .expect("second producer binding");
    let (second_info, second_preconditions, second_contracts) = execute_info(&world, 113);
    let second = execution
        .execute(
            &second_executable,
            &second_info,
            &second_preconditions,
            &second_contracts,
            &[],
            &buffers,
        )
        .expect("second event");
    assert_ne!(first_handle, second.event.handle);
    execution
        .wait_event(second.event(), u64::MAX)
        .expect("second event settles");
    assert_eq!(execution.session.events.borrow().len(), 0);
    execution
        .unload_region(&second_executable)
        .expect("second producer retires");
    assert_eq!(execution.session.events.borrow().len(), 0);
    execution
        .free(fixture.owner.input_allocation())
        .expect("input");
    execution
        .free(fixture.owner.output_allocation())
        .expect("output");
    execution
        .close_device(fixture.owner.device())
        .expect("device");
    execution.destroy(fixture.owner.backend()).expect("backend");
    fixture.host.shutdown().expect("shutdown");
}

#[test]
fn allocation_token_retirement_preserves_live_pending_and_retired_producer_events() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let fixture = execution_fixture(fixture::Behaviour::conforming());
    let execution = fixture.owner.execution().clone();
    let world = ConformanceWorld::fixed();
    let input = super::ExecutionBufferBinding::new(
        fixture.owner.input_allocation(),
        0,
        16,
        0,
        super::repr::ExecutionBufferRepr::ACCESS_READ,
    )
    .expect("input binding");
    let output = super::ExecutionBufferBinding::new(
        fixture.owner.output_allocation(),
        0,
        16,
        1,
        super::repr::ExecutionBufferRepr::ACCESS_WRITE,
    )
    .expect("output binding");
    let bindings = [input, output];
    let buffers =
        super::ExecutionBuffersFront::new(&bindings[..1], &bindings[1..]).expect("bound buffers");
    let mut events = Vec::new();
    for intent in 114..117 {
        let (info, preconditions, contracts) = execute_info(&world, intent);
        events.push(
            execution
                .execute(
                    fixture.owner.executable(),
                    &info,
                    &preconditions,
                    &contracts,
                    &[],
                    &buffers,
                )
                .expect("producer event"),
        );
    }
    events[1].event.state.set(super::ChildState::CleanupPending);
    events[2].event.state.set(super::ChildState::Retired);
    fixture
        .owner
        .input_allocation
        .finish(&Ok::<(), PluginRefusal>(()));
    fixture
        .owner
        .output_allocation
        .finish(&Ok::<(), PluginRefusal>(()));

    let records = execution.session.events.borrow();
    assert_eq!(records.len(), 3);
    assert!(
        records
            .values()
            .any(|record| record.state.get() == super::ChildState::Live)
    );
    assert!(
        records
            .values()
            .any(|record| record.state.get() == super::ChildState::CleanupPending)
    );
    assert!(
        records
            .values()
            .any(|record| record.state.get() == super::ChildState::Retired)
    );
    drop(records);

    fixture
        .owner
        .executable
        .finish(&Ok::<(), PluginRefusal>(()));
    let records = execution.session.events.borrow();
    assert_eq!(records.len(), 2);
    assert!(
        records
            .values()
            .all(|record| record.state.get() != super::ChildState::Retired)
    );
    assert!(
        records
            .values()
            .any(|record| record.state.get() == super::ChildState::Live)
    );
    assert!(
        records
            .values()
            .any(|record| record.state.get() == super::ChildState::CleanupPending)
    );
}

#[test]
fn lower_terminal_success_is_converted_and_fences_before_next_dispatch() {
    let _lock = fixture::behaviour_lock();
    LOWER_TERMINAL_COPY_CALLS.store(0, Ordering::SeqCst);
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.memory.table.copy_from_host = Some(lower_terminal_copy);
    let fixture = execution_fixture_with_tables(tables);
    let execution = fixture.owner.execution().clone();
    let device = fixture.owner.device.handle;
    let allocation = fixture.owner.input_allocation.allocation;
    let permit = execution
        .session
        .enter(GroupFunction::CopyFromHost)
        .expect("outer call owns the gate");
    let outcome = execution
        .session
        .call_held(&permit, GroupFunction::CopyFromHost, |adapter| {
            let lower = adapter.copy_from_host(device, allocation, 0, &[7]);
            assert!(matches!(
                lower,
                Err(PluginRefusal::PluginRefused {
                    function: GroupFunction::CopyFromHost,
                    status: Status::DEVICE_LOST,
                })
            ));
            Ok::<(), PluginRefusal>(())
        });
    drop(permit);
    assert!(matches!(outcome, Err(PluginRefusal::StatePoisoned)));
    assert!(execution.terminally_fenced());
    assert_eq!(LOWER_TERMINAL_COPY_CALLS.load(Ordering::SeqCst), 1);
    assert!(matches!(
        execution.create(create_info()),
        Err(PluginRefusal::StatePoisoned)
    ));
    assert_eq!(LOWER_TERMINAL_COPY_CALLS.load(Ordering::SeqCst), 1);
}

#[cfg(unix)]
#[path = "session_retention_worker_tests.rs"]
mod session_retention_worker_tests;

/// **The typed session carries the three placement words, and a device front it closed or another
/// session opened is refused before the plugin is reached** (ADR-0039).
///
/// **Mutation.** Drop `same_session` or the device front's own check from any of the three: its
/// row answers the plugin's figures instead of the refusal, and fails.
#[test]
fn the_placement_words_ride_the_typed_session_and_refuse_a_front_it_cannot_use() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (other_host, other) = execution();
    let (host, execution) = execution();
    let backend = execution.create(create_info()).expect("backend");
    let device = execution
        .open_device(&backend, 7, create_info().security)
        .expect("device");
    // **The other session opens a device of its own**, so the lower adapter behind it knows a
    // device of the same handle: only the typed session's own check tells the two apart.
    let other_backend = other.create(create_info()).expect("the other backend");
    let other_device = other
        .open_device(&other_backend, 7, create_info().security)
        .expect("the other device");
    let shape = conformance::conformance_shape();
    let fp16 = crate::plugin::repr::KvBlockBytesRepr::ENCODING_FP16;
    let figures = execution
        .placement_capabilities(&device)
        .expect("the device is described");
    assert_eq!(figures.device_total, fixture::FIXTURE_DEVICE_BYTES);
    let block = execution
        .kv_block_bytes(&device, &shape, fp16, fp16)
        .expect("a block cost");
    assert_eq!(block.block_positions, figures.block_positions);
    let working = execution
        .working_set(&device, &shape, 1, 256, 256)
        .expect("a working set");
    assert_eq!(working.bytes, fixture::FIXTURE_WORKING_SET_BYTES);

    // A front of another session is foreign before dispatch.
    for (function, answer) in [
        (
            GroupFunction::GetPlacementCapabilities,
            other.placement_capabilities(&device).map(|_| ()),
        ),
        (
            GroupFunction::GetKvBlockBytes,
            other
                .kv_block_bytes(&device, &shape, fp16, fp16)
                .map(|_| ()),
        ),
        (
            GroupFunction::WorkingSetBytes,
            other.working_set(&device, &shape, 1, 256, 256).map(|_| ()),
        ),
    ] {
        assert_eq!(answer, Err(PluginRefusal::MalformedBuffer { function }));
    }
    // And a front this session closed is spent.
    execution.close_device(&device).expect("closed");
    assert!(execution.placement_capabilities(&device).is_err());
    assert!(
        execution
            .kv_block_bytes(&device, &shape, fp16, fp16)
            .is_err()
    );
    assert!(execution.working_set(&device, &shape, 1, 256, 256).is_err());
    execution.destroy(&backend).expect("destroyed");
    other.close_device(&other_device).expect("the other closed");
    other.destroy(&other_backend).expect("the other destroyed");
    host.shutdown().expect("shutdown");
    other_host.shutdown().expect("shutdown the other");
}

#[test]
fn retained_source_device_stays_live_for_work_and_blocks_its_own_close() {
    let _lock = fixture::behaviour_lock();
    let fixture = execution_fixture(fixture::Behaviour::conforming());
    let execution = fixture.owner.execution();
    let device = fixture.owner.device();
    let mut original = super::OriginalSourceSessionRetentionFrame::prepare();
    original.retain(&execution.session, device);
    assert!(original.completed());
    assert!(original.cause().is_none());
    for function in [
        GroupFunction::BeginModelLoad,
        GroupFunction::StreamingWindowBytes,
        GroupFunction::Execute,
    ] {
        assert!(super::check_child(&execution.session, &device.state, function).is_ok());
    }
    assert!(matches!(
        execution.close_device(device),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::CloseDevice,
            status: Status::BUSY,
        })
    ));
    let unrelated = execution
        .open_device(
            fixture.owner.backend(),
            ConformanceWorld::fixed().physical_device,
            device.security,
        )
        .expect("another original device");
    assert!(execution.close_device(&unrelated).is_ok());
    assert_eq!(execution.session.active_source_rows.get(), 1);
    assert_eq!(device.state.get(), super::ChildState::LiveWithSourceRows(1));
    drop(original);
    assert_eq!(execution.session.active_source_rows.get(), 1);
    assert_eq!(device.state.get(), super::ChildState::LiveWithSourceRows(1));
}

#[test]
fn source_session_refusal_retains_actual_cause_before_changing_counts() {
    let _lock = fixture::behaviour_lock();
    let first = execution_fixture(fixture::Behaviour::conforming());
    let second = execution_fixture(fixture::Behaviour::conforming());
    let mut original = super::OriginalSourceSessionRetentionFrame::prepare();
    original.retain(&first.owner.execution().session, second.owner.device());
    assert!(matches!(
        original.cause(),
        Some(PluginRefusal::MalformedBuffer {
            function: GroupFunction::BeginModelLoad,
        })
    ));
    assert!(original.original().is_none());
    assert!(!original.completed());
    assert_eq!(first.owner.execution().session.active_source_rows.get(), 0);
    assert_eq!(second.owner.execution().session.active_source_rows.get(), 0);
    assert_eq!(second.owner.device().state.get(), super::ChildState::Live);
    original.retain(&first.owner.execution().session, first.owner.device());
    assert!(matches!(
        original.cause(),
        Some(PluginRefusal::MalformedBuffer {
            function: GroupFunction::BeginModelLoad,
        })
    ));
    assert_eq!(first.owner.execution().session.active_source_rows.get(), 0);
}

#[test]
fn source_session_count_overflow_preserves_original_live_device_and_cause() {
    let _lock = fixture::behaviour_lock();
    let fixture = execution_fixture(fixture::Behaviour::conforming());
    let session = &fixture.owner.execution().session;
    session.active_source_rows.set(usize::MAX);
    let mut original = super::OriginalSourceSessionRetentionFrame::prepare();
    original.retain(session, fixture.owner.device());
    assert!(matches!(
        original.cause(),
        Some(PluginRefusal::MalformedBuffer {
            function: GroupFunction::BeginModelLoad,
        })
    ));
    assert_eq!(session.active_source_rows.get(), usize::MAX);
    assert_eq!(fixture.owner.device().state.get(), super::ChildState::Live);
}

#[test]
fn generic_retirement_cannot_replace_a_retained_source_device_state() {
    let _lock = fixture::behaviour_lock();
    let fixture = execution_fixture(fixture::Behaviour::conforming());
    let session = &fixture.owner.execution().session;
    let device = fixture.owner.device();
    let mut original = super::OriginalSourceSessionRetentionFrame::prepare();
    original.retain(session, device);
    session.retire_child(&device.state);
    assert_eq!(device.state.get(), super::ChildState::LiveWithSourceRows(1));
    assert_eq!(session.active_source_rows.get(), 1);
    assert!(session.terminal.get());
    assert!(original.original().is_some());
}

#[test]
fn device_source_count_overflow_does_not_increment_the_normal_session_count() {
    let _lock = fixture::behaviour_lock();
    let fixture = execution_fixture(fixture::Behaviour::conforming());
    let session = &fixture.owner.execution().session;
    let device = fixture.owner.device();
    device
        .state
        .set(super::ChildState::LiveWithSourceRows(usize::MAX));
    let mut original = super::OriginalSourceSessionRetentionFrame::prepare();
    original.retain(session, device);
    assert!(matches!(
        original.cause(),
        Some(PluginRefusal::MalformedBuffer {
            function: GroupFunction::BeginModelLoad,
        })
    ));
    assert!(!original.completed());
    assert!(original.original().is_none());
    assert_eq!(session.active_source_rows.get(), 0);
    assert_eq!(
        device.state.get(),
        super::ChildState::LiveWithSourceRows(usize::MAX)
    );
}

mod source_parent_installation_tests {
    use super::super::*;
    use crate::plugin::conformance::ConformanceWorld;
    use crate::plugin::fixture::{self, Behaviour};
    use crate::plugin::hosting::{SourceParentInstallReply, WorkerOwnerState};
    use crate::plugin::source_parent_gate::SourceThreadObservation;
    use crate::plugin::status::Status;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static REFUSED_INSTALLATIONS: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn unpublished_source(
        _context: *mut core::ffi::c_void,
        _request: *const crate::plugin::repr::SourceParentRequest,
        _reply: *mut crate::plugin::repr::SourceParentReply,
    ) -> Status {
        Status::INVALID
    }

    extern "C" fn refuse_installation(
        _device: DeviceHandle,
        _endpoint: *const crate::plugin::repr::SourceParentEndpoint,
        _context: *const crate::plugin::repr::SourceOperationContext,
    ) -> Status {
        REFUSED_INSTALLATIONS.fetch_add(1, Ordering::SeqCst);
        Status::INVALID
    }

    fn installation_case(
        adapter: impl TrustedSessionTransport + 'static,
    ) -> (
        OriginalSourceRegistrationFrame,
        SourceParentRegistrationLease,
        ExecutionFront,
        BackendFront,
        DeviceFront,
    ) {
        let host = RegisteredHost::from_adapter(
            adapter,
            1,
            EventRetentionPolicy::new(NonZeroUsize::new(8).expect("eight fixture event records")),
        );
        let mut original = host.original_source_registration();
        let mut observation = SourceThreadObservation::prepare();
        observation
            .observe()
            .expect("observed the actual fixture thread");
        let registration =
            SourceParentRegistrationLease::retain_unpublished(41, 42, 43, &observation)
                .expect("retained the unpublished fixture registration");
        original.associate(&registration);
        assert!(original.associated());
        assert!(!original.completed());
        let (execution, _model) = host.split();
        let world = ConformanceWorld::fixed();
        let backend = execution
            .create(world.create_info(1))
            .expect("created the fixture backend");
        let device = execution
            .open_device(&backend, world.physical_device, world.security)
            .expect("opened the fixture device");
        (original, registration, execution, backend, device)
    }

    #[test]
    fn registration_poison_after_install_return_invalidates_completion_without_new_native_entry() {
        let _lock = fixture::behaviour_lock();
        fixture::configure(Behaviour::conforming());
        let adapter = InProcessAdapter::new(fixture::conforming_tables(), 1)
            .expect("admitted the original fixture tables");
        let (mut original, registration, _execution, _backend, device) = installation_case(adapter);
        let endpoint = registration
            .test_installer_endpoint(unpublished_source)
            .expect("the original callback lineage");
        original.install(&device, endpoint);
        assert!(original.completed());
        let reply = std::ptr::from_ref(original.native_reply.as_ref().expect("actual native OK"));
        assert_eq!(
            registration.check_issuance(),
            Err(crate::plugin::source_parent_gate::SourceGateRefusal::Unpublished)
        );
        assert!(!original.associated());
        assert!(!original.completed());
        assert_eq!(
            reply,
            std::ptr::from_ref(original.native_reply.as_ref().expect("same native OK"))
        );
        let (_, held) = fixture::installed_source_parent(device.handle)
            .expect("the native borrow survives the later gate refusal");
        assert_eq!(held.context, endpoint.context);
        original.install(&device, endpoint);
        assert_eq!(original.first_gate_cause, registration.first_cause());
        assert_eq!(
            reply,
            std::ptr::from_ref(original.native_reply.as_ref().expect("no new native reply"))
        );
        assert!(matches!(
            original.native_reply,
            Some(SourceParentInstallReply::Returned(Status::OK))
        ));
        fixture::configure(Behaviour::conforming());
        assert!(fixture::installed_source_parent(device.handle).is_none());
    }

    #[test]
    fn native_ok_cannot_complete_after_the_original_registration_refuses() {
        let _lock = fixture::behaviour_lock();
        fixture::configure(Behaviour::conforming());
        let mut observation = SourceThreadObservation::prepare();
        observation.observe().expect("the original fixture thread");
        let registration =
            SourceParentRegistrationLease::retain_unpublished(41, 42, 43, &observation)
                .expect("the original unpublished gate");
        let adapter = crate::plugin::tests::OwnerScriptedAdapter::new(
            WorkerOwnerState::Clear,
            WorkerOwnerState::Clear,
            false,
        )
        .check_unpublished_registration_after_source_install(registration.clone());
        let host = RegisteredHost::from_adapter(
            adapter,
            1,
            EventRetentionPolicy::new(NonZeroUsize::new(8).expect("eight fixture records")),
        );
        let mut original = host.original_source_registration();
        original.associate(&registration);
        let endpoint = registration
            .test_installer_endpoint(unpublished_source)
            .expect("the original callback lineage");
        let (execution, _model) = host.split();
        let world = ConformanceWorld::fixed();
        let backend = execution
            .create(world.create_info(1))
            .expect("the fixture backend");
        let device = execution
            .open_device(&backend, world.physical_device, world.security)
            .expect("the original fixture device");
        original.install(&device, endpoint);
        assert!(matches!(
            original.native_reply,
            Some(SourceParentInstallReply::Returned(Status::OK))
        ));
        assert_eq!(
            registration.first_cause(),
            Some(crate::plugin::source_parent_gate::SourceGateRefusal::Unpublished)
        );
        assert_eq!(original.first_gate_cause, registration.first_cause());
        assert!(!original.associated());
        assert!(!original.completed());
        let reply = std::ptr::from_ref(original.native_reply.as_ref().expect("native OK retained"));
        original.install(&device, endpoint);
        assert_eq!(
            reply,
            std::ptr::from_ref(original.native_reply.as_ref().expect("the same reply"))
        );
        let (_, held) = fixture::installed_source_parent(device.handle)
            .expect("the refused registration retains its native borrow");
        assert_eq!(held.context, endpoint.context);
        fixture::configure(Behaviour::conforming());
        assert!(fixture::installed_source_parent(device.handle).is_none());
    }

    #[test]
    fn a_different_callback_cannot_use_the_original_gate_address() {
        let _lock = fixture::behaviour_lock();
        fixture::configure(Behaviour::conforming());
        let adapter = InProcessAdapter::new(fixture::conforming_tables(), 1)
            .expect("admitted the original fixture tables");
        let (mut original, registration, _execution, _backend, device) = installation_case(adapter);
        let original_endpoint = registration
            .test_installer_endpoint(unpublished_source)
            .expect("the original unpublished callback");
        extern "C" fn different_callback(
            _context: *mut core::ffi::c_void,
            _request: *const crate::plugin::repr::SourceParentRequest,
            _reply: *mut crate::plugin::repr::SourceParentReply,
        ) -> Status {
            Status::BUSY
        }
        let mut altered = original_endpoint;
        altered.callback = Some(different_callback);
        original.install(&device, altered);
        assert!(matches!(
            original.cause(),
            Some(PluginRefusal::MalformedBuffer {
                function: GroupFunction::InstallSourceParent,
            })
        ));
        assert!(!original.native_entered);
        assert!(original.native_reply.is_none());
        assert!(fixture::installed_source_parent(device.handle).is_none());
        assert!(!original.completed());
        fixture::configure(Behaviour::conforming());
    }

    /// **A worker-hosted installation is refused before anything is sent**: the worker side is
    /// not built, so sending the opcode would retire the worker's channel.
    #[test]
    fn a_worker_hosted_installation_is_refused_before_it_is_sent() {
        let _lock = fixture::behaviour_lock();
        fixture::configure(Behaviour::conforming());
        let adapter = crate::plugin::tests::OwnerScriptedAdapter::new(
            WorkerOwnerState::Clear,
            WorkerOwnerState::Clear,
            false,
        )
        .reporting_worker_hosting();
        let (mut original, registration, _execution, _backend, device) = installation_case(adapter);
        let endpoint = registration
            .test_installer_endpoint(unpublished_source)
            .expect("the original unpublished callback");
        original.install(&device, endpoint);
        assert!(matches!(
            original.cause(),
            Some(PluginRefusal::PluginRefused {
                function: GroupFunction::InstallSourceParent,
                status: Status::UNSUPPORTED,
            })
        ));
        assert!(!original.native_entered);
        assert!(original.native_reply.is_none());
        assert!(fixture::installed_source_parent(device.handle).is_none());
        assert!(
            !original.session.terminal.get(),
            "the session is not fenced"
        );
        fixture::configure(Behaviour::conforming());
    }

    #[test]
    fn native_installation_retains_the_exact_gate_until_explicit_fixture_close() {
        let _lock = fixture::behaviour_lock();
        fixture::configure(Behaviour::conforming());
        let adapter = InProcessAdapter::new(fixture::conforming_tables(), 1)
            .expect("admitted the original fixture tables");
        let (mut original, registration, execution, backend, device) = installation_case(adapter);
        let endpoint = registration
            .test_installer_endpoint(unpublished_source)
            .expect("the original unpublished callback");
        original.install(&device, endpoint);
        assert!(original.completed());
        assert!(matches!(
            original.native_reply,
            Some(SourceParentInstallReply::Returned(Status::OK))
        ));
        let (context, held) = fixture::installed_source_parent(device.handle)
            .expect("the native device retains its actual borrowed endpoint");
        assert_eq!(Some(context), original.installation_context);
        assert_eq!(held.context, endpoint.context);
        assert!(std::ptr::fn_addr_eq(
            held.callback.expect("the installed callback"),
            unpublished_source
                as extern "C" fn(
                    *mut core::ffi::c_void,
                    *const crate::plugin::repr::SourceParentRequest,
                    *mut crate::plugin::repr::SourceParentReply,
                ) -> Status,
        ));
        assert!(registration.first_cause().is_none());
        execution
            .close_device(&device)
            .expect("closed the native fixture device");
        assert!(fixture::installed_source_parent(device.handle).is_none());
        execution
            .destroy(&backend)
            .expect("destroyed the fixture backend");
    }

    #[test]
    fn native_refusal_is_deposited_once_and_reentry_does_not_call_the_backend() {
        let _lock = fixture::behaviour_lock();
        fixture::configure(Behaviour::conforming());
        REFUSED_INSTALLATIONS.store(0, Ordering::SeqCst);
        let mut tables = fixture::conforming_tables();
        tables
            .model_artifact_load
            .as_mut()
            .expect("the table header")
            .expect("the model-load table")
            .install_source_parent = Some(refuse_installation);
        let adapter =
            InProcessAdapter::new(tables, 1).expect("admitted the refusing fixture table");
        let (mut original, registration, _execution, _backend, device) = installation_case(adapter);
        let endpoint = registration
            .test_installer_endpoint(unpublished_source)
            .expect("the original unpublished callback");
        original.install(&device, endpoint);
        assert!(matches!(
            original.native_reply,
            Some(SourceParentInstallReply::Returned(Status::INVALID))
        ));
        assert!(matches!(
            original.cause(),
            Some(PluginRefusal::PluginRefused {
                function: GroupFunction::InstallSourceParent,
                status: Status::INVALID,
            })
        ));
        assert!(!original.completed());
        let cause = std::ptr::from_ref(
            original
                .cause()
                .expect("the original raw-status classification"),
        );
        let reply = std::ptr::from_ref(
            original
                .native_reply
                .as_ref()
                .expect("the retained native reply"),
        );
        original.install(&device, endpoint);
        assert_eq!(
            cause,
            std::ptr::from_ref(original.cause().expect("the same first cause"))
        );
        assert_eq!(
            reply,
            std::ptr::from_ref(original.native_reply.as_ref().expect("the same raw reply"))
        );
        assert_eq!(REFUSED_INSTALLATIONS.load(Ordering::SeqCst), 1);
        assert!(fixture::installed_source_parent(device.handle).is_none());
        fixture::configure(Behaviour::conforming());
    }

    #[test]
    fn an_outer_panic_keeps_the_already_returned_native_reply_and_borrowed_body() {
        let _lock = fixture::behaviour_lock();
        fixture::configure(Behaviour::conforming());
        let adapter = crate::plugin::tests::OwnerScriptedAdapter::new(
            WorkerOwnerState::Clear,
            WorkerOwnerState::Clear,
            false,
        )
        .panic_after_source_install(Box::new(99_u64));
        let (mut original, registration, _execution, _backend, device) = installation_case(adapter);
        let endpoint = registration
            .test_installer_endpoint(unpublished_source)
            .expect("the original unpublished callback");
        original.install(&device, endpoint);
        assert!(matches!(
            original.native_reply,
            Some(SourceParentInstallReply::Returned(Status::OK))
        ));
        assert_eq!(
            original
                .native_panic
                .as_ref()
                .and_then(|payload| payload.downcast_ref::<u64>()),
            Some(&99)
        );
        assert!(matches!(
            original.cause(),
            Some(PluginRefusal::PluginPanicked {
                function: GroupFunction::InstallSourceParent,
            })
        ));
        assert!(!original.completed());
        let reply = std::ptr::from_ref(
            original
                .native_reply
                .as_ref()
                .expect("the actual native reply"),
        );
        let panic = std::ptr::from_ref(
            original
                .native_panic
                .as_ref()
                .expect("the actual outer panic"),
        );
        original.install(&device, endpoint);
        assert_eq!(
            reply,
            std::ptr::from_ref(original.native_reply.as_ref().expect("the unchanged reply"))
        );
        assert_eq!(
            panic,
            std::ptr::from_ref(original.native_panic.as_ref().expect("the unchanged panic"))
        );
        let (_, held) = fixture::installed_source_parent(device.handle)
            .expect("the uncertain native borrow remains held");
        assert_eq!(held.context, endpoint.context);
        fixture::configure(Behaviour::conforming());
        assert!(fixture::installed_source_parent(device.handle).is_none());
    }
}
