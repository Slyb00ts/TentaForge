// =============================================================================
// File: parent_tests.rs
// Description: Acceptance tests of the unenforced local source parent: refusal of funding through the real endpoint, nonce freshness, publication order and retirement.
// Example: cargo test -p tenta-device --features fixture parent_tests
// =============================================================================

use super::{
    OriginalSourceParent, OriginalSourceParentConstruction, RowCause, SourceOperationRefusal,
};
use crate::plugin::StartupConstruction;
use crate::plugin::conformance::ConformanceWorld;
use crate::plugin::fixture::{self, Behaviour};
use crate::plugin::groups::GroupFunction;
use crate::plugin::hosting::InProcessAdapter;
use crate::plugin::repr::{SourceParentReply, SourceParentRequest};
use crate::plugin::session::{
    BackendFront, DeviceFront, EventRetentionPolicy, ExecutionFront, ModelPort,
    TrustedExecutionHost,
};
use crate::plugin::status::Status;
use std::num::NonZeroUsize;

struct Opened {
    _host: TrustedExecutionHost,
    execution: ExecutionFront,
    port: ModelPort,
    backend: BackendFront,
    devices: Vec<DeviceFront>,
}

/// An in-process fixture session with `count` devices opened on one backend.
fn opened(count: usize) -> Opened {
    let host = TrustedExecutionHost::from_owned(
        Box::new(InProcessAdapter::new(fixture::conforming_tables(), 1).expect("fixture tables")),
        1,
        EventRetentionPolicy::new(NonZeroUsize::new(64).expect("nonzero")),
    )
    .expect("a trusted fixture host");
    let execution = host.execution();
    let port = host.model_port();
    let world = ConformanceWorld::fixed();
    let backend = execution
        .create(world.create_info(1))
        .expect("the fixture backend");
    let devices = (0..count)
        .map(|_| {
            execution
                .open_device(&backend, world.physical_device, world.security)
                .expect("a fixture device")
        })
        .collect();
    Opened {
        _host: host,
        execution,
        port,
        backend,
        devices,
    }
}

/// A completed, unpublished parent with `rows` rows over `port`'s session.
fn unpublished(port: &ModelPort, rows: usize) -> OriginalSourceParent<()> {
    let mut startup = StartupConstruction::holding();
    startup.acquire_process_entry_channel();
    match OriginalSourceParentConstruction::holding(startup, vec![(); rows])
        .complete_unenforced(port)
    {
        Ok(parent) => parent,
        Err(refused) => panic!("the parent was refused: {:?}", refused.cause()),
    }
}

fn first_cause(parent: &OriginalSourceParent<()>, row: usize) -> Option<RowCause> {
    parent
        .core
        .borrow()
        .rows
        .get(row)
        .and_then(|row| row.first_cause)
}

/// Sends one closed request through the installed endpoint, inside a native entry of `row`'s
/// fresh loan, exactly as a backend would, and answers its status, its reply and whether the loan
/// then settled.
fn funding_request(
    parent: &OriginalSourceParent<()>,
    device: &DeviceFront,
    sequence: u64,
) -> (Status, SourceParentReply, bool) {
    let (_, endpoint) = fixture::installed_source_parent(device.handle_for_test())
        .expect("the endpoint is installed");
    let callback = endpoint.callback.expect("the installed callback");
    let loan = parent.issue(0).expect("a loan of row 0");
    let (status, reply) = {
        let source = loan.current().expect("the current operation");
        let request = SourceParentRequest {
            struct_size: std::mem::size_of::<SourceParentRequest>() as u64,
            revision: 1,
            kind: 2,
            operation: *source.context(),
            sequence,
            site: 1,
            allocation_nonce: 0,
            owner_observation: 0,
            native_plan: 0,
            receipt: 0,
        };
        let mut reply = SourceParentReply {
            struct_size: std::mem::size_of::<SourceParentReply>() as u64,
            revision: 1,
            status: 0,
            operation: *source.context(),
            sequence: 0,
            phase: 0,
            outcome: 0,
            receipt: 0,
            reserved: 0,
        };
        let status = source
            .native_entry(GroupFunction::BeginModelLoad, || {
                Ok(callback(endpoint.context, &request, &mut reply))
            })
            .expect("the native entry ran");
        (status, reply)
    };
    let settled = loan.settle().is_ok();
    (status, reply, settled)
}

/// **A backend's funding request through the real endpoint is refused and fences the parent**
/// (the no-funding property of the unenforced profile).
#[test]
fn a_funding_request_through_the_real_endpoint_is_refused_and_fences_the_parent() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let opened = opened(1);
    let device = &opened.devices[0];
    let parent = fixture::published_source_parent(&opened.port, &[device], true);
    let (status, reply, settled) = funding_request(&parent, device, 1);
    assert_eq!(status, Status::INVALID);
    assert_eq!(reply.status, Status::INVALID.0);
    assert_eq!((reply.outcome, reply.receipt, reply.sequence), (0, 0, 1));
    assert_eq!(reply.phase, 8, "the row is Refused");
    assert_eq!(first_cause(&parent, 0), Some(RowCause::Policy));
    assert!(
        parent.registration.check_issuance().is_err(),
        "the gate is fenced"
    );
    assert!(!settled, "a refused row's loan cannot settle");
    assert!(parent.issue(0).is_err(), "no later loan is issued");
    fixture::configure(Behaviour::conforming());
}

/// A request at any sequence but the row's next one is a replay, refused before the policy.
#[test]
fn a_request_out_of_sequence_is_refused_as_a_replay() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let opened = opened(1);
    let device = &opened.devices[0];
    let parent = fixture::published_source_parent(&opened.port, &[device], true);
    let (status, _, settled) = funding_request(&parent, device, 2);
    assert_eq!(status, Status::INVALID);
    assert_eq!(first_cause(&parent, 0), Some(RowCause::Replay));
    assert!(parent.registration.check_issuance().is_err());
    assert!(!settled);
    fixture::configure(Behaviour::conforming());
}

/// **Every loan carries a fresh nonce**, and a context copied from a settled loan is refused while
/// the next loan of the same row is active.
#[test]
fn each_loan_has_a_fresh_nonce_and_a_stale_context_is_refused() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let opened = opened(1);
    let device = &opened.devices[0];
    let parent = fixture::published_source_parent(&opened.port, &[device], true);
    let first = parent.issue(0).expect("the first loan");
    let stale = *first.current().expect("the first operation").context();
    assert!(first.settle().is_ok());
    let second = parent.issue(0).expect("the second loan");
    let fresh = *second.current().expect("the second operation").context();
    assert_ne!(stale.operation_nonce, fresh.operation_nonce);
    assert_eq!(stale.row_incarnation, fresh.row_incarnation);
    let mut observation = crate::plugin::SourceThreadObservation::prepare();
    assert!(
        parent
            .registration
            .validate_current_operation(&second, &stale, &mut observation)
            .is_err(),
        "a context of the settled loan must not pass for the active one"
    );
    fixture::configure(Behaviour::conforming());
}

/// **An in-process parent publishes only when every opened device holds its installation.**
#[test]
fn publication_requires_an_installation_on_every_opened_device() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let opened = opened(2);
    let (first, second) = (&opened.devices[0], &opened.devices[1]);
    let parent = unpublished(&opened.port, 2);
    parent
        .install_device(&opened.port, first)
        .expect("the first installation");
    assert!(matches!(
        parent.publish(&opened.port, &[first, second]),
        Err(SourceOperationRefusal::Session)
    ));
    assert!(parent.registration.check_issuance().is_err());
    fixture::configure(Behaviour::conforming());
}

/// A refused installation fences the gate, and publication stays refused.
#[test]
fn a_refused_installation_keeps_publication_refused() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let opened = opened(1);
    let device = &opened.devices[0];
    let parent = unpublished(&opened.port, 1);
    fixture::refuse_only(Some(GroupFunction::InstallSourceParent));
    assert!(matches!(
        parent.install_device(&opened.port, device),
        Err(SourceOperationRefusal::Installation)
    ));
    fixture::refuse_only(None);
    assert!(parent.publish(&opened.port, &[device]).is_err());
    fixture::configure(Behaviour::conforming());
}

/// **A fence before publication is sticky**: a later `publish` cannot make the gate live.
#[test]
fn a_fence_before_publication_is_never_revived() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let opened = opened(1);
    let parent = unpublished(&opened.port, 1);
    parent.registration.fence();
    assert!(parent.publish(&opened.port, &[]).is_err());
    assert!(parent.registration.check_issuance().is_err());
    fixture::configure(Behaviour::conforming());
}

/// **A row is admitted only on a device that holds this parent's installation.**
#[test]
fn a_row_on_an_uninstalled_device_is_not_admitted() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let opened = opened(2);
    let (installed, bare) = (&opened.devices[0], &opened.devices[1]);
    let parent = unpublished(&opened.port, 1);
    parent
        .install_device(&opened.port, installed)
        .expect("the installation");
    parent
        .publish(&opened.port, &[installed])
        .expect("publication over the installed device");
    assert!(matches!(
        parent.admit_row(0, &opened.port, bare, bare.security()),
        Err(SourceOperationRefusal::Installation)
    ));
    fixture::configure(Behaviour::conforming());
}

/// **A row whose session release is refused is not retired**, and its device stays open.
#[test]
fn a_row_whose_release_is_refused_is_not_retired() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let opened = opened(1);
    let device = &opened.devices[0];
    let parent = fixture::published_source_parent(&opened.port, &[device], true);
    opened.port.fence_session_for_test();
    assert!(parent.retire_row(0).is_err());
    assert_eq!(first_cause(&parent, 0), Some(RowCause::UnknownDisposal));
    fixture::configure(Behaviour::conforming());
}

/// A row retires after its releases, and its device closes.
#[test]
fn a_released_row_retires_and_its_device_closes() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let opened = opened(1);
    let device = &opened.devices[0];
    let parent = fixture::published_source_parent(&opened.port, &[device], true);
    parent.retire_row(0).expect("the row retires");
    assert!(
        parent.retire_row(0).is_err(),
        "a retired row is not retired twice"
    );
    opened
        .execution
        .close_device(device)
        .expect("the device closes");
    opened
        .execution
        .destroy(&opened.backend)
        .expect("the backend is destroyed");
    fixture::configure(Behaviour::conforming());
}

/// **A native borrow that outlives its parent keeps the gate alive** while its device is open,
/// and costs nothing once the device closed.
#[test]
fn an_installation_on_an_open_device_keeps_its_gate_alive() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let open_gate = {
        let opened = opened(1);
        let device = &opened.devices[0];
        let parent = fixture::published_source_parent(&opened.port, &[device], true);
        parent.registration.gate_for_test()
    };
    assert!(
        open_gate.upgrade().is_some(),
        "the backend still holds a pointer to this gate"
    );
    let closed_gate = {
        let opened = opened(1);
        let device = &opened.devices[0];
        let parent = fixture::published_source_parent(&opened.port, &[device], true);
        parent.retire_row(0).expect("the row retires");
        opened
            .execution
            .close_device(device)
            .expect("the device closes");
        parent.registration.gate_for_test()
    };
    assert!(
        closed_gate.upgrade().is_none(),
        "a closed device's installation keeps nothing alive"
    );
    fixture::configure(Behaviour::conforming());
}
