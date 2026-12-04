// =============================================================================
// File: opened_identity_tests.rs
// Description: Witnesses of the ADR-0031 opened device identity call in both hosting modes: host
//              admission and fencing, the opcode-47 wire, hosting parity, conformance check 20 and
//              the opcode 45/46 stale-generation parity.
// Example: cargo test -p tenta-device --features fixture --lib opened_identity_tests
// =============================================================================

// The fixtures of these tests are Unix sockets and processes: off Unix the tests that use them are not built, and what only they use is not either.
#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

use super::api::{
    DeviceEntryRepr, DeviceListRepr, OpenedDeviceIdentityApi, OpenedDeviceIdentityReport,
    OptionalApiTable, PluginTables,
};
use super::bridge::{BridgeClient, Encoder, Opcode, Wire, WorkerExit, serve};
use super::conformance::{
    self, CheckOutcome, ConformanceCheck, ConformanceWorld, identity_follows_declaration,
};
use super::error::{BridgeDefect, PluginRefusal, PluginResult, RefusalCode};
use super::ffi;
use super::fixture::{self, Behaviour};
use super::groups::{CapabilityPredicate, FunctionGroup, GroupFunction};
use super::hosting::{BackendAdapter, InProcessAdapter, WorkerOwnerState, WorkerTransport};
use super::lifecycle::{LifecycleHandle, LifecyclePhase};
use super::registry::{AdapterRegistry, PluginDeclaration, PredicateSet};
use super::repr::{BackendHandle, DeviceHandle, SliceRepr};
use super::status::Status;
use super::tests::{
    OwnerScriptedAdapter, ScriptedStream, frame, frame_count, reply_payloads, run_conformance,
    stream_output,
};
use std::io::{Cursor, Read, Write};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const IDENTITY: GroupFunction = GroupFunction::GetOpenedDeviceIdentity;

// ---- the scripted plugin ----------------------------------------------------------------------------

static IDENTITY_CALLS: AtomicUsize = AtomicUsize::new(0);
static IDENTITY_MODE: AtomicUsize = AtomicUsize::new(MODE_VALID);
static IDENTITY_STATUS: AtomicU32 = AtomicU32::new(0);
static SEEN_RAW: AtomicU64 = AtomicU64::new(0);
static SEEN_GENERATION: AtomicU64 = AtomicU64::new(0);
static PROBE_CALLS: AtomicUsize = AtomicUsize::new(0);
static DESCRIPTOR_CALLS: AtomicUsize = AtomicUsize::new(0);

/// Writes [`valid_report`] and answers `OK`.
const MODE_VALID: usize = 0;
/// Writes the all-zero PCI address `0000:00:00.0` and answers `OK`.
const MODE_ZERO_BDF: usize = 1;
/// Answers `OK` without writing.
const MODE_UNTOUCHED: usize = 2;
/// Writes a report with `struct_size` 31 and answers `OK`.
const MODE_STRUCT_31: usize = 3;
/// Writes a report with the superseded `version` 1 and answers `OK`.
const MODE_VERSION_1: usize = 4;
/// Writes a report with `identity_kind` 2 (Apple registry) over PCI bytes whose tail is nonzero,
/// and answers `OK`.
const MODE_KIND_2: usize = 5;
/// Writes a report with the reserved `identity_kind` 3 and answers `OK`.
const MODE_KIND_3: usize = 6;
/// Writes a report with `identity_kind` 4 and answers `OK`.
const MODE_KIND_4: usize = 7;
/// Writes a report with PCI tail byte 9 set and answers `OK`.
const MODE_TAIL_9: usize = 8;
/// Writes a malformed report (`struct_size` 31) and answers `INVALID`: the no-identity answer.
const MODE_NO_IDENTITY: usize = 9;
/// Answers `IDENTITY_STATUS` without writing.
const MODE_STATUS: usize = 10;
/// Panics inside the plugin's own guard, which answers `PANIC`.
const MODE_UNWIND: usize = 11;
/// Writes `0000:07:00.0` for every handle and answers `OK`.
const MODE_SPOOF: usize = 12;

/// A PCI address no fixture uses anywhere else: domain 0xabcd, bus 0x71, device 0x1c, function 5.
fn valid_report() -> OpenedDeviceIdentityReport {
    OpenedDeviceIdentityReport::pci(0xabcd, 0x71, 0x1c, 5).expect("a valid PCI address")
}

extern "C" fn scripted_identity(
    device: DeviceHandle,
    out: *mut OpenedDeviceIdentityReport,
) -> Status {
    ffi::guard(|| {
        IDENTITY_CALLS.fetch_add(1, Ordering::SeqCst);
        SEEN_RAW.store(device.0.raw, Ordering::SeqCst);
        SEEN_GENERATION.store(device.0.generation, Ordering::SeqCst);
        let mut report = valid_report();
        let status = match IDENTITY_MODE.load(Ordering::SeqCst) {
            MODE_VALID => Status::OK,
            MODE_ZERO_BDF => {
                report = OpenedDeviceIdentityReport::pci(0, 0, 0, 0).expect("zero BDF");
                Status::OK
            }
            MODE_UNTOUCHED => return Status::OK,
            MODE_STRUCT_31 => {
                report.struct_size = 31;
                Status::OK
            }
            MODE_VERSION_1 => {
                report.version = 1;
                Status::OK
            }
            MODE_KIND_2 => {
                report.identity_kind = 2;
                report.identity[9] = 1;
                Status::OK
            }
            MODE_KIND_3 => {
                report.identity_kind = 3;
                Status::OK
            }
            MODE_KIND_4 => {
                report.identity_kind = 4;
                Status::OK
            }
            MODE_TAIL_9 => {
                report.identity[9] = 1;
                Status::OK
            }
            MODE_NO_IDENTITY => {
                report.struct_size = 31;
                Status::INVALID
            }
            MODE_STATUS => return Status(IDENTITY_STATUS.load(Ordering::SeqCst)),
            MODE_UNWIND => panic!("the scripted identity callback unwinds"),
            MODE_SPOOF => {
                report = OpenedDeviceIdentityReport::pci(0, 7, 0, 0).expect("0000:07:00.0");
                Status::OK
            }
            _ => return Status::INVALID,
        };
        match ffi::write_out_within_call(IDENTITY, out, report) {
            Ok(()) => status,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn counted_probe(_backend: BackendHandle, out: *mut DeviceListRepr) -> Status {
    ffi::guard(|| {
        PROBE_CALLS.fetch_add(1, Ordering::SeqCst);
        let list = DeviceListRepr {
            devices: SliceRepr {
                ptr: std::ptr::null(),
                len: 0,
            },
        };
        match ffi::write_out_within_call(GroupFunction::Probe, out, list) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn free_counted_probe(_backend: BackendHandle, _list: DeviceListRepr) -> Status {
    Status::OK
}

fn descriptor_entry() -> DeviceEntryRepr {
    let mut path = [0_u8; 32];
    path[..4].copy_from_slice(b"wire");
    DeviceEntryRepr {
        physical_device: 7,
        adapter_instance: 1,
        adapter_path_kind: path,
        adapter_path_kind_len: 4,
        adapter_path_version: 1,
    }
}

type EntryFields = (u64, u64, [u8; 32], u32, u32);

fn entry_fields(entry: DeviceEntryRepr) -> EntryFields {
    (
        entry.physical_device,
        entry.adapter_instance,
        entry.adapter_path_kind,
        entry.adapter_path_kind_len,
        entry.adapter_path_version,
    )
}

extern "C" fn counted_descriptor(_device: DeviceHandle, out: *mut DeviceEntryRepr) -> Status {
    ffi::guard(|| {
        DESCRIPTOR_CALLS.fetch_add(1, Ordering::SeqCst);
        match ffi::write_out_within_call(GroupFunction::GetDescriptor, out, descriptor_entry()) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The conforming fixture with the identity group offered through [`scripted_identity`].
fn identity_tables() -> PluginTables {
    let mut tables = fixture::conforming_tables();
    tables.opened_device_identity = OptionalApiTable::present(OpenedDeviceIdentityApi {
        get_opened_device_identity: Some(scripted_identity),
        ..OpenedDeviceIdentityApi::empty()
    });
    tables
}

/// The conforming fixture with counted probe and descriptor callbacks.
fn counted_observation_tables() -> PluginTables {
    let mut tables = fixture::conforming_tables();
    tables.core.probe = Some(counted_probe);
    tables.core.free_device_list = Some(free_counted_probe);
    tables.core.get_descriptor = Some(counted_descriptor);
    tables
}

/// What the conforming fixture declares, plus the identity predicate.
fn identity_predicates() -> PredicateSet {
    PredicateSet::from_bits(
        ConformanceWorld::fixed().expected_predicates
            | (1 << CapabilityPredicate::OpenedDeviceIdentity.bit()),
    )
    .expect("known predicate bits")
}

/// Resets the fixture and the scripted callbacks. The caller holds the fixture lock.
fn script(mode: usize) {
    fixture::configure(Behaviour::conforming());
    IDENTITY_CALLS.store(0, Ordering::SeqCst);
    IDENTITY_MODE.store(mode, Ordering::SeqCst);
    IDENTITY_STATUS.store(0, Ordering::SeqCst);
    SEEN_RAW.store(0, Ordering::SeqCst);
    SEEN_GENERATION.store(0, Ordering::SeqCst);
    PROBE_CALLS.store(0, Ordering::SeqCst);
    DESCRIPTOR_CALLS.store(0, Ordering::SeqCst);
}

fn calls() -> usize {
    IDENTITY_CALLS.load(Ordering::SeqCst)
}

/// A backend with one device open through `adapter`.
fn open_one(adapter: &mut dyn BackendAdapter) -> (BackendHandle, DeviceHandle) {
    let world = ConformanceWorld::fixed();
    let generation = u32::try_from(adapter.generation()).expect("a small generation");
    let backend = adapter
        .create(world.create_info(generation))
        .expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    (backend, device)
}

fn opened_in_process(tables: PluginTables) -> (InProcessAdapter, BackendHandle, DeviceHandle) {
    let mut adapter = InProcessAdapter::new(tables, 1).expect("tables are admitted");
    let (backend, device) = open_one(&mut adapter);
    (adapter, backend, device)
}

/// `(code, status, terminally fenced)` of a refusal, the hosting-equivalence triple.
fn triple<T>(result: &PluginResult<T>, fenced: bool) -> Option<(RefusalCode, Status, bool)> {
    result
        .as_ref()
        .err()
        .map(|refusal| (refusal.code(), refusal.status(), fenced))
}

fn report_bytes(report: &OpenedDeviceIdentityReport) -> [u8; 32] {
    let mut bytes = [0_u8; 32];
    bytes[..8].copy_from_slice(&(report.struct_size as u64).to_le_bytes());
    bytes[8..12].copy_from_slice(&report.version.to_le_bytes());
    bytes[12..16].copy_from_slice(&report.identity_kind.to_le_bytes());
    bytes[16..].copy_from_slice(&report.identity);
    bytes
}

// ---- independent wire bytes -----------------------------------------------------------------------

fn words(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The opcode-47 request payload, built without the codec: opcode, raw, generation.
fn identity_request(raw: u64, generation: u64) -> Vec<u8> {
    let mut bytes = 47_u32.to_le_bytes().to_vec();
    bytes.extend_from_slice(&raw.to_le_bytes());
    bytes.extend_from_slice(&generation.to_le_bytes());
    bytes
}

/// A success reply payload, built without the codec: tag 0, then the 32 report bytes.
fn identity_success(report: &OpenedDeviceIdentityReport) -> Vec<u8> {
    let mut bytes = 0_u32.to_le_bytes().to_vec();
    bytes.extend_from_slice(&report_bytes(report));
    bytes
}

fn handle_reply(raw: u64, generation: u64) -> Vec<u8> {
    let mut bytes = 0_u32.to_le_bytes().to_vec();
    bytes.extend_from_slice(&raw.to_le_bytes());
    bytes.extend_from_slice(&generation.to_le_bytes());
    frame(&bytes)
}

fn empty_probe_reply() -> Vec<u8> {
    frame(&words(&[0, 0]))
}

fn descriptor_reply() -> Vec<u8> {
    let entry = descriptor_entry();
    let mut bytes = 0_u32.to_le_bytes().to_vec();
    bytes.extend_from_slice(&entry.physical_device.to_le_bytes());
    bytes.extend_from_slice(&entry.adapter_instance.to_le_bytes());
    bytes.extend_from_slice(&entry.adapter_path_kind);
    bytes.extend_from_slice(&entry.adapter_path_kind_len.to_le_bytes());
    bytes.extend_from_slice(&entry.adapter_path_version.to_le_bytes());
    frame(&bytes)
}

/// A client over scripted replies that has created backend `(1, 1)` and opened device `(2, 1)`;
/// `rest` follows those two replies. The returned stream shares the client's output.
fn scripted_client(rest: &[u8]) -> (BridgeClient<ScriptedStream>, ScriptedStream, DeviceHandle) {
    let stream = ScriptedStream {
        input: Cursor::new([handle_reply(1, 1), handle_reply(2, 1), rest.to_vec()].concat()),
        output: Arc::new(Mutex::new(Vec::new())),
    };
    let mut client = BridgeClient::new(stream.clone(), 1);
    let (_, device) = open_one(&mut client);
    assert_eq!(device, DeviceHandle::new(2, 1));
    (client, stream, device)
}

// ---- thread workers --------------------------------------------------------------------------------

/// How a thread worker ended, as a copied value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Exit {
    CleanShutdown,
    PeerClosed,
    Refused(RefusalCode, Status),
    Quarantined(RefusalCode, Status),
    QuarantinedWithoutReply,
}

fn exit_of<A, S>(exit: &WorkerExit<'_, A, S>) -> Exit {
    match exit {
        WorkerExit::CleanShutdown { .. } => Exit::CleanShutdown,
        WorkerExit::PeerClosed { .. } => Exit::PeerClosed,
        WorkerExit::Refused { .. } => {
            let error = exit
                .original()
                .dispatch_refusal()
                .expect("the original refusal");
            Exit::Refused(error.code(), error.status())
        }
        WorkerExit::Quarantined { .. } => {
            let original = exit.original();
            match original
                .dispatch_refusal()
                .or(original.preparation_refusal())
            {
                Some(error) => Exit::Quarantined(error.code(), error.status()),
                None => Exit::QuarantinedWithoutReply,
            }
        }
    }
}

/// The client end of a thread worker, recording every byte the worker sent back.
#[cfg(unix)]
struct RecordingStream {
    inner: std::os::unix::net::UnixStream,
    received: Arc<Mutex<Vec<u8>>>,
}

#[cfg(unix)]
impl Read for RecordingStream {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let count = self.inner.read(buffer)?;
        self.received
            .lock()
            .expect("received lock")
            .extend_from_slice(&buffer[..count]);
        Ok(count)
    }
}

#[cfg(unix)]
impl Write for RecordingStream {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        self.inner.write(buffer)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

#[cfg(unix)]
struct Worker {
    handle: std::thread::JoinHandle<()>,
    summary: std::sync::mpsc::Receiver<Exit>,
    acknowledgement: std::sync::mpsc::SyncSender<()>,
    received: Arc<Mutex<Vec<u8>>>,
    /// A clone of the client endpoint for raw frames.
    raw: std::os::unix::net::UnixStream,
}

#[cfg(unix)]
impl Worker {
    /// The worker's exit. The client end must already be closed or the loop already ended.
    fn exit(self) -> Exit {
        drop(self.raw);
        let summary = self
            .summary
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("the worker retained its exit");
        self.acknowledgement
            .send(())
            .expect("the worker awaits acknowledgement");
        self.handle.join().expect("the worker thread did not panic");
        summary
    }

    fn replies(&self) -> Vec<Vec<u8>> {
        reply_payloads(&self.received.lock().expect("received lock"))
    }
}

/// Serves an adapter built inside a worker thread over a connected local stream.
#[cfg(unix)]
fn spawn<A, F>(generation: u64, construct: F) -> (RecordingStream, Worker)
where
    A: WorkerTransport + Unpin,
    F: FnOnce() -> A + Send + 'static,
{
    let (core, worker) = std::os::unix::net::UnixStream::pair().expect("a stream pair");
    let received = Arc::new(Mutex::new(Vec::new()));
    let raw = core.try_clone().expect("a client endpoint clone");
    let (summary_sender, summary) = std::sync::mpsc::sync_channel(1);
    let (acknowledgement, acknowledgement_receiver) = std::sync::mpsc::sync_channel(1);
    let handle = std::thread::spawn(move || {
        let mut original = super::bridge::WorkerServeBody::holding(
            super::bridge::WorkerAdapterInput::Construct,
            worker,
            generation,
        );
        let mut summary_failure = None;
        let mut acknowledgement_failure = None;
        original.construct(|| Ok(construct()));
        let exit = serve(std::pin::Pin::new(&mut original));
        let write_shutdown_failure = exit
            .original()
            .stream()
            .shutdown(std::net::Shutdown::Write)
            .err()
            .filter(|error| {
                // macOS answers a write shutdown of a socket whose peer already closed with ENOTCONN.
                !(cfg!(target_os = "macos") && error.kind() == std::io::ErrorKind::NotConnected)
            });
        if write_shutdown_failure.is_none() {
            if let Err(error) = summary_sender.send(exit_of(&exit)) {
                summary_failure = Some(error);
            } else if let Err(error) =
                acknowledgement_receiver.recv_timeout(std::time::Duration::from_secs(60))
            {
                acknowledgement_failure = Some(error);
            } else {
                return;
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
    });
    (
        RecordingStream {
            inner: core,
            received: Arc::clone(&received),
        },
        Worker {
            handle,
            summary,
            acknowledgement,
            received,
            raw,
        },
    )
}

#[cfg(unix)]
fn identity_worker(generation: u64) -> (BridgeClient<RecordingStream>, Worker) {
    let (stream, worker) = spawn(generation, move || {
        InProcessAdapter::new(identity_tables(), generation).expect("admitted")
    });
    (BridgeClient::new(stream, generation), worker)
}

// ---- W19-W24: in-process hosting -------------------------------------------------------------------

/// W19: every pre-callback refusal enters no callback and fences nothing.
#[test]
fn identity_pre_callback_refusals_enter_no_callback() {
    let _lock = fixture::behaviour_lock();
    script(MODE_VALID);
    let (mut adapter, _, device) = opened_in_process(identity_tables());

    assert_eq!(
        adapter.opened_device_identity(DeviceHandle::NULL),
        Err(PluginRefusal::MalformedBuffer { function: IDENTITY })
    );
    let stale = DeviceHandle::new(device.0.raw, device.generation() + 1);
    let answer = adapter.opened_device_identity(stale);
    assert_eq!(
        answer,
        Err(PluginRefusal::StaleGeneration {
            expected: 1,
            observed: 2
        })
    );
    assert_eq!(
        triple(&answer, adapter.terminally_fenced()),
        Some((
            RefusalCode::STALE_GENERATION,
            Status::STALE_GENERATION,
            false
        ))
    );
    let unknown = DeviceHandle::new(device.0.raw + 999, device.generation());
    assert_eq!(
        adapter.opened_device_identity(unknown),
        Err(PluginRefusal::MalformedBuffer { function: IDENTITY })
    );
    assert!(!adapter.terminally_fenced());
    assert_eq!(calls(), 0, "a pre-callback refusal entered the callback");

    // The group absent: the conforming fixture does not offer it. The fixture serves one backend at
    // a time, so its state is reset; the first adapter's callbacks do not read it.
    fixture::configure(Behaviour::conforming());
    let (mut absent, _, absent_device) = opened_in_process(fixture::conforming_tables());
    let answer = absent.opened_device_identity(absent_device);
    assert!(matches!(
        answer,
        Err(PluginRefusal::CapabilityWithoutFunction {
            group: FunctionGroup::OpenedDeviceIdentity,
            function: IDENTITY,
            ..
        })
    ));
    assert_eq!(
        triple(&answer, absent.terminally_fenced()),
        Some((
            RefusalCode::CAPABILITY_WITHOUT_FUNCTION,
            Status::UNSUPPORTED,
            false
        ))
    );

    // An already fenced adapter with the group present.
    IDENTITY_MODE.store(MODE_UNTOUCHED, Ordering::SeqCst);
    assert!(adapter.opened_device_identity(device).is_err());
    assert!(adapter.terminally_fenced());
    IDENTITY_MODE.store(MODE_VALID, Ordering::SeqCst);
    let before = calls();
    assert_eq!(
        adapter.opened_device_identity(device),
        Err(PluginRefusal::WorkerLost { incarnation: 1 })
    );
    assert_eq!(calls(), before, "a fenced adapter entered the callback");
}

/// W08c: a call on an adapter whose group is absent answers code 8, unfenced, through the direct
/// and the registered adapter.
#[test]
fn an_absent_identity_group_answers_capability_without_function_unfenced() {
    let _lock = fixture::behaviour_lock();
    script(MODE_VALID);
    let tables = fixture::conforming_tables();
    let declared = PredicateSet::from_bits(ConformanceWorld::fixed().expected_predicates)
        .expect("known predicate bits");
    let plugin = AdapterRegistry::new()
        .register(&PluginDeclaration::new(&tables, declared, &[]))
        .expect("the conforming fixture registers");
    let direct = InProcessAdapter::new(tables, plugin.generation()).expect("admitted");
    let registered = InProcessAdapter::registered(tables, plugin.generation(), plugin.lifecycle())
        .expect("admitted");
    for mut adapter in [direct, registered] {
        fixture::configure(Behaviour::conforming());
        let (_, device) = open_one(&mut adapter);
        let answer = adapter.opened_device_identity(device);
        assert_eq!(
            triple(&answer, adapter.terminally_fenced()),
            Some((
                RefusalCode::CAPABILITY_WITHOUT_FUNCTION,
                Status::UNSUPPORTED,
                false
            ))
        );
        assert!(adapter.health(device).is_ok(), "the absent group fenced");
    }
}

/// W20: the callback sees exactly the handle and the host returns exactly the report.
#[test]
fn identity_success_passes_the_exact_handle_and_returns_the_report() {
    let _lock = fixture::behaviour_lock();
    script(MODE_VALID);
    let (mut adapter, _, device) = opened_in_process(identity_tables());
    let report = adapter
        .opened_device_identity(device)
        .expect("an admitted report");
    assert_eq!(calls(), 1);
    assert_eq!(SEEN_RAW.load(Ordering::SeqCst), device.0.raw);
    assert_eq!(SEEN_GENERATION.load(Ordering::SeqCst), device.0.generation);
    assert_eq!(report_bytes(&report), report_bytes(&valid_report()));
    assert_eq!(report, valid_report());
    assert!(!adapter.terminally_fenced());
    assert_eq!(adapter.worker_owner_state(), WorkerOwnerState::Clear);
}

/// W21: `OK` without a write is `MissingOutput`, fences, and leaves only Drain calls admitted.
#[test]
fn identity_answer_without_writing_is_missing_output_and_fences() {
    let _lock = fixture::behaviour_lock();
    script(MODE_UNTOUCHED);
    let (mut adapter, _, device) = opened_in_process(identity_tables());
    assert_eq!(
        adapter.opened_device_identity(device),
        Err(PluginRefusal::MissingOutput { function: IDENTITY })
    );
    assert!(adapter.terminally_fenced());
    assert_eq!(
        adapter.health(device).map(|_| ()),
        Err(PluginRefusal::WorkerLost { incarnation: 1 })
    );
    assert_ne!(
        adapter.close_device(device),
        Err(PluginRefusal::WorkerLost { incarnation: 1 }),
        "close_device is a Drain call and stays admitted after the fence"
    );
}

/// W22: every inadmissible report after `OK` is `MalformedBuffer` and fences.
#[test]
fn inadmissible_identity_reports_are_malformed_and_fence() {
    let _lock = fixture::behaviour_lock();
    for (mode, case) in [
        (MODE_STRUCT_31, "struct_size 31"),
        (MODE_VERSION_1, "version 1"),
        (MODE_KIND_2, "identity_kind 2 with a nonzero tail"),
        (MODE_KIND_3, "reserved identity_kind 3"),
        (MODE_KIND_4, "identity_kind 4"),
        (MODE_TAIL_9, "PCI tail byte 9"),
    ] {
        script(mode);
        let (mut adapter, _, device) = opened_in_process(identity_tables());
        assert_eq!(
            adapter.opened_device_identity(device),
            Err(PluginRefusal::MalformedBuffer { function: IDENTITY }),
            "{case}"
        );
        assert!(adapter.terminally_fenced(), "{case} did not fence");
        assert_eq!(calls(), 1, "{case}");
    }
}

/// W23: the no-identity answer is an unfenced `(12, INVALID)`; the slot it wrote is never read and
/// a later call on the same handle may succeed.
#[test]
fn no_identity_is_an_unfenced_invalid_refusal_and_a_later_call_may_succeed() {
    let _lock = fixture::behaviour_lock();
    script(MODE_NO_IDENTITY);
    let (mut adapter, _, device) = opened_in_process(identity_tables());
    let answer = adapter.opened_device_identity(device);
    assert_eq!(
        answer,
        Err(PluginRefusal::PluginRefused {
            function: IDENTITY,
            status: Status::INVALID
        })
    );
    assert_eq!(
        triple(&answer, adapter.terminally_fenced()),
        Some((RefusalCode::PLUGIN_REFUSED, Status::INVALID, false))
    );
    assert_eq!(adapter.worker_owner_state(), WorkerOwnerState::Clear);

    IDENTITY_MODE.store(MODE_VALID, Ordering::SeqCst);
    assert_eq!(adapter.opened_device_identity(device), Ok(valid_report()));
    assert_eq!(calls(), 2);
    assert!(!adapter.terminally_fenced());
}

/// W24: the per-status table of section 4.4.
#[test]
fn identity_statuses_follow_the_descriptor_fence_rule() {
    let _lock = fixture::behaviour_lock();
    let fencing: [(usize, u32, PluginRefusal); 4] = [
        (
            MODE_UNWIND,
            0,
            PluginRefusal::PluginPanicked { function: IDENTITY },
        ),
        (
            MODE_STATUS,
            Status::PANIC.0,
            PluginRefusal::PluginPanicked { function: IDENTITY },
        ),
        (
            MODE_STATUS,
            Status::DEVICE_LOST.0,
            PluginRefusal::PluginRefused {
                function: IDENTITY,
                status: Status::DEVICE_LOST,
            },
        ),
        (MODE_STATUS, 99, PluginRefusal::UnknownStatus { raw: 99 }),
    ];
    for (mode, status, expected) in fencing {
        script(mode);
        IDENTITY_STATUS.store(status, Ordering::SeqCst);
        let (mut adapter, _, device) = opened_in_process(identity_tables());
        assert_eq!(
            adapter.opened_device_identity(device),
            Err(expected.clone())
        );
        assert!(adapter.terminally_fenced(), "{expected:?} did not fence");
    }

    script(MODE_STATUS);
    IDENTITY_STATUS.store(Status::UNSUPPORTED.0, Ordering::SeqCst);
    let (mut adapter, _, device) = opened_in_process(identity_tables());
    let answer = adapter.opened_device_identity(device);
    assert_eq!(
        answer,
        Err(PluginRefusal::LateUnsupported {
            group: FunctionGroup::OpenedDeviceIdentity,
            function: IDENTITY
        })
    );
    assert_eq!(
        triple(&answer, adapter.terminally_fenced()),
        Some((RefusalCode::LATE_UNSUPPORTED, Status::UNSUPPORTED, false))
    );

    for status in [
        Status::BUSY,
        Status::DRAINING,
        Status::STALE_GENERATION,
        Status::VERSION_MISMATCH,
        Status::DENIED,
        Status::CANCELLED,
        Status::ALREADY_RELEASED,
    ] {
        script(MODE_STATUS);
        IDENTITY_STATUS.store(status.0, Ordering::SeqCst);
        let (mut adapter, _, device) = opened_in_process(identity_tables());
        assert_eq!(
            adapter.opened_device_identity(device),
            Err(PluginRefusal::PluginRefused {
                function: IDENTITY,
                status
            })
        );
        assert!(!adapter.terminally_fenced(), "{status} fenced");
        assert!(
            adapter.health(device).is_ok(),
            "{status} stopped the adapter"
        );
    }
}

// ---- W06c: phase admission through every hosting path ----------------------------------------------

/// W06c: the call is an Observation, entered in every phase through a registered in-process
/// adapter and through a registered client with a thread worker, each phase moved by a lifecycle
/// alias of the registration. The fixture serves one backend at a time, so the two modes run one
/// after the other, each on its own registration.
#[cfg(unix)]
#[test]
fn identity_is_answered_in_every_lifecycle_phase_in_both_modes() {
    let _lock = fixture::behaviour_lock();
    for mode in ["in-process", "worker"] {
        script(MODE_VALID);
        let tables = identity_tables();
        let plugin = AdapterRegistry::new()
            .register(&PluginDeclaration::new(&tables, identity_predicates(), &[]))
            .expect("the identity fixture registers");
        let generation = plugin.generation();
        let alias: LifecycleHandle = plugin.lifecycle();
        let mut worker = None;
        let mut adapter: Box<dyn BackendAdapter> = if mode == "in-process" {
            Box::new(
                InProcessAdapter::registered(tables, generation, plugin.lifecycle())
                    .expect("admitted"),
            )
        } else {
            let (stream, spawned) = spawn(generation, move || {
                InProcessAdapter::new(identity_tables(), generation).expect("admitted")
            });
            worker = Some(spawned);
            Box::new(BridgeClient::registered(stream, generation, alias.clone()))
        };
        let (_, device) = open_one(adapter.as_mut());
        for phase in [
            LifecyclePhase::Active,
            LifecyclePhase::Draining,
            LifecyclePhase::Quiesced,
            LifecyclePhase::Released,
            LifecyclePhase::Detached,
        ] {
            match phase {
                LifecyclePhase::Active => {}
                LifecyclePhase::Draining => alias.begin_draining().expect("draining"),
                LifecyclePhase::Quiesced => alias.quiesce().expect("quiesced"),
                LifecyclePhase::Released => alias.release_devices().expect("released"),
                LifecyclePhase::Detached => alias.detach().expect("detached"),
            }
            assert_eq!(alias.phase(), Ok(phase));
            let before = calls();
            assert_eq!(
                adapter.opened_device_identity(device),
                Ok(valid_report()),
                "{mode} in {phase:?}"
            );
            assert_eq!(calls(), before + 1, "{mode}: the callback in {phase:?}");
        }
        drop(adapter);
        if let Some(worker) = worker {
            assert_eq!(worker.exit(), Exit::PeerClosed);
        }
    }
}

// ---- W25-W28: the wire -----------------------------------------------------------------------------

/// W25: the request, success and refusal bytes, built independently of the codec.
#[cfg(unix)]
#[test]
fn identity_wire_bytes_match_an_independent_construction() {
    let _lock = fixture::behaviour_lock();
    script(MODE_VALID);
    let report = valid_report();

    // The client's request and its decoding of an independent success reply.
    let success = identity_success(&report);
    assert_eq!(success.len(), 36);
    assert_eq!(frame(&success).len(), 40);
    let (mut client, stream, device) = scripted_client(&frame(&success));
    assert_eq!(client.opened_device_identity(device), Ok(report));
    let output = stream_output(&stream);
    let requests = reply_payloads(&output);
    assert_eq!(requests.len(), 3);
    let request = identity_request(2, 1);
    assert_eq!(request.len(), 20);
    assert_eq!(requests[2], request);
    assert_eq!(frame(&request).len(), 24);
    assert!(output.ends_with(&frame(&request)));
    let transcript_request = frame(&request);

    // The server's real success and refusal replies, from a thread worker.
    let (mut client, worker) = identity_worker(1);
    let (_, device) = open_one(&mut client);
    assert_eq!(client.opened_device_identity(device), Ok(report));
    IDENTITY_MODE.store(MODE_NO_IDENTITY, Ordering::SeqCst);
    assert!(client.opened_device_identity(device).is_err());
    IDENTITY_MODE.store(MODE_UNTOUCHED, Ordering::SeqCst);
    assert!(client.opened_device_identity(device).is_err());
    assert!(client.terminally_fenced());
    let received = worker.received.lock().expect("received lock").clone();
    let replies = reply_payloads(&received);
    assert_eq!(replies.len(), 5);
    assert_eq!(replies[2], success, "the server's success reply");
    let ordinary = words(&[1, RefusalCode::PLUGIN_REFUSED.0, Status::INVALID.0]);
    let terminal = words(&[2, RefusalCode::MISSING_OUTPUT.0, Status::INVALID.0]);
    assert_eq!(replies[3], ordinary);
    assert_eq!(replies[4], terminal);
    assert_eq!(frame(&replies[3]).len(), 16);
    drop(client);
    assert_eq!(
        worker.exit(),
        Exit::Quarantined(RefusalCode::MISSING_OUTPUT, Status::INVALID)
    );

    eprintln!(
        "W25 request frame: {}\nW25 success frame: {}\nW25 ordinary refusal frame: {}\nW25 terminal refusal frame: {}",
        hex(&transcript_request),
        hex(&frame(&success)),
        hex(&frame(&ordinary)),
        hex(&frame(&terminal))
    );
}

fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// W26: the client refuses a success reply that is too long, too short or inadmissible, becomes
/// terminal and writes nothing afterwards.
#[test]
fn identity_client_retires_on_every_malformed_success_reply() {
    let _lock = fixture::behaviour_lock();
    script(MODE_VALID);
    let valid = identity_success(&valid_report());
    let mut longer = valid.clone();
    longer.push(0);
    let shorter = valid[..35].to_vec();
    let malformed = |edit: &dyn Fn(&mut OpenedDeviceIdentityReport)| {
        let mut report = valid_report();
        edit(&mut report);
        identity_success(&report)
    };
    let cases: [(&str, Vec<u8>, PluginRefusal); 6] = [
        (
            "one trailing byte",
            longer,
            PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::TrailingBytes,
            },
        ),
        (
            "one byte short",
            shorter,
            PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::ShortFrame,
            },
        ),
        (
            "struct_size 31",
            malformed(&|report: &mut OpenedDeviceIdentityReport| report.struct_size = 31),
            PluginRefusal::MalformedBuffer { function: IDENTITY },
        ),
        (
            "PCI tail byte",
            malformed(&|report: &mut OpenedDeviceIdentityReport| report.identity[15] = 1),
            PluginRefusal::MalformedBuffer { function: IDENTITY },
        ),
        (
            "identity_kind 2 with a nonzero tail",
            malformed(&|report: &mut OpenedDeviceIdentityReport| {
                report.identity_kind = 2;
                report.identity[9] = 1;
            }),
            PluginRefusal::MalformedBuffer { function: IDENTITY },
        ),
        (
            "reserved identity_kind 3",
            malformed(&|report: &mut OpenedDeviceIdentityReport| report.identity_kind = 3),
            PluginRefusal::MalformedBuffer { function: IDENTITY },
        ),
    ];
    for (case, reply, expected) in cases {
        let (mut client, stream, device) =
            scripted_client(&[frame(&reply), frame(&valid)].concat());
        assert_eq!(
            client.opened_device_identity(device),
            Err(expected),
            "{case}"
        );
        assert!(
            client.terminally_fenced(),
            "{case} did not retire the client"
        );
        let written = frame_count(&stream_output(&stream));
        assert_eq!(written, 3, "{case}");
        assert_eq!(
            client.opened_device_identity(device),
            Err(PluginRefusal::WorkerLost { incarnation: 1 }),
            "{case}"
        );
        assert_eq!(
            frame_count(&stream_output(&stream)),
            written,
            "{case}: a retired client wrote a frame"
        );
    }
}

/// W27: the worker refuses an opcode-47 request with a trailing byte or a short handle before
/// dispatch: no reply, no callback, a refused exit.
#[cfg(unix)]
#[test]
fn identity_requests_of_the_wrong_length_end_the_worker_without_a_callback() {
    let _lock = fixture::behaviour_lock();
    let mut transcripts = Vec::new();
    for (case, defect) in [
        ("trailing byte", BridgeDefect::TrailingBytes),
        ("twelve-byte handle", BridgeDefect::ShortFrame),
    ] {
        script(MODE_VALID);
        let (mut client, mut worker) = identity_worker(1);
        let (_, device) = open_one(&mut client);
        let mut request = identity_request(device.0.raw, device.0.generation);
        if defect == BridgeDefect::TrailingBytes {
            request.push(0);
        } else {
            request.truncate(16);
        }
        let framed = frame(&request);
        worker.raw.write_all(&framed).expect("request written");
        let replies_before = worker.replies().len();
        worker
            .raw
            .shutdown(std::net::Shutdown::Write)
            .or_else(|error| {
                // macOS answers a write shutdown of a socket whose peer already closed with ENOTCONN.
                if cfg!(target_os = "macos") && error.kind() == std::io::ErrorKind::NotConnected {
                    Ok(())
                } else {
                    Err(error)
                }
            })
            .expect("client write half closed");
        let received = Arc::clone(&worker.received);
        drop(client);
        assert_eq!(
            worker.exit(),
            Exit::Refused(RefusalCode::BRIDGE_PROTOCOL, Status::INVALID),
            "{case}"
        );
        assert_eq!(calls(), 0, "{case}: the callback was entered");
        assert_eq!(
            reply_payloads(&received.lock().expect("received lock")).len(),
            replies_before,
            "{case}: the worker replied"
        );
        transcripts.push(format!(
            "W27 {case}: {} ({} bytes framed)",
            hex(&framed),
            framed.len()
        ));
    }
    eprintln!("{}", transcripts.join("\n"));
    // The defect itself, which the exit code does not distinguish.
    for (bytes, defect) in [
        (
            [identity_request(2, 1), vec![0]].concat(),
            BridgeDefect::TrailingBytes,
        ),
        (
            identity_request(2, 1)[..16].to_vec(),
            BridgeDefect::ShortFrame,
        ),
    ] {
        script(MODE_VALID);
        let stream = ScriptedStream {
            input: Cursor::new(frame(&bytes)),
            output: Arc::new(Mutex::new(Vec::new())),
        };
        let adapter = InProcessAdapter::new(identity_tables(), 1).expect("admitted");
        let mut original = super::bridge::WorkerServeBody::holding(
            super::bridge::WorkerAdapterInput::Existing(adapter),
            stream.clone(),
            1,
        );
        match serve(std::pin::Pin::new(&mut original)) {
            WorkerExit::Refused { original } => {
                assert_eq!(
                    original.as_ref().get_ref().dispatch_refusal(),
                    Some(&PluginRefusal::BridgeProtocol { defect })
                );
            }
            other => panic!("the malformed request ended as {:?}", exit_of(&other)),
        }
        assert!(stream_output(&stream).is_empty());
        assert_eq!(calls(), 0);
    }
}

/// W28: opcode 47 is the fifteenth group's function, function-bearing, and not a cleanup opcode;
/// the opcode table has exactly 47 entries.
#[test]
fn opcode_47_is_a_function_bearing_observation_and_the_table_has_75_entries() {
    let _lock = fixture::behaviour_lock();
    assert_eq!(Opcode::GetOpenedDeviceIdentity as u32, 47);

    // The table, observed through the server: every raw value it does not know ends the loop as
    // `UnknownOpcode`, and every value it knows reaches validation or dispatch instead.
    let mut known = Vec::new();
    for raw in 0_u32..=132 {
        script(MODE_VALID);
        let stream = ScriptedStream {
            input: Cursor::new(frame(&raw.to_le_bytes())),
            output: Arc::new(Mutex::new(Vec::new())),
        };
        let adapter = InProcessAdapter::new(identity_tables(), 1).expect("admitted");
        let mut original = super::bridge::WorkerServeBody::holding(
            super::bridge::WorkerAdapterInput::Existing(adapter),
            stream,
            1,
        );
        let exit = serve(std::pin::Pin::new(&mut original));
        let unknown = matches!(
            exit.original().dispatch_refusal(),
            Some(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::UnknownOpcode
            })
        );
        if !unknown {
            known.push(raw);
        }
    }
    // 61 is ADR-0036's `WaitEventRetiringFront`; 62 to 64 are ADR-0037's serving-support group;
    // 65 is ADR-0038's step word; 66 to 68 are ADR-0039's placement-capabilities group; 69 to 71
    // are ADR-0040's weight-streaming group; 72 is the ABI 16 source-parent installation; 73 is
    // ADR-0043's encode word; 74 and 75 are ADR-0045's graph words; 76 is ABI 19's cache-encoding
    // row (ADR-0039 amendment of 2026-10-06); 77 to 80 are ABI 20's speculative-verification
    // group; 81 and 82 are ABI 21's device-span group; 83 to 86 are ABI 22's compute-precision
    // group; 87 to 89 are ABI 23's tensor-span group; 90 is ABI 24's tensor-composition word; 91
    // is ABI 25's tensor-exchange word; 92 to 95 are ABI 26's cache-sharing group; 96 and 97 are
    // ABI 27's recurrent-snapshots group; 98 and 99 are ABI 28's prefix-transfer group; 100 is
    // ABI 30's batched-prefill word; 101 to 103 are ABI 31's speech-window group; 104 and 105 are
    // ABI 32's greedy-rows group 106 is ABI 33's greedy verify, 107 and 108 are ABI 35's
    // speech-synthesis group, 109 to 112 are ABI 36's async-step group, 113 is ABI 38's
    // tower-attachment word, 114 is ABI 39's shared-graph-weights word, and 115 to 117 are ABI 41's
    // seat-lifecycle group, 118 is ABI 42's refusal-reason word, 119 is ABI 43's speech-batch word, and 120 and 121 are ABI 44's
    // chained-greedy group, 122 and 123 are ABI 45's sampled-rows group, 124 and 125 are ABI
    // 46's speculative words of that group, 126 to 128 are ABI 47's unit-tier words of group 19,
    // 129 to 131 are ABI 49's seat-image group, and 132 is ABI 53's seat pin.
    assert_eq!(known, (1..=132).collect::<Vec<_>>());

    // The client maps function-bearing replies to typed refusals naming this function.
    let refusal =
        |tag: u32, code: RefusalCode, status: Status| frame(&words(&[tag, code.0, status.0]));
    for (tag, code, status, expected, terminal) in [
        (
            1,
            RefusalCode::PLUGIN_REFUSED,
            Status::INVALID,
            PluginRefusal::PluginRefused {
                function: IDENTITY,
                status: Status::INVALID,
            },
            false,
        ),
        (
            1,
            RefusalCode::MALFORMED_BUFFER,
            Status::INVALID,
            PluginRefusal::MalformedBuffer { function: IDENTITY },
            false,
        ),
        (
            2,
            RefusalCode::PLUGIN_REFUSED,
            Status::DEVICE_LOST,
            PluginRefusal::PluginRefused {
                function: IDENTITY,
                status: Status::DEVICE_LOST,
            },
            true,
        ),
        (
            2,
            RefusalCode::MISSING_OUTPUT,
            Status::INVALID,
            PluginRefusal::MissingOutput { function: IDENTITY },
            true,
        ),
        (
            2,
            RefusalCode::MALFORMED_BUFFER,
            Status::INVALID,
            PluginRefusal::MalformedBuffer { function: IDENTITY },
            true,
        ),
        (
            2,
            RefusalCode::PLUGIN_PANICKED,
            Status::PANIC,
            PluginRefusal::PluginPanicked { function: IDENTITY },
            true,
        ),
        (
            1,
            RefusalCode::LATE_UNSUPPORTED,
            Status::UNSUPPORTED,
            PluginRefusal::Bridged {
                code: RefusalCode::LATE_UNSUPPORTED,
                status: Status::UNSUPPORTED,
            },
            false,
        ),
    ] {
        let (mut client, _, device) = scripted_client(&refusal(tag, code, status));
        assert_eq!(
            client.opened_device_identity(device),
            Err(expected.clone()),
            "tag {tag} code {code:?}"
        );
        assert_eq!(client.terminally_fenced(), terminal, "{expected:?}");
    }

    // A cleanup opcode is answered from the fixed cleanup reply path; opcode 47 is answered with a
    // 36-byte success payload through the ordinary dispatch.
    let mut create = Encoder::with_opcode(Opcode::Create);
    ConformanceWorld::fixed().create_info(1).encode(&mut create);
    let mut open = Encoder::with_opcode(Opcode::OpenDevice);
    BackendHandle::new(1, 1).encode(&mut open);
    open.u64(ConformanceWorld::fixed().physical_device);
    ConformanceWorld::fixed().security.encode(&mut open);
    script(MODE_VALID);
    let probe = {
        let mut adapter = InProcessAdapter::new(identity_tables(), 1).expect("admitted");
        open_one(&mut adapter).1
    };
    script(MODE_VALID);
    let stream = ScriptedStream {
        input: Cursor::new(
            [
                frame(&create.finish().expect("create request")),
                frame(&open.finish().expect("open request")),
                frame(&identity_request(probe.0.raw, probe.0.generation)),
            ]
            .concat(),
        ),
        output: Arc::new(Mutex::new(Vec::new())),
    };
    let adapter = InProcessAdapter::new(identity_tables(), 1).expect("admitted");
    let mut original = super::bridge::WorkerServeBody::holding(
        super::bridge::WorkerAdapterInput::Existing(adapter),
        stream.clone(),
        1,
    );
    let exit = serve(std::pin::Pin::new(&mut original));
    assert_eq!(exit_of(&exit), Exit::PeerClosed);
    let replies = reply_payloads(&stream_output(&stream));
    assert_eq!(replies.len(), 3);
    assert_eq!(replies[2], identity_success(&valid_report()));
}

// ---- W29: hosting parity ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParityCase {
    Script(usize, u32),
    NullHandle,
    StaleGeneration,
    UnknownDevice,
    GroupAbsent,
    FencedAdapter,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ParityOutcome {
    Report([u8; 32]),
    Refused(RefusalCode, Status, bool),
}

fn parity_outcome(
    answer: &PluginResult<OpenedDeviceIdentityReport>,
    fenced: bool,
) -> ParityOutcome {
    match answer {
        Ok(report) => {
            assert!(!fenced, "a success fenced");
            ParityOutcome::Report(report_bytes(report))
        }
        Err(refusal) => ParityOutcome::Refused(refusal.code(), refusal.status(), fenced),
    }
}

fn parity_device(case: ParityCase, device: DeviceHandle) -> DeviceHandle {
    match case {
        ParityCase::NullHandle => DeviceHandle::NULL,
        ParityCase::StaleGeneration => DeviceHandle::new(device.0.raw, device.generation() + 1),
        ParityCase::UnknownDevice => DeviceHandle::new(device.0.raw + 999, device.generation()),
        _ => device,
    }
}

fn parity_prepare(case: ParityCase) -> PluginTables {
    match case {
        ParityCase::Script(mode, status) => {
            script(mode);
            IDENTITY_STATUS.store(status, Ordering::SeqCst);
        }
        _ => script(MODE_VALID),
    }
    if case == ParityCase::GroupAbsent {
        fixture::conforming_tables()
    } else {
        identity_tables()
    }
}

/// Runs one case against `adapter` and answers the outcome, the typed refusal and whether a
/// following `health` succeeded on the same adapter.
fn parity_call(
    adapter: &mut dyn BackendAdapter,
    case: ParityCase,
) -> (
    ParityOutcome,
    PluginResult<OpenedDeviceIdentityReport>,
    bool,
) {
    let (_, device) = open_one(adapter);
    if case == ParityCase::FencedAdapter {
        IDENTITY_MODE.store(MODE_UNTOUCHED, Ordering::SeqCst);
        assert!(adapter.opened_device_identity(device).is_err());
        assert!(adapter.terminally_fenced());
        IDENTITY_MODE.store(MODE_VALID, Ordering::SeqCst);
    }
    let answer = adapter.opened_device_identity(parity_device(case, device));
    let outcome = parity_outcome(&answer, adapter.terminally_fenced());
    let health = adapter.health(device).is_ok();
    (outcome, answer, health)
}

/// W29: one scripted table, hosted in-process and by a thread worker, answers every case with the
/// same `(code, status, fenced)` and byte-identical successes.
#[cfg(unix)]
#[test]
fn identity_hosting_modes_agree_case_by_case() {
    let _lock = fixture::behaviour_lock();
    let refused = |code: RefusalCode, status: Status, fenced: bool| {
        Some(ParityOutcome::Refused(code, status, fenced))
    };
    let zero = OpenedDeviceIdentityReport::pci(0, 0, 0, 0).expect("zero BDF");
    // Each case with the outcome section 4.4 of the design states for it, so the two modes are
    // compared with each other and with the table.
    let cases = [
        (
            "valid PCI",
            ParityCase::Script(MODE_VALID, 0),
            Some(ParityOutcome::Report(report_bytes(&valid_report()))),
        ),
        (
            "zero BDF",
            ParityCase::Script(MODE_ZERO_BDF, 0),
            Some(ParityOutcome::Report(report_bytes(&zero))),
        ),
        (
            "untouched",
            ParityCase::Script(MODE_UNTOUCHED, 0),
            refused(RefusalCode::MISSING_OUTPUT, Status::INVALID, true),
        ),
        (
            "malformed (struct_size 31)",
            ParityCase::Script(MODE_STRUCT_31, 0),
            refused(RefusalCode::MALFORMED_BUFFER, Status::INVALID, true),
        ),
        (
            "kind 2 with a nonzero tail",
            ParityCase::Script(MODE_KIND_2, 0),
            refused(RefusalCode::MALFORMED_BUFFER, Status::INVALID, true),
        ),
        (
            "INVALID (no identity, slot written)",
            ParityCase::Script(MODE_NO_IDENTITY, 0),
            refused(RefusalCode::PLUGIN_REFUSED, Status::INVALID, false),
        ),
        (
            "UNSUPPORTED",
            ParityCase::Script(MODE_STATUS, Status::UNSUPPORTED.0),
            refused(RefusalCode::LATE_UNSUPPORTED, Status::UNSUPPORTED, false),
        ),
        (
            "DEVICE_LOST",
            ParityCase::Script(MODE_STATUS, Status::DEVICE_LOST.0),
            refused(RefusalCode::PLUGIN_REFUSED, Status::DEVICE_LOST, true),
        ),
        (
            "PANIC",
            ParityCase::Script(MODE_STATUS, Status::PANIC.0),
            refused(RefusalCode::PLUGIN_PANICKED, Status::PANIC, true),
        ),
        (
            "unwind",
            ParityCase::Script(MODE_UNWIND, 0),
            refused(RefusalCode::PLUGIN_PANICKED, Status::PANIC, true),
        ),
        (
            "raw 99",
            ParityCase::Script(MODE_STATUS, 99),
            refused(RefusalCode::UNKNOWN_STATUS, Status::INVALID, true),
        ),
        (
            "BUSY",
            ParityCase::Script(MODE_STATUS, Status::BUSY.0),
            refused(RefusalCode::PLUGIN_REFUSED, Status::BUSY, false),
        ),
        (
            "null handle",
            ParityCase::NullHandle,
            refused(RefusalCode::MALFORMED_BUFFER, Status::INVALID, false),
        ),
        (
            "stale generation",
            ParityCase::StaleGeneration,
            refused(
                RefusalCode::STALE_GENERATION,
                Status::STALE_GENERATION,
                false,
            ),
        ),
        (
            "unknown device",
            ParityCase::UnknownDevice,
            refused(RefusalCode::MALFORMED_BUFFER, Status::INVALID, false),
        ),
        (
            "group absent",
            ParityCase::GroupAbsent,
            refused(
                RefusalCode::CAPABILITY_WITHOUT_FUNCTION,
                Status::UNSUPPORTED,
                false,
            ),
        ),
        (
            "fenced adapter",
            ParityCase::FencedAdapter,
            refused(RefusalCode::WORKER_LOST, Status::DEVICE_LOST, true),
        ),
    ];
    let mut table = vec![
        "| case | in-process | worker | worker reply tag | worker exit | health after |".to_owned(),
        "| --- | --- | --- | --- | --- | --- |".to_owned(),
    ];
    for (name, case, expected) in cases {
        let tables = parity_prepare(case);
        let mut adapter = InProcessAdapter::new(tables, 1).expect("admitted");
        let (here, here_answer, here_health) = parity_call(&mut adapter, case);

        let tables = parity_prepare(case);
        let (stream, worker) = spawn(1, move || {
            InProcessAdapter::new(tables, 1).expect("admitted")
        });
        let mut client = BridgeClient::new(stream, 1);
        let (there, there_answer, there_health) = parity_call(&mut client, case);
        assert_eq!(here, there, "{name}: the hosting modes disagree");
        assert_eq!(
            Some(here.clone()),
            expected,
            "{name}: the section 4.4 outcome"
        );
        assert_eq!(here_health, there_health, "{name}: health after the call");

        let fenced = matches!(here, ParityOutcome::Refused(_, _, true));
        assert_eq!(here_health, !fenced, "{name}: health after the call");
        if case == ParityCase::Script(MODE_NO_IDENTITY, 0) {
            assert_eq!(here_answer, there_answer, "{name}: the typed refusal");
            assert_eq!(
                here_answer,
                Err(PluginRefusal::PluginRefused {
                    function: IDENTITY,
                    status: Status::INVALID
                })
            );
        }
        let replies = worker.replies();
        let identity_reply = match case {
            // Refused by the client before a frame; the reply read last is the open device's.
            ParityCase::NullHandle | ParityCase::StaleGeneration | ParityCase::UnknownDevice => {
                None
            }
            // The fencing call's reply; the second call never left the client.
            ParityCase::FencedAdapter => replies.get(2),
            // create, open, identity (health follows only when the worker still serves).
            _ => replies.get(2),
        };
        let tag = identity_reply
            .map(|reply| u32::from_le_bytes(reply[..4].try_into().expect("a reply tag")));
        if fenced {
            assert!(
                client.terminally_fenced(),
                "{name}: the client is not terminal"
            );
            if case != ParityCase::FencedAdapter {
                assert_eq!(
                    tag,
                    Some(2),
                    "{name}: a fencing refusal was not tagged terminal"
                );
            }
        } else if case == ParityCase::Script(MODE_VALID, 0)
            || case == ParityCase::Script(MODE_ZERO_BDF, 0)
        {
            assert_eq!(tag, Some(0), "{name}");
        } else if identity_reply.is_some() {
            assert_eq!(tag, Some(1), "{name}: an ordinary refusal was not tagged 1");
        }
        if !fenced {
            client.shutdown().expect("worker shutdown");
        }
        drop(client);
        let exit = worker.exit();
        if fenced {
            assert!(matches!(exit, Exit::Quarantined(..)), "{name}: {exit:?}");
        } else {
            assert_eq!(exit, Exit::CleanShutdown, "{name}");
        }
        let render = |outcome: &ParityOutcome| match outcome {
            ParityOutcome::Report(bytes) => format!("report {}", hex(&bytes[16..21])),
            ParityOutcome::Refused(code, status, fenced) => {
                format!("({}, {status}, fenced={fenced})", code.0)
            }
        };
        table.push(format!(
            "| {name} | {} | {} | {} | {exit:?} | {} |",
            render(&here),
            render(&there),
            tag.map_or_else(|| "no frame".to_owned(), |tag| tag.to_string()),
            here_health
        ));
    }
    eprintln!("{}", table.join("\n"));
}

// ---- W31, W32: owner state and spoofing ------------------------------------------------------------

extern "C" fn panicking_probe(_backend: BackendHandle, _out: *mut DeviceListRepr) -> Status {
    Status::PANIC
}

/// W31: identity is served while a retryable probe owner is retained and leaves it in place; with
/// an unknown acquisition retained it is refused as lost in-process and by a terminal reply.
#[cfg(unix)]
#[test]
fn identity_does_not_require_or_touch_the_probe_owner() {
    let _lock = fixture::behaviour_lock();

    // RetryablePreflight, in-process.
    script(MODE_VALID);
    let mut owner = OwnerScriptedAdapter::new(
        WorkerOwnerState::RetryablePreflight,
        WorkerOwnerState::Clear,
        false,
    );
    owner.inner = InProcessAdapter::new(identity_tables(), 1).expect("admitted");
    let attempts = owner.cleanup_attempts();
    let (_, device) = open_one(&mut owner);
    assert_eq!(owner.opened_device_identity(device), Ok(valid_report()));
    assert_eq!(
        owner.worker_owner_state(),
        WorkerOwnerState::RetryablePreflight
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 0);

    // RetryablePreflight, served by a worker: the reply is a success and the owner is settled
    // only at exit.
    script(MODE_VALID);
    let mut create = Encoder::with_opcode(Opcode::Create);
    ConformanceWorld::fixed().create_info(1).encode(&mut create);
    let mut open = Encoder::with_opcode(Opcode::OpenDevice);
    BackendHandle::new(1, 1).encode(&mut open);
    open.u64(ConformanceWorld::fixed().physical_device);
    ConformanceWorld::fixed().security.encode(&mut open);
    let expected_device = {
        let mut adapter = InProcessAdapter::new(identity_tables(), 1).expect("admitted");
        open_one(&mut adapter).1
    };
    script(MODE_VALID);
    let mut health = Encoder::with_opcode(Opcode::Health);
    expected_device.encode(&mut health);
    let stream = ScriptedStream {
        input: Cursor::new(
            [
                frame(&create.finish().expect("create request")),
                frame(&open.finish().expect("open request")),
                frame(&identity_request(
                    expected_device.0.raw,
                    expected_device.0.generation,
                )),
                frame(&health.finish().expect("health request")),
            ]
            .concat(),
        ),
        output: Arc::new(Mutex::new(Vec::new())),
    };
    // The scripted preparation keeps the owner retryable, so every preparation is counted and the
    // exit stays quarantined: one attempt is the exit's own.
    let mut owner = OwnerScriptedAdapter::new(
        WorkerOwnerState::RetryablePreflight,
        WorkerOwnerState::RetryablePreflight,
        false,
    );
    owner.inner = InProcessAdapter::new(identity_tables(), 1).expect("admitted");
    let attempts = owner.cleanup_attempts();
    let mut original = super::bridge::WorkerServeBody::holding(
        super::bridge::WorkerAdapterInput::Existing(owner),
        stream.clone(),
        1,
    );
    let exit = serve(std::pin::Pin::new(&mut original));
    assert_eq!(
        exit_of(&exit),
        Exit::Quarantined(RefusalCode::WORKER_LOST, Status::DEVICE_LOST)
    );
    let replies = reply_payloads(&stream_output(&stream));
    assert_eq!(replies.len(), 4);
    assert_eq!(replies[2], identity_success(&valid_report()));
    assert_eq!(
        &replies[3][..4],
        &0_u32.to_le_bytes(),
        "health after identity"
    );
    assert_eq!(
        attempts.load(Ordering::SeqCst),
        1,
        "the owner was settled only by the exit"
    );

    // UnknownAcquisition, in-process: a probe callback that panics retains the owner and fences.
    script(MODE_VALID);
    let mut tables = identity_tables();
    tables.core.probe = Some(panicking_probe);
    let (mut adapter, backend, device) = opened_in_process(tables);
    assert!(adapter.probe(backend).is_err());
    assert_eq!(adapter.worker_owner_state(), WorkerOwnerState::Terminal);
    let answer = adapter.opened_device_identity(device);
    assert_eq!(answer, Err(PluginRefusal::WorkerLost { incarnation: 1 }));
    assert_eq!(
        triple(&answer, adapter.terminally_fenced()),
        Some((RefusalCode::WORKER_LOST, Status::DEVICE_LOST, true))
    );
    assert_eq!(calls(), 0);

    // UnknownAcquisition, served by a worker: the identity request is answered with the terminal
    // tag and the worker ends quarantined.
    script(MODE_VALID);
    let (stream, mut worker) = spawn(1, move || {
        let mut tables = identity_tables();
        tables.core.probe = Some(panicking_probe);
        let (mut adapter, backend, _) = opened_in_process(tables);
        assert!(adapter.probe(backend).is_err());
        adapter
    });
    worker
        .raw
        .write_all(&frame(&identity_request(expected_device.0.raw, 1)))
        .expect("request written");
    let mut reader = stream;
    let mut receive = super::bridge::OriginalFrameIo::holding();
    let reply = super::bridge::read_frame(&mut reader, &mut receive).expect("a reply");
    assert_eq!(
        reply,
        words(&[2, RefusalCode::WORKER_LOST.0, Status::DEVICE_LOST.0])
    );
    drop(reader);
    assert_eq!(
        worker.exit(),
        Exit::Quarantined(RefusalCode::WORKER_LOST, Status::DEVICE_LOST)
    );
    assert_eq!(calls(), 0);
}

/// W32: a plugin reporting another card's address for every handle is accepted structurally in
/// both modes; nothing is compared, registered or converted.
#[cfg(unix)]
#[test]
fn a_spoofed_identity_is_accepted_structurally_and_grants_nothing() {
    let _lock = fixture::behaviour_lock();
    script(MODE_SPOOF);
    let spoofed = OpenedDeviceIdentityReport::pci(0, 7, 0, 0).expect("0000:07:00.0");
    let tables = identity_tables();
    let mut registry = AdapterRegistry::new();
    let plugin = registry
        .register(&PluginDeclaration::new(&tables, identity_predicates(), &[]))
        .expect("registered");
    let next_generation = registry.next_generation();
    let predicates = plugin.predicates();
    let world = ConformanceWorld::fixed();

    let mut in_process =
        InProcessAdapter::registered(tables, plugin.generation(), plugin.lifecycle())
            .expect("admitted");
    let generation = plugin.generation();
    let (stream, worker) = spawn(generation, move || {
        InProcessAdapter::new(identity_tables(), generation).expect("admitted")
    });
    let mut client = BridgeClient::new(stream, generation);
    for adapter in [
        &mut in_process as &mut dyn BackendAdapter,
        &mut client as &mut dyn BackendAdapter,
    ] {
        // The fixture serves one backend at a time; the callback does not read its state.
        fixture::configure(Behaviour::conforming());
        let (backend, first) = open_one(adapter);
        let second = adapter
            .open_device(backend, world.physical_device + 1, world.security)
            .expect("a second device");
        assert_ne!(first, second);
        for device in [first, second] {
            assert_eq!(adapter.opened_device_identity(device), Ok(spoofed));
        }
        assert!(!adapter.terminally_fenced());
    }
    assert_eq!(registry.next_generation(), next_generation);
    assert_eq!(plugin.predicates().bits(), predicates.bits());
    client.shutdown().expect("worker shutdown");
    drop(client);
    assert_eq!(worker.exit(), Exit::CleanShutdown);

    for (file, source) in [
        ("hosting.rs", include_str!("hosting.rs")),
        ("bridge.rs", include_str!("bridge.rs")),
    ] {
        let bodies = identity_method_bodies(source);
        assert!(!bodies.is_empty(), "{file} has no identity method");
        for body in bodies {
            for forbidden in [
                "DeviceRegistry",
                "AdapterRegistration",
                "HardwareIdentity",
                "reserve",
                "SecurityEnvelope",
            ] {
                assert!(
                    !body.contains(forbidden),
                    "{file}: the identity method names {forbidden}"
                );
            }
        }
    }
}

/// Every `fn opened_device_identity(` body in `source`, up to the next item at the same depth.
fn identity_method_bodies(source: &str) -> Vec<&str> {
    let mut bodies = Vec::new();
    let mut rest = source;
    while let Some(start) = rest.find("fn opened_device_identity(") {
        let tail = &rest[start..];
        let end = ["\n    fn ", "\n}\n"]
            .iter()
            .filter_map(|marker| tail.find(marker))
            .min()
            .unwrap_or(tail.len());
        bodies.push(&tail[..end]);
        rest = &tail[end..];
    }
    bodies
}

// ---- W33 (in-process), W48: conformance check 20 ---------------------------------------------------

/// W33, in-process part: check 20 is second in report order and in the run, and holds for every
/// fixture whose run produces a report.
#[test]
fn check_20_is_second_and_holds_for_every_in_process_fixture_run() {
    let _lock = fixture::behaviour_lock();
    assert_eq!(
        ConformanceCheck::ALL[1],
        ConformanceCheck::OpenedDeviceIdentityFollowsDeclaration
    );
    assert_eq!(ConformanceCheck::ALL.len(), 61);
    assert_eq!(
        ConformanceCheck::OpenedDeviceIdentityFollowsDeclaration.name(),
        "opened-device-identity-follows-declaration"
    );
    let mut stopped = Vec::new();
    for name in fixture::MISBEHAVIOUR_NAMES {
        fixture::configure(fixture::behaviour_named(name).expect("a named fixture"));
        let adapter = InProcessAdapter::new(fixture::conforming_tables(), 1).expect("admitted");
        match run_conformance(adapter, &ConformanceWorld::fixed()) {
            Ok(report) => {
                let ran: Vec<_> = report
                    .results()
                    .iter()
                    .map(super::conformance::CheckResult::check)
                    .collect();
                assert_eq!(ran, ConformanceCheck::ALL.to_vec(), "{name}");
                assert_eq!(
                    report.results()[1].outcome(),
                    CheckOutcome::Held,
                    "{name}\n{}",
                    report.render()
                );
            }
            Err(error) => {
                // A run that stops returns no report. Every such stop is a later setup step's
                // refusal, not check 20's call: that call has no `?`, and on the same fixture it
                // answers the undeclared-capability refusal without a fence.
                stopped.push(name);
                fixture::configure(fixture::behaviour_named(name).expect("a named fixture"));
                let mut adapter =
                    InProcessAdapter::new(fixture::conforming_tables(), 1).expect("admitted");
                let world = ConformanceWorld::fixed();
                if let Ok(backend) = adapter.create(world.create_info(1)) {
                    let device = adapter
                        .open_device(backend, world.physical_device, world.security)
                        .expect("opened");
                    let answer = adapter.opened_device_identity(device);
                    assert_eq!(
                        identity_follows_declaration(false, &answer, adapter.terminally_fenced()),
                        CheckOutcome::Held,
                        "{name} stopped the suite with {error:?}; check 20's call answered {answer:?}"
                    );
                } else {
                    assert_eq!(name, "answer-without-writing", "{name}: {error:?}");
                }
            }
        }
    }
    // The fixtures whose suite run stops before a report, as observed at this base.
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

/// W48: the check-20 classifier over every row of section 5.6.
#[test]
fn the_check_20_classifier_follows_the_declaration_table() {
    let report = Ok(valid_report());
    let no_identity = Err(PluginRefusal::PluginRefused {
        function: IDENTITY,
        status: Status::INVALID,
    });
    let late = Err(PluginRefusal::LateUnsupported {
        group: FunctionGroup::OpenedDeviceIdentity,
        function: IDENTITY,
    });
    let lost = Err(PluginRefusal::PluginRefused {
        function: IDENTITY,
        status: Status::DEVICE_LOST,
    });
    let undeclared = Err(PluginRefusal::CapabilityWithoutFunction {
        group: FunctionGroup::OpenedDeviceIdentity,
        function: IDENTITY,
        capability: "opened-device-identity",
    });
    let bridged_undeclared = Err(PluginRefusal::Bridged {
        code: RefusalCode::CAPABILITY_WITHOUT_FUNCTION,
        status: Status::UNSUPPORTED,
    });
    let bridged_late = Err(PluginRefusal::Bridged {
        code: RefusalCode::LATE_UNSUPPORTED,
        status: Status::UNSUPPORTED,
    });
    let rows: [(
        bool,
        &PluginResult<OpenedDeviceIdentityReport>,
        bool,
        CheckOutcome,
    ); 16] = [
        (true, &report, false, CheckOutcome::Held),
        (
            true,
            &report,
            true,
            CheckOutcome::Violated(RefusalCode::WORKER_LOST),
        ),
        (true, &no_identity, false, CheckOutcome::Held),
        (
            true,
            &no_identity,
            true,
            CheckOutcome::Violated(RefusalCode::PLUGIN_REFUSED),
        ),
        (
            true,
            &late,
            false,
            CheckOutcome::Violated(RefusalCode::LATE_UNSUPPORTED),
        ),
        (
            true,
            &late,
            true,
            CheckOutcome::Violated(RefusalCode::LATE_UNSUPPORTED),
        ),
        (
            true,
            &bridged_late,
            false,
            CheckOutcome::Violated(RefusalCode::LATE_UNSUPPORTED),
        ),
        (
            true,
            &lost,
            true,
            CheckOutcome::Violated(RefusalCode::PLUGIN_REFUSED),
        ),
        (
            true,
            &undeclared,
            false,
            CheckOutcome::Violated(RefusalCode::CAPABILITY_WITHOUT_FUNCTION),
        ),
        (false, &undeclared, false, CheckOutcome::Held),
        (false, &bridged_undeclared, false, CheckOutcome::Held),
        (
            false,
            &undeclared,
            true,
            CheckOutcome::Violated(RefusalCode::CAPABILITY_WITHOUT_FUNCTION),
        ),
        (false, &report, false, CheckOutcome::Unrefused),
        (false, &report, true, CheckOutcome::Unrefused),
        (
            false,
            &no_identity,
            false,
            CheckOutcome::Violated(RefusalCode::PLUGIN_REFUSED),
        ),
        (
            false,
            &late,
            false,
            CheckOutcome::Violated(RefusalCode::LATE_UNSUPPORTED),
        ),
    ];
    for (declared, answer, fenced, expected) in rows {
        assert_eq!(
            identity_follows_declaration(declared, answer, fenced),
            expected,
            "declared={declared} answer={answer:?} fenced={fenced}"
        );
    }
}

/// Design client step 3 (ADR-0031): a device handle of the current generation that this client never
/// opened, and the null handle, are refused before any opcode 47 frame is written. The scripted
/// stream holds a valid success reply, so a request that did cross would be answered `Ok`.
///
/// Mutation caught: the client-side `device_contexts` membership check removed (fresh-context review OWN-2).
#[cfg(unix)]
#[test]
fn an_unopened_identity_handle_is_refused_without_a_frame() {
    let _lock = fixture::behaviour_lock();
    script(MODE_VALID);
    let (mut client, stream, device) = scripted_client(&frame(&identity_success(&valid_report())));
    let before = stream_output(&stream);
    for handle in [DeviceHandle::new(device.0.raw + 999, 1), DeviceHandle::NULL] {
        let answer = client.opened_device_identity(handle);
        assert_eq!(
            answer.as_ref().map_err(PluginRefusal::code),
            Err(RefusalCode::MALFORMED_BUFFER),
            "{handle:?}"
        );
        assert_eq!(
            stream_output(&stream),
            before,
            "a refused identity wrote a frame"
        );
        assert!(!client.terminally_fenced());
    }
    assert_eq!(client.opened_device_identity(device), Ok(valid_report()));
}

// ---- W45, W46: opcode 45 and 46 stale-generation parity --------------------------------------------

/// W45: the client probe answers another generation with `StaleGeneration` before any frame, as
/// in-process hosting does; null stays `MalformedBuffer`.
#[cfg(unix)]
#[test]
fn a_stale_probe_handle_is_refused_as_stale_in_both_modes_without_traffic() {
    let _lock = fixture::behaviour_lock();
    script(MODE_VALID);
    let stale_refusal = PluginRefusal::StaleGeneration {
        expected: 1,
        observed: 2,
    };

    // Client bytes.
    let stream = ScriptedStream {
        input: Cursor::new([handle_reply(1, 1), empty_probe_reply()].concat()),
        output: Arc::new(Mutex::new(Vec::new())),
    };
    let mut client = BridgeClient::new(stream.clone(), 1);
    let backend = client
        .create(ConformanceWorld::fixed().create_info(1))
        .expect("created");
    let before = stream_output(&stream);
    let stale = BackendHandle::new(backend.0.raw, backend.generation() + 1);
    let answer = client.probe(stale).map(|entries| entries.len());
    assert_eq!(answer, Err(stale_refusal.clone()));
    assert_eq!(
        triple(&answer, client.terminally_fenced()),
        Some((
            RefusalCode::STALE_GENERATION,
            Status::STALE_GENERATION,
            false
        ))
    );
    assert_eq!(
        stream_output(&stream),
        before,
        "a stale probe wrote a frame"
    );
    assert_eq!(client.worker_owner_state(), WorkerOwnerState::Clear);
    assert_eq!(
        client
            .probe(BackendHandle::NULL)
            .map(|entries| entries.len()),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::Probe
        })
    );
    assert_eq!(stream_output(&stream), before);
    assert_eq!(client.probe(backend).map(|entries| entries.len()), Ok(0));
    assert_eq!(frame_count(&stream_output(&stream)), 2);

    // A thread worker with a counted probe callback.
    let (stream, worker) = spawn(1, || {
        InProcessAdapter::new(counted_observation_tables(), 1).expect("admitted")
    });
    let mut client = BridgeClient::new(stream, 1);
    let backend = client
        .create(ConformanceWorld::fixed().create_info(1))
        .expect("created");
    assert_eq!(
        client
            .probe(BackendHandle::new(backend.0.raw, 2))
            .map(|entries| entries.len()),
        Err(stale_refusal.clone())
    );
    assert_eq!(PROBE_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(client.probe(backend).map(|entries| entries.len()), Ok(0));
    assert_eq!(PROBE_CALLS.load(Ordering::SeqCst), 1);
    client.shutdown().expect("worker shutdown");
    drop(client);
    assert_eq!(worker.exit(), Exit::CleanShutdown);

    // In-process.
    script(MODE_VALID);
    let (mut adapter, backend, _) = opened_in_process(counted_observation_tables());
    let answer = adapter
        .probe(BackendHandle::new(backend.0.raw, 2))
        .map(|entries| entries.len());
    assert_eq!(answer, Err(stale_refusal));
    assert_eq!(
        triple(&answer, adapter.terminally_fenced()),
        Some((
            RefusalCode::STALE_GENERATION,
            Status::STALE_GENERATION,
            false
        ))
    );
    assert_eq!(
        adapter
            .probe(BackendHandle::NULL)
            .map(|entries| entries.len()),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::Probe
        })
    );
    assert_eq!(PROBE_CALLS.load(Ordering::SeqCst), 0);
    eprintln!(
        "W45 client output after create: {} (stale and null probes add nothing)",
        hex(&before)
    );
}

/// W46: the client descriptor answers another generation with `StaleGeneration` before any frame
/// and before membership, as in-process hosting does; null and unknown stay `MalformedBuffer`.
#[cfg(unix)]
#[test]
fn a_stale_descriptor_handle_is_refused_as_stale_in_both_modes_without_traffic() {
    let _lock = fixture::behaviour_lock();
    script(MODE_VALID);
    let stale_refusal = PluginRefusal::StaleGeneration {
        expected: 1,
        observed: 2,
    };
    let malformed = PluginRefusal::MalformedBuffer {
        function: GroupFunction::GetDescriptor,
    };

    // Client bytes.
    let (mut client, stream, device) = scripted_client(&descriptor_reply());
    let before = stream_output(&stream);
    let answer = client
        .descriptor(DeviceHandle::new(device.0.raw, 2))
        .map(entry_fields);
    assert_eq!(answer, Err(stale_refusal.clone()));
    assert_eq!(
        triple(&answer, client.terminally_fenced()),
        Some((
            RefusalCode::STALE_GENERATION,
            Status::STALE_GENERATION,
            false
        ))
    );
    // A stale handle the client never opened is still stale: generation before membership.
    assert_eq!(
        client
            .descriptor(DeviceHandle::new(device.0.raw + 999, 2))
            .map(entry_fields),
        Err(stale_refusal.clone())
    );
    assert_eq!(
        client.descriptor(DeviceHandle::NULL).map(entry_fields),
        Err(malformed.clone())
    );
    assert_eq!(
        client
            .descriptor(DeviceHandle::new(device.0.raw + 999, 1))
            .map(entry_fields),
        Err(malformed.clone())
    );
    assert_eq!(
        stream_output(&stream),
        before,
        "a refused descriptor wrote a frame"
    );
    assert!(!client.terminally_fenced());
    assert_eq!(
        client.descriptor(device).map(entry_fields),
        Ok(entry_fields(descriptor_entry()))
    );
    assert_eq!(frame_count(&stream_output(&stream)), 3);

    // A thread worker with a counted descriptor callback.
    let (stream, worker) = spawn(1, || {
        InProcessAdapter::new(counted_observation_tables(), 1).expect("admitted")
    });
    let mut client = BridgeClient::new(stream, 1);
    let (_, device) = open_one(&mut client);
    assert_eq!(
        client
            .descriptor(DeviceHandle::new(device.0.raw, 2))
            .map(entry_fields),
        Err(stale_refusal.clone())
    );
    assert_eq!(DESCRIPTOR_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(
        client.descriptor(device).map(entry_fields),
        Ok(entry_fields(descriptor_entry()))
    );
    assert_eq!(DESCRIPTOR_CALLS.load(Ordering::SeqCst), 1);
    client.shutdown().expect("worker shutdown");
    drop(client);
    assert_eq!(worker.exit(), Exit::CleanShutdown);

    // In-process.
    script(MODE_VALID);
    let (mut adapter, _, device) = opened_in_process(counted_observation_tables());
    let answer = adapter
        .descriptor(DeviceHandle::new(device.0.raw, 2))
        .map(entry_fields);
    assert_eq!(answer, Err(stale_refusal));
    assert_eq!(
        triple(&answer, adapter.terminally_fenced()),
        Some((
            RefusalCode::STALE_GENERATION,
            Status::STALE_GENERATION,
            false
        ))
    );
    assert_eq!(
        adapter.descriptor(DeviceHandle::NULL).map(entry_fields),
        Err(malformed.clone())
    );
    assert_eq!(
        adapter
            .descriptor(DeviceHandle::new(device.0.raw + 999, 1))
            .map(entry_fields),
        Err(malformed)
    );
    assert_eq!(DESCRIPTOR_CALLS.load(Ordering::SeqCst), 0);
    eprintln!(
        "W46 client output after create and open: {} (stale, null and unknown descriptors add nothing)",
        hex(&before)
    );
}

// ---- ADR-0039: the worker client admits a placement report it decodes -----------------------------

/// A success reply carrying a placement report, laid out field by field as the bridge encodes one.
fn placement_success(report: &super::repr::PlacementCapabilitiesRepr) -> Vec<u8> {
    let mut bytes = 0_u32.to_le_bytes().to_vec();
    bytes.extend_from_slice(&(report.struct_size as u64).to_le_bytes());
    bytes.extend_from_slice(&report.tier_count.to_le_bytes());
    bytes.extend_from_slice(&report.reserved.to_le_bytes());
    for word in [
        report.device_free,
        report.device_total,
        report.host_free,
        report.host_total,
        report.allocation_granule,
        report.alignment,
        report.driver_headroom,
        report.block_positions,
        report.prefill_chunk_positions,
    ] {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// **A worker that sends an inadmissible placement report is refused by the client that decodes it**
/// (ADR-0039, ADR-0012): the client admits the decoded value again rather than trusting the worker
/// to have, so a zero granule or more free than total from a worker that did not admit its own
/// report is `MalformedBuffer` here, and an admissible one is handed back as sent.
///
/// **Mutation.** Drop the client's `report.admit()?` after decoding: the zero-granule row answers
/// `Ok`, and this fails.
#[test]
fn a_worker_placement_report_is_admitted_again_by_the_client() {
    let _lock = fixture::behaviour_lock();
    let valid = super::repr::PlacementCapabilitiesRepr {
        struct_size: std::mem::size_of::<super::repr::PlacementCapabilitiesRepr>(),
        tier_count: super::repr::PlacementCapabilitiesRepr::TWO_TIERS,
        reserved: 0,
        device_free: 1 << 30,
        device_total: 2 << 30,
        host_free: 1 << 30,
        host_total: 2 << 30,
        allocation_granule: 2 << 20,
        alignment: 4096,
        driver_headroom: 512 << 20,
        block_positions: 16,
        prefill_chunk_positions: 256,
    };
    let (mut client, _, device) = scripted_client(&frame(&placement_success(&valid)));
    assert_eq!(client.placement_capabilities(device), Ok(valid));
    for inadmissible in [
        super::repr::PlacementCapabilitiesRepr {
            allocation_granule: 0,
            ..valid
        },
        super::repr::PlacementCapabilitiesRepr {
            device_free: valid.device_total + 1,
            ..valid
        },
    ] {
        let (mut client, _, device) = scripted_client(&frame(&placement_success(&inadmissible)));
        assert_eq!(
            client.placement_capabilities(device),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetPlacementCapabilities
            }),
            "{inadmissible:?}"
        );
    }
    // **And a question the host refuses is not sent.** An undefined encoding tag and zero seats
    // are refused by the client before a byte crosses: the scripted stream holds no reply, and the
    // two requests it saw are the create and the open.
    let (mut client, stream, device) = scripted_client(&[]);
    let shape = conformance::conformance_shape();
    let fp16 = super::repr::KvBlockBytesRepr::ENCODING_FP16;
    assert_eq!(
        client.kv_block_bytes(device, &shape, 0, fp16),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetKvBlockBytes
        })
    );
    assert_eq!(
        client.kv_block_bytes(device, &shape, fp16, 4),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetKvBlockBytes
        })
    );
    assert_eq!(
        client.working_set(device, &shape, 0, 256, 256),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::WorkingSetBytes
        })
    );
    assert_eq!(
        reply_payloads(&stream_output(&stream)).len(),
        2,
        "a refused placement question was sent to the worker"
    );
    assert!(!client.terminally_fenced());
}
