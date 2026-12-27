// =============================================================================
// File: tests.rs
// Description: The plugin's tests that need no card: the declaration against the tables, the
//              registry's verdict, the bookkeeping over a host-memory card port, the identity
//              report and the refusals the C surface makes before any driver call.
// =============================================================================

use crate::plugin::capability::{self, OPENED_CARD_FLOOR};
use crate::plugin::card::{CardFacts, CardPort};
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::executor::{self, NVIDIA_ADAPTER_PATH_KIND, NvidiaBackend};
use crate::plugin::{hosting, identity, tables};
use std::cell::{Cell, RefCell};
use std::fs;
use std::path::Path;
use std::rc::Rc;
use tenta_device::plugin::api::{
    BackendCreateInfo, CapabilityBlobRepr, HealthRepr, IDENTITY_KIND_PCI,
};
use tenta_device::plugin::error::{ActiveResource, RefusalCode};
use tenta_device::plugin::groups::{CapabilityPredicate, PLUGIN_FUNCTION_GROUPS};
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::registry::{AdapterRegistry, PluginDeclaration, PredicateSet};
use tenta_device::plugin::repr::{
    BackendHandle, BackendSubmitIdentity, ContentHashRepr, DeviceHandle, EventHandle,
    OperationAttemptKeyRepr, SecurityEnvelope, SliceRepr,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

const SECURITY: SecurityEnvelope = SecurityEnvelope {
    security_context: 11,
    tenant: 23,
};

// ---- a card made of host memory -----------------------------------------------------------------

/// One card of the host port: its facts and whether its allocations should fail.
struct HostCard {
    facts: CardFacts,
    exhausted: Cell<bool>,
    /// The card's ledger and its ordinary memory account, as a driver card keeps them.
    ledger: tenta_cache::device_ledger::DeviceLedger,
    ordinary: std::sync::OnceLock<Option<tenta_cache::device_ledger::Account>>,
}

/// A [`CardPort`] over host memory: what the executor's bookkeeping runs on when there is no card.
struct HostCards {
    count: u32,
    facts: CardFacts,
    /// Ordinals another opener holds.
    held_elsewhere: Vec<u32>,
    opens: Rc<Cell<usize>>,
}

impl HostCards {
    fn new(count: u32, total_memory: u64) -> Self {
        Self {
            count,
            facts: CardFacts {
                total_memory,
                compute_capability: (8, 6),
                pci_domain: 0,
                pci_bus: 0x41,
                pci_device: 0,
                integrated: false,
                free_now: None,
                report_free: None,
            },
            held_elsewhere: Vec::new(),
            opens: Rc::new(Cell::new(0)),
        }
    }
}

impl CardPort for HostCards {
    type Card = Rc<HostCard>;
    type Buffer = Rc<RefCell<Vec<u8>>>;

    fn device_count(&mut self) -> NvidiaResult<u32> {
        Ok(self.count)
    }

    fn open(&mut self, ordinal: u32) -> NvidiaResult<Self::Card> {
        if self.held_elsewhere.contains(&ordinal) {
            return Err(NvidiaRefusal::CardHeldElsewhere);
        }
        self.opens.set(self.opens.get() + 1);
        Ok(Rc::new(HostCard {
            facts: self.facts,
            exhausted: Cell::new(false),
            ledger: tenta_cache::device_ledger::DeviceLedger::new(),
            ordinary: std::sync::OnceLock::new(),
        }))
    }

    fn facts(card: &Self::Card) -> CardFacts {
        card.facts
    }

    fn alloc(card: &Self::Card, bytes: usize) -> NvidiaResult<Self::Buffer> {
        if card.exhausted.get() {
            return Err(NvidiaRefusal::OutOfDeviceMemory);
        }
        Ok(Rc::new(RefCell::new(vec![0xee; bytes])))
    }

    fn write(buffer: &Self::Buffer, offset: usize, bytes: &[u8]) -> NvidiaResult<()> {
        buffer.borrow_mut()[offset..offset + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn read(buffer: &Self::Buffer, offset: usize, into: &mut [u8]) -> NvidiaResult<()> {
        into.copy_from_slice(&buffer.borrow()[offset..offset + into.len()]);
        Ok(())
    }

    fn copy(to: &Self::Buffer, from: &Self::Buffer, bytes: usize) -> NvidiaResult<()> {
        let source = from.borrow()[..bytes].to_vec();
        to.borrow_mut()[..bytes].copy_from_slice(&source);
        Ok(())
    }

    fn zero(buffer: &Self::Buffer) -> NvidiaResult<()> {
        buffer.borrow_mut().fill(0);
        Ok(())
    }

    fn ordinary_account(
        card: &Self::Card,
        rows: u32,
        most: u64,
    ) -> Option<&tenta_cache::device_ledger::Account> {
        card.ordinary
            .get_or_init(|| {
                card.ledger
                    .open(
                        tenta_cache::device_ledger::OwnerKey::UNNAMED,
                        tenta_cache::device_ledger::AccountClass::Ordinary { rows, most },
                        crate::driver::CLASS_GRANULE,
                    )
                    .ok()
            })
            .as_ref()
    }
}

fn create_info(generation: u32) -> BackendCreateInfo {
    BackendCreateInfo {
        struct_size: std::mem::size_of::<BackendCreateInfo>(),
        abi_version: PLUGIN_ABI_VERSION,
        generation,
        security: SECURITY,
    }
}

/// A host backend with one created handle.
fn created(port: HostCards) -> (NvidiaBackend<HostCards>, BackendHandle) {
    let mut backend = NvidiaBackend::new(port);
    let handle = backend.create(&create_info(3)).expect("created");
    (backend, handle)
}

/// A host backend with one device open on card 0 (physical 1).
fn opened(total_memory: u64) -> (NvidiaBackend<HostCards>, BackendHandle, DeviceHandle) {
    let (mut backend, handle) = created(HostCards::new(2, total_memory));
    let device = backend.open_device(handle, 1, SECURITY).expect("opened");
    (backend, handle, device)
}

fn status<T: std::fmt::Debug>(result: NvidiaResult<T>) -> Status {
    match result {
        Ok(value) => panic!("expected a refusal, got {value:?}"),
        Err(refusal) => refusal.status(),
    }
}

fn hash_of(seed: u8) -> ContentHashRepr {
    let mut digest = [0_u8; 32];
    for (index, slot) in digest.iter_mut().enumerate() {
        *slot = seed.wrapping_add(index as u8);
    }
    let name = b"tentaforge.nvidia-tests";
    let mut schema_name = [0_u8; 32];
    schema_name[..name.len()].copy_from_slice(name);
    ContentHashRepr {
        digest,
        schema_name,
        schema_version: 1,
        schema_name_len: name.len() as u32,
    }
}

fn submit_identity(security: SecurityEnvelope, intent: u64) -> BackendSubmitIdentity {
    BackendSubmitIdentity {
        struct_size: std::mem::size_of::<BackendSubmitIdentity>(),
        submission_intent: intent,
        snapshot_hash: hash_of(9),
        attempt: OperationAttemptKeyRepr {
            operation_kind: 1,
            sequence: 1,
            incarnation: 1,
            recovery_domain: 1,
            portable_identity: hash_of(3),
        },
        state_read_lease_ids: SliceRepr::empty(),
        security,
    }
}

// ---- the declaration and the tables -------------------------------------------------------------

#[test]
fn the_declaration_and_the_offered_groups_are_one_statement() {
    let tables = tables::tables();
    let declared = capability::declared_predicates();
    let mut offered = 0_usize;
    for entry in PLUGIN_FUNCTION_GROUPS {
        let admitted = entry
            .presence()
            .holds_for(|predicate| declared.holds(predicate));
        assert_eq!(
            tables.offers(entry.group()).expect("valid tables"),
            admitted,
            "{} offered and admitted disagree ({})",
            entry.group(),
            entry.presence().describe()
        );
        offered += usize::from(admitted);
    }
    assert_eq!(
        offered, 39,
        "core, telemetry/health, memory, queues/events, identity, placement, executable, model load, seats, serving support, step rows, step side rows, speculative verify, cache sharing, recurrent snapshots, device span, tensor span, tensor composition, prefix transfer, batched prefill, prompt chunk run, compute precision, model encode, tensor graph, speech window, greedy rows, speech synthesis, async step, tower attachment, shared graph weights, seat lifecycle, refusal reason, chained greedy, sampled rows, seat image, prefix transfer async, disk directory, tensor graph async and speech patches"
    );
}

/// The exact set of groups this backend offers and the capability predicate bits it declares, written out: a group
/// dropped by a merge or a rebase (or added without saying so) fails here by name, and an intended change edits
/// this list in the same commit.
#[test]
fn the_offered_groups_and_declared_predicates_are_pinned_by_name() {
    let tables = tables::tables();
    let declared = capability::declared_predicates();
    let offered: Vec<String> = PLUGIN_FUNCTION_GROUPS
        .iter()
        .filter(|entry| tables.offers(entry.group()).expect("valid tables"))
        .map(|entry| entry.group().to_string())
        .collect();
    assert_eq!(
        offered, PINNED_GROUPS,
        "the offered groups changed: {offered:?}"
    );
    assert_eq!(
        format!("{:#x}", declared.bits()),
        PINNED_PREDICATE_BITS,
        "the declared capability predicates changed"
    );
}

const PINNED_GROUPS: [&str; 39] = [
    "core",
    "memory",
    "queues-events",
    "executable",
    "telemetry-health",
    "model-artifact-load",
    "opened-device-identity",
    "model-execution-state",
    "serving-support",
    "model-step-rows",
    "placement-capabilities",
    "model-encode",
    "tensor-graph",
    "speculative-verify",
    "device-span",
    "compute-precision",
    "tensor-span",
    "tensor-composition",
    "cache-sharing",
    "recurrent-snapshots",
    "prefix-transfer",
    "batched-prefill",
    "speech-window",
    "greedy-rows",
    "speech-synthesis",
    "async-step",
    "tower-attachment",
    "shared-graph-weights",
    "seat-lifecycle",
    "refusal-reason",
    "chained-greedy",
    "sampled-rows",
    "seat-image",
    "prefix-transfer-async",
    "disk-directory",
    "tensor-graph-async",
    "prompt-chunk-run",
    "step-side-rows",
    "speech-patches",
];
const PINNED_PREDICATE_BITS: &str = "0x1dfffbbffeffbf403";

#[test]
fn the_declaration_is_memory_and_copy_with_memory_caps_and_identity_only() {
    let expected = PredicateSet::empty()
        .with(CapabilityPredicate::MemoryAndCopy)
        .with(CapabilityPredicate::MemoryCapabilities)
        .with(CapabilityPredicate::OpenedDeviceIdentity)
        .with(CapabilityPredicate::PlacementCapabilities)
        .with(CapabilityPredicate::AnyCoreInference)
        .with(CapabilityPredicate::ModelArtifactLoad)
        .with(CapabilityPredicate::ModelExecutionState)
        .with(CapabilityPredicate::ServingSupport)
        .with(CapabilityPredicate::ModelStepRows)
        .with(CapabilityPredicate::StepSideRows)
        .with(CapabilityPredicate::SideRowsBehind)
        .with(CapabilityPredicate::SpeculativeVerify)
        .with(CapabilityPredicate::SpeculativeDraft)
        .with(CapabilityPredicate::CacheSharing)
        .with(CapabilityPredicate::PrefixAtOwnEnd)
        .with(CapabilityPredicate::RecurrentSnapshots)
        .with(CapabilityPredicate::DeviceSpan)
        .with(CapabilityPredicate::StageWorkingSet)
        .with(CapabilityPredicate::TensorSpan)
        .with(CapabilityPredicate::TensorComposition)
        .with(CapabilityPredicate::PrefixTransfer)
        .with(CapabilityPredicate::BatchedPrefill)
        .with(CapabilityPredicate::PromptChunkRun)
        .with(CapabilityPredicate::ComputePrecision)
        .with(CapabilityPredicate::ModelEncode)
        .with(CapabilityPredicate::ModelEncodeMean)
        .with(CapabilityPredicate::ModelEncodeFirst)
        .with(CapabilityPredicate::TensorGraph)
        .with(CapabilityPredicate::SpeechWindow)
        .with(CapabilityPredicate::GreedyRows)
        .with(CapabilityPredicate::GreedyVerify)
        .with(CapabilityPredicate::SpeechSynthesis)
        .with(CapabilityPredicate::AsyncStep)
        .with(CapabilityPredicate::TowerAttachment)
        .with(CapabilityPredicate::SharedGraphWeights)
        .with(CapabilityPredicate::SeatLifecycle)
        .with(CapabilityPredicate::RefusalReason)
        .with(CapabilityPredicate::ChainedGreedy)
        .with(CapabilityPredicate::ChainedSampled)
        .with(CapabilityPredicate::SampledRows)
        .with(CapabilityPredicate::SpeculativeSampling)
        .with(CapabilityPredicate::SampledSoftCap)
        .with(CapabilityPredicate::SeatImage)
        .with(CapabilityPredicate::OneBudgetPool)
        .with(CapabilityPredicate::SeatPin)
        .with(CapabilityPredicate::SeatSpill)
        .with(CapabilityPredicate::PrefixTransferAsync)
        .with(CapabilityPredicate::PrefixSpill)
        .with(CapabilityPredicate::DiskDirectory)
        .with(CapabilityPredicate::TensorGraphAsync)
        .with(CapabilityPredicate::SpeechPatches);
    assert_eq!(capability::declared_predicates().bits(), expected.bits());
    assert!(!capability::nvidia_capabilities(OPENED_CARD_FLOOR).async_copy);
}

#[test]
fn every_card_with_memory_declares_the_registered_predicates() {
    for total_memory in [1, 8 << 30, 128 << 30, u64::MAX] {
        let facts = CardFacts {
            total_memory,
            compute_capability: (8, 6),
            pci_domain: 0,
            pci_bus: 1,
            pci_device: 0,
            integrated: false,
            free_now: None,
            report_free: None,
        };
        assert_eq!(
            capability::predicates_for(capability::card_limits(&facts)).bits(),
            capability::declared_predicates().bits(),
            "a card of {total_memory} bytes"
        );
    }
    let empty = CardFacts {
        total_memory: 0,
        compute_capability: (8, 6),
        pci_domain: 0,
        pci_bus: 1,
        pci_device: 0,
        integrated: false,
        free_now: None,
        report_free: None,
    };
    assert!(
        !capability::predicates_for(capability::card_limits(&empty))
            .holds(CapabilityPredicate::MemoryCapabilities),
        "a card with no memory declares no memory caps, which is why open_device refuses one"
    );
}

#[test]
fn registration_admits_this_backend() {
    let tables = tables::tables();
    let mut registry = AdapterRegistry::new();
    let admitted = hosting::register(&mut registry, &tables).expect("the backend registers");
    use tenta_device::plugin::groups::FunctionGroup;
    for group in [
        FunctionGroup::Core,
        FunctionGroup::TelemetryHealth,
        FunctionGroup::Memory,
        FunctionGroup::QueuesEvents,
        FunctionGroup::OpenedDeviceIdentity,
        FunctionGroup::PlacementCapabilities,
        FunctionGroup::Executable,
        FunctionGroup::ModelArtifactLoad,
        FunctionGroup::ModelExecutionState,
        FunctionGroup::ServingSupport,
        FunctionGroup::ModelStepRows,
    ] {
        assert!(admitted.admits(group), "{group} is admitted");
    }
    for group in [FunctionGroup::State, FunctionGroup::WeightStreaming] {
        assert!(!admitted.admits(group), "{group} is not admitted");
    }
}

#[test]
fn registration_refuses_a_capability_without_its_group() {
    let tables = tables::tables();
    let widened = capability::declared_predicates().with(CapabilityPredicate::WeightStreaming);
    let refusal = AdapterRegistry::new()
        .register(&PluginDeclaration::new(&tables, widened, &[]))
        .expect_err("weight streaming without its group is refused");
    assert_eq!(refusal.code(), RefusalCode::CAPABILITY_WITHOUT_GROUP);
}

#[test]
fn registration_refuses_a_group_without_its_capability() {
    let tables = tables::tables();
    let narrowed = PredicateSet::empty()
        .with(CapabilityPredicate::MemoryAndCopy)
        .with(CapabilityPredicate::MemoryCapabilities);
    assert!(
        AdapterRegistry::new()
            .register(&PluginDeclaration::new(&tables, narrowed, &[]))
            .is_err(),
        "the identity group offered without its predicate is refused"
    );
}

#[test]
fn the_optional_metrics_are_null_and_health_is_not() {
    let tables = tables::tables();
    assert!(tables.telemetry_health.device_metrics.is_none());
    assert!(tables.telemetry_health.utilization.is_none());
    assert!(tables.telemetry_health.health.is_some());
}

/// `unsafe` lives in the two `ffi.rs` modules; in the plugin's every block carries a `SAFETY:`.
#[test]
fn unsafe_lives_only_in_the_two_ffi_modules() {
    let block = concat!("unsafe", " {");
    let function = concat!("unsafe", " fn");
    let allowance = concat!("allow(", "unsafe_code)");
    let mut plugin_blocks = 0_usize;
    let mut plugin_justifications = 0_usize;
    let mut pending = vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("src")];
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(&directory).expect("a readable source directory") {
            let path = entry.expect("a readable entry").path();
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            if path.extension().and_then(|value| value.to_str()) != Some("rs") {
                continue;
            }
            let is_ffi = path.file_name().and_then(|value| value.to_str()) == Some("ffi.rs");
            let in_plugin = path
                .parent()
                .is_some_and(|parent| parent.ends_with("plugin"));
            let text = fs::read_to_string(&path).expect("a readable source file");
            for line in text.lines() {
                let trimmed = line.trim();
                if trimmed.starts_with("//") {
                    if in_plugin && is_ffi && trimmed.contains("SAFETY:") {
                        plugin_justifications += 1;
                    }
                    continue;
                }
                if trimmed.contains(block) || trimmed.contains(function) {
                    assert!(is_ffi, "unsafe outside an ffi module: {}", path.display());
                    plugin_blocks += usize::from(in_plugin);
                }
                if trimmed.contains(allowance) {
                    assert!(
                        is_ffi,
                        "unsafe_code allowed outside ffi: {}",
                        path.display()
                    );
                }
            }
        }
    }
    assert!(plugin_blocks > 0, "the plugin's ffi module has its unsafe");
    assert_eq!(plugin_blocks, plugin_justifications);
}

// ---- core, over the host port -------------------------------------------------------------------

#[test]
fn create_is_per_incarnation_and_reads_its_envelope() {
    let mut backend = NvidiaBackend::new(HostCards::new(1, 1 << 20));
    let mut zero = create_info(1);
    zero.security.tenant = 0;
    assert_eq!(status(backend.create(&zero)), Status::DENIED);
    let mut version = create_info(1);
    version.abi_version += 1;
    assert_eq!(status(backend.create(&version)), Status::VERSION_MISMATCH);
    let handle = backend.create(&create_info(4)).expect("created");
    assert_eq!(handle.generation(), 4);
    // A second front of the same incarnation is admitted (the host creates one for its device probe and one
    // for the load); another incarnation beside a live one is refused.
    let second = backend.create(&create_info(4)).expect("a second front");
    assert_eq!(status(backend.create(&create_info(5))), Status::BUSY);
    backend.destroy(second).expect("destroyed");
    backend.destroy(handle).expect("destroyed");
    assert!(
        backend.create(&create_info(5)).is_ok(),
        "a destroyed backend is created again"
    );
}

#[test]
fn probe_lists_every_card_with_physical_ids_from_one() {
    let (mut backend, handle) = created(HostCards::new(3, 1 << 20));
    let listed: Vec<u64> = backend
        .probe(handle)
        .expect("probed")
        .iter()
        .map(|entry| entry.physical_device)
        .collect();
    assert_eq!(listed, [1, 2, 3]);
    let entry = backend.probe(handle).expect("probed again")[0];
    let length = entry.adapter_path_kind_len as usize;
    assert_eq!(&entry.adapter_path_kind[..length], NVIDIA_ADAPTER_PATH_KIND);
    assert_eq!(entry.adapter_instance, 1);
    // Two lists are out: detach is refused until both come back.
    for phase in [
        LifecyclePhase::Draining,
        LifecyclePhase::Quiesced,
        LifecyclePhase::Released,
    ] {
        backend.set_lifecycle_phase(handle, phase).expect("phase");
    }
    assert_eq!(
        status(backend.set_lifecycle_phase(handle, LifecyclePhase::Detached)),
        Status::BUSY
    );
    backend.free_device_list(handle).expect("returned");
    backend.free_device_list(handle).expect("returned");
    backend
        .set_lifecycle_phase(handle, LifecyclePhase::Detached)
        .expect("detached");
}

#[test]
fn open_device_refuses_before_it_touches_a_card() {
    let port = HostCards::new(2, 1 << 20);
    let opens = Rc::clone(&port.opens);
    let (mut backend, handle) = created(port);
    let zero = SecurityEnvelope {
        security_context: 0,
        tenant: 23,
    };
    assert_eq!(status(backend.open_device(handle, 1, zero)), Status::DENIED);
    assert_eq!(
        status(backend.open_device(handle, 0, SECURITY)),
        Status::INVALID
    );
    assert_eq!(
        status(backend.open_device(handle, 3, SECURITY)),
        Status::INVALID
    );
    let stale = BackendHandle::new(handle.0.raw, handle.generation() + 1);
    assert_eq!(
        status(backend.open_device(stale, 1, SECURITY)),
        Status::STALE_GENERATION
    );
    assert_eq!(opens.get(), 0, "no refused open reached the card");
}

#[test]
fn a_card_held_by_another_opener_is_busy() {
    let mut port = HostCards::new(2, 1 << 20);
    port.held_elsewhere.push(1);
    let (mut backend, handle) = created(port);
    assert_eq!(
        status(backend.open_device(handle, 2, SECURITY)),
        Status::BUSY
    );
    assert!(backend.open_device(handle, 1, SECURITY).is_ok());
}

#[test]
fn a_card_without_memory_is_not_served() {
    let (mut backend, handle) = created(HostCards::new(1, 0));
    assert_eq!(
        status(backend.open_device(handle, 1, SECURITY)),
        Status::BUSY
    );
    assert_eq!(backend.opened_cards(), 0);
}

#[test]
fn handles_on_one_card_share_it_and_the_last_close_releases_it() {
    let port = HostCards::new(1, 1 << 20);
    let opens = Rc::clone(&port.opens);
    let (mut backend, handle) = created(port);
    let first = backend.open_device(handle, 1, SECURITY).expect("first");
    let second = backend.open_device(handle, 1, SECURITY).expect("second");
    assert_ne!(first, second);
    assert_eq!(opens.get(), 1, "one opener per card in this process");
    backend.close_device(first).expect("closed");
    assert_eq!(
        backend.opened_cards(),
        1,
        "the second handle still holds the card"
    );
    backend.close_device(second).expect("closed");
    assert_eq!(backend.opened_cards(), 0);
    assert_eq!(status(backend.health(second)), Status::INVALID);
}

#[test]
fn descriptor_capabilities_and_health_answer_for_an_open_device() {
    let (backend, _, device) = opened(1 << 20);
    let entry = backend.descriptor(device).expect("descriptor");
    assert_eq!(entry.physical_device, 1);
    let blob: CapabilityBlobRepr = backend.capabilities(device, 0b101, 1).expect("blob");
    assert_eq!(
        (blob.predicates, blob.compliance_scopes, blob.reserved),
        (0b101, 1, 0)
    );
    let health: HealthRepr = backend.health(device).expect("health");
    assert_eq!((health.healthy, health.incarnation), (1, 3));
    let (declared, probes) = backend.wrong_answer_declaration(device).expect("declared");
    assert!(!declared && probes.is_empty());
    backend.subscribe_events(device).expect("subscribed");
}

// ---- memory, over the host port -----------------------------------------------------------------

#[test]
fn alloc_refuses_empty_too_large_and_a_full_card() {
    let (mut backend, _, device) = opened(4096);
    assert_eq!(status(backend.alloc(device, 0)), Status::INVALID);
    assert_eq!(status(backend.alloc(device, 4097)), Status::INVALID);
    assert!(
        backend.alloc(device, 4096).is_ok(),
        "the card's whole memory is one allocation"
    );
    let stale = DeviceHandle::new(device.0.raw, device.generation() + 1);
    assert_eq!(status(backend.alloc(stale, 16)), Status::STALE_GENERATION);
}

#[test]
fn the_driver_running_out_of_memory_is_busy() {
    let (mut backend, handle) = created(HostCards::new(1, 1 << 20));
    let device = backend.open_device(handle, 1, SECURITY).expect("opened");
    let first = backend.alloc(device, 64).expect("allocated");
    backend
        .with_card_of(device, |card| card.exhausted.set(true))
        .expect("the card");
    assert_eq!(status(backend.alloc(device, 64)), Status::BUSY);
    backend.free(device, first).expect("freed");
}

/// **The memory API's allocations are the card's ordinary account** (ADR-0069 step 2a): an allocation holds its granted
/// bytes (whole class granules) and a row from its map to its free; one the card refuses takes nothing; the account
/// is a class of the card's ledger, beside no pool, so the ledger counts no pool account. **Mutation caught:** a free
/// that gives nothing back, or a refused allocation left charged.
#[test]
fn the_memory_apis_allocations_are_the_cards_ordinary_account() {
    use crate::driver::CLASS_GRANULE;
    let (mut backend, handle) = created(HostCards::new(1, 1 << 30));
    let device = backend.open_device(handle, 1, SECURITY).expect("opened");
    let first = backend.alloc(device, 64).expect("allocated");
    let second = backend.alloc(device, CLASS_GRANULE + 1).expect("allocated");
    let held = |backend: &mut NvidiaBackend<HostCards>| {
        let mut figures = None;
        backend
            .with_card_of(device, |card| {
                let account = card
                    .ordinary
                    .get()
                    .and_then(Option::as_ref)
                    .expect("the account");
                figures = Some((
                    account.own_mapped(),
                    account.promised(),
                    card.ledger.accounts(),
                ));
            })
            .expect("the card");
        figures.expect("the figures")
    };
    assert_eq!(held(&mut backend), (3 * CLASS_GRANULE, 0, 0));
    backend
        .with_card_of(device, |card| card.exhausted.set(true))
        .expect("the card");
    assert_eq!(status(backend.alloc(device, 64)), Status::BUSY);
    assert_eq!(
        held(&mut backend),
        (3 * CLASS_GRANULE, 0, 0),
        "a refused allocation takes nothing"
    );
    backend.free(device, second).expect("freed");
    assert_eq!(held(&mut backend), (CLASS_GRANULE, 0, 0));
    backend.free(device, first).expect("freed");
    assert_eq!(held(&mut backend), (0, 0, 0));
}

#[test]
fn host_bytes_round_trip_at_an_offset_and_a_range_past_the_end_is_refused() {
    let (mut backend, _, device) = opened(1 << 20);
    let allocation = backend.alloc(device, 32).expect("allocated");
    let payload: Vec<u8> = (0..8).collect();
    let event = backend
        .copy_from_host(device, allocation, 24, &payload)
        .expect("written");
    assert_eq!(backend.query_event(event).expect("queried"), 1);
    let mut back = [0_u8; 8];
    backend
        .copy_to_host(device, allocation, 24, &mut back)
        .expect("read");
    assert_eq!(back.to_vec(), payload);
    assert_eq!(
        status(backend.copy_from_host(device, allocation, 25, &payload)),
        Status::INVALID
    );
    assert_eq!(
        status(backend.copy_to_host(device, allocation, u64::MAX, &mut back)),
        Status::INVALID
    );
}

#[test]
fn a_copy_moves_bytes_between_allocations_of_one_device() {
    let (mut backend, handle, device) = opened(1 << 20);
    let source = backend.alloc(device, 16).expect("source");
    let target = backend.alloc(device, 8).expect("target");
    backend
        .copy_from_host(device, source, 0, &[0xa5; 16])
        .expect("written");
    assert_eq!(
        status(backend.copy(device, source, target, 16)),
        Status::INVALID
    );
    backend.copy(device, source, target, 8).expect("copied");
    let mut back = [0_u8; 8];
    backend
        .copy_to_host(device, target, 0, &mut back)
        .expect("read");
    assert_eq!(back, [0xa5; 8]);
    // An allocation of another device handle is not this device's.
    let other = backend
        .open_device(handle, 2, SECURITY)
        .expect("second card");
    let foreign = backend.alloc(other, 8).expect("foreign");
    assert_eq!(
        status(backend.copy(device, source, foreign, 8)),
        Status::INVALID
    );
}

#[test]
fn free_zeroes_the_bytes_and_the_handle_is_refused_after() {
    let (mut backend, _, device) = opened(1 << 20);
    let allocation = backend.alloc(device, 16).expect("allocated");
    backend
        .copy_from_host(device, allocation, 0, &[0x5a; 16])
        .expect("written");
    let retained = backend.buffer_of(device, allocation).expect("the buffer");
    backend.free(device, allocation).expect("freed");
    assert_eq!(
        *retained.borrow(),
        vec![0; 16],
        "the bytes were zeroed before release"
    );
    assert_eq!(
        Rc::strong_count(&retained),
        1,
        "the plugin holds the buffer no more"
    );
    assert_eq!(status(backend.free(device, allocation)), Status::INVALID);
    let mut back = [0_u8; 1];
    assert_eq!(
        status(backend.copy_to_host(device, allocation, 0, &mut back)),
        Status::INVALID
    );
}

#[test]
fn allocation_rows_are_bounded_and_a_retired_row_is_reused() {
    let (mut backend, _, device) = opened(1 << 20);
    let mut live = Vec::new();
    loop {
        match backend.alloc(device, 1) {
            Ok(allocation) => live.push(allocation),
            Err(refusal) => {
                assert_eq!(refusal, NvidiaRefusal::AllocationRowsFull);
                break;
            }
        }
    }
    assert_eq!(live.len(), 1024);
    backend.free(device, live[0]).expect("freed");
    assert!(
        backend.alloc(device, 1).is_ok(),
        "the retired row made room"
    );
}

#[test]
fn residency_answers_a_complete_event_and_import_is_refused() {
    let (mut backend, _, device) = opened(1 << 20);
    let allocation = backend.alloc(device, 8).expect("allocated");
    let event = backend.residency(device, allocation).expect("resident");
    assert_eq!(backend.query_event(event).expect("queried"), 1);
    assert_eq!(
        status(backend.residency(device, allocation + 100)),
        Status::INVALID
    );
    assert_eq!(
        status(backend.import_external_memory(device, 7)),
        Status::INVALID
    );
}

#[test]
fn close_device_refuses_while_an_allocation_or_a_queue_is_live() {
    let (mut backend, _, device) = opened(1 << 20);
    let allocation = backend.alloc(device, 8).expect("allocated");
    let refused = backend.close_device(device).expect_err("a live allocation");
    assert_eq!(refused.status(), Status::BUSY);
    // the sentence its record carries names the live row, its bytes and the count
    assert_eq!(
        refused.to_string(),
        format!(
            "live allocations on the device: 1; the first is allocation {allocation:#x} of 8 bytes"
        )
    );
    backend.free(device, allocation).expect("freed");
    let queue = backend.create_queue(device, 0).expect("queue");
    assert_eq!(status(backend.close_device(device)), Status::BUSY);
    backend.destroy_queue(queue).expect("destroyed");
    backend.close_device(device).expect("closed");
}

// ---- queues, events and callbacks, over the host port -------------------------------------------

static DELIVERED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

extern "C" fn counting(_identity: *const BackendSubmitIdentity, _context: u32) -> Status {
    DELIVERED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    Status::OK
}

/// Two replicas of one model on two cards submit equal identities (each device's executor numbers its own intents), so an
/// execution is a replay only of one on its own device, and a replay answers the output bytes the execution wrote: an
/// answer of none against an output the host offered is refused by the host as unaccounted and fences the session.
#[test]
fn an_execution_replays_only_on_its_own_device_and_answers_what_it_wrote() {
    let (mut backend, handle) = created(HostCards::new(2, 1 << 20));
    let first = backend.open_device(handle, 1, SECURITY).expect("card 1");
    let second = backend.open_device(handle, 2, SECURITY).expect("card 2");
    let identity = submit_identity(SECURITY, 7);
    let fresh = |start: executor::ExecutionStart| match start {
        executor::ExecutionStart::Fresh(key) => key,
        executor::ExecutionStart::Replay(..) => panic!("a first execution on its device is fresh"),
    };
    let key = fresh(
        backend
            .begin_execution(first.0.raw, &identity)
            .expect("admitted"),
    );
    let event = backend.finish_execution(key, 993_280);
    let other = fresh(
        backend
            .begin_execution(second.0.raw, &identity)
            .expect("admitted"),
    );
    backend.finish_execution(other, 4_096);
    match backend
        .begin_execution(first.0.raw, &identity)
        .expect("admitted")
    {
        executor::ExecutionStart::Replay(replayed, written) => {
            assert_eq!(replayed, event);
            assert_eq!(written, 993_280);
        }
        executor::ExecutionStart::Fresh(_) => panic!("a repeat on the same device is a replay"),
    }
    match backend
        .begin_execution(second.0.raw, &identity)
        .expect("admitted")
    {
        executor::ExecutionStart::Replay(_, written) => assert_eq!(written, 4_096),
        executor::ExecutionStart::Fresh(_) => panic!("a repeat on the same device is a replay"),
    }
}

#[test]
fn a_submission_is_admitted_against_its_device_envelope() {
    let (mut backend, _, device) = opened(1 << 20);
    let queue = backend.create_queue(device, 0).expect("queue");
    let mut sized = submit_identity(SECURITY, 1);
    sized.struct_size -= 1;
    assert_eq!(status(backend.submit(queue, &sized, &[])), Status::INVALID);
    assert_eq!(
        status(backend.submit(queue, &submit_identity(SECURITY, 0), &[])),
        Status::INVALID
    );
    let other_context = SecurityEnvelope {
        security_context: 12,
        tenant: 23,
    };
    let other_tenant = SecurityEnvelope {
        security_context: 11,
        tenant: 24,
    };
    assert_eq!(
        status(backend.submit(queue, &submit_identity(other_context, 1), &[])),
        Status::DENIED
    );
    assert_eq!(
        status(backend.submit(queue, &submit_identity(other_tenant, 1), &[])),
        Status::DENIED
    );
}

#[test]
fn a_repeated_submission_answers_the_same_event_and_one_callback() {
    let (mut backend, _, device) = opened(1 << 20);
    backend
        .register_callback(device, counting, 5)
        .expect("registered");
    let queue = backend.create_queue(device, 0).expect("queue");
    let identity = submit_identity(SECURITY, 1);
    let first = backend.submit(queue, &identity, &[]).expect("submitted");
    let (callback, context) = backend.take_pending_delivery().expect("owed once");
    assert_eq!(context, 5);
    backend.record_callback_status(callback(&identity, context));
    let again = backend
        .submit(queue, &identity, &[1, 2])
        .expect("resubmitted");
    assert_eq!(first, again);
    assert!(
        backend.take_pending_delivery().is_none(),
        "no second callback"
    );
    assert_eq!(backend.deliveries(), 1);
    assert_eq!(backend.last_callback_status(), Some(Status::OK));
    assert_eq!(
        backend.held(ActiveResource::Lease),
        0,
        "leases are retired with the call"
    );
    // A registered callback holds the device open.
    assert_eq!(status(backend.close_device(device)), Status::BUSY);
    backend
        .unregister_callback_of(device)
        .expect("unregistered");
}

#[test]
fn a_callback_that_unwound_is_retired() {
    let (mut backend, _, device) = opened(1 << 20);
    backend
        .register_callback(device, counting, 0)
        .expect("registered");
    assert_eq!(backend.held(ActiveResource::Callback), 1);
    backend.record_callback_status(Status::PANIC);
    assert_eq!(backend.held(ActiveResource::Callback), 0);
}

#[test]
fn a_request_is_held_until_its_event_is_waited_and_blocks_quiesce() {
    let (mut backend, handle, device) = opened(1 << 20);
    let queue = backend.create_queue(device, 0).expect("queue");
    let event = backend
        .submit(queue, &submit_identity(SECURITY, 1), &[])
        .expect("submitted");
    assert_eq!(backend.held(ActiveResource::Request), 1);
    backend
        .set_lifecycle_phase(handle, LifecyclePhase::Draining)
        .expect("draining");
    assert_eq!(
        status(backend.set_lifecycle_phase(handle, LifecyclePhase::Quiesced)),
        Status::BUSY
    );
    backend.wait_event(event).expect("waited");
    backend
        .wait_event(event)
        .expect("a second wait retires nothing");
    assert_eq!(backend.held(ActiveResource::Request), 0);
    backend
        .set_lifecycle_phase(handle, LifecyclePhase::Quiesced)
        .expect("quiesced");
}

#[test]
fn cancel_is_refused_and_a_stale_event_is_refused_by_generation() {
    let (mut backend, _, device) = opened(1 << 20);
    let allocation = backend.alloc(device, 8).expect("allocated");
    let event = backend.residency(device, allocation).expect("event");
    assert_eq!(status(backend.cancel_event(event)), Status::INVALID);
    let stale = EventHandle::new(event.0.raw, event.generation() + 1);
    assert_eq!(status(backend.query_event(stale)), Status::STALE_GENERATION);
    let unknown = EventHandle::new(event.0.raw + 1000, event.generation());
    assert_eq!(status(backend.wait_event(unknown)), Status::INVALID);
}

// ---- lifecycle, over the host port --------------------------------------------------------------

#[test]
fn draining_refuses_new_work_then_quiesces_releases_and_detaches() {
    let (mut backend, handle, device) = opened(1 << 20);
    let allocation = backend.alloc(device, 8).expect("allocated");
    assert_eq!(
        status(backend.set_lifecycle_phase(handle, LifecyclePhase::Active)),
        Status::INVALID
    );
    backend
        .set_lifecycle_phase(handle, LifecyclePhase::Draining)
        .expect("draining");
    assert_eq!(status(backend.alloc(device, 8)), Status::DRAINING);
    assert_eq!(status(backend.create_queue(device, 0)), Status::DRAINING);
    assert_eq!(backend.health(device).expect("health").healthy, 0);
    backend
        .free(device, allocation)
        .expect("a free is not new work");
    backend
        .set_lifecycle_phase(handle, LifecyclePhase::Quiesced)
        .expect("quiesced");
    backend
        .set_lifecycle_phase(handle, LifecyclePhase::Released)
        .expect("released");
    assert_eq!(backend.opened_cards(), 0, "release gives the cards back");
    assert_eq!(status(backend.health(device)), Status::INVALID);
    backend
        .set_lifecycle_phase(handle, LifecyclePhase::Detached)
        .expect("detached");
    assert_eq!(backend.phase(), LifecyclePhase::Detached);
}

// ---- the opened device identity -----------------------------------------------------------------

#[test]
fn the_identity_report_is_the_cards_pci_address_with_function_zero() {
    let (backend, _, device) = opened(1 << 20);
    let facts = backend.facts_of(device).expect("facts");
    let report = backend.opened_device_identity(device).expect("report");
    assert_eq!(report.identity_kind, IDENTITY_KIND_PCI);
    let expected = tenta_device::plugin::api::OpenedDeviceIdentityReport::pci(
        facts.pci_domain as u16,
        facts.pci_bus as u8,
        facts.pci_device as u8,
        0,
    )
    .expect("encodable");
    assert_eq!(report, expected);
    assert_eq!(report.identity[2], 0x41);
}

#[test]
fn an_address_that_does_not_fit_the_report_is_refused_not_truncated() {
    let fits = CardFacts {
        total_memory: 1,
        compute_capability: (8, 6),
        pci_domain: 0xffff,
        pci_bus: 0xff,
        pci_device: 31,
        integrated: false,
        free_now: None,
        report_free: None,
    };
    assert!(identity::report_from_facts(&fits).is_ok());
    for facts in [
        CardFacts {
            pci_domain: 0x1_0000,
            ..fits
        },
        CardFacts {
            pci_bus: 0x100,
            ..fits
        },
        CardFacts {
            pci_device: 32,
            ..fits
        },
    ] {
        assert_eq!(
            status(identity::report_from_facts(&facts)),
            Status::INVALID,
            "{facts:?}"
        );
    }
}

// ---- the C surface, before any driver call ------------------------------------------------------

#[test]
fn the_c_surface_refuses_before_any_driver_call() {
    use tenta_device::plugin::ffi as core_ffi;
    use tenta_device::plugin::groups::GroupFunction;
    let _lock = executor::plugin_lock();
    executor::reset();
    let tables = tables::tables();
    let create = tables.core.create.expect("create");
    let info = create_info(1);
    // A null out-parameter is refused, and nothing was published: the next create succeeds.
    assert_eq!(create(&info, std::ptr::null_mut()), Status::INVALID);
    assert_eq!(
        create(std::ptr::null(), std::ptr::null_mut()),
        Status::INVALID
    );
    let backend = core_ffi::call_out(GroupFunction::Create, BackendHandle::NULL, |out| {
        create(&info, out)
    })
    .expect("created");
    let open = tables.core.open_device.expect("open_device");
    let zero = SecurityEnvelope {
        security_context: 0,
        tenant: 1,
    };
    let mut device = DeviceHandle::NULL;
    assert_eq!(open(backend, 1, &zero, &mut device), Status::DENIED);
    assert_eq!(open(backend, 0, &SECURITY, &mut device), Status::INVALID);
    assert_eq!(
        open(backend, 1, std::ptr::null(), &mut device),
        Status::INVALID
    );
    let unknown = DeviceHandle::new(999, backend.generation());
    let health = tables.telemetry_health.health.expect("health");
    let mut answer = HealthRepr {
        struct_size: 0,
        healthy: 9,
        incarnation: 0,
        reset_count: 0,
    };
    assert_eq!(health(unknown, &mut answer), Status::INVALID);
    let identity = tables
        .opened_device_identity
        .as_ref()
        .ok()
        .flatten()
        .and_then(|table| table.get_opened_device_identity)
        .expect("group 14");
    let mut report = tenta_device::plugin::api::OpenedDeviceIdentityReport::UNWRITTEN;
    assert_eq!(identity(unknown, &mut report), Status::INVALID);
    let memory = tables.memory.as_ref().ok().flatten().expect("memory");
    let mut allocation = 0_u64;
    assert_eq!(
        (memory.alloc.expect("alloc"))(unknown, 8, &mut allocation),
        Status::INVALID
    );
    let lifecycle = tables.core.set_lifecycle_phase.expect("lifecycle");
    assert_eq!(lifecycle(backend, u32::MAX), Status::INVALID);
    assert_eq!((tables.core.destroy.expect("destroy"))(backend), Status::OK);
    executor::reset();
}

// ---- on a card (ignored: each opens a NVIDIA card, which is a GPU process) ----------------------

/// The driver's per-card lock: a card already held by another opener is refused `BUSY` by
/// `open_device`, and served once that opener lets go.
#[test]
#[ignore = "opens a NVIDIA card"]
fn a_card_another_opener_holds_is_refused_busy() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let driver = crate::driver::Driver::load().expect("the driver loads");
    let elsewhere = driver.open(0).expect("card 0 opens directly");
    let tables = tables::tables();
    let create = tables.core.create.expect("create");
    let open = tables.core.open_device.expect("open_device");
    let mut backend = BackendHandle::NULL;
    assert_eq!(create(&create_info(1), &mut backend), Status::OK);
    let mut device = DeviceHandle::NULL;
    assert_eq!(open(backend, 1, &SECURITY, &mut device), Status::BUSY);
    drop(elsewhere);
    assert_eq!(open(backend, 1, &SECURITY, &mut device), Status::OK);
    assert_eq!(
        (tables.core.close_device.expect("close"))(device),
        Status::OK
    );
    assert_eq!((tables.core.destroy.expect("destroy"))(backend), Status::OK);
    executor::reset();
}

/// The same tables hosted behind the adapter contract: open the first card, move bytes through
/// device memory and back, and close it.
#[test]
#[ignore = "opens a NVIDIA card"]
fn the_in_process_adapter_moves_bytes_through_a_card() {
    use tenta_device::plugin::hosting::BackendAdapter;
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the adapter builds");
    let generation = u32::try_from(adapter.generation()).expect("a small generation");
    let backend = adapter.create(create_info(generation)).expect("created");
    let device = adapter
        .open_device(backend, 1, SECURITY)
        .expect("card 0 opens");
    assert_eq!(adapter.health(device).expect("health").healthy, 1);
    let allocation = adapter.alloc(device, 1 << 16).expect("allocated");
    let payload: Vec<u8> = (0..1_u32 << 16).map(|index| (index * 7) as u8).collect();
    let written = adapter
        .copy_from_host(device, allocation, 0, &payload)
        .expect("written");
    adapter.wait_event(written, 0).expect("write settled");
    let mut back = vec![0_u8; payload.len()];
    let read = adapter
        .copy_to_host(device, allocation, 0, &mut back)
        .expect("read");
    adapter.wait_event(read, 0).expect("read settled");
    assert_eq!(back, payload);
    adapter.free(device, allocation).expect("freed");
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
    executor::reset();
}

/// **Check 27 on the card, both profile versions** (TF-P02-080): the `onnx-graph` conformance head of version 1 (Relu and a
/// state pair) and of version 2 (Mul, Concat, Slice) loaded through groups 13 and 21, run on the first NVIDIA card and
/// held to their expected bits, in this process.
#[test]
#[ignore = "opens a NVIDIA card"]
fn the_onnx_graph_conformance_heads_hold_on_the_card() {
    use tenta_device::plugin::conformance::{
        CheckOutcome, onnx_graph_check, onnx_graph_pipeline_check, shared_graph_weights_check,
    };
    use tenta_device::plugin::hosting::BackendAdapter;
    use tenta_device::plugin::repr::{ModelLoadContextRepr, SourceOperationContext};
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the adapter builds");
    let generation = u32::try_from(adapter.generation()).expect("a small generation");
    let backend = adapter.create(create_info(generation)).expect("created");
    let device = adapter
        .open_device(backend, 1, SECURITY)
        .expect("card 0 opens");
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: SECURITY,
        device_incarnation: device.generation(),
        source_operation: SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 1,
            parent_incarnation: 1,
            row_id: 1,
            row_incarnation: 1,
            transport_incarnation: 1,
            operation_nonce: 1,
        },
    };
    let v1 = onnx_graph_check(&mut adapter, device, &context);
    let v2 = onnx_graph_pipeline_check(&mut adapter, device, &context);
    // ABI 39: three loads of the conformance head, one sharing the span of another, run to the same bits.
    let shared = shared_graph_weights_check(
        &mut adapter,
        device,
        &context,
        crate::plugin::capability::declared_predicates().bits(),
    );
    println!("check27 v1={v1:?} v2={v2:?} check44 shared={shared:?}");
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
    executor::reset();
    assert_eq!(v1, CheckOutcome::Held);
    assert_eq!(v2, CheckOutcome::Held);
    assert_eq!(shared, CheckOutcome::Held);
}

/// **Check 58 on the card** (ABI 67 group 47, the ADR-0013 amendment of 2026-12-01): the conformance crate's
/// `onnx_graph_async_check` on the `onnx-graph` conformance head, the plugin in process on card 0. Two calls in flight on two
/// seats, a third call, a run and a release `BUSY`, the calls collected in the other order answering the run alone and their own
/// state, a collected ticket `INVALID`.
#[test]
#[ignore = "opens a NVIDIA card"]
fn check_58_holds_on_the_card() {
    use tenta_device::plugin::conformance::{CheckOutcome, onnx_graph_async_check};
    use tenta_device::plugin::hosting::BackendAdapter;
    use tenta_device::plugin::repr::{ModelLoadContextRepr, SourceOperationContext};
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the adapter builds");
    let generation = u32::try_from(adapter.generation()).expect("a small generation");
    let backend = adapter.create(create_info(generation)).expect("created");
    let device = adapter
        .open_device(backend, 1, SECURITY)
        .expect("card 0 opens");
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: SECURITY,
        device_incarnation: device.generation(),
        source_operation: SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 1,
            parent_incarnation: 1,
            row_id: 1,
            row_incarnation: 1,
            transport_incarnation: 1,
            operation_nonce: 1,
        },
    };
    let outcome = onnx_graph_async_check(&mut adapter, device, &context);
    assert_eq!(outcome, CheckOutcome::Held, "check 58: {outcome:?}");
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
    executor::reset();
}

// ---- ABI 42 group 39: the refusal reason ---------------------------------------------------------------------------

/// **A refusal crossing the boundary leaves its reason on the device the word resolved, and only there**: the helpers
/// every model word ends in (`finish`, `finish_unit`, `answering`) and the graph errors' conversion record a reason for a
/// reason, nothing for a caller's error, nothing when the word resolved no device, and the status is unchanged.
///
/// **Mutation.** Make `cross` answer the status without noting, or note without the resolved device: a row fails.
#[test]
fn a_refusal_crossing_the_boundary_leaves_its_reason_on_the_resolved_device() {
    use crate::plugin::error::NvidiaHandleKind;
    use crate::plugin::graph::NvidiaGraphError;
    use crate::plugin::reason;
    use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
    let device = 0x7f01_u64;
    reason::clear(device);
    reason::set_current(device);
    assert_eq!(reason::current(), device);
    let memory = NvidiaRefusal::OutOfDeviceMemory;
    assert_eq!(memory.cross(), memory.status());
    assert_eq!(reason::last(device).code, Reason::MEMORY);
    // a refusal that only repeats one already recorded keeps it: a poisoned load, and a graph's wrapper of a
    // backend refusal that was recorded where it crossed
    assert_eq!(
        NvidiaRefusal::ModelLoadPoisoned.cross(),
        NvidiaRefusal::ModelLoadPoisoned.status()
    );
    assert_eq!(reason::last(device).code, Reason::MEMORY);
    let wrapped = NvidiaGraphError::backend(&NvidiaRefusal::OutOfDeviceMemory);
    assert_eq!(wrapped.cross(), Status::BUSY);
    assert_eq!(
        reason::last(device).code,
        Reason::MEMORY,
        "the graph's wrapper keeps the record its inner refusal wrote"
    );
    // **a refused word always sets the device's record**: a caller's error has none of its own, so it sets NONE
    // and an earlier word's sentence is never read beside it
    let stale = NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model);
    assert_eq!(stale.cross(), Status::INVALID);
    assert_eq!(
        reason::last(device).code,
        Reason::NONE,
        "a caller's error sets NONE"
    );
    let unsupported = NvidiaGraphError::Unsupported("a width of 7 columns no kernel serves");
    assert_eq!(unsupported.cross(), Status::UNSUPPORTED);
    let record = reason::last(device);
    assert_eq!(record.code, Reason::UNSUPPORTED_WIDTH);
    assert!(record.text().is_some_and(|text| text.contains("7 columns")));
    assert!(record.admit().is_ok());
    reason::forget_current();
    assert_eq!(reason::current(), 0);
    NvidiaRefusal::AllocationBeyondCard.cross();
    assert_eq!(
        reason::last(device).code,
        Reason::UNSUPPORTED_WIDTH,
        "a word that resolved no device records nothing"
    );
    reason::clear(device);
}

/// **The refusal reason at the plugin word, on a card** (ABI 42 group 39): a device that has refused nothing answers
/// `NONE`; a refused allocation names the memory rule and its sentence; asking sets nothing; a caller's error (a
/// zero-length request) sets `NONE`; the record is one the host admits; closing and reopening the device forgets it; an unknown
/// device handle and a null out-parameter are refused.
///
/// **Mutation.** Skip the note in the helpers the core words end in, key the record by anything but the device, or
/// skip the clear at open: a row fails.
#[test]
#[ignore = "opens a NVIDIA card"]
fn the_refusal_reason_follows_the_last_refusal_of_the_device() {
    use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
    let _lock = executor::plugin_lock();
    executor::reset();
    let tables = tables::tables();
    let create = tables.core.create.expect("create");
    let open = tables.core.open_device.expect("open_device");
    let close = tables.core.close_device.expect("close_device");
    let reason = tables
        .refusal_reason
        .as_ref()
        .ok()
        .flatten()
        .and_then(|table| table.get_refusal_reason)
        .expect("group 39");
    let memory = tables.memory.as_ref().ok().flatten().expect("memory");
    let alloc = memory.alloc.expect("alloc");
    let mut backend = BackendHandle::NULL;
    assert_eq!(create(&create_info(1), &mut backend), Status::OK);
    let mut device = DeviceHandle::NULL;
    assert_eq!(open(backend, 1, &SECURITY, &mut device), Status::OK);
    let ask = |device: DeviceHandle| {
        let mut record = Reason::UNWRITTEN;
        let status = reason(device, &mut record);
        (status, record)
    };
    let (status, record) = ask(device);
    assert_eq!(status, Status::OK);
    assert_eq!((record.code, record.detail_len), (Reason::NONE, 0));
    assert!(record.admit().is_ok());
    let mut allocation = 0_u64;
    assert_eq!(alloc(device, u64::MAX, &mut allocation), Status::INVALID);
    let (status, record) = ask(device);
    assert_eq!(status, Status::OK);
    assert_eq!(record.code, Reason::MEMORY);
    assert_eq!(
        record.text(),
        Some("the allocation is larger than the card holds")
    );
    assert!(record.admit().is_ok(), "{:?}", record.admit());
    // asking sets nothing: the record stands however often it is read, and a handle the word does not know
    // clears nothing
    assert_eq!(ask(device).1.code, Reason::MEMORY);
    assert_eq!(
        ask(DeviceHandle::new(999, backend.generation())).0,
        Status::INVALID
    );
    assert_eq!(ask(device).1.code, Reason::MEMORY);
    // a refused word always sets the device's record: a caller's error has none of its own, so it sets NONE
    assert_eq!(alloc(device, 0, &mut allocation), Status::INVALID);
    assert_eq!(
        ask(device).1.code,
        Reason::NONE,
        "an empty request is the caller's: the record is NONE, not the earlier word's"
    );
    let unknown = DeviceHandle::new(999, backend.generation());
    assert_eq!(ask(unknown).0, Status::INVALID);
    assert_eq!(reason(device, std::ptr::null_mut()), Status::INVALID);
    assert_eq!(close(device), Status::OK);
    assert_eq!(open(backend, 1, &SECURITY, &mut device), Status::OK);
    assert_eq!(
        ask(device).1.code,
        Reason::NONE,
        "a device that has just opened has refused nothing"
    );
    assert_eq!(close(device), Status::OK);
    assert_eq!((tables.core.destroy.expect("destroy"))(backend), Status::OK);
    executor::reset();
}

/// **Every word of the backend runs behind the record guard** (`reason::word`), so the shared rule holds for a word by
/// construction and a word added without it fails here: every `extern "C" fn` of the word files answers through
/// `reason::word(`, except the ones named with their reason. A walk over the sources, since the tables hold function
/// pointers and say nothing of their bodies.
#[test]
fn every_word_runs_behind_the_record_guard() {
    // (word, why it is outside the guard)
    const OUTSIDE: [(&str, &str); 5] = [
        ("get_refusal_reason", "reads the record and sets nothing"),
        (
            "load_region",
            "answers through compile_region, a guarded word",
        ),
        (
            "prepare_rebind",
            "answers INVALID before any handle is read",
        ),
        (
            "publish_rebind",
            "answers INVALID before any handle is read",
        ),
        ("abort_rebind", "answers INVALID before any handle is read"),
    ];
    let sources = [
        ("async_step.rs", include_str!("async_step.rs")),
        ("chained_greedy.rs", include_str!("chained_greedy.rs")),
        ("composition.rs", include_str!("composition.rs")),
        ("encode.rs", include_str!("encode.rs")),
        ("model_tables.rs", include_str!("model_tables.rs")),
        ("span.rs", include_str!("span.rs")),
        ("speech.rs", include_str!("speech.rs")),
        ("tables.rs", include_str!("tables.rs")),
        ("voice.rs", include_str!("voice.rs")),
    ];
    let (mut words, mut outside) = (0, Vec::new());
    for (file, source) in sources {
        let mut rest = source;
        while let Some(at) = rest.find("extern \"C\" fn ") {
            let from = &rest[at + "extern \"C\" fn ".len()..];
            let name: String = from
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            // the body ends at the first line that closes the function
            let body = from.split("\n}\n").next().unwrap_or(from);
            words += 1;
            if !body.contains("reason::word(") {
                assert!(
                    OUTSIDE.iter().any(|(word, _)| *word == name),
                    "{file}: the word `{name}` does not run behind reason::word"
                );
                outside.push(name);
            }
            rest = from;
        }
    }
    assert!(words > 100, "the walk found the words: {words}");
    outside.sort();
    let mut named: Vec<&str> = OUTSIDE.iter().map(|(word, _)| *word).collect();
    named.sort_unstable();
    assert_eq!(
        outside, named,
        "the words outside the guard are exactly the named ones"
    );
}
