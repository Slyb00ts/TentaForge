// =============================================================================
// File: matrix.rs
// Description: Chapter 36's backend conformance rows, run against this backend. One suite through
//              the adapter contract, one through the raw tables, and the reason for the split.
// Example: matrix::through_adapter(&mut adapter, &CpuWorld::fixed())?
// =============================================================================

//! Two matrices, and the split between them is the finding rather than a convenience.
//!
//! [`through_adapter`] takes `&mut dyn BackendAdapter` and cannot tell how far its calls travel, so
//! running it twice — once in this process, once against a worker over the bridge — and comparing
//! the two row by row is what "the hosting mode is policy, not a change of contract" means for this
//! backend.
//!
//! [`through_tables`] exists because a third of what a backend does has no method on the adapter
//! contract at all: `probe`, `alloc`, `free`, `copy`, `register_callback`, `wait_event`,
//! `unload_region`, `fork_state`, `append_state`, `release_state` and the whole draining lifecycle.
//! Those rows are exercised by calling the `#[repr(C)]` tables directly, which works in this
//! process and nowhere else, and every one of them carries the reason it cannot travel. The list is
//! `evidence/TF-P02-028/abi-gaps.md`.

use crate::capability;
use crate::error::CpuRefusal;
use crate::executor::{CPU_PHYSICAL_DEVICE, cpu_state_profile};
use crate::host;
use crate::plugin;
use crate::region;
use sha2::Digest;
use tenta_conformance::backend_matrix::{
    BackendConformanceMatrix, ConformanceArea, MatrixRow, RowOutcome, RowReach,
};
use tenta_device::plugin::api::{
    BackendCreateInfo, BindInfoRepr, DeviceListRepr, ExecuteInfoRepr, ExecuteResultRepr,
    MaintenanceCommitInfoRepr, StateTransitionRepr,
};
use tenta_device::plugin::binding::{BackendWork, ExactRelocation, ExecuteRequest};
use tenta_device::plugin::conformance::{CheckOutcome, precondition_digest};
use tenta_device::plugin::error::{ActiveResource, PluginRefusal, PluginResult, RefusalCode};
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::hosting::{BackendAdapter, ExecutionBuffers};
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::repr::{
    ArtifactRepr, BackendHandle, BackendSubmitIdentity, ContentHashRepr, DeviceHandle, EventHandle,
    ExecutableHandle, KvBlockBytesRepr, OperationAttemptKeyRepr, PlacementCapabilitiesRepr,
    ProfileRefRepr, QueueHandle, SecurityEnvelope, SliceRepr, StateHandle,
    StateRepresentationRequirementRepr,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

/// The fixture every row of both matrices runs on.
///
/// Fixed and built the same way on both sides of the bridge: the worker constructs its own copy
/// rather than receiving one, so a difference between the two hosting modes cannot come from the
/// inputs having travelled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuWorld {
    pub physical_device: u64,
    pub security: SecurityEnvelope,
    pub other_context: SecurityEnvelope,
    pub other_tenant: SecurityEnvelope,
}

impl CpuWorld {
    /// The one world both matrices run in.
    #[must_use]
    pub const fn fixed() -> Self {
        Self {
            physical_device: CPU_PHYSICAL_DEVICE,
            security: SecurityEnvelope {
                security_context: 11,
                tenant: 23,
            },
            other_context: SecurityEnvelope {
                security_context: 12,
                tenant: 23,
            },
            other_tenant: SecurityEnvelope {
                security_context: 11,
                tenant: 24,
            },
        }
    }

    /// The capability bitset this backend must report.
    ///
    /// One call into [`capability::declared_predicates`], so the row that compares
    /// `get_capabilities` against it is comparing the reported value with the declaration the
    /// registry admitted, not with a second copy of it written here.
    #[must_use]
    pub fn expected_predicates(&self) -> u64 {
        capability::declared_predicates().bits()
    }

    /// The compliance scopes this backend must report.
    ///
    /// One call into [`capability::cpu_scopes`], for the same reason: the row that reads
    /// `get_capabilities` compares it against what the registration declared, not against a second
    /// copy of the answer written here.
    #[must_use]
    pub fn expected_scopes(&self) -> u32 {
        capability::cpu_scopes().flags().bits()
    }

    #[must_use]
    pub fn create_info(&self, generation: u32) -> BackendCreateInfo {
        BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation,
            security: self.security,
        }
    }
}

/// The name of the fixture in both rendered tables.
pub const CPU_FIXTURE: &str = "cpu-tables";

/// The name of every requirement, once.
///
/// The row texts are constants rather than literals at the call site so the two matrices, the
/// evidence table and the cross-mode comparison all name the same requirement with the same words.
mod requirement {
    pub const CREATE_AND_OPEN: &str = "create and open answer with handles that are not null";
    pub const UNKNOWN_PHYSICAL: &str = "a physical device this backend does not have is refused";
    pub const OPEN_WITHOUT_CONTEXT: &str = "an open under a zero security context is refused";
    pub const CREATE_WITHOUT_CONTEXT: &str = "a create under a zero security context is refused";
    pub const CAPABILITIES_EXACT: &str =
        "reported predicates and compliance scopes are exactly the declared set";
    pub const UNDECLARED_PERSISTENT: &str =
        "a call into the persistent-state group is refused before it travels";
    pub const UNDECLARED_RECOVERY: &str =
        "a call into the attempt-recovery group is refused before it travels";
    pub const HEALTH_ANSWERED: &str = "health is answered";
    pub const NO_LATE_UNSUPPORTED: &str =
        "a required operation does not answer unsupported after activation";
    pub const HOST_ROUND_TRIP: &str =
        "host bytes reach a device allocation and come back unchanged";
    pub const FREED_ALLOCATION: &str = "a freed allocation is refused";
    pub const OUTPUT_BUFFER: &str =
        "an execute writes what it produced into the declared output buffer";
    pub const FOREIGN_BUFFER: &str =
        "an execute against an allocation this device does not have is refused";
    pub const QUEUE_CREATED: &str = "a queue is created through the declared queues/events group";
    pub const QUEUE_SUBMISSION: &str = "a submission on that queue answers with an event";
    pub const EXECUTE_ANSWERS: &str = "a submission answers with an event";
    pub const EXECUTE_DEDUPED: &str = "the same submission identity answers with the same event";
    pub const EXECUTE_NO_INTENT: &str = "a submission with no intent is refused";
    pub const EXECUTE_OTHER_CONTEXT: &str =
        "a submission under another security context is refused";
    pub const EXECUTE_OTHER_TENANT: &str = "a submission under another tenant is refused";
    pub const UNKNOWN_REGION: &str = "an address that names no region is refused";
    pub const CATALOGUED_REGION: &str = "a catalogued address compiles to an executable";
    pub const BIND_EXACT: &str = "a bind carrying an exact requirement is refused";
    pub const BIND_OTHER_CONTEXT: &str = "a bind under another security context is refused";
    pub const RELOCATION: &str = "an exact relocation does not change the executable handle";
    pub const EXECUTE_UNBOUND: &str = "an execute on an unbound executable is refused";
    pub const EXECUTE_NO_PRECONDITIONS: &str = "an execute without preconditions is refused";
    pub const EXECUTE_ECHOES: &str = "an execute echoes this submission's preconditions";
    pub const PRECONDITIONS_NOT_CACHED: &str =
        "a second submission is not answered with the first one's preconditions";
    pub const ENVELOPE_SURVIVES: &str = "the security envelope survives the round trip";
    pub const UNKNOWN_STATE_PROFILE: &str =
        "a state representation of an unknown profile is refused";
    pub const KNOWN_STATE_PROFILE: &str =
        "a state representation of the declared profile is materialised";
    pub const UNCHAINED_TRANSITIONS: &str =
        "a maintenance commit whose transitions do not chain is refused";
    pub const MAINTENANCE_COMMITS: &str =
        "a maintenance commit at a safe point answers with an event";
    pub const MAINTENANCE_NOT_EXECUTE: &str = "a maintenance commit is not an execute";
    pub const PLACEMENT_FOLLOWS_DECLARATION: &str =
        "the placement report is admitted and counts an allocation this adapter holds (check 24)";
    pub const PLACEMENT_ONE_TIER: &str =
        "the placement report is one tier of host memory, charged at the page, with no pool";
    pub const PLACEMENT_SIZING_REFUSED: &str =
        "a pool block's cost and a working set are refused, and nothing is fenced";
    pub const DESTROY_HELD: &str =
        "destroy is refused while an executable and a state are still live";

    pub const PROBE_LISTS: &str = "probe lists exactly the devices the backend has";
    pub const DESCRIPTOR_PATH: &str = "a device descriptor names its adapter path";
    pub const DEVICE_LIST_HELD: &str = "a device list still held blocks detach";
    pub const COPY_MOVES_BYTES: &str = "a copy moves the bytes of one allocation into another";
    pub const FREE_ZEROES: &str = "freeing an allocation zeroes the bytes it held";
    pub const IMPORT_REFUSED: &str =
        "importing external memory is refused, because no shared address space was declared";
    pub const REQUEST_ACCOUNTING: &str = "an execute leaves no request outstanding, and the submit that admits one is offered beside the wait that retires it";
    pub const CANCEL_REFUSED: &str = "cancelling an event that already completed is refused";
    pub const CALLBACK_ONCE: &str =
        "a completion callback is delivered once per submission identity";
    pub const UNLOAD_BOUND: &str = "unloading a region a state is bound to is refused";
    pub const BINDING_SCHEMA: &str =
        "a binding schema is a content address derived from the region";
    pub const REBIND: &str = "a prepared rebind is a second executable, published or aborted";
    pub const FORK_COPIES: &str = "forking a state copies its blocks";
    pub const APPEND_LEASES: &str =
        "appending blocks answers with an event and a complete set of leases";
    pub const UNKNOWN_STATE_ADDRESS: &str =
        "importing a state address nobody checkpointed is refused";
    pub const RELEASE_BOUND: &str = "releasing a bound state is refused";
    pub const OPTIONAL_METRICS: &str =
        "the two optional metrics are null and registration still admits";
    pub const DRAINING_ORDER: &str =
        "draining refuses new work, then quiesces, then releases, then detaches";
    pub const DETACH_HELD: &str = "detach is refused while a lease is outstanding";
}

/// The reasons a row cannot travel further than this process.
mod reason {
    pub const NO_PROBE: &str = "BackendAdapter has no probe or get_descriptor";
    pub const NO_MEMORY: &str =
        "BackendAdapter has no device-to-device copy, residency or import_external_memory";
    // The reason changed with ABI version 5 and the rows did not. It used to be that the whole
    // queues/events group was gated away from this backend (`abi-gaps.md` G11); the group is offered
    // now, and what still keeps these four functions off the adapter path is that `BackendAdapter`
    // does not carry them — which is G5, a different gap with a different fix.
    pub const NO_EVENTS: &str = "BackendAdapter has no query_event, wait_event or cancel_event, though the plugin offers all three";
    pub const NO_CALLBACK: &str = "BackendAdapter has no register_callback or unregister_callback, though the plugin offers both";
    pub const NO_EXECUTABLE_LIFECYCLE: &str =
        "BackendAdapter has no unload_region, get_binding_schema or rebind";
    pub const NO_STATE_LIFECYCLE: &str =
        "BackendAdapter has no fork_state, append_state, import_state or release_state";
    pub const NO_TABLE_SHAPE: &str = "the adapter contract does not expose the function table";
}

/// An execute that declares no buffers.
///
/// This backend's regions are content-addressed and carry their own backing, so a submission that
/// only runs one names no input and no output. Declaring buffers is what
/// `execute_writes_into_the_declared_output_buffer` does, and that is where the channel is
/// exercised.
#[must_use]
pub fn no_buffers() -> ExecutionBuffers<'static> {
    ExecutionBuffers::new(&[], &[])
}

fn expect_ok<T>(answer: PluginResult<T>) -> RowOutcome {
    match answer {
        Ok(_) => RowOutcome::Held,
        Err(refusal) => RowOutcome::Violated(refusal.code().0),
    }
}

fn expect_refusal<T>(answer: PluginResult<T>, expected: RefusalCode) -> RowOutcome {
    match answer {
        Ok(_) => RowOutcome::Unrefused,
        Err(refusal) if refusal.code() == expected => RowOutcome::Held,
        Err(refusal) => RowOutcome::Violated(refusal.code().0),
    }
}

fn held_if(condition: bool) -> RowOutcome {
    if condition {
        RowOutcome::Held
    } else {
        RowOutcome::Unrefused
    }
}

fn hash_of(seed: u8) -> ContentHashRepr {
    let mut digest = [0_u8; 32];
    for (index, slot) in digest.iter_mut().enumerate() {
        *slot = seed.wrapping_add(u8::try_from(index & 0xff).unwrap_or(0));
    }
    let mut schema_name = [0_u8; 32];
    let name = b"tentaforge.cpu-matrix";
    if let Some(slot) = schema_name.get_mut(..name.len()) {
        slot.copy_from_slice(name);
    }
    ContentHashRepr {
        digest,
        schema_name,
        schema_version: 1,
        schema_name_len: u32::try_from(name.len()).unwrap_or(0),
    }
}

fn identity(security: SecurityEnvelope, intent: u64) -> BackendSubmitIdentity {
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

pub(crate) fn requirement_for(profile: ProfileRefRepr) -> StateRepresentationRequirementRepr {
    StateRepresentationRequirementRepr {
        struct_size: std::mem::size_of::<StateRepresentationRequirementRepr>(),
        is_exact: 1,
        error_contract: 0,
        phase: 0,
        layout_class: 0,
        memory_space: 0,
        tier: 0,
        profile,
    }
}

/// The region every row that needs one runs.
pub fn matrix_region() -> region::CpuRegion {
    let catalogue = region::catalogue();
    catalogue
        .into_iter()
        .find(|entry| {
            entry.operation == region::CpuOperation::ResidualAdd
                && entry.distribution == region::InputDistribution::Uniform
                && entry.stride == 1
                && entry.ragged_step == 0
        })
        // The catalogue is built by this crate and always contains this entry;
        // `the_matrix_region_is_in_the_catalogue` is the test that says so, and falling back to the
        // first entry rather than panicking keeps a defect here from crossing C as an unwind.
        .unwrap_or_else(|| {
            region::catalogue()
                .first()
                .copied()
                .unwrap_or(region::CpuRegion {
                    operation: region::CpuOperation::ResidualAdd,
                    rows: 1,
                    row_elements: 8,
                    ragged_step: 0,
                    stride: 1,
                    distribution: region::InputDistribution::Uniform,
                    scalar_bits: 0,
                    position: 0,
                    seed: 1,
                })
        })
}

/// The rows that go through the hosting-neutral adapter contract.
///
/// Every row here runs identically in both hosting modes, and
/// `conformance_matrix_is_identical_in_process_and_worker` is what compares the two results row by
/// row and in order.
pub fn through_adapter(
    adapter: &mut dyn BackendAdapter,
    world: &CpuWorld,
) -> PluginResult<BackendConformanceMatrix> {
    let hosting = adapter.hosting().as_str();
    let mut matrix = BackendConformanceMatrix::new(crate::hosting::CPU_BACKEND_NAME, hosting);
    let mut row =
        |area: ConformanceArea, requirement: &'static str, test: &'static str, outcome| {
            matrix.push(MatrixRow::new(
                area,
                requirement,
                test,
                CPU_FIXTURE,
                RowReach::Adapter,
                outcome,
            ));
        };

    let generation = u32::try_from(adapter.generation()).unwrap_or(u32::MAX);
    // Before the create that succeeds, the one that must not. `BackendCreateInfo` carries a
    // security envelope and this backend used to accept any of them, including a zero one it
    // refuses on `open_device` — a field on the struct that nothing on the plugin's side read.
    let anonymous = BackendCreateInfo {
        security: SecurityEnvelope {
            security_context: 0,
            tenant: 0,
        },
        ..world.create_info(generation)
    };
    let refused_anonymous = expect_refusal(adapter.create(anonymous), RefusalCode::PLUGIN_REFUSED);
    let backend = adapter.create(world.create_info(generation))?;
    row(
        ConformanceArea::Discovery,
        requirement::CREATE_WITHOUT_CONTEXT,
        "create_without_a_context_is_refused",
        refused_anonymous,
    );
    let device = adapter.open_device(backend, world.physical_device, world.security)?;
    row(
        ConformanceArea::Discovery,
        requirement::CREATE_AND_OPEN,
        "create_and_open_answer_with_handles",
        held_if(!backend.is_null() && !device.is_null()),
    );
    row(
        ConformanceArea::Discovery,
        requirement::UNKNOWN_PHYSICAL,
        "unknown_physical_device_is_refused",
        expect_refusal(
            adapter.open_device(backend, world.physical_device ^ 0x5555, world.security),
            RefusalCode::PLUGIN_REFUSED,
        ),
    );
    row(
        ConformanceArea::Discovery,
        requirement::OPEN_WITHOUT_CONTEXT,
        "open_device_without_a_context_is_refused",
        expect_refusal(
            adapter.open_device(
                backend,
                world.physical_device,
                SecurityEnvelope {
                    security_context: 0,
                    tenant: 0,
                },
            ),
            RefusalCode::PLUGIN_REFUSED,
        ),
    );

    // a worker's bridge declares group 47 absent (ABI 67: two calls in flight hold host buffers across words), so the
    // worker answers the declaration without it
    let expected = if adapter.hosting() == tenta_device::plugin::hosting::HostingMode::WorkerProcess
    {
        world.expected_predicates()
            & !(1_u64 << tenta_device::plugin::groups::CapabilityPredicate::TensorGraphAsync.bit())
    } else {
        world.expected_predicates()
    };
    let expected_scopes = world.expected_scopes();
    row(
        ConformanceArea::CapabilityVerifier,
        requirement::CAPABILITIES_EXACT,
        "capabilities_are_exactly_the_declared_set",
        match adapter.capabilities(device) {
            // Both halves. A predicate says which function group is present; a scope says what
            // chapter 11 says the backend is compliant for, and the second used to cross as a zero
            // this backend wrote itself.
            Ok(blob) => held_if(
                blob.predicates == expected
                    && blob.compliance_scopes == expected_scopes
                    && expected_scopes != 0,
            ),
            Err(refusal) => RowOutcome::Violated(refusal.code().0),
        },
    );
    // **Check 24, the device suite's own function, asked through this adapter** (ADR-0039), on a
    // device nothing has run on yet: an event of a later row depends on the whole device and holds
    // every `free` on it busy until it is waited, and the check gives its allocation back. The
    // suite's fixed world cannot run against this profile
    // (`the_device_suite_cannot_run_against_a_narrower_capability_profile`), so the one check the
    // placement group is held to is called here instead — the same classifier, in both hosting
    // modes, and not a copy of it that could drift.
    row(
        ConformanceArea::CapabilityVerifier,
        requirement::PLACEMENT_FOLLOWS_DECLARATION,
        "placement_capabilities_follow_declaration",
        match tenta_device::plugin::conformance::placement_capabilities_check(
            &mut *adapter,
            device,
            expected,
        )? {
            CheckOutcome::Held => RowOutcome::Held,
            CheckOutcome::Violated(code) => RowOutcome::Violated(code.0),
            CheckOutcome::Unrefused => RowOutcome::Unrefused,
            // `CheckOutcome` is non-exhaustive; an outcome this matrix does not know is not held.
            _ => RowOutcome::NotRun("an outcome this build of the matrix does not know"),
        },
    );
    row(
        ConformanceArea::CapabilityVerifier,
        requirement::PLACEMENT_ONE_TIER,
        "placement_reports_one_tier_of_host_memory",
        match adapter.placement_capabilities(device) {
            Ok(report) => held_if(
                report.tier_count == PlacementCapabilitiesRepr::ONE_TIER
                    && report.host_total == 0
                    && report.host_free == 0
                    && report.block_positions == 16
                    && report.allocation_granule == report.alignment
                    && report.device_free <= report.device_total
                    && report.driver_headroom <= report.device_total,
            ),
            Err(refusal) => RowOutcome::Violated(refusal.code().0),
        },
    );
    row(
        ConformanceArea::CapabilityVerifier,
        requirement::PLACEMENT_SIZING_REFUSED,
        "placement_sizing_words_are_refused_without_a_fence",
        {
            let shape = tenta_device::plugin::conformance::conformance_shape();
            let refused_invalid = |answer: PluginResult<()>| {
                matches!(answer, Err(PluginRefusal::PluginRefused { status, .. })
                    if status == Status::INVALID)
            };
            let blocks = refused_invalid(
                adapter
                    .kv_block_bytes(
                        device,
                        &shape,
                        KvBlockBytesRepr::ENCODING_FP16,
                        KvBlockBytesRepr::ENCODING_FP16,
                    )
                    .map(|_| ()),
            );
            let working =
                refused_invalid(adapter.working_set(device, &shape, 1, 256, 256).map(|_| ()));
            held_if(blocks && working && !adapter.terminally_fenced())
        },
    );
    row(
        ConformanceArea::CapabilityVerifier,
        requirement::UNDECLARED_PERSISTENT,
        "undeclared_persistent_group_is_refused",
        expect_refusal(
            adapter.open_store(device, 1),
            RefusalCode::CAPABILITY_WITHOUT_FUNCTION,
        ),
    );
    row(
        ConformanceArea::CapabilityVerifier,
        requirement::UNDECLARED_RECOVERY,
        "undeclared_recovery_group_is_refused",
        expect_refusal(
            adapter.recovery_position(backend),
            RefusalCode::CAPABILITY_WITHOUT_FUNCTION,
        ),
    );

    row(
        ConformanceArea::TelemetryHealth,
        requirement::HEALTH_ANSWERED,
        "health_is_answered",
        expect_ok(adapter.health(device)),
    );
    row(
        ConformanceArea::TelemetryHealth,
        requirement::NO_LATE_UNSUPPORTED,
        "required_operation_does_not_answer_unsupported",
        match adapter.health(device) {
            Ok(_) => RowOutcome::Held,
            Err(PluginRefusal::LateUnsupported { .. }) => {
                RowOutcome::Violated(RefusalCode::LATE_UNSUPPORTED.0)
            }
            Err(refusal) => RowOutcome::Violated(refusal.code().0),
        },
    );

    // Memory, through the adapter contract. `BackendAdapter` grew `alloc`, `free`, `copy_from_host`
    // and `copy_to_host` on 2026-08-21, so these rows travel: the same bytes go down a socket in
    // worker hosting and come back, which is what makes the round trip a statement about the
    // boundary rather than about this process.
    let staged = [0x5a_u8; 32];
    let mut returned = [0_u8; 32];
    let host_round_trip = adapter.alloc(device, 64).and_then(|allocation| {
        let upload = adapter.copy_from_host(device, allocation, 0, &staged)?;
        adapter.wait_event(upload, u64::MAX)?;
        let download = adapter.copy_to_host(device, allocation, 0, &mut returned)?;
        adapter.wait_event(download, u64::MAX)?;
        Ok(allocation)
    });
    row(
        ConformanceArea::Memory,
        requirement::HOST_ROUND_TRIP,
        "host_bytes_reach_the_device_and_come_back",
        match &host_round_trip {
            Ok(_) => held_if(returned == staged),
            Err(refusal) => RowOutcome::Violated(refusal.code().0),
        },
    );
    row(
        ConformanceArea::Memory,
        requirement::FREED_ALLOCATION,
        "a_freed_allocation_is_refused",
        match &host_round_trip {
            Ok(allocation) => match adapter.free(device, *allocation) {
                Ok(()) => match adapter.copy_to_host(device, *allocation, 0, &mut returned) {
                    Err(PluginRefusal::MalformedBuffer {
                        function: GroupFunction::CopyToHost,
                    }) => RowOutcome::Held,
                    Ok(_) => RowOutcome::Unrefused,
                    Err(refusal) => RowOutcome::Violated(refusal.code().0),
                },
                Err(refusal) => RowOutcome::Violated(refusal.code().0),
            },
            Err(refusal) => RowOutcome::Violated(refusal.code().0),
        },
    );

    // **These two rows used to be one, and it read the other way.** Chapter 34 gated the
    // queues/events group on `MemoryAndCopy` *and* event caps; this backend has no asynchronous
    // work and no interop, so a call into eight implemented functions was refused at the boundary
    // before it travelled, and the row recorded that refusal as the requirement. `TF-P02-072`
    // corrected the condition to the scope chapter 11.1 defines the group inside, and what the
    // group does is now what is checked.
    let queue = adapter.create_queue(device, 0);
    row(
        ConformanceArea::Events,
        requirement::QUEUE_CREATED,
        "the_queues_group_registers_on_the_scope_that_defines_it",
        match &queue {
            Ok(handle) => held_if(!handle.is_null()),
            Err(refusal) => RowOutcome::Violated(refusal.code().0),
        },
    );
    row(
        ConformanceArea::Events,
        requirement::QUEUE_SUBMISSION,
        "the_queues_group_registers_on_the_scope_that_defines_it",
        match &queue {
            Ok(handle) => match adapter.submit(*handle, &own_identity(world), &[]) {
                Ok(event) => held_if(!event.is_null()),
                Err(refusal) => RowOutcome::Violated(refusal.code().0),
            },
            Err(refusal) => RowOutcome::Violated(refusal.code().0),
        },
    );

    row(
        ConformanceArea::Graphs,
        requirement::UNKNOWN_REGION,
        "unknown_region_address_is_refused",
        expect_refusal(
            adapter.compile_region(device, &ArtifactRepr::from_hash(hash_of(200))),
            RefusalCode::PLUGIN_REFUSED,
        ),
    );
    let region = matrix_region();
    let bytes = region.canonical_bytes();
    let executable =
        adapter.compile_region(device, &ArtifactRepr::of(region.content_hash(), &bytes))?;
    row(
        ConformanceArea::Graphs,
        requirement::CATALOGUED_REGION,
        "catalogued_address_compiles",
        held_if(!executable.is_null()),
    );

    let exact_bind = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: any_profile(),
        carries_exact_requirement: 1,
        security: world.security,
        allocations: SliceRepr::empty(),
    };
    row(
        ConformanceArea::BindingAbi,
        requirement::BIND_EXACT,
        "bind_refuses_an_exact_requirement",
        expect_refusal(
            adapter.bind(executable, &exact_bind, &[]),
            RefusalCode::BIND_CARRIES_EXACT_REQUIREMENT,
        ),
    );
    let foreign_bind = BindInfoRepr {
        carries_exact_requirement: 0,
        security: world.other_context,
        ..exact_bind
    };
    row(
        ConformanceArea::BindingAbi,
        requirement::BIND_OTHER_CONTEXT,
        "bind_under_another_context_is_refused",
        expect_refusal(
            adapter.bind(executable, &foreign_bind, &[]),
            RefusalCode::PLUGIN_REFUSED,
        ),
    );
    row(
        ConformanceArea::BindingAbi,
        requirement::RELOCATION,
        "relocation_preserves_the_executable",
        expect_ok(ExactRelocation::of(executable).apply(executable)),
    );

    let preconditions = [
        requirement_for(any_profile()),
        requirement_for(any_profile()),
    ];
    let contracts = [hash_of(4)];
    let unbound_info = ExecuteInfoRepr {
        struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
        identity: identity(world.security, 200),
        exact_preconditions: SliceRepr::empty(),
        publication_contracts: SliceRepr::empty(),
        inputs: SliceRepr::empty(),
        outputs: SliceRepr::empty(),
    };
    row(
        ConformanceArea::Kernels,
        requirement::EXECUTE_UNBOUND,
        "execute_before_bind_is_refused",
        expect_refusal(
            adapter.execute(
                executable,
                &unbound_info,
                &preconditions,
                &contracts,
                &[],
                no_buffers(),
            ),
            RefusalCode::PLUGIN_REFUSED,
        ),
    );

    let good_bind = BindInfoRepr {
        carries_exact_requirement: 0,
        security: world.security,
        ..exact_bind
    };
    adapter.bind(executable, &good_bind, &[])?;

    row(
        ConformanceArea::Kernels,
        requirement::EXECUTE_NO_PRECONDITIONS,
        "execute_without_preconditions_is_refused",
        expect_refusal(
            adapter.execute(
                executable,
                &unbound_info,
                &[],
                &contracts,
                &[],
                no_buffers(),
            ),
            RefusalCode::EXECUTE_WITHOUT_PRECONDITIONS,
        ),
    );

    let digest = precondition_digest(&preconditions);
    let executed = adapter.execute(
        executable,
        &unbound_info,
        &preconditions,
        &contracts,
        &[],
        no_buffers(),
    );
    row(
        ConformanceArea::Kernels,
        requirement::EXECUTE_ECHOES,
        "execute_echoes_this_submissions_preconditions",
        match &executed {
            Ok(result) => {
                let mut with_slices = unbound_info;
                with_slices.exact_preconditions = SliceRepr::of(&preconditions);
                with_slices.publication_contracts = SliceRepr::of(&contracts);
                match ExecuteRequest::admit(&with_slices)
                    .and_then(|request| request.confirm(result, &digest))
                {
                    Ok(()) => RowOutcome::Held,
                    Err(refusal) => RowOutcome::Violated(refusal.code().0),
                }
            }
            Err(refusal) => RowOutcome::Violated(refusal.code().0),
        },
    );
    let second_info = ExecuteInfoRepr {
        identity: identity(world.security, 201),
        ..unbound_info
    };
    let second = adapter.execute(
        executable,
        &second_info,
        &preconditions,
        &contracts,
        &[],
        no_buffers(),
    );
    row(
        ConformanceArea::Kernels,
        requirement::PRECONDITIONS_NOT_CACHED,
        "preconditions_are_not_cached",
        match &second {
            Ok(result) => {
                let mut with_slices = second_info;
                with_slices.exact_preconditions = SliceRepr::of(&preconditions);
                with_slices.publication_contracts = SliceRepr::of(&contracts);
                match ExecuteRequest::admit(&with_slices)
                    .and_then(|request| request.confirm(result, &digest))
                {
                    Ok(()) => RowOutcome::Held,
                    Err(refusal) => RowOutcome::Violated(refusal.code().0),
                }
            }
            Err(refusal) => RowOutcome::Violated(refusal.code().0),
        },
    );
    row(
        ConformanceArea::TenantBindings,
        requirement::ENVELOPE_SURVIVES,
        "security_envelope_survives_the_round_trip",
        match &second {
            Ok(result) => match world.security.unchanged(result.observed_security) {
                Ok(()) => RowOutcome::Held,
                Err(_) => RowOutcome::Unrefused,
            },
            Err(refusal) => RowOutcome::Violated(refusal.code().0),
        },
    );

    // The submission-identity contract, on the function that carries it. `BackendSubmitIdentity`
    // travels on `execute` as well as on `submit`, and `submit` is in a group this backend does not
    // declare — so these four rows are where "one logical submission, answered once" and "somebody
    // else's envelope is refused" are checked.
    row(
        ConformanceArea::Events,
        requirement::EXECUTE_ANSWERS,
        "execute_answers_with_an_event",
        match &executed {
            Ok(result) => held_if(!result.event.is_null()),
            Err(refusal) => RowOutcome::Violated(refusal.code().0),
        },
    );
    row(
        ConformanceArea::Events,
        requirement::EXECUTE_DEDUPED,
        "repeated_submission_is_deduplicated",
        match (
            &executed,
            &adapter.execute(
                executable,
                &unbound_info,
                &preconditions,
                &contracts,
                &[],
                no_buffers(),
            ),
        ) {
            (Ok(before), Ok(again)) => held_if(before.event == again.event),
            (Err(refusal), _) | (_, Err(refusal)) => RowOutcome::Violated(refusal.code().0),
        },
    );
    let no_intent = ExecuteInfoRepr {
        identity: identity(world.security, 0),
        ..unbound_info
    };
    row(
        ConformanceArea::Events,
        requirement::EXECUTE_NO_INTENT,
        "submission_without_intent_is_refused",
        expect_refusal(
            adapter.execute(
                executable,
                &no_intent,
                &preconditions,
                &contracts,
                &[],
                no_buffers(),
            ),
            RefusalCode::PLUGIN_REFUSED,
        ),
    );
    let other_context = ExecuteInfoRepr {
        identity: identity(world.other_context, 202),
        ..unbound_info
    };
    row(
        ConformanceArea::TenantBindings,
        requirement::EXECUTE_OTHER_CONTEXT,
        "submission_under_another_context_is_refused",
        expect_refusal(
            adapter.execute(
                executable,
                &other_context,
                &preconditions,
                &contracts,
                &[],
                no_buffers(),
            ),
            RefusalCode::PLUGIN_REFUSED,
        ),
    );
    let other_tenant = ExecuteInfoRepr {
        identity: identity(world.other_tenant, 203),
        ..unbound_info
    };
    row(
        ConformanceArea::TenantBindings,
        requirement::EXECUTE_OTHER_TENANT,
        "submission_under_another_tenant_is_refused",
        expect_refusal(
            adapter.execute(
                executable,
                &other_tenant,
                &preconditions,
                &contracts,
                &[],
                no_buffers(),
            ),
            RefusalCode::PLUGIN_REFUSED,
        ),
    );

    // The execution I/O channel, through the adapter contract. Until 2026-08-21 no function of this
    // ABI carried a byte of a workload; these two rows are what stops that gap from re-opening
    // unnoticed.
    let sink = adapter.alloc(device, 4096);
    let declared = match &sink {
        Ok(allocation) => vec![tenta_device::plugin::repr::ExecutionBufferRepr::new(
            *allocation,
            0,
            4096,
            0,
            tenta_device::plugin::repr::ExecutionBufferRepr::ACCESS_WRITE,
        )],
        Err(_) => Vec::new(),
    };
    let into_buffer = ExecuteInfoRepr {
        identity: identity(world.security, 204),
        ..unbound_info
    };
    row(
        ConformanceArea::Kernels,
        requirement::OUTPUT_BUFFER,
        "execute_writes_into_the_declared_output_buffer",
        match adapter.execute(
            executable,
            &into_buffer,
            &preconditions,
            &contracts,
            &[],
            ExecutionBuffers::new(&[], &declared),
        ) {
            Ok(result) => held_if(result.output_bytes_written > 0),
            Err(refusal) => RowOutcome::Violated(refusal.code().0),
        },
    );
    let fabricated = match &sink {
        Ok(allocation) => vec![tenta_device::plugin::repr::ExecutionBufferRepr::new(
            allocation ^ 0x5555,
            0,
            4096,
            0,
            tenta_device::plugin::repr::ExecutionBufferRepr::ACCESS_WRITE,
        )],
        Err(_) => Vec::new(),
    };
    let elsewhere = ExecuteInfoRepr {
        identity: identity(world.security, 205),
        ..unbound_info
    };
    row(
        ConformanceArea::Kernels,
        requirement::FOREIGN_BUFFER,
        "execute_against_a_foreign_allocation_is_refused",
        expect_refusal(
            adapter.execute(
                executable,
                &elsewhere,
                &preconditions,
                &contracts,
                &[],
                ExecutionBuffers::new(&[], &fabricated),
            ),
            RefusalCode::PLUGIN_REFUSED,
        ),
    );

    let unknown_profile = ProfileRefRepr::new("not-a-cpu-profile", 1, hash_of(5), hash_of(6))?;
    row(
        ConformanceArea::SlotLifecycle,
        requirement::UNKNOWN_STATE_PROFILE,
        "unknown_state_profile_is_refused",
        expect_refusal(
            adapter.materialize_state(device, requirement_for(unknown_profile)),
            RefusalCode::PLUGIN_REFUSED,
        ),
    );
    let state = adapter.materialize_state(device, requirement_for(any_profile()))?;
    row(
        ConformanceArea::SlotLifecycle,
        requirement::KNOWN_STATE_PROFILE,
        "declared_state_profile_materialises",
        held_if(!state.is_null()),
    );

    let maintenance = MaintenanceCommitInfoRepr {
        struct_size: std::mem::size_of::<MaintenanceCommitInfoRepr>(),
        transitions: SliceRepr::empty(),
        safe_point: hash_of(10),
        security: world.security,
    };
    let unchained = [StateTransitionRepr {
        from: unknown_profile,
        to: any_profile(),
        is_lossy: 0,
        admission: hash_of(8),
        durability_class: 1,
        orphan_ref: hash_of(9),
    }];
    row(
        ConformanceArea::SlotLifecycle,
        requirement::UNCHAINED_TRANSITIONS,
        "unchained_maintenance_transitions_are_refused",
        expect_refusal(
            adapter.maintenance_commit(state, &maintenance, &unchained),
            RefusalCode::PLUGIN_REFUSED,
        ),
    );
    let chained = [StateTransitionRepr {
        from: any_profile(),
        to: any_profile(),
        is_lossy: 0,
        admission: hash_of(8),
        durability_class: 1,
        orphan_ref: hash_of(9),
    }];
    row(
        ConformanceArea::SlotLifecycle,
        requirement::MAINTENANCE_COMMITS,
        "maintenance_commit_answers_with_an_event",
        expect_ok(adapter.maintenance_commit(state, &maintenance, &chained)),
    );
    row(
        ConformanceArea::SlotLifecycle,
        requirement::MAINTENANCE_NOT_EXECUTE,
        "maintenance_is_not_execute",
        expect_refusal(
            BackendWork::Maintenance(maintenance).into_execute(),
            RefusalCode::MAINTENANCE_ON_EXECUTE_PATH,
        ),
    );
    row(
        ConformanceArea::SlotLifecycle,
        requirement::DESTROY_HELD,
        "destroy_with_live_resources_is_refused",
        expect_refusal(adapter.destroy(backend), RefusalCode::PLUGIN_REFUSED),
    );

    // The draining lifecycle over the adapter contract:
    // 1. Moving to Draining succeeds.
    // 2. New work (alloc) is refused while draining (answers DRAINING).
    // 3. Quiescing is refused while work (state lease / request) is still outstanding.
    // 4. Detaching directly without quiescing/releasing is refused out of order.
    let draining_entered = adapter
        .set_lifecycle_phase(backend, LifecyclePhase::Draining)
        .is_ok();
    // A placement report may acquire the device, so the ABI classes it new work (ADR-0039).
    let new_work_refused =
        adapter.alloc(device, 64).is_err() && adapter.placement_capabilities(device).is_err();
    let quiesce_refused = adapter
        .set_lifecycle_phase(backend, LifecyclePhase::Quiesced)
        .is_err();
    let out_of_order_refused = adapter
        .set_lifecycle_phase(backend, LifecyclePhase::Detached)
        .is_err();
    row(
        ConformanceArea::SlotLifecycle,
        requirement::DRAINING_ORDER,
        "draining_then_detach",
        held_if(draining_entered && new_work_refused && quiesce_refused && out_of_order_refused),
    );

    Ok(matrix)
}

/// The rows that can only be reached by calling the plugin's function tables directly.
///
/// Every one of them carries the reason it cannot go through the adapter contract, and the reason
/// is always the same shape: the ABI has the function and `BackendAdapter` does not.
pub fn through_tables(world: &CpuWorld) -> BackendConformanceMatrix {
    let tables = plugin::tables();
    let mut matrix = BackendConformanceMatrix::new(crate::hosting::CPU_BACKEND_NAME, "abi-tables");
    let mut push = |area: ConformanceArea,
                    requirement: &'static str,
                    test: &'static str,
                    reason: &'static str,
                    outcome| {
        matrix.push(MatrixRow::new(
            area,
            requirement,
            test,
            CPU_FIXTURE,
            RowReach::AbiTableOnly(reason),
            outcome,
        ));
    };

    let generation = 1_u32;
    // Every state these rows materialise, so the draining row can give the leases back through the
    // ABI instead of guessing which handles exist.
    let mut states: Vec<StateHandle> = Vec::new();
    let Some(create) = tables.core.create else {
        return matrix;
    };
    let info = world.create_info(generation);
    let backend = match core_ffi::call_out(GroupFunction::Create, BackendHandle::NULL, |out| {
        create(&info, out)
    }) {
        Ok(handle) => handle,
        Err(refusal) => {
            push(
                ConformanceArea::Discovery,
                requirement::CREATE_AND_OPEN,
                "create_and_open_answer_with_handles",
                reason::NO_TABLE_SHAPE,
                RowOutcome::Violated(refusal.code().0),
            );
            return matrix;
        }
    };

    // ---- discovery ----
    push(
        ConformanceArea::Discovery,
        requirement::PROBE_LISTS,
        "probe_lists_one_device",
        reason::NO_PROBE,
        probe_row(&tables, backend),
    );
    let device = match open_device(&tables, backend, world.physical_device, world.security) {
        Ok(device) => device,
        Err(refusal) => {
            push(
                ConformanceArea::Discovery,
                requirement::DESCRIPTOR_PATH,
                "descriptor_names_the_adapter_path",
                reason::NO_PROBE,
                RowOutcome::Violated(refusal.code().0),
            );
            return matrix;
        }
    };
    push(
        ConformanceArea::Discovery,
        requirement::DESCRIPTOR_PATH,
        "descriptor_names_the_adapter_path",
        reason::NO_PROBE,
        descriptor_row(&tables, device),
    );
    push(
        ConformanceArea::Discovery,
        requirement::DEVICE_LIST_HELD,
        "outstanding_device_list_blocks_detach",
        reason::NO_PROBE,
        device_list_row(&tables, backend),
    );

    // ---- memory ----
    push(
        ConformanceArea::Memory,
        requirement::COPY_MOVES_BYTES,
        "copy_moves_the_bytes",
        reason::NO_MEMORY,
        copy_row(&tables, device),
    );
    push(
        ConformanceArea::Memory,
        requirement::FREE_ZEROES,
        "free_zeroes_the_allocation",
        reason::NO_MEMORY,
        free_row(&tables, device),
    );
    push(
        ConformanceArea::Memory,
        requirement::IMPORT_REFUSED,
        "import_external_memory_is_refused",
        reason::NO_MEMORY,
        import_row(&tables, device),
    );

    // ---- events ----
    push(
        ConformanceArea::Events,
        requirement::REQUEST_ACCOUNTING,
        "an_admitted_request_is_offered_beside_its_retirement",
        reason::NO_EVENTS,
        request_accounting_row(&tables, device, world),
    );
    push(
        ConformanceArea::Events,
        requirement::CANCEL_REFUSED,
        "cancel_is_refused_because_nothing_is_in_flight",
        reason::NO_EVENTS,
        cancel_row(&tables, device, world),
    );
    push(
        ConformanceArea::Events,
        requirement::CALLBACK_ONCE,
        "callback_is_delivered_once_per_identity",
        reason::NO_CALLBACK,
        callback_row(&tables, device, world),
    );

    // ---- graphs and binding ----
    push(
        ConformanceArea::Graphs,
        requirement::BINDING_SCHEMA,
        "binding_schema_is_derived_from_the_region",
        reason::NO_EXECUTABLE_LIFECYCLE,
        binding_schema_row(&tables, device),
    );
    push(
        ConformanceArea::BindingAbi,
        requirement::REBIND,
        "prepare_publish_and_abort_rebind",
        reason::NO_EXECUTABLE_LIFECYCLE,
        rebind_row(&tables, device, world),
    );
    push(
        ConformanceArea::Graphs,
        requirement::UNLOAD_BOUND,
        "unload_with_bound_state_is_refused",
        reason::NO_EXECUTABLE_LIFECYCLE,
        unload_row(&tables, device, &mut states),
    );

    // ---- state ----
    push(
        ConformanceArea::SlotLifecycle,
        requirement::FORK_COPIES,
        "fork_copies_the_blocks",
        reason::NO_STATE_LIFECYCLE,
        fork_row(&tables, device, &mut states),
    );
    push(
        ConformanceArea::SlotLifecycle,
        requirement::APPEND_LEASES,
        "append_answers_with_leases",
        reason::NO_STATE_LIFECYCLE,
        append_row(&tables, device, &mut states),
    );
    push(
        ConformanceArea::SlotLifecycle,
        requirement::UNKNOWN_STATE_ADDRESS,
        "unknown_state_address_is_refused",
        reason::NO_STATE_LIFECYCLE,
        import_state_row(&tables, device),
    );
    push(
        ConformanceArea::SlotLifecycle,
        requirement::RELEASE_BOUND,
        "release_of_a_bound_state_is_refused",
        reason::NO_STATE_LIFECYCLE,
        release_row(&tables, device, &mut states),
    );

    // ---- telemetry ----
    push(
        ConformanceArea::TelemetryHealth,
        requirement::OPTIONAL_METRICS,
        "optional_metrics_are_null",
        reason::NO_TABLE_SHAPE,
        held_if(
            tables.telemetry_health.device_metrics.is_none()
                && tables.telemetry_health.utilization.is_none()
                && tables.telemetry_health.health.is_some(),
        ),
    );

    // ---- lifecycle ----
    push(
        ConformanceArea::SlotLifecycle,
        requirement::DETACH_HELD,
        "detach_with_active_lease_is_refused",
        reason::NO_STATE_LIFECYCLE,
        detach_row(&tables, backend),
    );
    push(
        ConformanceArea::SlotLifecycle,
        requirement::DRAINING_ORDER,
        "draining_then_detach",
        reason::NO_STATE_LIFECYCLE,
        draining_row(&tables, backend, device, &states),
    );

    matrix
}

fn open_device(
    tables: &tenta_device::plugin::api::PluginTables,
    backend: BackendHandle,
    physical: u64,
    security: SecurityEnvelope,
) -> PluginResult<DeviceHandle> {
    let open = tables
        .core
        .open_device
        .ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::OpenDevice,
        })?;
    core_ffi::call_out(GroupFunction::OpenDevice, DeviceHandle::NULL, |out| {
        open(backend, physical, &security, out)
    })
}

fn probe_row(
    tables: &tenta_device::plugin::api::PluginTables,
    backend: BackendHandle,
) -> RowOutcome {
    let (Some(probe), Some(free)) = (tables.core.probe, tables.core.free_device_list) else {
        return RowOutcome::NotRun("the core table is incomplete");
    };
    let empty = DeviceListRepr {
        devices: SliceRepr::empty(),
    };
    let listed =
        core_ffi::call_out_unwitnessed(GroupFunction::Probe, empty, |out| probe(backend, out));
    let outcome = match listed {
        Ok(list) => match core_ffi::read_slice(GroupFunction::Probe, list.devices) {
            Ok(devices) => held_if(
                devices.len() == 1
                    && devices
                        .first()
                        .is_some_and(|entry| entry.physical_device == CPU_PHYSICAL_DEVICE),
            ),
            Err(refusal) => RowOutcome::Violated(refusal.code().0),
        },
        Err(refusal) => RowOutcome::Violated(refusal.code().0),
    };
    // Giving the list back is part of the row: a probe that could not be freed would leave the
    // backend permanently undetachable, and a row that ignored that would be reporting half of it.
    match core_ffi::call(GroupFunction::FreeDeviceList, || free(backend, empty)) {
        Ok(()) => outcome,
        Err(refusal) => RowOutcome::Violated(refusal.code().0),
    }
}

fn descriptor_row(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
) -> RowOutcome {
    let Some(get) = tables.core.get_descriptor else {
        return RowOutcome::NotRun("the core table is incomplete");
    };
    let witness = tenta_device::plugin::api::DeviceEntryRepr {
        physical_device: u64::MAX,
        adapter_instance: u64::MAX,
        adapter_path_kind: [0xff; 32],
        adapter_path_kind_len: u32::MAX,
        adapter_path_version: u32::MAX,
    };
    match core_ffi::call_out_unwitnessed(GroupFunction::GetDescriptor, witness, |out| {
        get(device, out)
    }) {
        Ok(entry) => {
            let length = usize::try_from(entry.adapter_path_kind_len).unwrap_or(0);
            held_if(
                entry.physical_device == CPU_PHYSICAL_DEVICE
                    && entry.adapter_path_kind.get(..length)
                        == Some(crate::executor::CPU_ADAPTER_PATH_KIND),
            )
        }
        Err(refusal) => RowOutcome::Violated(refusal.code().0),
    }
}

fn device_list_row(
    tables: &tenta_device::plugin::api::PluginTables,
    backend: BackendHandle,
) -> RowOutcome {
    let (Some(probe), Some(free), Some(set_lifecycle)) = (
        tables.core.probe,
        tables.core.free_device_list,
        tables.core.set_lifecycle_phase,
    ) else {
        return RowOutcome::NotRun("the core table is incomplete");
    };
    let empty = DeviceListRepr {
        devices: SliceRepr::empty(),
    };
    if core_ffi::call_out_unwitnessed(GroupFunction::Probe, empty, |out| probe(backend, out))
        .is_err()
    {
        return RowOutcome::Unrefused;
    }
    // A list the caller has not given back is a buffer the plugin still owns, so detaching would
    // free memory somebody is still allowed to read.
    // The refusal is compared by *reason*, not by "it refused". A detach from an active phase is
    // refused anyway, out of lifecycle order, so a row that only checked for an error would pass
    // for a backend that never looked at the device list at all.
    let while_held = core_ffi::call(GroupFunction::SetLifecyclePhase, || {
        set_lifecycle(backend, LifecyclePhase::Detached.as_repr())
    });
    let returned = core_ffi::call(GroupFunction::FreeDeviceList, || free(backend, empty)).is_ok();
    let once_returned = core_ffi::call(GroupFunction::SetLifecyclePhase, || {
        set_lifecycle(backend, LifecyclePhase::Detached.as_repr())
    });
    held_if(
        matches!(
            while_held,
            Err(PluginRefusal::PluginRefused {
                status: Status::BUSY,
                ..
            })
        ) && returned
            && matches!(
                once_returned,
                Err(PluginRefusal::PluginRefused {
                    status: Status::INVALID,
                    ..
                })
            ),
    )
}

fn copy_row(tables: &tenta_device::plugin::api::PluginTables, device: DeviceHandle) -> RowOutcome {
    let Some(memory) = tables.memory.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the memory group is absent");
    };
    let (Some(alloc), Some(copy)) = (memory.alloc, memory.copy) else {
        return RowOutcome::NotRun("the memory table is incomplete");
    };
    let Ok(source) =
        core_ffi::call_out(GroupFunction::Alloc, u64::MAX, |out| alloc(device, 16, out))
    else {
        return RowOutcome::Unrefused;
    };
    let Ok(target) =
        core_ffi::call_out(GroupFunction::Alloc, u64::MAX, |out| alloc(device, 16, out))
    else {
        return RowOutcome::Unrefused;
    };
    let payload = [0xa5_u8; 16];
    let Some(copy_from_host) = memory.copy_from_host else {
        return RowOutcome::NotRun("the memory table is incomplete");
    };
    if core_ffi::call_out(GroupFunction::CopyFromHost, EventHandle::NULL, |out| {
        copy_from_host(device, source, 0, SliceRepr::of(&payload), out)
    })
    .is_err()
    {
        return RowOutcome::Unrefused;
    }
    if core_ffi::call_out(GroupFunction::Copy, EventHandle::NULL, |out| {
        copy(device, source, target, 16, out)
    })
    .is_err()
    {
        return RowOutcome::Unrefused;
    }
    held_if(host::allocation_bytes(target).is_ok_and(|bytes| bytes == payload.to_vec()))
}

fn free_row(tables: &tenta_device::plugin::api::PluginTables, device: DeviceHandle) -> RowOutcome {
    let Some(memory) = tables.memory.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the memory group is absent");
    };
    let (Some(alloc), Some(free)) = (memory.alloc, memory.free) else {
        return RowOutcome::NotRun("the memory table is incomplete");
    };
    let Ok(allocation) =
        core_ffi::call_out(GroupFunction::Alloc, u64::MAX, |out| alloc(device, 32, out))
    else {
        return RowOutcome::Unrefused;
    };
    let Some(copy_from_host) = memory.copy_from_host else {
        return RowOutcome::NotRun("the memory table is incomplete");
    };
    let payload = [0xa5_u8; 32];
    if core_ffi::call_out(GroupFunction::CopyFromHost, EventHandle::NULL, |out| {
        copy_from_host(device, allocation, 0, SliceRepr::of(&payload), out)
    })
    .is_err()
    {
        return RowOutcome::Unrefused;
    }
    if core_ffi::call(GroupFunction::Free, || free(device, allocation)).is_err() {
        return RowOutcome::Unrefused;
    }
    // The digest witnesses the actual zeroed bytes before their backing was dropped.
    let zeroed_digest: [u8; 32] = sha2::Sha256::digest([0_u8; 32]).into();
    held_if(
        host::allocation_release_witness(allocation).is_ok_and(|witness| {
            witness.bytes == payload.len() && witness.zeroed_digest == zeroed_digest
        }) && host::allocation_bytes(allocation).is_err(),
    )
}

fn import_row(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
) -> RowOutcome {
    let Some(memory) = tables.memory.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the memory group is absent");
    };
    let Some(import) = memory.import_external_memory else {
        return RowOutcome::NotRun("the memory table is incomplete");
    };
    expect_refusal(
        core_ffi::call_out(GroupFunction::ImportExternalMemory, u64::MAX, |out| {
            import(device, 7, out)
        }),
        RefusalCode::PLUGIN_REFUSED,
    )
}

/// One event, produced the only way this backend can produce one.
///
/// The event these rows observe comes from `execute` — the other function of this ABI that admits a
/// `BackendSubmitIdentity` and answers with an `EventHandle`. Until ABI version 5 that was the
/// only kind of event this backend could produce through an offered group, and nothing offered
/// could wait on it; the queues/events group is offered now, so the wait exists.
fn bound_executable(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
    world: &CpuWorld,
) -> Option<ExecutableHandle> {
    let bind = tables.executable.as_ref().ok()??.bind?;
    let executable = compile(tables, device).ok()?;
    let info = probe_bind(world);
    core_ffi::call(GroupFunction::Bind, || bind(executable, &info)).ok()?;
    Some(executable)
}

/// One execute of one bound executable, under one submission identity.
fn execute_on(
    tables: &tenta_device::plugin::api::PluginTables,
    executable: ExecutableHandle,
    world: &CpuWorld,
    intent: u64,
) -> Option<EventHandle> {
    let execute = tables.executable.as_ref().ok()??.execute?;
    let preconditions = probe_preconditions();
    let contracts = probe_contracts();
    let info = ExecuteInfoRepr {
        struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
        identity: identity(world.security, intent),
        exact_preconditions: SliceRepr::of(&preconditions),
        publication_contracts: SliceRepr::of(&contracts),
        inputs: SliceRepr::empty(),
        outputs: SliceRepr::empty(),
    };
    let witness = ExecuteResultRepr {
        struct_size: 0,
        event: EventHandle::NULL,
        observed_submission_intent: 0,
        observed_precondition_digest: ContentHashRepr::ZERO,
        observed_security: SecurityEnvelope {
            security_context: 0,
            tenant: 0,
        },
        output_bytes_written: u64::MAX,
    };
    let result = core_ffi::call_out_unwitnessed(GroupFunction::Execute, witness, |out| {
        execute(executable, &info, out)
    })
    .ok()?;
    Some(result.event)
}

/// One event, produced the only way this backend can produce one, on a fresh executable.
fn executed_event(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
    world: &CpuWorld,
    intent: u64,
) -> Option<EventHandle> {
    let executable = bound_executable(tables, device, world)?;
    execute_on(tables, executable, world, intent)
}

/// The request accounting of both functions of this ABI that admit a submission identity.
///
/// Two facts, and they are one rule. `execute` is offered and leaves nothing outstanding: the only
/// function in this ABI that retires an `ActiveResource::Request` is `wait_event`, which belongs to
/// the queues/events group this backend may not offer and which `BackendAdapter` does not carry
/// either — so a request admitted by an execute would be one no offered function could ever give
/// back, and `quiesce`, `release_devices` and `detach` would refuse for the life of the process.
/// `submit` admits one and is offered *beside* its `wait_event`, in the same group, so there the
/// pair exists and the wait is what retires it.
///
/// This row calls `submit` through [`crate::plugin::queues_table`] rather than through
/// [`crate::plugin::tables`], which since ABI version 5 is the same table reached two ways. The
/// difference the row is about is "admitted with its retirement" against "admitted without one",
/// and it is `execute` that has no retirement, not `submit`.
fn request_accounting_row(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
    world: &CpuWorld,
) -> RowOutcome {
    // An offered execute, and nothing outstanding behind it.
    let before = host::held(ActiveResource::Request);
    let Some(event) = executed_event(tables, device, world, 300) else {
        return RowOutcome::Unrefused;
    };
    let complete = host::query_event(event);
    let after_execute = host::held(ActiveResource::Request);

    // The unoffered group, where the admission and its retirement are offered together.
    let queues = plugin::queues_table();
    let (Some(create_queue), Some(submit), Some(wait)) =
        (queues.create_queue, queues.submit, queues.wait_event)
    else {
        return RowOutcome::NotRun("the queues table is incomplete");
    };
    let Ok(queue) = core_ffi::call_out(GroupFunction::CreateQueue, QueueHandle::NULL, |out| {
        create_queue(device, 0, out)
    }) else {
        return RowOutcome::Unrefused;
    };
    let submitted = identity(world.security, 302);
    let Ok(submitted_event) = core_ffi::call_out(GroupFunction::Submit, EventHandle::NULL, |out| {
        submit(queue, &submitted, out)
    }) else {
        return RowOutcome::Unrefused;
    };
    let after_submit = host::held(ActiveResource::Request);
    let waited = core_ffi::call(GroupFunction::WaitEvent, || wait(submitted_event, 0));
    let after_wait = host::held(ActiveResource::Request);

    held_if(
        complete == Ok(1)
            && after_execute == before
            && after_submit == before + 1
            && waited.is_ok()
            && after_wait == before,
    )
}

fn cancel_row(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
    world: &CpuWorld,
) -> RowOutcome {
    let Some(event) = executed_event(tables, device, world, 301) else {
        return RowOutcome::Unrefused;
    };
    // The execute that produced this event left nothing outstanding, so this row has nothing to
    // give back: what it checks is that a completed event cannot be cancelled, and that saying so
    // as a refusal is the honest answer rather than an `Ok` that would report stopping work a
    // caller can still observe.
    held_if(
        host::cancel_event(event) == Err(CpuRefusal::ExecutableNotBound)
            && host::held(ActiveResource::Request) == 0,
    )
}

/// The core-side callback the callback row registers. It counts and it does not unwind.
extern "C" fn counting_callback(_identity: *const BackendSubmitIdentity, _context: u32) -> Status {
    crate::plugin::word(|| Status::OK)
}

fn callback_row(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
    world: &CpuWorld,
) -> RowOutcome {
    if host::register_callback(device, counting_callback, 7).is_err() {
        return RowOutcome::Unrefused;
    }
    let Some(executable) = bound_executable(tables, device, world) else {
        host::unregister_callback();
        return RowOutcome::Unrefused;
    };
    let before = host::deliveries();
    let first = execute_on(tables, executable, world, 400);
    // The same submission identity on the same executable. One logical completion means one
    // callback, and the second execute answers with the event the first one produced rather than
    // running again.
    let again = execute_on(tables, executable, world, 400);
    let after = host::deliveries();
    let answered = host::last_callback_status();
    // Not "a wait retired it": the execute admitted no request at all, because no function this
    // backend offers could have retired one.
    let retired = host::held(ActiveResource::Request) == 0;
    host::unregister_callback();
    held_if(
        first.is_some()
            && first == again
            && after == before + 1
            && retired
            // The core's handler answered, and what it answered was read rather than dropped.
            && answered == Some(Status::OK),
    )
}

fn compile(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
) -> PluginResult<ExecutableHandle> {
    let executable = tables
        .executable
        .as_ref()?
        .ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::CompileRegion,
        })?;
    let compile = executable
        .compile_region
        .ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::CompileRegion,
        })?;
    let region = matrix_region();
    let bytes = region.canonical_bytes();
    let artifact = ArtifactRepr::of(region.content_hash(), &bytes);
    core_ffi::call_out(
        GroupFunction::CompileRegion,
        ExecutableHandle::NULL,
        |out| compile(device, &artifact, out),
    )
}

fn binding_schema_row(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
) -> RowOutcome {
    let Some(group) = tables.executable.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the executable group is absent");
    };
    let Some(schema) = group.get_binding_schema else {
        return RowOutcome::NotRun("the executable table is incomplete");
    };
    let Ok(executable) = compile(tables, device) else {
        return RowOutcome::Unrefused;
    };
    match core_ffi::call_out(
        GroupFunction::GetBindingSchema,
        ContentHashRepr::ZERO,
        |out| schema(executable, out),
    ) {
        // A schema that is the region's own address would be a schema that says nothing about the
        // binding; it has to be derived from the region and be a different digest.
        Ok(answer) => held_if(
            answer != ContentHashRepr::ZERO
                && answer.digest != matrix_region().content_hash().digest
                && answer.schema_name == matrix_region().content_hash().schema_name,
        ),
        Err(refusal) => RowOutcome::Violated(refusal.code().0),
    }
}

fn rebind_row(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
    world: &CpuWorld,
) -> RowOutcome {
    let Some(group) = tables.executable.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the executable group is absent");
    };
    let (Some(prepare), Some(publish), Some(abort)) = (
        group.prepare_rebind,
        group.publish_rebind,
        group.abort_rebind,
    ) else {
        return RowOutcome::NotRun("the executable table is incomplete");
    };
    let Ok(executable) = compile(tables, device) else {
        return RowOutcome::Unrefused;
    };
    let info = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: any_profile(),
        carries_exact_requirement: 0,
        security: world.security,
        allocations: SliceRepr::empty(),
    };
    let prepared = core_ffi::call_out(
        GroupFunction::PrepareRebind,
        ExecutableHandle::NULL,
        |out| prepare(executable, &info, out),
    );
    let Ok(candidate) = prepared else {
        return RowOutcome::Unrefused;
    };
    let published = core_ffi::call(GroupFunction::PublishRebind, || {
        publish(executable, candidate)
    });
    // A candidate that was published is gone; aborting it again has to be refused rather than
    // silently accepted, because a second abort would be an abort of something else.
    let aborted_twice = core_ffi::call(GroupFunction::AbortRebind, || abort(candidate));
    held_if(candidate != executable && published.is_ok() && aborted_twice.is_err())
}

fn materialize(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
) -> PluginResult<StateHandle> {
    let group = tables.state.as_ref()?.ok_or(PluginRefusal::MissingOutput {
        function: GroupFunction::MaterializeState,
    })?;
    let materialize = group
        .materialize_state
        .ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::MaterializeState,
        })?;
    let requirement = requirement_for(any_profile());
    core_ffi::call_out(GroupFunction::MaterializeState, StateHandle::NULL, |out| {
        materialize(device, &requirement, out)
    })
}

fn unload_row(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
    ledger: &mut Vec<StateHandle>,
) -> RowOutcome {
    let (Some(group), Some(state_group)) = (
        tables.executable.as_ref().ok().flatten(),
        tables.state.as_ref().ok().flatten(),
    ) else {
        return RowOutcome::NotRun("the executable or state group is absent");
    };
    let (Some(unload), Some(bind_state)) = (group.unload_region, state_group.bind_state) else {
        return RowOutcome::NotRun("the tables are incomplete");
    };
    let (Ok(executable), Ok(state)) = (compile(tables, device), materialize(tables, device)) else {
        return RowOutcome::Unrefused;
    };
    ledger.push(state);
    if core_ffi::call(GroupFunction::BindState, || bind_state(state, executable)).is_err() {
        return RowOutcome::Unrefused;
    }
    expect_refusal(
        core_ffi::call(GroupFunction::UnloadRegion, || unload(executable)),
        RefusalCode::PLUGIN_REFUSED,
    )
}

fn fork_row(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
    ledger: &mut Vec<StateHandle>,
) -> RowOutcome {
    let Some(group) = tables.state.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the state group is absent");
    };
    let (Some(fork), Some(append)) = (group.fork_state, group.append_state) else {
        return RowOutcome::NotRun("the state table is incomplete");
    };
    let Ok(state) = materialize(tables, device) else {
        return RowOutcome::Unrefused;
    };
    ledger.push(state);
    let range = tenta_device::plugin::api::BlockRangeRepr {
        first_block: 0,
        block_count: 2,
        tier: 0,
        reserved: 0,
    };
    let witness = tenta_device::plugin::api::AsyncStateResultRepr {
        struct_size: 0,
        event: EventHandle::NULL,
        block_replica_leases: SliceRepr::empty(),
        representation_generation_lease: 0,
    };
    if core_ffi::call_out_unwitnessed(GroupFunction::AppendState, witness, |out| {
        append(state, &range, out)
    })
    .is_err()
    {
        return RowOutcome::Unrefused;
    }
    let Ok(forked) = core_ffi::call_out(GroupFunction::ForkState, StateHandle::NULL, |out| {
        fork(state, out)
    }) else {
        return RowOutcome::Unrefused;
    };
    ledger.push(forked);
    held_if(
        forked != state
            && host::state_block(forked, 1).is_ok()
            && host::state_block(forked, 1) == host::state_block(state, 1),
    )
}

fn append_row(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
    ledger: &mut Vec<StateHandle>,
) -> RowOutcome {
    let Some(group) = tables.state.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the state group is absent");
    };
    let Some(append) = group.append_state else {
        return RowOutcome::NotRun("the state table is incomplete");
    };
    let Ok(state) = materialize(tables, device) else {
        return RowOutcome::Unrefused;
    };
    ledger.push(state);
    let range = tenta_device::plugin::api::BlockRangeRepr {
        first_block: 0,
        block_count: 3,
        tier: 0,
        reserved: 0,
    };
    let witness = tenta_device::plugin::api::AsyncStateResultRepr {
        struct_size: 0,
        event: EventHandle::NULL,
        block_replica_leases: SliceRepr::empty(),
        representation_generation_lease: 0,
    };
    let answered = core_ffi::call_out_unwitnessed(GroupFunction::AppendState, witness, |out| {
        append(state, &range, out)
    });
    let Ok(result) = answered else {
        return RowOutcome::Unrefused;
    };
    let leases = core_ffi::read_slice(GroupFunction::AppendState, result.block_replica_leases);
    // The three things chapter 34 requires together: the event, one replica lease per block, and
    // the top-level representation generation lease.
    held_if(
        !result.event.is_null()
            && result.representation_generation_lease != 0
            && leases.map(|values| values.len()) == Ok(3),
    )
}

fn import_state_row(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
) -> RowOutcome {
    let Some(group) = tables.state.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the state group is absent");
    };
    let Some(import) = group.import_state else {
        return RowOutcome::NotRun("the state table is incomplete");
    };
    let witness = tenta_device::plugin::api::AsyncStateResultRepr {
        struct_size: 0,
        event: EventHandle::NULL,
        block_replica_leases: SliceRepr::empty(),
        representation_generation_lease: 0,
    };
    let address = hash_of(77);
    expect_refusal(
        core_ffi::call_out_unwitnessed(GroupFunction::ImportState, witness, |out| {
            import(device, &address, out)
        }),
        RefusalCode::PLUGIN_REFUSED,
    )
}

fn release_row(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
    ledger: &mut Vec<StateHandle>,
) -> RowOutcome {
    let Some(group) = tables.state.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the state group is absent");
    };
    let (Some(release), Some(bind_state)) = (group.release_state, group.bind_state) else {
        return RowOutcome::NotRun("the state table is incomplete");
    };
    let (Ok(executable), Ok(state)) = (compile(tables, device), materialize(tables, device)) else {
        return RowOutcome::Unrefused;
    };
    ledger.push(state);
    if core_ffi::call(GroupFunction::BindState, || bind_state(state, executable)).is_err() {
        return RowOutcome::Unrefused;
    }
    expect_refusal(
        core_ffi::call(GroupFunction::ReleaseState, || release(state)),
        RefusalCode::PLUGIN_REFUSED,
    )
}

fn detach_row(
    tables: &tenta_device::plugin::api::PluginTables,
    backend: BackendHandle,
) -> RowOutcome {
    let Some(set_lifecycle) = tables.core.set_lifecycle_phase else {
        return RowOutcome::NotRun("the core table is incomplete");
    };
    // Every state materialised above still holds a lease, so a detach now is a detach with work
    // outstanding.
    let detach_refused = core_ffi::call(GroupFunction::SetLifecyclePhase, || {
        set_lifecycle(backend, LifecyclePhase::Detached.as_repr())
    })
    .is_err();
    held_if(host::held(ActiveResource::Lease) > 0 && detach_refused)
}

fn draining_row(
    tables: &tenta_device::plugin::api::PluginTables,
    backend: BackendHandle,
    device: DeviceHandle,
    states: &[StateHandle],
) -> RowOutcome {
    let Some(group) = tables.state.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the state group is absent");
    };
    let (Some(release), Some(bind_state)) = (group.release_state, group.bind_state) else {
        return RowOutcome::NotRun("the state table is incomplete");
    };
    let Some(set_lifecycle) = tables.core.set_lifecycle_phase else {
        return RowOutcome::NotRun("the core table is incomplete");
    };
    if core_ffi::call(GroupFunction::SetLifecyclePhase, || {
        set_lifecycle(backend, LifecyclePhase::Draining.as_repr())
    })
    .is_err()
    {
        return RowOutcome::Unrefused;
    }
    // From here nothing new is admitted, and that is checked before anything is given back.
    let refused_while_draining = matches!(
        materialize(tables, device),
        Err(PluginRefusal::PluginRefused {
            status: Status::DRAINING,
            ..
        })
    );
    // Quiescing is only true when nothing is outstanding, so it is refused while the leases are
    // still held and allowed once they are not. That ordering is the whole of "waits for leases".
    let refused_before_drain = core_ffi::call(GroupFunction::SetLifecyclePhase, || {
        set_lifecycle(backend, LifecyclePhase::Quiesced.as_repr())
    })
    .is_err();
    // A state may appear twice in the ledger — a fork and its source both go in — so an individual
    // release is allowed to refuse a handle that is already gone. What has to hold is the state
    // afterwards, and `drained` below is what asserts it: every lease, every request and every
    // callback given back.
    for state in states {
        // A null executable is the unbind, which is what lets a bound state be released at all.
        let unbound = core_ffi::call(GroupFunction::BindState, || {
            bind_state(*state, ExecutableHandle::NULL)
        });
        if unbound.is_ok() {
            let released = core_ffi::call(GroupFunction::ReleaseState, || release(*state));
            if released.is_err() {
                return RowOutcome::Unrefused;
            }
        }
    }
    let drained = host::held(ActiveResource::Lease) == 0
        && host::held(ActiveResource::Request) == 0
        && host::held(ActiveResource::Callback) == 0;
    held_if(
        refused_while_draining
            && refused_before_drain
            && drained
            && core_ffi::call(GroupFunction::SetLifecyclePhase, || {
                set_lifecycle(backend, LifecyclePhase::Quiesced.as_repr())
            })
            .is_ok()
            && core_ffi::call(GroupFunction::SetLifecyclePhase, || {
                set_lifecycle(backend, LifecyclePhase::Released.as_repr())
            })
            .is_ok()
            && core_ffi::call(GroupFunction::SetLifecyclePhase, || {
                set_lifecycle(backend, LifecyclePhase::Detached.as_repr())
            })
            .is_ok()
            && host::may_unload()
            && host::phase() == LifecyclePhase::Detached,
    )
}

/// The content address of the region both matrices use.
#[must_use]
pub fn matrix_region_address() -> ContentHashRepr {
    matrix_region().content_hash()
}

/// The artifact descriptor of the region both matrices use, backed by static canonical bytes.
#[must_use]
pub fn matrix_region_artifact() -> ArtifactRepr {
    static BYTES: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    let slice = BYTES.get_or_init(|| matrix_region().canonical_bytes());
    ArtifactRepr::of(matrix_region_address(), slice)
}

/// A fallback profile reference, for the one path where building the real one could fail.
fn any_profile() -> ProfileRefRepr {
    cpu_state_profile().unwrap_or(ProfileRefRepr {
        name: [0; 32],
        name_len: 0,
        version: 1,
        body_hash: ContentHashRepr::ZERO,
        schema_ref: ContentHashRepr::ZERO,
    })
}

/// The exact preconditions a probe execute carries.
#[must_use]
pub fn probe_preconditions() -> Vec<StateRepresentationRequirementRepr> {
    vec![requirement_for(any_profile())]
}

/// The publication contracts a probe execute carries.
#[must_use]
pub fn probe_contracts() -> Vec<ContentHashRepr> {
    vec![hash_of(4)]
}

/// One execute, for a probe that is about something other than the execute's own shape.
#[must_use]
pub fn execute_probe(world: &CpuWorld) -> ExecuteInfoRepr {
    ExecuteInfoRepr {
        struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
        identity: identity(world.security, 900),
        exact_preconditions: SliceRepr::empty(),
        publication_contracts: SliceRepr::empty(),
        inputs: SliceRepr::empty(),
        outputs: SliceRepr::empty(),
    }
}

/// One bind that carries the stable constraint and nothing that belongs to a submission.
#[must_use]
pub fn probe_bind(world: &CpuWorld) -> BindInfoRepr {
    BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: any_profile(),
        carries_exact_requirement: 0,
        security: world.security,
        // No stable allocations: this backend's regions are content-addressed and carry their own
        // backing, so a bind names a constraint and nothing else. The rows that do declare buffers
        // declare them per execute.
        allocations: SliceRepr::empty(),
    }
}

/// One submission carrying a tenant that is not the one the device was opened under.
#[must_use]
pub fn foreign_identity(world: &CpuWorld) -> BackendSubmitIdentity {
    identity(world.other_tenant, 901)
}

/// One well-formed submission under the device's own security context.
///
/// Public because `every_offered_new_work_function_is_refused_while_draining` drives `submit`, and
/// a refusal that came from a malformed identity rather than from the drain would be the test
/// passing for the wrong reason.
#[must_use]
pub fn own_identity(world: &CpuWorld) -> BackendSubmitIdentity {
    identity(world.security, 902)
}
