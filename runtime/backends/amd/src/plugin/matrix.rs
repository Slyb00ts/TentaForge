// =============================================================================
// File: matrix.rs
// Description: Chapter 36's backend conformance rows, run against the AMD backend. One suite through
//              the adapter contract, one through the raw tables.
// Example: matrix::through_adapter(&mut adapter, &AmdWorld::on(device))?
// =============================================================================

//! Two matrices for the AMD backend:
//!
//! [`through_adapter`] exercises the backend through `&mut dyn BackendAdapter`, verifying that all
//! required contracts (Discovery, CapabilityVerifier, TelemetryHealth, Memory, Graphs, BindingAbi,
//! Kernels, SlotLifecycle) hold identically regardless of hosting mode.
//!
//! [`through_tables`] exercises direct C ABI function table entries, recording the properties
//! and refusals of functions exposed through the versioned tables.

use crate::plugin::capability;
use crate::plugin::executor::AMD_ADAPTER_PATH_KIND;
use crate::plugin::hosting::AMD_BACKEND_NAME;
use crate::plugin::tables;
use sha2::{Digest, Sha256};
use tenta_conformance::backend_matrix::{
    BackendConformanceMatrix, ConformanceArea, MatrixRow, RowOutcome, RowReach,
};
use tenta_device::plugin::api::{BackendCreateInfo, BindInfoRepr, DeviceListRepr, ExecuteInfoRepr};
use tenta_device::plugin::binding::{ExactRelocation, ExecuteRequest};
use tenta_device::plugin::conformance::{
    CheckOutcome, chained_greedy_follows_declaration, chained_sampled_follows_declaration,
    chained_sampled_host_rules_hold, conformance_shape, conformance_unit_shape,
    precondition_digest, prefix_spill_follows_declaration,
    prefix_transfer_async_follows_declaration, refusal_reason_follows_declaration,
    seat_spill_and_stage_working_set_follow_declaration, unit_tiers_follows_declaration,
    unit_tiers_host_rules_hold,
};
use tenta_device::plugin::error::{PluginRefusal, PluginResult, RefusalCode};
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::{CapabilityPredicate, GroupFunction};
use tenta_device::plugin::hosting::{BackendAdapter, ExecutionBuffers, WorkerTransport};
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::repr::{
    ArtifactRepr, BackendHandle, BackendSubmitIdentity, CHAINED_TOKEN_GIVEN, ChainedStepRepr,
    ContentHashRepr, DeviceHandle, EventHandle, ExecutableHandle, ExecutionBufferRepr,
    GreedyPickRepr, KvBlockBytesRepr, KvLayoutRepr, ModelHandle, ModelShapeRepr, MoeShapeRepr,
    MutSliceRepr, OperationAttemptKeyRepr, ProfileRefRepr, RefusalReasonRepr, SeatContextRepr,
    SecurityEnvelope, SliceRepr, StateRepresentationRequirementRepr, StreamShapeRepr,
    SuppressedTokensRepr, WorkspaceHandle,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

/// The fixture every row of both matrices runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AmdWorld {
    pub physical_device: u64,
    pub security: SecurityEnvelope,
    pub other_context: SecurityEnvelope,
    pub other_tenant: SecurityEnvelope,
}

impl AmdWorld {
    /// The world on one named card.
    ///
    /// The card is a parameter and not an environment read inside this function, so the caller
    /// resolves it once for the whole run and where a refusal is a failure with a message. What the
    /// previous shape did, it did through `AmdWorld::fixed`: a value the environment could not be
    /// read as silently became the *second* card, a guess about which silicon the run is about, made
    /// where nobody could see it. The host's selection is the only thing that names the card, so naming it is
    /// the caller's to get wrong out loud rather than this constructor's to guess at quietly.
    ///
    /// The physical device is the `gpu_id` the KFD topology reports for the card's PCI address now
    /// (ADR-0030 point 6), so a host that does not have the card is refused here.
    pub fn on(device: crate::discovery::Device) -> Result<Self, crate::discovery::DiscoveryError> {
        let physical_device = u64::from(crate::discovery::locate(device)?.gpu_id);
        Ok(Self {
            physical_device,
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
        })
    }

    /// The capability bitset this backend must report.
    #[must_use]
    pub fn expected_predicates(&self) -> u128 {
        capability::declared_predicates().bits()
    }

    /// The compliance scopes this backend must report.
    #[must_use]
    pub fn expected_scopes(&self) -> u32 {
        capability::amd_scopes().flags().bits()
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
pub const AMD_FIXTURE: &str = "amd-tables";

/// Requirement names, stated once.
pub mod requirement {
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
    pub const QUEUE_CREATED: &str = "a queue is created through the declared queues/events group";
    pub const QUEUE_SUBMISSION: &str = "a submission on that queue answers with an event";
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
    pub const DESTROY_HELD: &str =
        "destroy is refused while an executable and a state are still live";
    pub const DRAINING_ORDER: &str =
        "draining refuses new work, then quiesces, then releases, then detaches";

    pub const PROBE_LISTS: &str = "probe lists exactly the devices the backend has";
    pub const DESCRIPTOR_PATH: &str = "a device descriptor names its adapter path";
    pub const DEVICE_LIST_HELD: &str = "a device list still held blocks detach";
    pub const COPY_MOVES_BYTES: &str = "a copy moves the bytes of one allocation into another";
    pub const FREE_ZEROES: &str = "freeing an allocation zeroes the bytes it held";
    pub const IMPORT_REFUSED: &str =
        "importing external memory is refused, because no shared address space was declared";
    pub const BINDING_SCHEMA: &str =
        "a binding schema is a content address derived from the region";
    pub const REBIND: &str = "a prepared rebind is a second executable, published or aborted";
    pub const UNLOAD_REGION: &str = "unloading an executable succeeds";
    pub const OPTIONAL_METRICS: &str =
        "the two optional metrics are null and registration still admits";

    pub const REFUSAL_REASON_NONE: &str =
        "a device that has refused nothing answers an admitted record with no reason";
    pub const REFUSAL_REASON_NAMES_RULE: &str =
        "a refused word leaves its device a closed code and a bounded sentence naming the rule";
    pub const REFUSAL_REASON_PER_DEVICE: &str = "a second open device keeps its own refusal reason";

    pub const CHAINED_GREEDY_DECLARED: &str = "the chained greedy words on a seat and an executable nobody holds are refused, never \
         answered and never fenced (conformance check 48)";

    pub const CHAINED_SAMPLED_DECLARED: &str = "the chained sampled picks' words on a seat and an executable nobody holds are \
         refused, never answered and never fenced, and the host's rules for them hold (conformance check 59)";

    pub const UNIT_TIERS_DECLARED: &str = "the unit-tier plan of the routed conformance shape is admitted or refused INVALID, and \
         a plan about no manifest or past the profile bound, homes on a load nobody began and the \
         tiers of a seat nobody holds are never answered, never fenced (conformance check 51)";

    pub const PREFIX_TRANSFER_ASYNC_DECLARED: &str = "a poll, a collect and the limits of the asynchronous transfers on \
         a workspace nobody holds are refused for their ownership, never answered and never fenced, and the host's \
         admission refuses every broken poll, collect and limits record (conformance check 53)";

    pub const SEAT_SPILL_AND_STAGE_WORKING_SET_DECLARED: &str = "a spill of a seat on a workspace nobody \
         holds and a stage working-set question of no stages are refused, never answered and never fenced \
         (conformance check 54)";

    pub const PREFIX_SPILL_DECLARED: &str = "a spill of a cached prefix on a share naming no workspace, of one \
         block and of none, is refused for its ownership, never answered and never fenced, and the host's \
         admission refuses every broken share (conformance check 55)";
}

mod reason {
    pub const NO_PROBE: &str = "BackendAdapter has no probe or get_descriptor";
    pub const NO_MEMORY: &str = "BackendAdapter has no device-to-device copy";
    pub const NO_EXECUTABLE_LIFECYCLE: &str =
        "BackendAdapter has no unload_region, get_binding_schema or rebind";
    pub const NO_TABLE_SHAPE: &str = "the adapter contract does not expose the function table";
}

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

/// Holds only when the backend refused *and* the refusal crossed as this status.
///
/// [`expect_refusal`] compares a [`RefusalCode`], and for the refusals these rows meet the code is
/// the coarser of the two: `PluginRefusal::code()` answers `RefusalCode::PLUGIN_REFUSED` for a
/// refusal bridged from a status the plugin named — and **every refusal these rows meet is one of
/// those** — whatever that status was, and which one it was lives in `PluginRefusal::status()`. A
/// row that asked only for the code would hold on `BUSY`, on `DRAINING` and on `INVALID` alike —
/// that is, on exactly the "some error" it claims not to be asking for.
///
/// **The qualifier above is load-bearing, and not every variant collapses.** `LateUnsupported`,
/// `PluginPanicked` and `UnknownStatus` each carry their own code, so a claim about `code()` in
/// general — a `code()` "collapses every refusal to one code" — would be false; the rows this doc is
/// about meet none of the three. The scoping is in the sentence rather than in a paragraph after it,
/// because a reader who takes the clause alone has already read it wrong once: the flat form of this
/// claim has been corrected here twice.
///
/// **How far the status narrows, exactly.** `DRAINING` and `BUSY` are each produced by one variant
/// of [`AmdPluginRefusal`], so a row asking for one of those pins the kind of refusal and fails on
/// any other. `INVALID` is not like that: twelve variants map to it, so an `INVALID` arm pins *the
/// family* and not the variant inside it. Measured: a mutant answering the detach with
/// `UnknownHandle` — a refusal that has nothing to do with lifecycle order — still renders this row
/// `held`. The finer discriminator would have to cross the ABI, and the bridged refusal carries a
/// status, not a variant; so this is the tightest comparison the boundary can support, and it is
/// written here as that rather than as "which refusal this is".
fn expect_refusal_status<T>(answer: PluginResult<T>, expected: Status) -> RowOutcome {
    match answer {
        Ok(_) => RowOutcome::Unrefused,
        Err(refusal) if refusal.status() == expected => RowOutcome::Held,
        Err(refusal) => RowOutcome::Violated(refusal.code().0),
    }
}

/// Folds several outcomes into one: the first that did not hold, or `held` when all did.
///
/// A row is one outcome but a rule may have several steps, and a row that collapsed them into a
/// conjunction of `is_err()` booleans would report *unrefused* for a step the backend answered with
/// a refusal of the wrong kind. Each step keeps its own answer through [`expect_ok`],
/// [`expect_refusal`] or [`expect_refusal_status`], and the first step that disagrees is the one
/// reported. What a failing step renders is the refusal's *code*, because that is what a
/// [`RowOutcome::Violated`] carries: a row whose steps are separated by status fails on the wrong
/// kind all the same — the separation is what buys that — while its render stays a code, which names
/// the kind of failure at most and never the step.
fn all_held(outcomes: &[RowOutcome]) -> RowOutcome {
    outcomes
        .iter()
        .find(|outcome| !matches!(outcome, RowOutcome::Held))
        .copied()
        .unwrap_or(RowOutcome::Held)
}

/// A row of one of the device crate's conformance checks, rendered in this matrix's terms.
fn row_of(outcome: CheckOutcome) -> RowOutcome {
    match outcome {
        CheckOutcome::Held => RowOutcome::Held,
        CheckOutcome::Violated(code) => RowOutcome::Violated(code.0),
        CheckOutcome::Unrefused => RowOutcome::Unrefused,
        // `CheckOutcome` is non-exhaustive; an outcome this matrix does not know is not held.
        _ => RowOutcome::Violated(RefusalCode::PLUGIN_REFUSED.0),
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
    let name = b"tentaforge.amd-matrix";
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

fn any_profile() -> ProfileRefRepr {
    ProfileRefRepr::new(
        capability::AMD_OPERATOR_PROFILE,
        capability::AMD_OPERATOR_PROFILE_VERSION,
        hash_of(1),
        hash_of(2),
    )
    .unwrap_or(ProfileRefRepr {
        name: [0; 32],
        name_len: 0,
        version: 1,
        body_hash: ContentHashRepr::ZERO,
        schema_ref: ContentHashRepr::ZERO,
    })
}

fn requirement_for(profile: ProfileRefRepr) -> StateRepresentationRequirementRepr {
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

pub fn matrix_artifact() -> (ContentHashRepr, Vec<u8>) {
    let bytes = b"tentaforge.amd-native-kfd.matrix.artifact.payload".to_vec();
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    let mut hash = hash_of(100);
    hash.digest = digest;
    (hash, bytes)
}

/// The rows that go through the BackendAdapter contract.
pub fn through_adapter<A: WorkerTransport>(
    adapter: &mut A,
    world: &AmdWorld,
) -> PluginResult<BackendConformanceMatrix> {
    let hosting = adapter.hosting().as_str();
    let mut matrix = BackendConformanceMatrix::new(AMD_BACKEND_NAME, hosting);
    let mut row =
        |area: ConformanceArea, requirement: &'static str, test: &'static str, outcome| {
            matrix.push(MatrixRow::new(
                area,
                requirement,
                test,
                AMD_FIXTURE,
                RowReach::Adapter,
                outcome,
            ));
        };

    let generation = u32::try_from(adapter.generation()).unwrap_or(u32::MAX);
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

    let expected = world.expected_predicates();
    let expected_scopes = world.expected_scopes();
    row(
        ConformanceArea::CapabilityVerifier,
        requirement::CAPABILITIES_EXACT,
        "capabilities_are_exactly_the_declared_set",
        match adapter.capabilities(device) {
            Ok(blob) => held_if(
                blob.predicate_bits() == expected
                    && blob.compliance_scopes == expected_scopes
                    && expected_scopes != 0,
            ),
            Err(refusal) => RowOutcome::Violated(refusal.code().0),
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
    let queue_event = match &queue {
        Ok(handle) => match adapter.submit(*handle, &identity(world.security, 209), &[]) {
            Ok(event) => {
                row(
                    ConformanceArea::Events,
                    requirement::QUEUE_SUBMISSION,
                    "the_queues_group_registers_on_the_scope_that_defines_it",
                    held_if(!event.is_null()),
                );
                Some(event)
            }
            Err(refusal) => {
                row(
                    ConformanceArea::Events,
                    requirement::QUEUE_SUBMISSION,
                    "the_queues_group_registers_on_the_scope_that_defines_it",
                    RowOutcome::Violated(refusal.code().0),
                );
                None
            }
        },
        Err(refusal) => {
            row(
                ConformanceArea::Events,
                requirement::QUEUE_SUBMISSION,
                "the_queues_group_registers_on_the_scope_that_defines_it",
                RowOutcome::Violated(refusal.code().0),
            );
            None
        }
    };
    if let Some(event) = queue_event {
        adapter.wait_event(event, u64::MAX)?;
    }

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

    refusal_reason_rows(adapter, backend, device, world, &mut row)?;

    // **Check 48** (ABI 44 group 41): the enqueue on a seat context and an executable nobody holds,
    // and the collect of a ticket nobody enqueued, as the device crate's suite asks them.
    let chained_seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: world.security,
        device_incarnation: device.generation().max(1),
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        slot: 0,
        reserved: 0,
    };
    let chained_step = ChainedStepRepr {
        struct_size: std::mem::size_of::<ChainedStepRepr>(),
        slot: 0,
        token: 1,
        position: 0,
        token_source: CHAINED_TOKEN_GIVEN,
        reserved: 0,
    };
    let enqueued =
        adapter.enqueue_step_greedy(ExecutableHandle::NULL, &chained_seat, &[chained_step], 1);
    let mut picks = [GreedyPickRepr::default(); 1];
    let collected = adapter.collect_step_greedy(ExecutableHandle::NULL, 2, &mut picks);
    let chained_mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::ModelExecutionState.bit())
        | (1 << CapabilityPredicate::AsyncStep.bit())
        | (1 << CapabilityPredicate::GreedyRows.bit())
        | (1 << CapabilityPredicate::ChainedGreedy.bit());
    row(
        ConformanceArea::CapabilityVerifier,
        requirement::CHAINED_GREEDY_DECLARED,
        "chained_greedy_follows_declaration",
        row_of(chained_greedy_follows_declaration(
            world.expected_predicates() & chained_mask == chained_mask,
            &enqueued,
            &collected,
            adapter.terminally_fenced(),
        )),
    );

    // **Check 59** (ABI 70): the chained sampled picks' words, asked as check 48 asks the greedy ones.
    let sampled_draw = tenta_device::plugin::repr::SamplingParamsRepr {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 0,
        soft_cap: 0.0,
        seed: 1,
        position: 0,
    };
    let enqueued_picks = adapter.enqueue_step_picks(
        ExecutableHandle::NULL,
        &chained_seat,
        &[chained_step],
        &[tenta_device::plugin::repr::SAMPLED_KIND_SAMPLED],
        &[sampled_draw],
        3,
    );
    let mut drawn = [tenta_device::plugin::repr::SampledPickRepr::default(); 1];
    let collected_picks =
        adapter.collect_step_picks(ExecutableHandle::NULL, 4, &mut [], &mut drawn);
    let sampled_mask = chained_mask
        | (1 << CapabilityPredicate::SampledRows.bit())
        | (1 << CapabilityPredicate::ChainedSampled.bit());
    row(
        ConformanceArea::CapabilityVerifier,
        requirement::CHAINED_SAMPLED_DECLARED,
        "chained_sampled_follows_declaration",
        row_of(chained_sampled_follows_declaration(
            world.expected_predicates() & sampled_mask == sampled_mask,
            &enqueued_picks,
            &collected_picks,
            chained_sampled_host_rules_hold(),
            adapter.terminally_fenced(),
        )),
    );

    // Conformance check 53 (ABI 54): the asynchronous transfer words on a workspace nobody holds.
    let transfer_poll = adapter.poll_transfer(&chained_seat, 1);
    let transfer_collect = adapter.collect_transfer(&chained_seat, 1);
    let transfer_limits = adapter.get_transfer_async_limits(&chained_seat);
    let transfer_mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::ModelExecutionState.bit())
        | (1 << CapabilityPredicate::PrefixTransfer.bit())
        | (1 << CapabilityPredicate::PrefixTransferAsync.bit());
    row(
        ConformanceArea::CapabilityVerifier,
        requirement::PREFIX_TRANSFER_ASYNC_DECLARED,
        "prefix_transfer_async_follows_declaration",
        row_of(prefix_transfer_async_follows_declaration(
            world.expected_predicates() & transfer_mask == transfer_mask,
            &transfer_poll,
            &transfer_collect,
            &transfer_limits,
            adapter.terminally_fenced(),
        )),
    );

    // Conformance check 54 (ABI 56): a spill on a workspace nobody holds, a stage question of none.
    let spill = adapter.spill_seat(&chained_seat, 1);
    let stage = adapter
        .plan_stage_working_set(device, &conformance_shape(), None, None, 1, 16, &[], &[])
        .map(|answers| answers.len() as u64);
    let spill_mask = (1 << CapabilityPredicate::SeatLifecycle.bit())
        | (1 << CapabilityPredicate::OneBudgetPool.bit())
        | (1 << CapabilityPredicate::SeatSpill.bit());
    let stage_mask = (1 << CapabilityPredicate::DeviceSpan.bit())
        | (1 << CapabilityPredicate::ComputePrecision.bit())
        | (1 << CapabilityPredicate::StageWorkingSet.bit());
    row(
        ConformanceArea::CapabilityVerifier,
        requirement::SEAT_SPILL_AND_STAGE_WORKING_SET_DECLARED,
        "seat_spill_and_stage_working_set_follow_declaration",
        row_of(seat_spill_and_stage_working_set_follow_declaration(
            (
                world.expected_predicates() & spill_mask == spill_mask,
                world.expected_predicates() & stage_mask == stage_mask,
            ),
            (&spill, &stage),
            adapter.terminally_fenced(),
        )),
    );

    // Conformance check 55 (ABI 59): a prefix spill on a share naming no workspace, of one block and none.
    let share = tenta_device::plugin::repr::PrefixShareRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::PrefixShareRepr>(),
        security: chained_seat.security,
        device_incarnation: chained_seat.device_incarnation,
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        slot: 0,
        scope: tenta_device::plugin::repr::PrefixShareRepr::SCOPE_CONTEXT,
        handle: 1,
        positions: 0,
        owner_tenant: chained_seat.security.tenant,
        owner_context: chained_seat.security.security_context,
    };
    let spill_one = adapter.spill_prefix(&share, 1);
    let spill_none = adapter.spill_prefix(&share, 0);
    let prefix_mask = (1 << CapabilityPredicate::CacheSharing.bit())
        | (1 << CapabilityPredicate::OneBudgetPool.bit())
        | (1 << CapabilityPredicate::PrefixSpill.bit());
    row(
        ConformanceArea::CapabilityVerifier,
        requirement::PREFIX_SPILL_DECLARED,
        "prefix_spill_follows_declaration",
        row_of(prefix_spill_follows_declaration(
            world.expected_predicates() & prefix_mask == prefix_mask,
            (&spill_one, &spill_none),
            adapter.terminally_fenced(),
        )),
    );

    // Conformance check 51 (ABI 47): the unit-tier words, as the device crate's suite asks them.
    let unit_shape = conformance_unit_shape();
    let unit_hash = ContentHashRepr::of(&tenta_core_types::ContentHash::new(
        tenta_core_types::SchemaId::new("plugin-conformance", 1).expect("a schema"),
        [51; 32],
    ))
    .expect("an address");
    let unit_manifest = b"plugin-conformance-manifest";
    let unit_plan = adapter.plan_unit_tiers(device, &unit_shape, unit_manifest, unit_hash, &[]);
    let unit_no_manifest = adapter
        .plan_unit_tiers(device, &unit_shape, &[], unit_hash, &[])
        .map(|_| ());
    let unit_past_bound = adapter
        .plan_unit_tiers(
            device,
            &unit_shape,
            unit_manifest,
            unit_hash,
            &vec![1_u32; tenta_device::plugin::repr::UNIT_PROFILE_MAX_COUNTS + 1],
        )
        .map(|_| ());
    let mut unit_homes = tenta_device::plugin::repr::UnitHomesRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::UnitHomesRepr>(),
        classes: [tenta_device::plugin::repr::UnitHomeCountsRepr::default();
            tenta_device::plugin::repr::UNIT_CLASSES],
        card_pool_slots: 0,
        host_cache_slots: 0,
        profile_present: 0,
        reserved: 0,
        profile: ContentHashRepr::ZERO,
    };
    unit_homes.classes[tenta_device::plugin::repr::UNIT_CLASS_EXPERT].card = 24;
    let unit_stray_load =
        adapter.set_unit_homes(
            tenta_device::plugin::repr::ModelLoadHandle::NULL,
            &tenta_device::plugin::repr::ModelLoadContextRepr {
                struct_size: std::mem::size_of::<tenta_device::plugin::repr::ModelLoadContextRepr>()
                    as u64,
                security: world.security,
                device_incarnation: device.generation(),
                // No load was begun, so no source operation is named: the word must be refused
                // whatever this context says.
                source_operation: tenta_device::plugin::repr::SourceOperationContext {
                    struct_size: std::mem::size_of::<
                        tenta_device::plugin::repr::SourceOperationContext,
                    >() as u64,
                    revision: 1,
                    reserved: 0,
                    endpoint_id: 1,
                    parent_incarnation: 1,
                    row_id: 0,
                    row_incarnation: 0,
                    transport_incarnation: 1,
                    operation_nonce: 0,
                },
            },
            &unit_homes,
        );
    let unit_stray_seat = adapter
        .get_unit_tiers(&SeatContextRepr {
            device_incarnation: device.generation().max(1),
            ..chained_seat
        })
        .map(|_| ());
    let unit_mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::WeightStreaming.bit())
        | (1 << CapabilityPredicate::UnitTiers.bit());
    row(
        ConformanceArea::CapabilityVerifier,
        requirement::UNIT_TIERS_DECLARED,
        "unit_tiers_follows_declaration",
        row_of(unit_tiers_follows_declaration(
            world.expected_predicates() & unit_mask == unit_mask,
            &unit_plan,
            &[
                unit_no_manifest,
                unit_past_bound,
                unit_stray_load,
                unit_stray_seat,
            ],
            unit_tiers_host_rules_hold(),
            adapter.terminally_fenced(),
        )),
    );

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

    row(
        ConformanceArea::Graphs,
        requirement::UNKNOWN_REGION,
        "unknown_region_address_is_refused",
        expect_refusal(
            adapter.compile_region(device, &ArtifactRepr::from_hash(hash_of(200))),
            RefusalCode::PLUGIN_REFUSED,
        ),
    );
    let (artifact_hash, bytes) = matrix_artifact();
    let executable = adapter.compile_region(device, &ArtifactRepr::of(artifact_hash, &bytes))?;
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

    let sink = adapter.alloc(device, 4096);
    let declared = match &sink {
        Ok(allocation) => vec![ExecutionBufferRepr::new(
            *allocation,
            0,
            4096,
            0,
            ExecutionBufferRepr::ACCESS_WRITE,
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
        Ok(allocation) => vec![ExecutionBufferRepr::new(
            allocation ^ 0x5555,
            0,
            4096,
            0,
            ExecutionBufferRepr::ACCESS_WRITE,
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

    row(
        ConformanceArea::SlotLifecycle,
        requirement::DESTROY_HELD,
        "destroy_with_live_resources_is_refused",
        expect_refusal(adapter.destroy(backend), RefusalCode::PLUGIN_REFUSED),
    );

    // Each step of the order is asked for its exact answer, not for "some error" — and for these
    // refusals the exact answer is the *status*, because every plugin refusal carries the same code
    // and only the status separates them. Measured on this host's card: work during a drain crosses
    // as `DRAINING`, a quiesce with the device still open crosses as `BUSY` (something is still
    // live, ask again). A detach straight from draining never reaches the plugin: since ADR-0029 this
    // unregistered adapter mirrors the phase and refuses it as `LIFECYCLE_OUT_OF_ORDER` (that
    // transition never becomes legal by waiting). The producer's own out-of-order refusal is
    // reached by the table matrix instead. The device stays open across the two out-of-order
    // attempts on purpose — quiescing is the step that requires it closed, and this row is what
    // says the backend does not quietly take it early.
    row(
        ConformanceArea::SlotLifecycle,
        requirement::DRAINING_ORDER,
        "draining_then_detach",
        all_held(&[
            expect_ok(adapter.set_lifecycle_phase(backend, LifecyclePhase::Draining)),
            expect_refusal_status(adapter.alloc(device, 64), Status::DRAINING),
            expect_refusal_status(
                adapter.set_lifecycle_phase(backend, LifecyclePhase::Quiesced),
                Status::BUSY,
            ),
            expect_refusal(
                adapter.set_lifecycle_phase(backend, LifecyclePhase::Detached),
                RefusalCode::LIFECYCLE_OUT_OF_ORDER,
            ),
        ]),
    );

    Ok(matrix)
}

/// A dense shape this backend's dense engine runs (a Llama 3 8B's), for the placement words the
/// refusal-reason rows provoke: refused for its encoding pair, never for the shape.
fn refusing_shape() -> ModelShapeRepr {
    ModelShapeRepr {
        struct_size: std::mem::size_of::<ModelShapeRepr>(),
        layers: 32,
        hidden: 4096,
        feed_forward: 14_336,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        kv_elements: 1024,
        rotary_dim: 128,
        rope_base_bits: 500_000.0_f32.to_bits(),
        epsilon_bits: 1e-5_f32.to_bits(),
        context: 32_768,
        vocabulary: 128_256,
        recurrence_present: 0,
        recurrence_reserved: 0,
        gdp: [0; 4],
        recurrence_state: 0,
        recurrence_key_heads: 0,
        recurrence_value_heads: 0,
        recurrence_conv_kernel: 0,
        recurrence_full_attention_interval: 0,
        moe: MoeShapeRepr::NONE,
        stream: StreamShapeRepr::NONE,
        kv_layout: KvLayoutRepr::NONE,
        suppressed: SuppressedTokensRepr::NONE,
    }
}

/// **Check 46 (ABI 42 group 39, `get_refusal_reason`) on the card, through the adapter**: every
/// answer is held to the device crate's own rule ([`refusal_reason_follows_declaration`]: declared,
/// an admitted record; never a fence) and then to what the record must say.
///
/// The refusals are provoked the card-light way: `get_kv_block_bytes` for an encoding pair the
/// host defines and no reader of this backend reads beside a dense model (keys E4M3 beside half
/// values, then E4M3 beside E4M3), refused by arithmetic over the shape before any card memory is
/// touched. A second device is opened on the same card so the record is shown to be the device's
/// own: the first device's refusal leaves the second's record `NONE`, and the second's refusal
/// leaves the first's sentence standing. The second device is closed again, so the rows after
/// these see the matrix they always saw.
fn refusal_reason_rows(
    adapter: &mut dyn BackendAdapter,
    backend: BackendHandle,
    device: DeviceHandle,
    world: &AmdWorld,
    row: &mut impl FnMut(ConformanceArea, &'static str, &'static str, RowOutcome),
) -> PluginResult<()> {
    let declared =
        world.expected_predicates() & (1 << CapabilityPredicate::RefusalReason.bit()) != 0;
    // The check's rule, then the record's own admission: an answer that is not `OK` is the
    // check's outcome and nothing more is read of it.
    let ask = |adapter: &mut dyn BackendAdapter, device: DeviceHandle| {
        let answer = adapter.refusal_reason(device);
        let outcome = row_of(refusal_reason_follows_declaration(
            declared,
            &answer,
            adapter.terminally_fenced(),
        ));
        match answer {
            Ok(record) if outcome == RowOutcome::Held => match record.admit() {
                Ok(()) => (RowOutcome::Held, Some(record)),
                Err(refusal) => (RowOutcome::Violated(refusal.code().0), None),
            },
            _ => (outcome, None),
        }
    };
    let none = |record: &RefusalReasonRepr| {
        record.code == RefusalReasonRepr::NONE && record.detail_len == 0
    };
    // What a refusal's record must be: a closed, nonzero code, a sentence within the buffer that is
    // UTF-8 and names the rule this backend refused by.
    let names = |record: &RefusalReasonRepr, code: u32, rule: &str| {
        record.code == code
            && record.code != RefusalReasonRepr::NONE
            && RefusalReasonRepr::code_name(record.code).is_some()
            && record.detail_len as usize <= RefusalReasonRepr::DETAIL_BYTES
            && record.text().is_some_and(|text| text.contains(rule))
    };

    let (outcome, first_before) = ask(adapter, device);
    row(
        ConformanceArea::TelemetryHealth,
        requirement::REFUSAL_REASON_NONE,
        "refusal_reason_of_a_fresh_device_is_none",
        if outcome == RowOutcome::Held {
            held_if(first_before.as_ref().is_some_and(none))
        } else {
            outcome
        },
    );

    let second = adapter.open_device(backend, world.physical_device, world.security)?;
    let shape = refusing_shape();
    let first_rule = format!(
        "no reader of this backend reads keys encoded {} beside values encoded {}",
        KvBlockBytesRepr::ENCODING_FP8_E4M3,
        KvBlockBytesRepr::ENCODING_FP16
    );
    let first_refused = adapter.kv_block_bytes(
        device,
        &shape,
        KvBlockBytesRepr::ENCODING_FP8_E4M3,
        KvBlockBytesRepr::ENCODING_FP16,
    );
    let (first_outcome, first_record) = ask(adapter, device);
    let (second_outcome, second_untouched) = ask(adapter, second);
    let named = match (&first_refused, first_outcome) {
        (Ok(_), _) => RowOutcome::Unrefused,
        (Err(_), RowOutcome::Held) => {
            let record = first_record.as_ref();
            if let Some(text) = record.and_then(RefusalReasonRepr::text) {
                println!(
                    "refusal reason on the card: {} ({} bytes): {text}",
                    RefusalReasonRepr::code_name(record.map_or(0, |r| r.code)).unwrap_or("?"),
                    text.len()
                );
            }
            held_if(record.is_some_and(|record| {
                names(record, RefusalReasonRepr::UNSUPPORTED_ENCODING, &first_rule)
            }))
        }
        (Err(_), outcome) => outcome,
    };
    row(
        ConformanceArea::TelemetryHealth,
        requirement::REFUSAL_REASON_NAMES_RULE,
        "refusal_reason_names_the_rule_of_the_refused_word",
        named,
    );

    let second_rule = format!(
        "no reader of this backend reads keys encoded {} beside values encoded {}",
        KvBlockBytesRepr::ENCODING_FP8_E4M3,
        KvBlockBytesRepr::ENCODING_FP8_E4M3
    );
    let second_refused = adapter.kv_block_bytes(
        second,
        &shape,
        KvBlockBytesRepr::ENCODING_FP8_E4M3,
        KvBlockBytesRepr::ENCODING_FP8_E4M3,
    );
    let (second_after_outcome, second_record) = ask(adapter, second);
    let (first_after_outcome, first_kept) = ask(adapter, device);
    let per_device = if second_refused.is_ok() {
        RowOutcome::Unrefused
    } else if let Some(failed) = [second_outcome, second_after_outcome, first_after_outcome]
        .into_iter()
        .find(|outcome| *outcome != RowOutcome::Held)
    {
        failed
    } else {
        held_if(
            second_untouched.as_ref().is_some_and(none)
                && second_record.as_ref().is_some_and(|record| {
                    names(
                        record,
                        RefusalReasonRepr::UNSUPPORTED_ENCODING,
                        &second_rule,
                    ) && !record.text().is_some_and(|text| text.contains(&first_rule))
                })
                && first_kept.as_ref().is_some_and(|record| {
                    first_record == Some(*record)
                        && names(record, RefusalReasonRepr::UNSUPPORTED_ENCODING, &first_rule)
                }),
        )
    };
    row(
        ConformanceArea::TelemetryHealth,
        requirement::REFUSAL_REASON_PER_DEVICE,
        "refusal_reason_is_kept_per_device",
        per_device,
    );
    adapter.close_device(second)
}

/// The rows that can only be reached by calling the plugin's function tables directly.
pub fn through_tables(world: &AmdWorld) -> BackendConformanceMatrix {
    let tables = tables::tables();
    let mut matrix = BackendConformanceMatrix::new(AMD_BACKEND_NAME, "abi-tables");
    let mut push = |area: ConformanceArea,
                    requirement: &'static str,
                    test: &'static str,
                    reason: &'static str,
                    outcome| {
        matrix.push(MatrixRow::new(
            area,
            requirement,
            test,
            AMD_FIXTURE,
            RowReach::AbiTableOnly(reason),
            outcome,
        ));
    };

    let generation = 1_u32;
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

    push(
        ConformanceArea::Discovery,
        requirement::PROBE_LISTS,
        "probe_lists_one_device",
        reason::NO_PROBE,
        probe_row(&tables, backend, world.physical_device),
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
        descriptor_row(&tables, device, world.physical_device),
    );
    push(
        ConformanceArea::Discovery,
        requirement::DEVICE_LIST_HELD,
        "outstanding_device_list_blocks_detach",
        reason::NO_PROBE,
        device_list_row(&tables, backend),
    );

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
        requirement::UNLOAD_REGION,
        "unload_executable_region",
        reason::NO_EXECUTABLE_LIFECYCLE,
        unload_row(&tables, device),
    );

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

    push(
        ConformanceArea::SlotLifecycle,
        requirement::DRAINING_ORDER,
        "draining_then_detach",
        reason::NO_TABLE_SHAPE,
        draining_row(&tables, backend, device),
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
    expected_physical: u64,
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
                        .is_some_and(|entry| entry.physical_device == expected_physical),
            ),
            Err(refusal) => RowOutcome::Violated(refusal.code().0),
        },
        Err(refusal) => RowOutcome::Violated(refusal.code().0),
    };
    match core_ffi::call(GroupFunction::FreeDeviceList, || free(backend, empty)) {
        Ok(()) => outcome,
        Err(refusal) => RowOutcome::Violated(refusal.code().0),
    }
}

fn descriptor_row(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
    expected_physical: u64,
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
                entry.physical_device == expected_physical
                    && entry.adapter_path_kind.get(..length) == Some(AMD_ADAPTER_PATH_KIND),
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
    let Some(queues_events) = tables.queues_events.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the queues/events group is absent");
    };
    let Some(wait_event) = queues_events.wait_event else {
        return RowOutcome::NotRun("the queues/events table is incomplete");
    };
    let (Some(alloc), Some(copy), Some(copy_from_host), Some(copy_to_host)) = (
        memory.alloc,
        memory.copy,
        memory.copy_from_host,
        memory.copy_to_host,
    ) else {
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
    let Ok(upload) = core_ffi::call_out(GroupFunction::CopyFromHost, EventHandle::NULL, |out| {
        copy_from_host(device, source, 0, SliceRepr::of(&payload), out)
    }) else {
        return RowOutcome::Unrefused;
    };
    if core_ffi::call(GroupFunction::WaitEvent, || wait_event(upload, u64::MAX)).is_err() {
        return RowOutcome::Unrefused;
    }
    let Ok(device_copy) = core_ffi::call_out(GroupFunction::Copy, EventHandle::NULL, |out| {
        copy(device, source, target, 16, out)
    }) else {
        return RowOutcome::Unrefused;
    };
    if core_ffi::call(GroupFunction::WaitEvent, || {
        wait_event(device_copy, u64::MAX)
    })
    .is_err()
    {
        return RowOutcome::Unrefused;
    }
    let mut returned = [0_u8; 16];
    let Ok(download) = core_ffi::call_out(GroupFunction::CopyToHost, EventHandle::NULL, |out| {
        copy_to_host(device, target, 0, MutSliceRepr::of(&mut returned), out)
    }) else {
        return RowOutcome::Unrefused;
    };
    if core_ffi::call(GroupFunction::WaitEvent, || wait_event(download, u64::MAX)).is_err() {
        return RowOutcome::Unrefused;
    }
    let outcome = held_if(returned == payload);
    if let Some(free) = memory.free {
        let _ = core_ffi::call(GroupFunction::Free, || free(device, source));
        let _ = core_ffi::call(GroupFunction::Free, || free(device, target));
    }
    outcome
}

fn free_row(tables: &tenta_device::plugin::api::PluginTables, device: DeviceHandle) -> RowOutcome {
    let Some(memory) = tables.memory.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the memory group is absent");
    };
    let (Some(alloc), Some(free)) = (memory.alloc, memory.free) else {
        return RowOutcome::NotRun("the memory table is incomplete");
    };
    let Some(queues_events) = tables.queues_events.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the queues/events group is absent");
    };
    let Some(wait_event) = queues_events.wait_event else {
        return RowOutcome::NotRun("the queues/events table is incomplete");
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
    let Ok(upload) = core_ffi::call_out(GroupFunction::CopyFromHost, EventHandle::NULL, |out| {
        copy_from_host(device, allocation, 0, SliceRepr::of(&payload), out)
    }) else {
        return RowOutcome::Unrefused;
    };
    if core_ffi::call(GroupFunction::WaitEvent, || wait_event(upload, u64::MAX)).is_err() {
        return RowOutcome::Unrefused;
    }
    if core_ffi::call(GroupFunction::Free, || free(device, allocation)).is_err() {
        return RowOutcome::Unrefused;
    }
    // Bytes, not a flag: the rule is that nothing that comes later can read what this held, so the
    // row reads the record back and holds only if every byte is zero. Reading those bytes *through
    // the boundary* is impossible by design — `copy_to_host` refuses a freed allocation, which is
    // the other half of the same rule — so the record is read directly, the way the CPU backend's
    // `host::allocation_bytes` serves the same row. The observer reads whichever backing the
    // allocation has, so the row measures the same rule on a host-backed build and on a card.
    let Some(bytes) = crate::plugin::executor::backend().freed_allocation_bytes(allocation) else {
        return RowOutcome::NotRun("the freed record could not be read back");
    };
    held_if(!bytes.is_empty() && bytes.iter().all(|byte| *byte == 0))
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

fn compile_artifact(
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
    let (hash, bytes) = matrix_artifact();
    let artifact = ArtifactRepr::of(hash, &bytes);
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
    let Ok(executable) = compile_artifact(tables, device) else {
        return RowOutcome::Unrefused;
    };
    let outcome = match core_ffi::call_out(
        GroupFunction::GetBindingSchema,
        ContentHashRepr::ZERO,
        |out| schema(executable, out),
    ) {
        Ok(hash) => held_if(hash.schema_version == 1 && hash.digest != [0; 32]),
        Err(refusal) => RowOutcome::Violated(refusal.code().0),
    };
    if let Some(unload) = group.unload_region {
        let _ = core_ffi::call(GroupFunction::UnloadRegion, || unload(executable));
    }
    outcome
}

fn rebind_row(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
    world: &AmdWorld,
) -> RowOutcome {
    let Some(group) = tables.executable.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the executable group is absent");
    };
    let (Some(bind), Some(prepare), Some(publish), Some(abort)) = (
        group.bind,
        group.prepare_rebind,
        group.publish_rebind,
        group.abort_rebind,
    ) else {
        return RowOutcome::NotRun("the executable table is incomplete");
    };
    let Ok(executable) = compile_artifact(tables, device) else {
        return RowOutcome::Unrefused;
    };
    let bind_info = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: any_profile(),
        carries_exact_requirement: 0,
        security: world.security,
        allocations: SliceRepr::empty(),
    };
    if core_ffi::call(GroupFunction::Bind, || bind(executable, &bind_info)).is_err() {
        return RowOutcome::Unrefused;
    }
    let candidate = match core_ffi::call_out(
        GroupFunction::PrepareRebind,
        ExecutableHandle::NULL,
        |out| prepare(executable, &bind_info, out),
    ) {
        Ok(handle) => handle,
        Err(refusal) => return RowOutcome::Violated(refusal.code().0),
    };
    let publish_ok = core_ffi::call(GroupFunction::PublishRebind, || {
        publish(executable, candidate)
    })
    .is_ok();
    let second_candidate = match core_ffi::call_out(
        GroupFunction::PrepareRebind,
        ExecutableHandle::NULL,
        |out| prepare(executable, &bind_info, out),
    ) {
        Ok(handle) => handle,
        Err(refusal) => return RowOutcome::Violated(refusal.code().0),
    };
    let abort_ok = core_ffi::call(GroupFunction::AbortRebind, || abort(second_candidate)).is_ok();
    let outcome = held_if(publish_ok && abort_ok);
    if let Some(unload) = group.unload_region {
        let _ = core_ffi::call(GroupFunction::UnloadRegion, || unload(executable));
    }
    outcome
}

fn unload_row(
    tables: &tenta_device::plugin::api::PluginTables,
    device: DeviceHandle,
) -> RowOutcome {
    let Some(group) = tables.executable.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the executable group is absent");
    };
    let Some(unload) = group.unload_region else {
        return RowOutcome::NotRun("the executable table is incomplete");
    };
    let Ok(executable) = compile_artifact(tables, device) else {
        return RowOutcome::Unrefused;
    };
    match core_ffi::call(GroupFunction::UnloadRegion, || unload(executable)) {
        Ok(()) => RowOutcome::Held,
        Err(refusal) => RowOutcome::Violated(refusal.code().0),
    }
}

fn draining_row(
    tables: &tenta_device::plugin::api::PluginTables,
    backend: BackendHandle,
    device: DeviceHandle,
) -> RowOutcome {
    let (Some(set_lifecycle), Some(close_device), Some(destroy)) = (
        tables.core.set_lifecycle_phase,
        tables.core.close_device,
        tables.core.destroy,
    ) else {
        return RowOutcome::NotRun("the core table is incomplete");
    };
    // Each of the six steps is an outcome rather than a boolean of its own. `drain_ok && …` would
    // report `unrefused` for a step the backend *refused*, which reads the same as a step that never
    // ran. All six must succeed; what changes is that a failing one renders `violated` instead of
    // `unrefused`. It still does not say *which* of the six: the outcome vocabulary carries the
    // refusal's *code*, and a code names the kind of failure at most — the one collapsed code for a
    // refusal bridged from this backend, and a panic, a late `UNSUPPORTED` or a status the table does
    // not name carrying their own but still not the step — so a failure names the fact and not which
    // of the six. Naming the step would take a finer channel through the ABI.
    all_held(&[
        expect_ok(core_ffi::call(GroupFunction::SetLifecyclePhase, || {
            set_lifecycle(backend, LifecyclePhase::Draining.as_repr())
        })),
        expect_ok(core_ffi::call(GroupFunction::CloseDevice, || {
            close_device(device)
        })),
        expect_ok(core_ffi::call(GroupFunction::SetLifecyclePhase, || {
            set_lifecycle(backend, LifecyclePhase::Quiesced.as_repr())
        })),
        expect_ok(core_ffi::call(GroupFunction::SetLifecyclePhase, || {
            set_lifecycle(backend, LifecyclePhase::Released.as_repr())
        })),
        expect_ok(core_ffi::call(GroupFunction::SetLifecyclePhase, || {
            set_lifecycle(backend, LifecyclePhase::Detached.as_repr())
        })),
        expect_ok(core_ffi::call(GroupFunction::Destroy, || destroy(backend))),
    ])
}
