// =============================================================================
// File: tests.rs
// Description: What this backend's side of the Plugin ABI is held to — mostly without touching the
//              device, and with one conformance matrix that runs the real backend.
// =============================================================================

//! Nearly every test here runs without touching the device. That is deliberate: the properties this
//! module is responsible for — what is declared, what the registry admits, what the draining gate
//! refuses and what an out-of-range argument does — are properties of the declaration and the state
//! machine, and a test that needed a card would be a test that does not run in the central gate.
//!
//! `conformance_matrix_through_adapter_and_tables` is the exception and says so where it stands: it
//! drives the whole backend, and the backend allocates through KFD when the host has a card and
//! falls back to host-backed memory when it does not. Both hosts have to pass it, and the evidence
//! records which one rendered it; a row that held on one and not the other would be the finding.
//!
//! The device-touching probe outside this module is `examples/plugin-abi-memory.rs`, which says so.

use super::capability::{AMD_MAX_ALLOCATION_BYTES, AMD_TOTAL_MEMORY_BYTES};
use super::error::{AmdHandleKind, AmdPluginRefusal, IdentityInconsistency, IdentityUnavailable};
use super::executor::{AMD_ADAPTER_PATH_KIND, RESIDENCY_EVICT, RESIDENCY_MAKE_RESIDENT};
use super::{capability, hosting, tables};
use tenta_device::plugin::api::{OptionalApiTable, PluginTables};
use tenta_device::plugin::error::ActiveResource;
use tenta_device::plugin::groups::{CapabilityPredicate, FunctionGroup, GroupFunction};
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::registry::AdapterRegistry;
use tenta_device::plugin::repr::{BackendSubmitIdentity, SecurityEnvelope};
use tenta_device::plugin::status::Status;

/// Every refusal this backend can produce, once each, for the properties that are about the set
/// rather than about one member.
fn every_refusal() -> Vec<AmdPluginRefusal> {
    vec![
        AmdPluginRefusal::NotAcceptingWork(LifecyclePhase::Draining),
        AmdPluginRefusal::MalformedStruct("BackendCreateInfo"),
        AmdPluginRefusal::MissingIdentity,
        AmdPluginRefusal::StaleGeneration {
            expected: 2,
            observed: 1,
        },
        AmdPluginRefusal::UnknownHandle(AmdHandleKind::Allocation),
        AmdPluginRefusal::StillHeld(AmdHandleKind::Device),
        AmdPluginRefusal::LifecycleOutOfOrder,
        AmdPluginRefusal::WrongPhysicalDevice {
            asked: 32_448,
            running: 48_578,
        },
        AmdPluginRefusal::BeyondDeclaredLimit { asked: 1, limit: 0 },
        AmdPluginRefusal::RangeOutsideAllocation {
            offset: 1,
            length: 2,
            size: 2,
        },
        AmdPluginRefusal::UnknownRequestKind {
            subject: "residency",
            raw: 9,
        },
        AmdPluginRefusal::Device("no such device".to_owned()),
        AmdPluginRefusal::ArtifactHashMismatch,
        AmdPluginRefusal::BindCarriesExactRequirement,
        AmdPluginRefusal::ExecutableNotBound,
        AmdPluginRefusal::ExecuteWithoutPreconditions,
        AmdPluginRefusal::ExecutionAlreadyObserved { intent: 7 },
        AmdPluginRefusal::OpenedIdentityUnavailable(IdentityUnavailable::NoRetainedContext),
        AmdPluginRefusal::OpenedIdentityUnavailable(IdentityUnavailable::DomainNotRepresentable),
        AmdPluginRefusal::OpenedIdentityInconsistent(
            IdentityInconsistency::ContextIsNotTheOpenedDevice {
                opened: 32_448,
                context: 48_578,
            },
        ),
        AmdPluginRefusal::OpenedIdentityInconsistent(IdentityInconsistency::RenderNodeNotBdf),
        AmdPluginRefusal::OpenedIdentityInconsistent(IdentityInconsistency::MalformedRetainedBdf),
        AmdPluginRefusal::OpenedIdentityInconsistent(
            IdentityInconsistency::TopologyAddressDisagreesWithBdf {
                domain: 0,
                location: 1_792,
            },
        ),
        AmdPluginRefusal::MalformedStepPayload("input header"),
        AmdPluginRefusal::PositionOutsideWindow {
            first: 4_090,
            count: 8,
            window: 4_096,
        },
        AmdPluginRefusal::NoResidentModel("this device holds no model"),
        AmdPluginRefusal::ModelOnAnotherCard {
            asked: 32_448,
            opened: 48_578,
            opened_bdf: "0000:03:00.0".to_owned(),
        },
        AmdPluginRefusal::EventPageOnAnotherCard {
            page: "0000:03:00.0".to_owned(),
            model: "0000:0b:00.0".to_owned(),
        },
        AmdPluginRefusal::ModelManifest("the metadata is truncated".to_owned()),
        AmdPluginRefusal::ModelLoadPoisoned,
        AmdPluginRefusal::ModelChunkMismatch {
            tensor: "blk.0.attn_q.weight".to_owned(),
            leaf: 3,
        },
        AmdPluginRefusal::EncodeRefused("an input past one pass".to_owned()),
    ]
}

#[test]
fn no_refusal_of_this_backend_crosses_as_unsupported() {
    for refusal in every_refusal() {
        assert_ne!(
            refusal.status(),
            Status::UNSUPPORTED,
            "{refusal} crossed as unsupported, which chapter 34 forbids for a function the registry \
             admitted"
        );
        assert_ne!(refusal.status(), Status::OK, "{refusal} crossed as success");
    }
}

#[test]
fn the_declaration_admits_exactly_the_groups_the_tables_offer() {
    let declared = capability::declared_predicates();
    let tables = tables::tables();
    for entry in tenta_device::plugin::groups::PLUGIN_FUNCTION_GROUPS {
        let admitted = entry
            .presence()
            .holds_for(|predicate| declared.holds(predicate));
        assert_eq!(
            admitted,
            tables.offers(entry.group()).expect("valid tables"),
            "group {} is admitted={admitted} but offered={}",
            entry.name(),
            tables.offers(entry.group()).expect("valid tables")
        );
    }
}

/// One state with one device open, on a host that may have no card at all.
///
/// The rules the queue tests are about — handles, generations, envelopes, the lifecycle — are not
/// rules about KFD, and every one of them would be untestable here if a device could only be had by
/// opening the hardware.
#[cfg(test)]
fn a_state_with_a_device() -> (
    super::executor::AmdBackend,
    tenta_device::plugin::repr::DeviceHandle,
    SecurityEnvelope,
) {
    use tenta_device::plugin::api::BackendCreateInfo;
    use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

    let mut state = super::executor::AmdBackend::isolated();
    let security = SecurityEnvelope {
        security_context: 7,
        tenant: 11,
    };
    state
        .create(&BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: 5,
            security,
        })
        .expect("create while active");
    let device = state.opened_for_a_test(48_578, security);
    (state, device, security)
}

/// One well-formed submission under a device's own envelope.
#[cfg(test)]
/// A well-formed source operation context for tests that exercise a refusal or a path which only
/// admits the context's shape; the backend looks the registration up by endpoint, not by this row.
fn a_source_operation() -> tenta_device::plugin::repr::SourceOperationContext {
    tenta_device::plugin::repr::SourceOperationContext {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::SourceOperationContext>()
            as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: 23,
        parent_incarnation: 29,
        row_id: 1,
        row_incarnation: 1,
        transport_incarnation: 19,
        operation_nonce: 1,
    }
}

fn an_identity(security: SecurityEnvelope, intent: u64) -> BackendSubmitIdentity {
    BackendSubmitIdentity {
        struct_size: std::mem::size_of::<BackendSubmitIdentity>(),
        submission_intent: intent,
        snapshot_hash: tenta_device::plugin::repr::ContentHashRepr::ZERO,
        attempt: tenta_device::plugin::repr::OperationAttemptKeyRepr {
            operation_kind: 1,
            sequence: 1,
            incarnation: 1,
            recovery_domain: 0,
            portable_identity: tenta_device::plugin::repr::ContentHashRepr::ZERO,
        },
        state_read_lease_ids: tenta_device::plugin::repr::SliceRepr::empty(),
        security,
    }
}

/// **An event this backend hands out is one it can be asked about.**
///
/// The consequence `evidence/TF-P02-028/abi-gaps.md` G11 named as the sharpest: `execute`, `copy`
/// and `residency` answer with an `EventHandle`, and until the queues group could be offered
/// nothing in the offered surface could query one, wait on one or cancel one. An event was handed
/// out and could not be looked at.
///
/// **Mutation.** Have `completed_event` mint a handle without recording it: this fails.
#[test]
fn an_event_from_a_submission_can_be_queried_waited_on_and_not_cancelled() {
    let (mut state, device, security) = a_state_with_a_device();
    let queue = state.create_queue(device, 3).expect("a queue opens");
    assert_eq!(state.queue_kind(queue).expect("the kind is kept"), 3);

    // Relative, not absolute: `create` counts the backend handle itself as a request, so what is
    // being measured here is what the submission added.
    let before = state.held(ActiveResource::Request);
    let event = state
        .submit(queue, &an_identity(security, 41), &[])
        .expect("a submission is admitted");
    assert_eq!(state.query_event(event).expect("the event answers"), 1);
    assert_eq!(
        state.held(ActiveResource::Request),
        before + 1,
        "the submission admitted no request, so nothing would block an unload"
    );

    // Cancelling work that finished inside its own call is a refusal, not an `Ok`.
    assert_eq!(
        state
            .cancel_event(event)
            .expect_err("a complete event was cancelled"),
        AmdPluginRefusal::NothingToCancel
    );

    state.wait_event(event).expect("the wait returns");
    assert_eq!(
        state.held(ActiveResource::Request),
        before,
        "the wait is what retires the request the submission admitted"
    );
    // And waiting twice does not retire twice.
    state.wait_event(event).expect("the second wait returns");
    assert_eq!(state.held(ActiveResource::Request), before);

    state.destroy_queue(queue).expect("the queue closes");
    assert_eq!(
        state
            .submit(queue, &an_identity(security, 42), &[])
            .expect_err("a destroyed queue took a submission"),
        AmdPluginRefusal::UnknownHandle(AmdHandleKind::Queue)
    );
}

/// **A submission this device may not run is refused, and the three faults are three answers.**
///
/// `single_context` is declared by this exposure, so a submission's envelope is compared for
/// equality with the device's rather than for membership in anything.
///
/// **Mutation.** Drop any one of the three checks: this fails on that one.
#[test]
fn a_submission_that_is_not_this_devices_is_refused_by_the_fault_it_has() {
    use crate::plugin::error::SubmissionDefect;

    let (mut state, device, security) = a_state_with_a_device();
    let queue = state.create_queue(device, 0).expect("a queue opens");

    let mut wrong_size = an_identity(security, 41);
    wrong_size.struct_size = 1;
    assert_eq!(
        state
            .submit(queue, &wrong_size, &[])
            .expect_err("a short struct"),
        AmdPluginRefusal::SubmissionIdentity(SubmissionDefect::StructSize)
    );

    assert_eq!(
        state
            .submit(queue, &an_identity(security, 0), &[])
            .expect_err("no intent"),
        AmdPluginRefusal::SubmissionIdentity(SubmissionDefect::MissingIntent)
    );

    let other_context = SecurityEnvelope {
        security_context: security.security_context + 1,
        tenant: security.tenant,
    };
    assert_eq!(
        state
            .submit(queue, &an_identity(other_context, 41), &[])
            .expect_err("another context"),
        AmdPluginRefusal::SubmissionIdentity(SubmissionDefect::SecurityContext)
    );

    let other_tenant = SecurityEnvelope {
        security_context: security.security_context,
        tenant: security.tenant + 1,
    };
    assert_eq!(
        state
            .submit(queue, &an_identity(other_tenant, 41), &[])
            .expect_err("another tenant"),
        AmdPluginRefusal::SubmissionIdentity(SubmissionDefect::Tenant)
    );
}

/// **A registered callback is a resource, and it can be given back through the ABI.**
///
/// Chapter 34 refuses an unload while a callback is registered, so a callback that could be
/// acquired and not released would make that rule permanently unsatisfiable. That was
/// `evidence/TF-P02-028/abi-gaps.md` G4: `unregister_callback` was added to the ABI and stayed
/// unreachable, because the whole group was gated away.
///
/// **Mutation.** Have `unregister_callback` leave the resource held: this fails.
#[test]
fn a_callback_is_acquired_and_released_through_the_offered_group() {
    extern "C" fn never_called(_identity: *const BackendSubmitIdentity, _context: u32) -> Status {
        Status::OK
    }

    let (mut state, device, _security) = a_state_with_a_device();
    assert_eq!(state.held(ActiveResource::Callback), 0);

    state
        .register_callback(device, never_called, 99)
        .expect("the handler registers");
    assert_eq!(state.held(ActiveResource::Callback), 1);

    // A second registration replaces the first rather than joining it: one handler per process.
    state
        .register_callback(device, never_called, 99)
        .expect("the handler is replaced");
    assert_eq!(state.held(ActiveResource::Callback), 1);

    state
        .unregister_callback(device, 99)
        .expect("the handler is given back");
    assert_eq!(state.held(ActiveResource::Callback), 0);
}

/// **The three admitting functions of the queues group are refused while draining.**
///
/// The ABI classes `create_queue`, `submit` and `register_callback` as new work, and a backend that
/// took any of them while draining would be admitting work it has just promised to stop taking.
///
/// **Mutation.** Drop the `admit_call` from any of the three: this fails on that one.
#[test]
fn the_queues_group_takes_no_new_work_while_draining() {
    extern "C" fn never_called(_identity: *const BackendSubmitIdentity, _context: u32) -> Status {
        Status::OK
    }

    let (mut state, device, security) = a_state_with_a_device();
    let queue = state
        .create_queue(device, 0)
        .expect("a queue opens while active");
    state.begin_draining().expect("begin draining");

    let draining = AmdPluginRefusal::NotAcceptingWork(LifecyclePhase::Draining);
    assert_eq!(
        state
            .create_queue(device, 0)
            .expect_err("a queue opened while draining"),
        draining
    );
    assert_eq!(
        state
            .submit(queue, &an_identity(security, 41), &[])
            .expect_err("a submission was taken while draining"),
        draining
    );
    assert_eq!(
        state
            .register_callback(device, never_called, 1)
            .expect_err("a handler registered while draining"),
        draining
    );

    // And what ends the drain is still served: a queue can be closed.
    state
        .destroy_queue(queue)
        .expect("the queue closes while draining");
}

/// **The queues group is offered by a backend that has nothing asynchronous, and that is correct.**
///
/// This test used to assert the group's *absence*, and its reason was the ABI's defect rather than
/// this exposure's: chapter 34 gated the group on `MemoryAndCopy` and an event capability read as
/// `async_copy || interop`, and neither half holds here — the asynchrony of this backend lives in
/// AQL submission, not in a copy. So eight implemented functions, including the only ones in the
/// whole ABI that can look at an event, were unreachable to a backend that confirms the entire
/// scope chapter 11.1 defines them inside, while `copy`, `residency`, `copy_from_host` and
/// `copy_to_host` went on handing events out. `TF-P02-072` corrected the condition.
///
/// The two facts the old test asserted are still asserted, because they are still true and are
/// still the reason `max_queue_depth` is zero.
#[test]
fn the_queues_group_is_offered_although_nothing_here_is_asynchronous() {
    assert!(!capability::amd_capabilities().async_copy);
    assert!(capability::AMD_INTEROP.is_empty());
    assert!(
        capability::declared_predicates().holds(CapabilityPredicate::MemoryAndCopy),
        "the scope that defines the queues group is not confirmed"
    );
    assert!(
        tables::tables()
            .queues_events
            .is_some()
            .expect("valid tables")
    );
    assert_eq!(
        capability::amd_capabilities().limits.max_queue_depth,
        0,
        "a queue of this backend is a lifetime and an owner, and nothing is ever queued behind one"
    );
}

#[test]
fn the_executable_group_is_admitted_by_core_inference_profile() {
    assert!(
        capability::declared_predicates().holds(CapabilityPredicate::AnyCoreInference),
        "a core-inference profile was confirmed, which makes all ten executable functions mandatory"
    );
    assert!(tables::tables().executable.is_some().expect("valid tables"));
}

#[test]
fn the_memory_group_is_admitted_by_both_halves_of_its_compound_condition() {
    let declared = capability::declared_predicates();
    assert!(declared.holds(CapabilityPredicate::MemoryAndCopy));
    assert!(declared.holds(CapabilityPredicate::MemoryCapabilities));
    assert!(tables::tables().memory.is_some().expect("valid tables"));
}

#[test]
fn registration_admits_this_backend_and_gives_it_a_generation() {
    let mut registry = AdapterRegistry::new();
    let tables = tables::tables();
    let plugin = hosting::register(&mut registry, &tables).expect("registration");
    assert!(plugin.generation() >= 1);
    assert_eq!(hosting::AMD_BACKEND_NAME, "tenta-backend-amd");
}

#[test]
fn registration_refuses_a_group_this_declaration_does_not_admit() {
    // The failure this backend is one bad line away from: offering a table the declaration says
    // nothing about. The registry is what catches it, and it catches it at registration rather than
    // at the first call. The state group is the one this exposure does not declare.
    let mut registry = AdapterRegistry::new();
    let honest = tables::tables();
    let mut overreaching: PluginTables = honest;
    overreaching.state = OptionalApiTable::present(tenta_device::plugin::api::StateApi::empty());
    let refusal = hosting::register(&mut registry, &overreaching)
        .expect_err("a state table nothing admits registered cleanly");
    // The *reason* is asserted, not just the refusal. An empty table is refused twice over — once
    // because nothing admits the group and once because its functions are null — and a test that
    // only asked `is_err()` could not tell the two apart.
    assert!(
        matches!(
            refusal,
            tenta_device::plugin::error::PluginRefusal::GroupWithoutCapability {
                group: FunctionGroup::State
            }
        ),
        "the state table was refused for the wrong reason: {refusal:?}"
    );
}

#[test]
fn two_registrations_of_one_registry_never_share_a_generation() {
    let mut registry = AdapterRegistry::new();
    let tables = tables::tables();
    let first = hosting::register(&mut registry, &tables).expect("first registration");
    let second = hosting::register(&mut registry, &tables).expect("second registration");
    assert_ne!(first.generation(), second.generation());
}

#[test]
fn the_adapter_path_kind_fits_the_field_it_crosses_in() {
    assert!(
        AMD_ADAPTER_PATH_KIND.len() <= 32,
        "the adapter path kind does not fit `DeviceEntryRepr::adapter_path_kind`"
    );
    assert!(!AMD_ADAPTER_PATH_KIND.is_empty());
}

#[test]
fn every_offered_table_declares_the_size_this_build_defines() {
    tables::tables().admit().expect("offered tables admitted");
}

#[test]
fn every_mandatory_function_of_every_offered_group_is_present() {
    let tables = tables::tables();
    for entry in tenta_device::plugin::groups::PLUGIN_FUNCTION_GROUPS {
        if !tables.offers(entry.group()).expect("valid tables") {
            continue;
        }
        for function in entry.functions() {
            if function.is_optional() {
                continue;
            }
            // A function mandatory only under a predicate this backend does not declare — group
            // 22's drafter words under `speculative-draft` — may be null.
            if matches!(
                function,
                GroupFunction::AttachDrafter | GroupFunction::Draft
            ) && !capability::amd_capabilities().speculative_draft
            {
                continue;
            }
            // ABI 47's unit words under `unit-tiers`, which no engine of this backend declares yet.
            if matches!(
                function,
                GroupFunction::PlanUnitTiers
                    | GroupFunction::SetUnitHomes
                    | GroupFunction::GetUnitTiers
            ) && !capability::amd_capabilities().unit_tiers
            {
                continue;
            }
            // ABI 53's pin under `seat-pin` the same way, until this backend declares it.
            if matches!(function, GroupFunction::PinSeat)
                && !capability::amd_capabilities().seat_pin
            {
                continue;
            }
            // ABI 56's two words under `seat-spill` and `stage-working-set` the same way.
            if matches!(function, GroupFunction::SpillSeat)
                && !capability::amd_capabilities().seat_spill
            {
                continue;
            }
            if matches!(function, GroupFunction::PlanStageWorkingSet)
                && !capability::amd_capabilities().stage_working_set
            {
                continue;
            }
            // ABI 59's prefix spill under `prefix-spill` the same way, until this backend declares it.
            if matches!(function, GroupFunction::SpillPrefix)
                && !capability::amd_capabilities().prefix_spill
            {
                continue;
            }
            // ABI 70's chained sampled picks under `chained-sampled` the same way.
            if matches!(
                function,
                GroupFunction::EnqueueStepPicks | GroupFunction::CollectStepPicks
            ) && !capability::amd_capabilities().chained_sampled
            {
                continue;
            }
            // ABI 46's speculative words under `speculative-sampling` the same way.
            if matches!(
                function,
                GroupFunction::VerifySpeculative | GroupFunction::DraftSampled
            ) && !capability::amd_capabilities().speculative_sampling
            {
                continue;
            }
            tables.require(*function).unwrap_or_else(|refusal| {
                panic!("{function:?} of an offered group is absent: {refusal:?}")
            });
        }
    }
}

#[test]
fn the_two_optional_telemetry_metrics_are_the_only_null_functions_offered() {
    let tables = tables::tables();
    let mut null = Vec::new();
    for entry in tenta_device::plugin::groups::PLUGIN_FUNCTION_GROUPS {
        if !tables.offers(entry.group()).expect("valid tables") {
            continue;
        }
        for function in entry.functions() {
            if tables.present(*function).expect("valid tables") == Some(false) {
                null.push(*function);
            }
        }
    }
    // And group 22's drafter words, which `speculative-draft` makes mandatory and this backend
    // does not declare until a drafter runs on it.
    let mut expected = vec![GroupFunction::DeviceMetrics, GroupFunction::Utilization];
    // Group 19's unit words (ABI 47), which `unit-tiers` makes mandatory and no engine here
    // declares yet.
    if !capability::amd_capabilities().unit_tiers {
        expected.extend([
            GroupFunction::PlanUnitTiers,
            GroupFunction::SetUnitHomes,
            GroupFunction::GetUnitTiers,
        ]);
    }
    if !capability::amd_capabilities().speculative_draft {
        expected.extend([GroupFunction::AttachDrafter, GroupFunction::Draft]);
    }
    // Group 23's stage working set (ABI 56), which `stage-working-set` makes mandatory.
    if !capability::amd_capabilities().stage_working_set {
        expected.push(GroupFunction::PlanStageWorkingSet);
    }
    // Group 28's prefix spill (ABI 59), which `prefix-spill` makes mandatory and this backend does not declare yet.
    if !capability::amd_capabilities().prefix_spill {
        expected.push(GroupFunction::SpillPrefix);
    }
    // Group 38's pin (ABI 53), which `seat-pin` makes mandatory and this backend does not declare yet.
    if !capability::amd_capabilities().seat_pin {
        expected.push(GroupFunction::PinSeat);
    }
    // And its spill (ABI 56), which `seat-spill` makes mandatory.
    if !capability::amd_capabilities().seat_spill {
        expected.push(GroupFunction::SpillSeat);
    }
    // Group 41's chained sampled picks (ABI 70), which `chained-sampled` makes mandatory.
    if !capability::amd_capabilities().chained_sampled {
        expected.extend([
            GroupFunction::EnqueueStepPicks,
            GroupFunction::CollectStepPicks,
        ]);
    }
    if !capability::amd_capabilities().speculative_sampling {
        expected.extend([
            GroupFunction::VerifySpeculative,
            GroupFunction::DraftSampled,
        ]);
    }
    assert_eq!(
        null, expected,
        "a function outside chapter 34's two optional metrics was left null"
    );
}

#[test]
fn the_declared_limits_are_the_ones_the_allocation_gate_enforces() {
    let capabilities = capability::amd_capabilities();
    assert_eq!(
        capabilities.limits.max_allocation_bytes,
        AMD_MAX_ALLOCATION_BYTES
    );
    assert_eq!(
        capabilities.limits.total_memory_bytes,
        AMD_TOTAL_MEMORY_BYTES
    );
    const { assert!(AMD_TOTAL_MEMORY_BYTES > AMD_MAX_ALLOCATION_BYTES) };
}

#[test]
fn an_allocation_beyond_the_declared_single_limit_is_refused() {
    let state = super::executor::backend();
    let refusal = state
        .admit_allocation_bytes(AMD_MAX_ALLOCATION_BYTES + 1)
        .expect_err("an allocation one byte past the declared ceiling was admitted");
    assert_eq!(
        refusal,
        AmdPluginRefusal::BeyondDeclaredLimit {
            asked: AMD_MAX_ALLOCATION_BYTES + 1,
            limit: AMD_MAX_ALLOCATION_BYTES,
        }
    );
    assert_eq!(refusal.status(), Status::INVALID);
    // And a zero-sized one, which KFD would refuse anyway but which this gate names.
    assert!(state.admit_allocation_bytes(0).is_err());
    assert!(
        state
            .admit_allocation_bytes(AMD_MAX_ALLOCATION_BYTES)
            .is_ok()
    );
}

#[test]
fn an_eviction_and_an_undefined_residency_code_are_both_refusals_and_not_defaults() {
    // Neither reaches the device: the two codes are the whole classification, and an undefined one
    // is an error rather than "probably make resident".
    assert_ne!(RESIDENCY_MAKE_RESIDENT, RESIDENCY_EVICT);
    let evict = AmdPluginRefusal::UnknownRequestKind {
        subject: "residency of an allocation this exposure never evicts",
        raw: RESIDENCY_EVICT,
    };
    let undefined = AmdPluginRefusal::UnknownRequestKind {
        subject: "residency",
        raw: 7,
    };
    assert_eq!(evict.status(), Status::INVALID);
    assert_eq!(undefined.status(), Status::INVALID);
}

#[test]
fn the_draining_gate_of_every_offered_function_is_the_abi_s_own_classification() {
    // The property that matters is not "this file has a gate" but "the gate is the one value the
    // ABI declares". `AmdBackend::admit_call` reads `GroupFunction::draining_admission`, so this
    // test asserts the consequence: no offered function of this backend is classed by a second
    // opinion written here.
    let tables = tables::tables();
    let mut new_work = 0_usize;
    for entry in tenta_device::plugin::groups::PLUGIN_FUNCTION_GROUPS {
        if !tables.offers(entry.group()).expect("valid tables") {
            continue;
        }
        for function in entry.functions() {
            let admission = function.draining_admission();
            assert!(
                LifecyclePhase::Active.admits(admission),
                "{function:?} is not served even while active"
            );
            if !LifecyclePhase::Draining.admits(admission) {
                new_work += 1;
            }
        }
    }
    assert!(
        new_work > 0,
        "no offered function of this backend is new work, so the draining gate refuses nothing"
    );
}

#[test]
fn the_core_and_telemetry_groups_are_the_ones_no_declaration_can_remove() {
    let tables = tables::tables();
    assert!(tables.offers(FunctionGroup::Core).expect("valid tables"));
    assert!(
        tables
            .offers(FunctionGroup::TelemetryHealth)
            .expect("valid tables")
    );
}

#[test]
fn a_second_security_context_is_refused_a_device_in_this_process() {
    use super::executor::AmdBackend;
    use tenta_device::plugin::repr::SecurityEnvelope;

    let held = SecurityEnvelope {
        security_context: 7,
        tenant: 1,
    };
    let same = SecurityEnvelope {
        security_context: 7,
        tenant: 2,
    };
    let other = SecurityEnvelope {
        security_context: 8,
        tenant: 1,
    };
    // Nothing open: any context may take the device.
    AmdBackend::admit_single_context(std::iter::empty(), other).expect("first open");
    // The same context again, even under a different tenant, is the same address space.
    AmdBackend::admit_single_context([held].iter(), same).expect("same context reopens");
    let refusal = AmdBackend::admit_single_context([held].iter(), other)
        .expect_err("a second security context opened a device in a single-context process");
    assert_eq!(
        refusal,
        AmdPluginRefusal::CrossContext { open: 7, asked: 8 }
    );
    assert_eq!(refusal.status(), Status::DENIED);
}

#[test]
fn the_declaration_says_this_process_serves_one_security_context() {
    // The refusal above is only honest if the declaration says so, and this is where the two are
    // tied together rather than agreeing by memory.
    use tenta_device::isolation::ExecutionIsolationMode;

    let capabilities = capability::amd_capabilities();
    assert_eq!(
        capabilities.execution_isolation.mode,
        ExecutionIsolationMode::SingleSecurityContext,
        "per-slot isolation was declared, which would make the cross-context refusal a lie"
    );
    assert!(!capabilities.execution_isolation.cross_tenant_batching);
}

#[test]
fn a_draining_backend_refuses_new_work_and_still_serves_the_calls_that_end_it() {
    use super::executor::AmdBackend;
    use tenta_device::plugin::api::BackendCreateInfo;
    use tenta_device::plugin::repr::{DeviceHandle, SecurityEnvelope};
    use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

    // A state of its own: draining the process-global one would drain it for every other test.
    let mut state = AmdBackend::isolated();
    let security = SecurityEnvelope {
        security_context: 1,
        tenant: 1,
    };
    let backend = state
        .create(&BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: 3,
            security,
        })
        .expect("create while active");
    assert_eq!(state.phase(), LifecyclePhase::Active);

    state.begin_draining().expect("begin draining");
    assert_eq!(state.phase(), LifecyclePhase::Draining);

    // New work, refused. `open_device` is classed `NewWork` by the ABI, and the refusal has to come
    // from the gate rather than from the device: this host may or may not have a card, and a
    // `DEVICE_LOST` here would mean the phase check never ran.
    let refused = state
        .open_device(backend, 48_578, security)
        .expect_err("a draining backend opened a device");
    assert_eq!(
        refused,
        AmdPluginRefusal::NotAcceptingWork(LifecyclePhase::Draining)
    );
    assert_eq!(refused.status(), Status::DRAINING);

    // An allocation is new work too, and the same gate is why it never reaches KFD.
    let allocation = state
        .alloc(DeviceHandle::new(1, 3), 4096)
        .expect_err("a draining backend allocated");
    assert_eq!(
        allocation,
        AmdPluginRefusal::NotAcceptingWork(LifecyclePhase::Draining)
    );

    // And the other half of chapter 34's sentence: the calls that let the drain finish still run.
    // `free` is classed `Drain`, so it gets past the gate and refuses for the honest reason — no
    // such device handle — rather than for the phase.
    let freeing = state
        .free(DeviceHandle::new(1, 3), 1)
        .expect_err("free answered success for a handle that does not exist");
    assert_eq!(
        freeing,
        AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device)
    );

    // `destroy` is `Drain` as well, so the backend can still be given back.
    state.destroy(backend).expect("destroy while draining");
    state.quiesce().expect("quiesce with nothing outstanding");
    state.release_devices().expect("release devices");
    state.detach().expect("detach");
    assert!(state.may_unload());
}

#[test]
fn a_range_that_leaves_the_allocation_is_refused_before_anything_is_written() {
    use super::executor::AmdBackend;

    AmdBackend::admit_range(0, 16, 16).expect("a range that exactly fills the allocation");
    AmdBackend::admit_range(8, 8, 16).expect("a range that ends at the last byte");
    for (offset, length, size) in [
        (0_u64, 17_u64, 16_u64),
        (16, 1, 16),
        (1, 16, 16),
        (0, 0, 16),
        (u64::MAX, 1, 16),
    ] {
        let refusal = AmdBackend::admit_range(offset, length, size).expect_err(
            "a range outside the allocation was admitted, which is a write through a mapped device \
             pointer",
        );
        assert_eq!(
            refusal,
            AmdPluginRefusal::RangeOutsideAllocation {
                offset,
                length,
                size,
            }
        );
        assert_eq!(refusal.status(), Status::INVALID);
    }
}

#[test]
fn the_wrong_answer_declaration_is_offered_and_still_served_while_draining() {
    // `evidence/TF-P02-029/plugin-abi-first-exposure.md` G12, from this backend's side. Two
    // properties, and the second is the one a phase gate could quietly break: the declaration is a
    // read, so a draining backend still answers it. A run being taken down mid-flight is exactly
    // the run whose admitted probes have to stay visible.
    use super::executor::AmdBackend;
    use tenta_device::plugin::api::BackendCreateInfo;
    use tenta_device::plugin::repr::{DeviceHandle, SecurityEnvelope};
    use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

    let tables = tables::tables();
    assert_eq!(
        tables
            .present(GroupFunction::WrongAnswerProbes)
            .expect("valid tables"),
        Some(true),
        "this backend offers the telemetry group without the declaration in it"
    );

    let mut state = AmdBackend::isolated();
    let security = SecurityEnvelope {
        security_context: 1,
        tenant: 1,
    };
    let backend = state
        .create(&BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: 3,
            security,
        })
        .expect("create while active");
    state.begin_draining().expect("begin draining");

    // The gate is what this asserts: `subscribe_events` is new work and is refused for the phase,
    // and the declaration in the same group is not — it reaches the device check and refuses there,
    // for the honest reason that no such device was ever opened on this host.
    assert_eq!(
        state
            .subscribe_events(DeviceHandle::new(1, 3))
            .expect_err("a draining backend accepted a subscription"),
        AmdPluginRefusal::NotAcceptingWork(LifecyclePhase::Draining)
    );
    assert_eq!(
        state
            .wrong_answer_declaration(DeviceHandle::new(1, 3))
            .expect_err("a device that was never opened answered"),
        AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device)
    );

    state.destroy(backend).expect("destroy while draining");
}

#[test]
fn the_declaration_this_backend_makes_is_no_wrong_answers() {
    let (declared, probes) = super::executor::AmdBackend::admitted_wrong_answers();
    assert!(!declared && probes.is_empty());
}

#[test]
fn executable_lifecycle_compile_schema_bind_rebind_execute_and_invalidate() {
    use sha2::{Digest, Sha256};
    use tenta_device::plugin::api::BindInfoRepr;
    use tenta_device::plugin::hosting::ExecutionBuffers;
    use tenta_device::plugin::repr::{
        ArtifactRepr, ContentHashRepr, ProfileRefRepr, StateRepresentationRequirementRepr,
    };

    let (mut state, device, security) = a_state_with_a_device();

    let bytes = b"test-region-program-code";
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    let mut hash = ContentHashRepr::ZERO;
    hash.digest = digest;
    let artifact = ArtifactRepr::of(hash, bytes);

    let executable = state
        .compile_region(device, &artifact)
        .expect("compiled region");
    assert_eq!(executable.generation(), 5);

    let schema = state
        .binding_schema(executable)
        .expect("binding schema hash");
    let mut hasher = Sha256::new();
    hasher.update(digest);
    hasher.update(b"binding-schema");
    let expected_schema_digest: [u8; 32] = hasher.finalize().into();
    assert_eq!(schema.digest, expected_schema_digest);

    let identity = an_identity(security, 100);
    let req = StateRepresentationRequirementRepr {
        struct_size: std::mem::size_of::<StateRepresentationRequirementRepr>(),
        is_exact: 1,
        error_contract: 0,
        phase: 0,
        layout_class: 0,
        memory_space: 0,
        tier: 0,
        profile: ProfileRefRepr::new("req", 1, ContentHashRepr::ZERO, ContentHashRepr::ZERO)
            .unwrap(),
    };
    let preconditions = [req];
    let contracts = [hash];

    // Execution before bind is refused:
    let unbound_err = state
        .execute(
            executable,
            &identity,
            &preconditions,
            &contracts,
            ExecutionBuffers::default(),
        )
        .expect_err("executable executed before bind");
    assert_eq!(unbound_err, AmdPluginRefusal::ExecutableNotBound);

    // Bind executable:
    let profile =
        ProfileRefRepr::new("decoder", 1, ContentHashRepr::ZERO, ContentHashRepr::ZERO).unwrap();
    let bind_info = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: profile,
        carries_exact_requirement: 0,
        security,
        allocations: tenta_device::plugin::repr::SliceRepr::empty(),
    };
    state
        .bind(executable, &bind_info, &[])
        .expect("bind successful");

    // Execute without preconditions is refused:
    let no_precond_err = state
        .execute(
            executable,
            &identity,
            &[],
            &contracts,
            ExecutionBuffers::default(),
        )
        .expect_err("execute without preconditions");
    assert_eq!(
        no_precond_err,
        AmdPluginRefusal::ExecuteWithoutPreconditions
    );

    // Execute successfully:
    let result = state
        .execute(
            executable,
            &identity,
            &preconditions,
            &contracts,
            ExecutionBuffers::default(),
        )
        .expect("execute successful");
    assert_eq!(result.observed_submission_intent, 100);
    assert_eq!(result.observed_security, security);
    assert_eq!(result.output_bytes_written, 0);

    // Deduplicated execute returns existing event and 0 written:
    let dedupe = state
        .execute(
            executable,
            &identity,
            &preconditions,
            &contracts,
            ExecutionBuffers::default(),
        )
        .expect("deduplicated execute");
    assert_eq!(dedupe.event, result.event);
    assert_eq!(dedupe.output_bytes_written, 0);

    // Prepare rebind candidate:
    let candidate = state
        .prepare_rebind(executable, &bind_info)
        .expect("prepared rebind candidate");
    assert_ne!(candidate, executable);

    // Publish candidate onto executable:
    state
        .publish_rebind(executable, candidate)
        .expect("published rebind");

    // Rebind candidate was consumed by publish:
    assert_eq!(
        state.abort_rebind(candidate).expect_err("already consumed"),
        AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable)
    );

    // Prepare another candidate and abort it:
    let candidate2 = state
        .prepare_rebind(executable, &bind_info)
        .expect("prepared rebind candidate 2");
    state.abort_rebind(candidate2).expect("aborted candidate 2");

    // Invalidate executable:
    state.invalidate(executable).expect("invalidated");
    let after_invalidation = state
        .execute(
            executable,
            &identity,
            &preconditions,
            &contracts,
            ExecutionBuffers::default(),
        )
        .expect_err("execute on invalidated executable");
    assert_eq!(
        after_invalidation,
        AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable)
    );

    // Unload executable:
    state.unload_region(executable).expect("unloaded");
}

#[test]
fn compile_region_refuses_corrupted_artifact_hash() {
    use tenta_device::plugin::repr::{ArtifactRepr, ContentHashRepr};

    let (mut state, device, _) = a_state_with_a_device();

    let bytes = b"artifact-bytes";
    let bad_hash = ContentHashRepr::ZERO; // All zeroes, does not match bytes
    let artifact = ArtifactRepr::of(bad_hash, bytes);

    let err = state
        .compile_region(device, &artifact)
        .expect_err("mismatched artifact hash");
    assert_eq!(err, AmdPluginRefusal::ArtifactHashMismatch);
}

#[test]
fn bind_refuses_exact_requirement_and_cross_tenant() {
    use crate::plugin::error::SubmissionDefect;
    use tenta_device::plugin::api::BindInfoRepr;
    use tenta_device::plugin::repr::{ArtifactRepr, ContentHashRepr, ProfileRefRepr};

    let (mut state, device, security) = a_state_with_a_device();
    let artifact = ArtifactRepr::from_hash(ContentHashRepr::ZERO);
    let executable = state
        .compile_region(device, &artifact)
        .expect("compiled region");

    let profile =
        ProfileRefRepr::new("decoder", 1, ContentHashRepr::ZERO, ContentHashRepr::ZERO).unwrap();

    // Exact requirement refusal:
    let exact_bind = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: profile,
        carries_exact_requirement: 1,
        security,
        allocations: tenta_device::plugin::repr::SliceRepr::empty(),
    };
    let err = state
        .bind(executable, &exact_bind, &[])
        .expect_err("exact requirement");
    assert_eq!(err, AmdPluginRefusal::BindCarriesExactRequirement);

    // Cross-tenant refusal:
    let mut foreign_security = security;
    foreign_security.tenant = 999;
    let foreign_bind = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: profile,
        carries_exact_requirement: 0,
        security: foreign_security,
        allocations: tenta_device::plugin::repr::SliceRepr::empty(),
    };
    let err = state
        .bind(executable, &foreign_bind, &[])
        .expect_err("foreign tenant");
    assert_eq!(
        err,
        AmdPluginRefusal::SubmissionIdentity(SubmissionDefect::Tenant)
    );
}

#[test]
fn a_draining_backend_refuses_executable_new_work_and_admits_drain() {
    use tenta_device::plugin::api::BindInfoRepr;
    use tenta_device::plugin::hosting::ExecutionBuffers;
    use tenta_device::plugin::repr::{
        ArtifactRepr, ContentHashRepr, ProfileRefRepr, StateRepresentationRequirementRepr,
    };

    let (mut state, device, security) = a_state_with_a_device();
    let artifact = ArtifactRepr::from_hash(ContentHashRepr::ZERO);
    let executable = state
        .compile_region(device, &artifact)
        .expect("compiled region while active");

    state.begin_draining().expect("begin draining");

    // New work refused:
    assert_eq!(
        state
            .compile_region(device, &artifact)
            .expect_err("compile while draining"),
        AmdPluginRefusal::NotAcceptingWork(LifecyclePhase::Draining)
    );

    let profile =
        ProfileRefRepr::new("decoder", 1, ContentHashRepr::ZERO, ContentHashRepr::ZERO).unwrap();
    let bind_info = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: profile,
        carries_exact_requirement: 0,
        security,
        allocations: tenta_device::plugin::repr::SliceRepr::empty(),
    };
    assert_eq!(
        state
            .bind(executable, &bind_info, &[])
            .expect_err("bind while draining"),
        AmdPluginRefusal::NotAcceptingWork(LifecyclePhase::Draining)
    );

    let identity = an_identity(security, 101);
    let req = StateRepresentationRequirementRepr {
        struct_size: std::mem::size_of::<StateRepresentationRequirementRepr>(),
        is_exact: 1,
        error_contract: 0,
        phase: 0,
        layout_class: 0,
        memory_space: 0,
        tier: 0,
        profile,
    };
    assert_eq!(
        state
            .execute(
                executable,
                &identity,
                &[req],
                &[ContentHashRepr::ZERO],
                ExecutionBuffers::default(),
            )
            .expect_err("execute while draining"),
        AmdPluginRefusal::NotAcceptingWork(LifecyclePhase::Draining)
    );

    // Drain functions admitted through gate:
    state
        .unload_region(executable)
        .expect("unload while draining");
}

#[test]
fn submit_without_matching_identity_is_rejected() {
    use crate::plugin::error::SubmissionDefect;

    let (mut state, device, security) = a_state_with_a_device();
    let queue = state.create_queue(device, 0).expect("queue opens");

    // 1. Struct size mismatch:
    let mut bad_size = an_identity(security, 100);
    bad_size.struct_size = std::mem::size_of::<BackendSubmitIdentity>() - 1;
    let err = state
        .submit(queue, &bad_size, &[])
        .expect_err("bad struct size must be rejected");
    assert_eq!(
        err,
        AmdPluginRefusal::SubmissionIdentity(SubmissionDefect::StructSize)
    );
    assert_eq!(err.status(), Status::DENIED);

    // 2. Missing intent (0):
    let no_intent = an_identity(security, 0);
    let err = state
        .submit(queue, &no_intent, &[])
        .expect_err("submission without intent must be rejected");
    assert_eq!(
        err,
        AmdPluginRefusal::SubmissionIdentity(SubmissionDefect::MissingIntent)
    );
    assert_eq!(err.status(), Status::DENIED);

    // 3. Foreign security context:
    let mut foreign_context = security;
    foreign_context.security_context = 999;
    let foreign_ctx_identity = an_identity(foreign_context, 100);
    let err = state
        .submit(queue, &foreign_ctx_identity, &[])
        .expect_err("submission under foreign security context must be rejected");
    assert_eq!(
        err,
        AmdPluginRefusal::SubmissionIdentity(SubmissionDefect::SecurityContext)
    );
    assert_eq!(err.status(), Status::DENIED);

    // 4. Foreign tenant:
    let mut foreign_tenant = security;
    foreign_tenant.tenant = 888;
    let foreign_tenant_identity = an_identity(foreign_tenant, 100);
    let err = state
        .submit(queue, &foreign_tenant_identity, &[])
        .expect_err("submission under foreign tenant must be rejected");
    assert_eq!(
        err,
        AmdPluginRefusal::SubmissionIdentity(SubmissionDefect::Tenant)
    );
    assert_eq!(err.status(), Status::DENIED);
}

#[test]
fn callback_returns_identity_unchanged() {
    use std::sync::atomic::{AtomicU64, Ordering};
    static OBSERVED_INTENT: AtomicU64 = AtomicU64::new(0);
    static OBSERVED_CONTEXT: AtomicU64 = AtomicU64::new(0);
    static OBSERVED_TENANT: AtomicU64 = AtomicU64::new(0);
    static OBSERVED_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    extern "C" fn record_identity(identity: *const BackendSubmitIdentity, _context: u32) -> Status {
        if let Some(id) = unsafe { identity.as_ref() } {
            OBSERVED_INTENT.store(id.submission_intent, Ordering::SeqCst);
            OBSERVED_CONTEXT.store(id.security.security_context, Ordering::SeqCst);
            OBSERVED_TENANT.store(id.security.tenant, Ordering::SeqCst);
            OBSERVED_SEQUENCE.store(id.attempt.sequence.into(), Ordering::SeqCst);
        }
        Status::OK
    }

    let (mut state, device, security) = a_state_with_a_device();
    state
        .register_callback(device, record_identity, 42)
        .expect("callback registered");
    let queue = state.create_queue(device, 0).expect("queue opens");

    let mut identity = an_identity(security, 12345);
    identity.attempt.sequence = 77;
    let _event = state
        .submit(queue, &identity, &[])
        .expect("submission succeeds");

    let owed = state.take_pending_delivery();
    assert!(owed.is_some(), "a pending delivery must be scheduled");
    if let Some((cb, ctx)) = owed {
        assert_eq!(ctx, 42);
        let status = cb(&identity, ctx);
        assert_eq!(status, Status::OK);
    }

    assert_eq!(OBSERVED_INTENT.load(Ordering::SeqCst), 12345);
    assert_eq!(
        OBSERVED_CONTEXT.load(Ordering::SeqCst),
        security.security_context
    );
    assert_eq!(OBSERVED_TENANT.load(Ordering::SeqCst), security.tenant);
    assert_eq!(OBSERVED_SEQUENCE.load(Ordering::SeqCst), 77);
}

#[cfg(test)]
fn test_bindings_schema() -> (
    tenta_plan::binding::BindingSchema,
    tenta_core_types::ContentHash,
    tenta_core_types::ContentHash,
    tenta_core_types::ContentHash,
    tenta_core_types::ContentHash,
) {
    use sha2::{Digest, Sha256};
    use tenta_core_types::{ContentHash, SchemaId};
    use tenta_plan::binding::{
        BindingFieldKind, BindingFieldSpec, BindingSchema, BindingSchemaId, BindingSchemaVersion,
    };
    use tenta_tensor::AccessMode;

    let domain = SchemaId::new("tf-amd-test", 1).expect("domain");
    let mut hasher = Sha256::new();
    hasher.update(b"exec");
    let exec_hash = ContentHash::new(domain.clone(), hasher.finalize().into());
    let mut hasher2 = Sha256::new();
    hasher2.update(b"artifact");
    let artifact_hash = ContentHash::new(domain.clone(), hasher2.finalize().into());
    let zero_hash = ContentHash::new(domain, [0; 32]);

    let schema = BindingSchema::seal(
        BindingSchemaId::new("decode-v1").expect("a schema id"),
        BindingSchemaVersion::new(1),
        vec![
            BindingFieldSpec::new("token-ids", BindingFieldKind::PerSlot, AccessMode::ReadOnly)
                .expect("field"),
            BindingFieldSpec::new("logits", BindingFieldKind::PerSlot, AccessMode::WriteOnly)
                .expect("field"),
        ],
        Vec::new(),
    )
    .expect("schema");
    let declared = schema
        .binding_hash(&exec_hash, &artifact_hash)
        .expect("declared");
    (schema, declared, exec_hash, artifact_hash, zero_hash)
}

fn test_slot_binding(
    lease: &tenta_executor::slot::RequestSlotLease,
) -> tenta_executor::bindings::RequestSlotBinding {
    tenta_executor::bindings::RequestSlotBinding::of(
        tenta_executor::batch::RequestSlotIndex::new(0),
        lease,
        tenta_executor::SecurityContextClaims::new(
            lease.context(),
            lease.tenant(),
            "slot-subject".to_owned(),
            vec!["inference".to_owned()],
            7,
            tenta_core_types::RevocationEpoch::new(4),
            tenta_core_types::SecureTimestamp::from_seconds(4_000),
        ),
    )
    .expect("claims match lease")
    .with_field(tenta_executor::bindings::BoundField::new(
        "token-ids",
        tenta_executor::bindings::ResourceRegion::new(1, 0, 64),
        tenta_tensor::AccessMode::ReadOnly,
    ))
    .with_field(tenta_executor::bindings::BoundField::new(
        "logits",
        tenta_executor::bindings::ResourceRegion::new(1, 64, 64),
        tenta_tensor::AccessMode::WriteOnly,
    ))
}

#[test]
fn bound_executable_survives_token_sequence_without_rebind() {
    use tenta_core_types::{BindingGeneration, PlanEpoch, RequestId, SecurityContextId, TenantId};
    use tenta_executor::batch::{
        BatchIndex, BatchIndexBinding, BatchIndexEntry, OccupiedBatchIndexEntry, RequestSlotIndex,
    };
    use tenta_executor::bindings::{ExecutionBindings, ExecutionBindingsDraft, ExecutionPhase};
    use tenta_executor::rebind::BoundExecutable;
    use tenta_executor::slot::{RequestSlotId, SlotRegistry};

    let (schema, declared, exec_hash, artifact_hash, zero_hash) = test_bindings_schema();

    let mut registry = SlotRegistry::new(1, 256).expect("registry");
    let slot_id = RequestSlotId::new(0);
    let request_id = RequestId::new(1).expect("request id");
    let tenant = TenantId::new(11).expect("tenant");
    let context = SecurityContextId::new(7).expect("context");
    let lease = registry
        .acquire(slot_id, PlanEpoch::from_raw(1), request_id, tenant, context)
        .expect("acquired");

    let entry = OccupiedBatchIndexEntry::of(
        BatchIndex::new(0),
        BatchIndex::new(0),
        RequestSlotIndex::new(0),
        &lease,
    );
    let batch_index = BatchIndexBinding::build(vec![BatchIndexEntry::Occupied(entry)], &registry)
        .expect("batch index");

    let slot_binding = test_slot_binding(&lease);

    let draft = ExecutionBindingsDraft {
        schema_hash: schema.canonical_hash().clone(),
        executable: exec_hash,
        artifact: artifact_hash,
        model_snapshot: tenta_executor::bindings::ModelSnapshotBinding::new(
            zero_hash.clone(),
            zero_hash.clone(),
        ),
        phase: ExecutionPhase::Decode,
        batch_index,
        request_slots: vec![slot_binding],
        shared_fields: Vec::new(),
    };

    let admission = tenta_executor::authorization::SlotAdmission::issue(
        tenta_executor::authorization::SlotOperationKind::Bind,
        lease.slot(),
        lease.generation(),
        lease.request(),
        lease.tenant(),
        lease.context(),
        1,
    );

    let bindings = ExecutionBindings::bind(&schema, &declared, draft, &registry, vec![admission])
        .expect("valid bindings");

    let initial_generation = BindingGeneration::from_raw(1);
    let bound = BoundExecutable::try_new(
        bindings,
        PlanEpoch::from_raw(1),
        initial_generation,
        zero_hash,
        tenta_state::BindingAssociationHolder::empty(),
    )
    .expect("a stateless binding");

    // The same BoundExecutable serves consecutive tokens; BindingGeneration does not grow:
    for token_step in 0..8_u64 {
        bound
            .still_valid(
                &registry,
                PlanEpoch::from_raw(1),
                schema.canonical_hash(),
                bound.adapter_snapshot(),
            )
            .expect("binding survives token sequence step without rebind");
        assert_eq!(
            bound.generation(),
            initial_generation,
            "binding generation must not advance during token sequence at step {token_step}"
        );
    }
}

#[test]
fn exact_relocation_does_not_invalidate_binding() {
    use tenta_core_types::{BindingGeneration, PlanEpoch, RequestId, SecurityContextId, TenantId};
    use tenta_executor::batch::{
        BatchIndex, BatchIndexBinding, BatchIndexEntry, OccupiedBatchIndexEntry, RequestSlotIndex,
    };
    use tenta_executor::bindings::{ExecutionBindings, ExecutionBindingsDraft, ExecutionPhase};
    use tenta_executor::rebind::BoundExecutable;
    use tenta_executor::slot::{RequestSlotId, SlotRegistry};

    let (schema, declared, exec_hash, artifact_hash, zero_hash) = test_bindings_schema();

    let mut registry = SlotRegistry::new(1, 256).expect("registry");
    let slot_id = RequestSlotId::new(0);
    let request_id = RequestId::new(1).expect("request id");
    let tenant = TenantId::new(11).expect("tenant");
    let context = SecurityContextId::new(7).expect("context");
    let lease = registry
        .acquire(slot_id, PlanEpoch::from_raw(1), request_id, tenant, context)
        .expect("acquired");

    let entry = OccupiedBatchIndexEntry::of(
        BatchIndex::new(0),
        BatchIndex::new(0),
        RequestSlotIndex::new(0),
        &lease,
    );
    let batch_index = BatchIndexBinding::build(vec![BatchIndexEntry::Occupied(entry)], &registry)
        .expect("batch index");

    let slot_binding = test_slot_binding(&lease);

    let draft = ExecutionBindingsDraft {
        schema_hash: schema.canonical_hash().clone(),
        executable: exec_hash,
        artifact: artifact_hash,
        model_snapshot: tenta_executor::bindings::ModelSnapshotBinding::new(
            zero_hash.clone(),
            zero_hash.clone(),
        ),
        phase: ExecutionPhase::Prefill,
        batch_index,
        request_slots: vec![slot_binding],
        shared_fields: Vec::new(),
    };

    let admission = tenta_executor::authorization::SlotAdmission::issue(
        tenta_executor::authorization::SlotOperationKind::Bind,
        lease.slot(),
        lease.generation(),
        lease.request(),
        lease.tenant(),
        lease.context(),
        1,
    );

    let bindings = ExecutionBindings::bind(&schema, &declared, draft, &registry, vec![admission])
        .expect("valid bindings");

    let bound = BoundExecutable::try_new(
        bindings,
        PlanEpoch::from_raw(1),
        BindingGeneration::from_raw(1),
        zero_hash,
        tenta_state::BindingAssociationHolder::empty(),
    )
    .expect("a stateless binding");

    // Exact relocation: representation generation moves underneath without altering plan epoch or binding
    bound
        .still_valid(
            &registry,
            PlanEpoch::from_raw(1),
            schema.canonical_hash(),
            bound.adapter_snapshot(),
        )
        .expect("exact relocation does not invalidate binding");
    assert_eq!(bound.generation(), BindingGeneration::from_raw(1));
    assert_eq!(bound.epoch(), PlanEpoch::from_raw(1));
}

#[test]
fn plan_epoch_change_forces_full_rebind() {
    use tenta_core_types::{BindingGeneration, PlanEpoch, RequestId, SecurityContextId, TenantId};
    use tenta_executor::batch::{
        BatchIndex, BatchIndexBinding, BatchIndexEntry, OccupiedBatchIndexEntry, RequestSlotIndex,
    };
    use tenta_executor::bindings::{ExecutionBindings, ExecutionBindingsDraft, ExecutionPhase};
    use tenta_executor::error::ExecutorRefusal;
    use tenta_executor::rebind::BoundExecutable;
    use tenta_executor::slot::{RequestSlotId, SlotRegistry};

    let (schema, declared, exec_hash, artifact_hash, zero_hash) = test_bindings_schema();

    let mut registry = SlotRegistry::new(1, 256).expect("registry");
    let slot_id = RequestSlotId::new(0);
    let request_id = RequestId::new(1).expect("request id");
    let tenant = TenantId::new(11).expect("tenant");
    let context = SecurityContextId::new(7).expect("context");
    let lease = registry
        .acquire(slot_id, PlanEpoch::from_raw(1), request_id, tenant, context)
        .expect("acquired");

    let entry = OccupiedBatchIndexEntry::of(
        BatchIndex::new(0),
        BatchIndex::new(0),
        RequestSlotIndex::new(0),
        &lease,
    );
    let batch_index = BatchIndexBinding::build(vec![BatchIndexEntry::Occupied(entry)], &registry)
        .expect("batch index");

    let slot_binding = test_slot_binding(&lease);

    let draft = ExecutionBindingsDraft {
        schema_hash: schema.canonical_hash().clone(),
        executable: exec_hash,
        artifact: artifact_hash,
        model_snapshot: tenta_executor::bindings::ModelSnapshotBinding::new(
            zero_hash.clone(),
            zero_hash.clone(),
        ),
        phase: ExecutionPhase::Prefill,
        batch_index,
        request_slots: vec![slot_binding],
        shared_fields: Vec::new(),
    };

    let admission = tenta_executor::authorization::SlotAdmission::issue(
        tenta_executor::authorization::SlotOperationKind::Bind,
        lease.slot(),
        lease.generation(),
        lease.request(),
        lease.tenant(),
        lease.context(),
        1,
    );

    let bindings = ExecutionBindings::bind(&schema, &declared, draft, &registry, vec![admission])
        .expect("valid bindings");

    let bound = BoundExecutable::try_new(
        bindings,
        PlanEpoch::from_raw(1),
        BindingGeneration::from_raw(1),
        zero_hash,
        tenta_state::BindingAssociationHolder::empty(),
    )
    .expect("a stateless binding");

    // Published epoch moves to 2: forces full rebind
    let refusal = bound
        .still_valid(
            &registry,
            PlanEpoch::from_raw(2),
            schema.canonical_hash(),
            bound.adapter_snapshot(),
        )
        .expect_err("plan epoch change must force full rebind");
    assert_eq!(
        refusal,
        ExecutorRefusal::EpochNotPublished {
            published: PlanEpoch::from_raw(2),
            submitted: PlanEpoch::from_raw(1),
        }
    );
}

#[test]
fn rebind_publish_race_resolves_by_generation_cas() {
    use std::sync::{Arc, Barrier};
    use std::thread;
    use tenta_core_types::{BindingGeneration, PlanEpoch, RequestId, SecurityContextId, TenantId};
    use tenta_executor::batch::{
        BatchIndex, BatchIndexBinding, BatchIndexEntry, OccupiedBatchIndexEntry, RequestSlotIndex,
    };
    use tenta_executor::bindings::{ExecutionBindings, ExecutionBindingsDraft, ExecutionPhase};
    use tenta_executor::error::ExecutorRefusal;
    use tenta_executor::rebind::{
        BoundExecutable, BoundExecutableSlot, PreparationDeadline, PreparationState,
    };
    use tenta_executor::slot::{RequestSlotId, SlotRegistry};

    let (schema, declared, exec_hash, artifact_hash, zero_hash) = test_bindings_schema();

    let mut registry = SlotRegistry::new(1, 256).expect("registry");
    let slot_id = RequestSlotId::new(0);
    let request_id = RequestId::new(1).expect("request id");
    let tenant = TenantId::new(11).expect("tenant");
    let context = SecurityContextId::new(7).expect("context");
    let lease = registry
        .acquire(slot_id, PlanEpoch::from_raw(1), request_id, tenant, context)
        .expect("acquired");

    let entry = OccupiedBatchIndexEntry::of(
        BatchIndex::new(0),
        BatchIndex::new(0),
        RequestSlotIndex::new(0),
        &lease,
    );
    let batch_index = BatchIndexBinding::build(vec![BatchIndexEntry::Occupied(entry)], &registry)
        .expect("batch index");

    let slot_binding = test_slot_binding(&lease);

    let draft = ExecutionBindingsDraft {
        schema_hash: schema.canonical_hash().clone(),
        executable: exec_hash,
        artifact: artifact_hash,
        model_snapshot: tenta_executor::bindings::ModelSnapshotBinding::new(
            zero_hash.clone(),
            zero_hash.clone(),
        ),
        phase: ExecutionPhase::Prefill,
        batch_index,
        request_slots: vec![slot_binding],
        shared_fields: Vec::new(),
    };

    let admission = tenta_executor::authorization::SlotAdmission::issue(
        tenta_executor::authorization::SlotOperationKind::Bind,
        lease.slot(),
        lease.generation(),
        lease.request(),
        lease.tenant(),
        lease.context(),
        1,
    );

    let bindings = ExecutionBindings::bind(&schema, &declared, draft, &registry, vec![admission])
        .expect("valid bindings");

    let active = BoundExecutable::try_new(
        bindings.clone(),
        PlanEpoch::from_raw(1),
        BindingGeneration::from_raw(1),
        zero_hash,
        tenta_state::BindingAssociationHolder::empty(),
    )
    .expect("a stateless binding");

    let slot = Arc::new(BoundExecutableSlot::new(active.clone()));
    let barrier = Arc::new(Barrier::new(2));

    let mut handles = Vec::new();
    for thread_idx in 0..2 {
        let slot_clone = Arc::clone(&slot);
        let barrier_clone = Arc::clone(&barrier);
        let candidate = BoundExecutable::try_new(
            bindings.clone(),
            PlanEpoch::from_raw(1),
            BindingGeneration::from_raw(2),
            active.adapter_snapshot().clone(),
            tenta_state::BindingAssociationHolder::empty(),
        )
        .expect("a stateless binding");
        let lease_id = tenta_executor::identity::RequestSlotLeaseId::new(thread_idx + 10).unwrap();
        let prepared = slot_clone
            .prepare(candidate, vec![lease_id], PreparationDeadline::at(50))
            .expect("prepared candidate");
        handles.push(thread::spawn(move || {
            barrier_clone.wait();
            (prepared.id(), slot_clone.publish(prepared))
        }));
    }

    let mut published = 0;
    let mut lost = 0;
    let mut prep_ids = Vec::new();
    for handle in handles {
        let (id, outcome) = handle.join().expect("thread join");
        prep_ids.push(id);
        match outcome {
            Ok(published_gen) => {
                assert_eq!(published_gen.generation(), BindingGeneration::from_raw(2));
                published += 1;
            }
            Err(ExecutorRefusal::LostRebindRace {
                expected,
                published: current,
            }) => {
                assert_eq!(expected, 1);
                assert_eq!(current, 2);
                lost += 1;
            }
            Err(other) => panic!("unexpected outcome: {other:?}"),
        }
    }
    assert_eq!(
        (published, lost),
        (1, 1),
        "exactly one publisher wins and one loses"
    );
    assert_eq!(
        slot.generation().expect("current generation"),
        BindingGeneration::from_raw(2)
    );

    // Winner's record is published, loser's is aborted:
    let states: Vec<PreparationState> = prep_ids
        .iter()
        .map(|id| slot.preparation_state(*id).expect("state"))
        .collect();
    assert_eq!(
        states
            .iter()
            .filter(|s| **s == PreparationState::Published)
            .count(),
        1
    );
    assert_eq!(
        states
            .iter()
            .filter(|s| **s == PreparationState::Aborted)
            .count(),
        1
    );
}

#[test]
fn binding_schema_hash_mismatch_is_rejected() {
    use tenta_core_types::{
        BindingGeneration, ContentHash, PlanEpoch, RequestId, SchemaId, SecurityContextId, TenantId,
    };
    use tenta_executor::batch::{
        BatchIndex, BatchIndexBinding, BatchIndexEntry, OccupiedBatchIndexEntry, RequestSlotIndex,
    };
    use tenta_executor::bindings::{ExecutionBindings, ExecutionBindingsDraft, ExecutionPhase};
    use tenta_executor::error::ExecutorRefusal;
    use tenta_executor::rebind::BoundExecutable;
    use tenta_executor::slot::{RequestSlotId, SlotRegistry};

    let (schema, declared, exec_hash, artifact_hash, zero_hash) = test_bindings_schema();

    let mut registry = SlotRegistry::new(1, 256).expect("registry");
    let slot_id = RequestSlotId::new(0);
    let request_id = RequestId::new(1).expect("request id");
    let tenant = TenantId::new(11).expect("tenant");
    let context = SecurityContextId::new(7).expect("context");
    let lease = registry
        .acquire(slot_id, PlanEpoch::from_raw(1), request_id, tenant, context)
        .expect("acquired");

    let entry = OccupiedBatchIndexEntry::of(
        BatchIndex::new(0),
        BatchIndex::new(0),
        RequestSlotIndex::new(0),
        &lease,
    );
    let batch_index = BatchIndexBinding::build(vec![BatchIndexEntry::Occupied(entry)], &registry)
        .expect("batch index");

    let slot_binding = test_slot_binding(&lease);

    // 1. Rejected at ExecutionBindings::bind when draft.schema_hash mismatches:
    let domain = SchemaId::new("tf-amd-test", 1).expect("domain");
    let bad_draft = ExecutionBindingsDraft {
        schema_hash: ContentHash::new(domain.clone(), [99; 32]), // Mismatched schema hash
        executable: exec_hash.clone(),
        artifact: artifact_hash.clone(),
        model_snapshot: tenta_executor::bindings::ModelSnapshotBinding::new(
            zero_hash.clone(),
            zero_hash.clone(),
        ),
        phase: ExecutionPhase::Prefill,
        batch_index: batch_index.clone(),
        request_slots: vec![slot_binding.clone()],
        shared_fields: Vec::new(),
    };
    let admission = tenta_executor::authorization::SlotAdmission::issue(
        tenta_executor::authorization::SlotOperationKind::Bind,
        lease.slot(),
        lease.generation(),
        lease.request(),
        lease.tenant(),
        lease.context(),
        1,
    );

    let err = ExecutionBindings::bind(&schema, &declared, bad_draft, &registry, vec![admission])
        .expect_err("mismatched draft schema hash must be rejected");
    assert_eq!(
        err,
        ExecutorRefusal::Plan(tenta_plan::PlanRefusal::BindingSchemaMismatch)
    );

    // 2. Rejected at BoundExecutable::still_valid when published schema hash mismatches:
    let good_draft = ExecutionBindingsDraft {
        schema_hash: schema.canonical_hash().clone(),
        executable: exec_hash,
        artifact: artifact_hash,
        model_snapshot: tenta_executor::bindings::ModelSnapshotBinding::new(
            zero_hash.clone(),
            zero_hash.clone(),
        ),
        phase: ExecutionPhase::Prefill,
        batch_index,
        request_slots: vec![slot_binding],
        shared_fields: Vec::new(),
    };
    let admission2 = tenta_executor::authorization::SlotAdmission::issue(
        tenta_executor::authorization::SlotOperationKind::Bind,
        lease.slot(),
        lease.generation(),
        lease.request(),
        lease.tenant(),
        lease.context(),
        1,
    );
    let bindings =
        ExecutionBindings::bind(&schema, &declared, good_draft, &registry, vec![admission2])
            .expect("valid bindings");

    let bound = BoundExecutable::try_new(
        bindings,
        PlanEpoch::from_raw(1),
        BindingGeneration::from_raw(1),
        zero_hash,
        tenta_state::BindingAssociationHolder::empty(),
    )
    .expect("a stateless binding");
    let wrong_schema = ContentHash::new(domain, [88; 32]);
    let err2 = bound
        .still_valid(
            &registry,
            PlanEpoch::from_raw(1),
            &wrong_schema,
            bound.adapter_snapshot(),
        )
        .expect_err("schema mismatch in still_valid must be rejected");
    assert_eq!(
        err2,
        ExecutorRefusal::Plan(tenta_plan::PlanRefusal::BindingSchemaMismatch)
    );
}

#[test]
fn vacant_entry_without_zeroization_proof_is_rejected() {
    use sha2::{Digest, Sha256};
    use tenta_core_types::{ContentHash, SchemaId};
    use tenta_executor::batch::{
        BatchIndex, BatchIndexBinding, BatchIndexEntry, VacantBatchIndexEntry, ZeroedSlotBinding,
    };
    use tenta_executor::error::ExecutorRefusal;
    use tenta_executor::slot::{RequestSlotId, SlotGeneration, SlotRegistry, ZeroizationProof};

    let registry = SlotRegistry::new(1, 256).expect("registry");
    let domain = SchemaId::new("tf-amd-test", 1).expect("domain");
    let mut hasher = Sha256::new();
    hasher.update(b"zero");
    let witness = ContentHash::new(domain, hasher.finalize().into());

    let proof = ZeroizationProof::new(RequestSlotId::new(0), SlotGeneration::initial(), witness);
    let vacant = VacantBatchIndexEntry::new(
        BatchIndex::new(0),
        BatchIndex::new(0),
        ZeroedSlotBinding::new(RequestSlotId::new(0), SlotGeneration::initial(), proof),
    );

    let err = BatchIndexBinding::build(vec![BatchIndexEntry::Vacant(vacant)], &registry)
        .expect_err("vacant entry without zeroization proof in registry must be rejected");
    assert_eq!(err, ExecutorRefusal::SlotNotZeroized { slot: 0 });
}

#[test]
fn abi_struct_layout_matches_single_source_constant() {
    use tenta_device::plugin::api::{
        BackendApi, BackendCreateInfo, ExecutableApi, MemoryApi, QueuesEventsApi,
        TelemetryHealthApi,
    };
    use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

    // 1. Offered tables declare exact size_of:
    let tables = tables::tables();
    assert_eq!(tables.core.struct_size, std::mem::size_of::<BackendApi>());
    assert_eq!(
        tables
            .memory
            .as_ref()
            .expect("valid tables")
            .expect("group offered")
            .struct_size,
        std::mem::size_of::<MemoryApi>()
    );
    assert_eq!(
        tables
            .queues_events
            .as_ref()
            .expect("valid tables")
            .expect("group offered")
            .struct_size,
        std::mem::size_of::<QueuesEventsApi>()
    );
    assert_eq!(
        tables.telemetry_health.struct_size,
        std::mem::size_of::<TelemetryHealthApi>()
    );
    assert_eq!(
        tables
            .executable
            .as_ref()
            .expect("valid tables")
            .expect("group offered")
            .struct_size,
        std::mem::size_of::<ExecutableApi>()
    );

    // 2. Cross-ABI struct sizes match single source constants:
    assert_eq!(
        std::mem::size_of::<BackendCreateInfo>(),
        BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: 1,
            security: SecurityEnvelope {
                security_context: 1,
                tenant: 1
            },
        }
        .struct_size
    );
    assert_eq!(
        std::mem::size_of::<BackendSubmitIdentity>(),
        an_identity(
            SecurityEnvelope {
                security_context: 1,
                tenant: 1
            },
            1
        )
        .struct_size
    );

    // 3. Mutating struct_size or ABI version is refused at the boundary:
    let security = SecurityEnvelope {
        security_context: 7,
        tenant: 11,
    };
    let mut uncreated_state = super::executor::AmdBackend::isolated();
    let mut bad_create = BackendCreateInfo {
        struct_size: std::mem::size_of::<BackendCreateInfo>() - 1,
        abi_version: PLUGIN_ABI_VERSION,
        generation: 1,
        security,
    };
    let refusal = uncreated_state
        .create(&bad_create)
        .expect_err("wrong create struct size");
    assert_eq!(
        refusal,
        AmdPluginRefusal::MalformedStruct("BackendCreateInfo")
    );
    assert_eq!(refusal.status(), Status::VERSION_MISMATCH);

    bad_create.struct_size = std::mem::size_of::<BackendCreateInfo>();
    bad_create.abi_version = PLUGIN_ABI_VERSION + 1;
    let refusal_ver = uncreated_state
        .create(&bad_create)
        .expect_err("unsupported ABI version");
    assert_eq!(
        refusal_ver,
        AmdPluginRefusal::MalformedStruct("BackendCreateInfo.abi_version")
    );
    assert_eq!(refusal_ver.status(), Status::VERSION_MISMATCH);

    let (mut state, device, security) = a_state_with_a_device();
    let queue = state.create_queue(device, 0).expect("queue opens");
    let mut bad_submit = an_identity(security, 10);
    bad_submit.struct_size = std::mem::size_of::<BackendSubmitIdentity>() + 8;
    let submit_refusal = state
        .submit(queue, &bad_submit, &[])
        .expect_err("wrong submit size");
    assert_eq!(
        submit_refusal,
        AmdPluginRefusal::SubmissionIdentity(crate::plugin::error::SubmissionDefect::StructSize)
    );
    assert_eq!(submit_refusal.status(), Status::DENIED);
}

/// Both matrices, run and rendered, with their dimensions pinned.
///
/// Mutation caught: dropping a row from either matrix. `all_held()` is vacuously true of a matrix
/// with fewer rows in it, so the row counts are what turn a lost requirement back into a failure.
///
/// Mutation caught: a row that stops exercising its rule. Each row is an outcome, not a boolean —
/// a backend that answered a step with a refusal of the wrong kind renders `violated(refusal N)`,
/// and one that stopped refusing renders `unrefused`, and both fail `all_held()`.
///
/// It is `#[ignore]`d because `AmdWorld::on` opens `/dev/kfd` and the render nodes of the card
/// the host selected, and a second process on a card that is measuring can fault it (TF-P02-068,
/// `evidence/TF-P02-068/kv-in-host-fault-2026-09-25.md`); the commit hook's test pass must not
/// touch the GPU.
#[test]
#[ignore = "requires the designated AMD device; root runs it alone"]
fn conformance_matrix_through_adapter_and_tables() {
    let _lock = super::executor::plugin_lock();
    super::executor::reset();
    let device = crate::discovery::Device::selected();
    let world = super::matrix::AmdWorld::on(device)
        .expect("the KFD topology reports the selected card at its PCI address");
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let adapter_matrix = super::matrix::through_adapter(&mut adapter, &world)
        .expect("the matrix ran through the adapter");
    assert!(
        adapter_matrix.all_held(),
        "adapter matrix has unheld rows:\n{}",
        adapter_matrix.render()
    );
    println!("{}", adapter_matrix.render());

    super::executor::reset();
    let tables_matrix = super::matrix::through_tables(&world);
    assert!(
        tables_matrix.all_held(),
        "tables matrix has unheld rows:\n{}",
        tables_matrix.render()
    );
    println!("{}", tables_matrix.render());
    super::executor::reset();

    // The dimensions are pinned, not just the outcomes: `all_held` is vacuously true of an empty
    // matrix and of one a row was dropped from, so a matrix that quietly lost rows would keep
    // passing. These are the counts the rendered evidence carries, and a change to either matrix
    // has to come through here.
    assert_eq!(
        adapter_matrix.rows().len(),
        40,
        "adapter matrix row count changed:\n{}",
        adapter_matrix.render()
    );
    assert_eq!(
        tables_matrix.rows().len(),
        11,
        "tables matrix row count changed:\n{}",
        tables_matrix.render()
    );
    assert_eq!(
        adapter_matrix.rows().len() + tables_matrix.rows().len(),
        51,
        "the two matrices together are the 51 rows the evidence renders (check 48 of ABI 44 \
         group 41 the forty-seventh, check 51 of ABI 47 the forty-eighth, check 53 of ABI 54 the \
         forty-ninth, check 54 of ABI 56 the fiftieth, check 55 of ABI 59 the fifty-first)"
    );
}

// ---- placement capabilities (ADR-0039) ------------------------------------------------------------

/// **The unit-tier words on what nobody holds are refused before anything is read** (ABI 47,
/// TF-P02-138 F3d): a plan on a device this executor never opened, homes on a load it never began,
/// the tiers of a seat whose model it never sealed. No card: the handles are refused first. The
/// table declares all three words beside the weight-streaming group, as bit 46 requires.
///
/// **Mutation.** Drop `device_raw` from `plan_unit_tiers`: the unknown handle is answered with a
/// plan, and this fails.
#[test]
fn the_unit_tier_words_refuse_what_nobody_holds() {
    let _lock = super::executor::plugin_lock();
    super::executor::reset();
    let unknown = tenta_device::plugin::repr::DeviceHandle::new(0x5a5a, 1);
    let shape = tenta_device::plugin::conformance::conformance_unit_shape();
    let mut backend = super::executor::backend();
    assert!(matches!(
        backend.plan_unit_tiers(
            unknown,
            &shape,
            b"plugin-conformance-manifest",
            tenta_device::plugin::repr::ContentHashRepr::ZERO,
            0
        ),
        Err(AmdPluginRefusal::UnknownHandle(_) | AmdPluginRefusal::StaleGeneration { .. })
    ));
    drop(backend);
    let table = tables::weight_streaming_table();
    assert!(
        table.plan_unit_tiers.is_some()
            && table.set_unit_homes.is_some()
            && table.get_unit_tiers.is_some()
    );
    let declared = super::capability::declared_predicates().bits();
    let weight_streaming =
        tenta_device::plugin::groups::CapabilityPredicate::WeightStreaming.mask();
    let unit_tiers = tenta_device::plugin::groups::CapabilityPredicate::UnitTiers.mask();
    assert_eq!(
        declared & (weight_streaming | unit_tiers),
        weight_streaming | unit_tiers
    );
    super::executor::reset();
}

/// **A placement word on a device this executor never opened is refused before any figure is
/// computed** — and, for the two words that read the card, before any context is opened. No card:
/// the handle is refused first.
///
/// **Mutation.** Drop `device_raw` from `kv_block_bytes`: the unknown handle is answered with a
/// block cost, and this fails.
#[test]
fn a_placement_word_on_an_unknown_device_is_refused_before_anything_is_read() {
    let _lock = super::executor::plugin_lock();
    super::executor::reset();
    let unknown = tenta_device::plugin::repr::DeviceHandle::new(0x5a5a, 1);
    let shape = tenta_device::plugin::conformance::conformance_shape();
    let fp16 = tenta_device::plugin::repr::KvBlockBytesRepr::ENCODING_FP16;
    let mut backend = super::executor::backend();
    assert!(matches!(
        backend.kv_block_bytes(unknown, &shape, fp16, fp16),
        Err(AmdPluginRefusal::UnknownHandle(_) | AmdPluginRefusal::StaleGeneration { .. })
    ));
    drop(backend);
    super::executor::reset();
}

// ---- opened device identity (ADR-0031, slice B) -------------------------------------------------
//
// Every test below runs without a device: the producer is exercised over hand-built profiles, and
// the executor and the `extern "C"` function over states that hold no native context. Nothing here
// opens `/dev/kfd` or a render node, and the source witness below is what keeps the producer from
// ever doing so.

/// Two addresses a retained context is given in these tests: data of the report's layout (bus 3
/// and bus 7 of domain 0), not the cards of any machine.
const FIRST_FIXTURE_BDF: &str = "0000:03:00.0";
const SECOND_FIXTURE_BDF: &str = "0000:07:00.0";

/// A validated profile of a retained context at `bdf`, with every discovered and observed number
/// arbitrary and the topology address consistent with the BDF.
fn a_retained_profile(bdf: &str) -> crate::discovery::TargetProfile {
    let address = crate::discovery::PciAddress::parse(bdf).expect("a canonical fixture address");
    crate::discovery::TargetProfile {
        kernel_release: Some("6.12.0-identity-fixture".to_owned()),
        kfd_version: crate::uapi::KfdIoctlGetVersionArgs {
            major_version: crate::uapi::KFD_IOCTL_MAJOR_VERSION,
            minor_version: 17,
        },
        bdf: bdf.to_owned(),
        driver: crate::discovery::EXPECTED_DRIVER.to_owned(),
        pci_revision: Some(0xc3),
        render_device_matches_bdf: true,
        gpu_id: 48_578,
        gfx_target_version: crate::discovery::R9700_GFX_TARGET_VERSION,
        vendor_id: crate::discovery::EXPECTED_VENDOR_ID,
        device_id: crate::discovery::R9700_DEVICE_ID,
        domain: address.domain(),
        location_id: address.kfd_location_id(),
        drm_render_minor: 131,
        fw_version: Some(1_000),
        sdma_fw_version: Some(2_000),
        wave_front_size: Some(64),
        simd_count: 32,
        simd_per_cu: 8,
        max_waves_per_simd: 4,
        cwsr_size: 12_345_678,
        ctl_stack_size: 12_288,
    }
}

/// The report of a consistent profile, opened on its own `gpu_id`.
fn report_of(
    profile: &crate::discovery::TargetProfile,
) -> tenta_device::plugin::api::OpenedDeviceIdentityReport {
    super::identity::report_from_profile(profile, u64::from(profile.gpu_id))
        .expect("a consistent profile has a report")
}

/// W36: the report of each selector's retained context is its PCI address, byte for byte.
///
/// The expected bytes are written out here rather than built with the device crate's encoder, so
/// the producer is compared with the layout and not with itself. The third address has a nonzero
/// domain, bus, device and function in every field so each byte position is distinguishable.
///
/// Mutations caught: the domain encoded big-endian; the bus written to byte 3; a kind other than
/// PCI.
#[test]
fn the_opened_identity_of_a_retained_context_is_its_validated_pci_address() {
    use tenta_device::plugin::api::{IDENTITY_KIND_PCI, OpenedDeviceIdentityReport};

    let mut first = [0_u8; 16];
    first[2] = 0x03;
    let mut second = [0_u8; 16];
    second[2] = 0x07;
    let mut spread = [0_u8; 16];
    spread[..5].copy_from_slice(&[0xcd, 0xab, 0xef, 0x1e, 0x06]);
    for (bdf, identity) in [
        (FIRST_FIXTURE_BDF, first),
        (SECOND_FIXTURE_BDF, second),
        ("abcd:ef:1e.6", spread),
    ] {
        let report = report_of(&a_retained_profile(bdf));
        assert_eq!(
            report,
            OpenedDeviceIdentityReport {
                struct_size: 32,
                version: 2,
                identity_kind: IDENTITY_KIND_PCI,
                identity,
            },
            "{bdf}"
        );
        assert_eq!(IDENTITY_KIND_PCI, 1);
        report
            .admit()
            .unwrap_or_else(|refusal| panic!("{bdf}: the device crate refused it: {refusal:?}"));
    }
}

/// W37: a retained context that is not what was validated at open is an invariant break, which
/// crosses as `DEVICE_LOST` and fences the adapter.
///
/// The two `gpu_id` values are arbitrary distinct numbers; neither is a remembered constant.
///
/// Mutations caught: the `gpu_id` comparison removed; the location check removed; the domain
/// comparison removed; an inconsistency mapped to `INVALID` (which would not fence).
#[test]
fn a_retained_context_that_breaks_an_invariant_crosses_as_device_lost() {
    use super::identity::report_from_profile;

    let first = FIRST_FIXTURE_BDF;
    let consistent = a_retained_profile(first);

    let mut renumbered = consistent.clone();
    renumbered.gpu_id = 48_578;
    let mut foreign_render_node = consistent.clone();
    foreign_render_node.render_device_matches_bdf = false;
    let mut trailing_space = consistent.clone();
    trailing_space.bdf = "0000:03:00.0 ".to_owned();
    let mut other_location = consistent.clone();
    other_location.location_id = 1_792;
    let mut other_domain = consistent.clone();
    other_domain.domain = 1;
    other_domain.location_id = 768;

    for (name, profile, opened, cause) in [
        (
            "renumbered context",
            renumbered,
            32_448,
            IdentityInconsistency::ContextIsNotTheOpenedDevice {
                opened: 32_448,
                context: 48_578,
            },
        ),
        (
            "render node of another BDF",
            foreign_render_node,
            48_578,
            IdentityInconsistency::RenderNodeNotBdf,
        ),
        (
            "BDF with a trailing space",
            trailing_space,
            48_578,
            IdentityInconsistency::MalformedRetainedBdf,
        ),
        (
            "location of 0000:07:00.0",
            other_location,
            48_578,
            IdentityInconsistency::TopologyAddressDisagreesWithBdf {
                domain: 0,
                location: 1_792,
            },
        ),
        (
            "domain 1",
            other_domain,
            48_578,
            IdentityInconsistency::TopologyAddressDisagreesWithBdf {
                domain: 1,
                location: 768,
            },
        ),
    ] {
        let refusal = report_from_profile(&profile, opened)
            .expect_err("an inconsistent retained context produced a report");
        assert_eq!(
            refusal,
            AmdPluginRefusal::OpenedIdentityInconsistent(cause),
            "{name}"
        );
        assert_eq!(refusal.status(), Status::DEVICE_LOST, "{name}");
    }
    assert_eq!(consistent.location_id, 768, "the fixture is 0000:03:00.0");
}

/// W38: a wide domain has no version-1 encoding and is the ordinary no-identity refusal, never a
/// truncation — but only once every invariant held.
///
/// Mutations caught: truncation to `u16` (a report with domain 0); the wide domain mapped to
/// `DEVICE_LOST` or `UNSUPPORTED`; representability checked before the address comparison.
#[test]
fn a_domain_version_1_cannot_encode_is_invalid_after_every_invariant_holds() {
    use super::identity::report_from_profile;

    let wide = a_retained_profile("10000:03:00.0");
    assert_eq!((wide.domain, wide.location_id), (0x1_0000, 768));
    let refusal =
        report_from_profile(&wide, u64::from(wide.gpu_id)).expect_err("a wide domain was encoded");
    assert_eq!(
        refusal,
        AmdPluginRefusal::OpenedIdentityUnavailable(IdentityUnavailable::DomainNotRepresentable)
    );
    assert_eq!(refusal.status(), Status::INVALID);

    // The invariant check wins: a topology that disagrees with a wide BDF is a broken context,
    // not a missing identity.
    let mut disagreeing = wide.clone();
    disagreeing.domain = 0;
    let refusal = report_from_profile(&disagreeing, u64::from(disagreeing.gpu_id))
        .expect_err("a disagreeing topology produced a report");
    assert_eq!(
        refusal,
        AmdPluginRefusal::OpenedIdentityInconsistent(
            IdentityInconsistency::TopologyAddressDisagreesWithBdf {
                domain: 0,
                location: 768,
            }
        )
    );
    assert_eq!(refusal.status(), Status::DEVICE_LOST);
}

/// W39: a device opened on a state that retains no native context answers the ordinary
/// no-identity refusal, opens nothing, and validates the handle first.
///
/// Mutations caught: the handle checked after the context (a stale or unknown handle reported as
/// "no identity"); the refusal mapped to `UNSUPPORTED`; a call class the draining gate refuses.
/// Opening a context from the producer (`self.context()`) does not compile, because the method
/// takes `&self`; the source witness
/// `the_opened_identity_producer_reads_only_the_retained_context` holds the rest of that rule
/// without running anything that could open the device.
#[test]
fn a_device_without_a_retained_context_has_no_opened_identity_and_opens_nothing() {
    let (mut state, device, _security) = a_state_with_a_device();
    let no_context =
        AmdPluginRefusal::OpenedIdentityUnavailable(IdentityUnavailable::NoRetainedContext);
    let leases = state.held(ActiveResource::Lease);
    assert!(!state.has_retained_context());

    let refusal = state
        .opened_device_identity(device)
        .expect_err("a state with no context produced an identity");
    assert_eq!(refusal, no_context);
    assert_eq!(refusal.status(), Status::INVALID);
    assert!(
        !state.has_retained_context(),
        "asking the identity opened a native context"
    );
    assert_eq!(state.held(ActiveResource::Lease), leases);

    // The handle is validated before the context is looked at.
    let stale =
        tenta_device::plugin::repr::DeviceHandle::new(device.0.raw, device.generation() + 1);
    assert_eq!(
        state.opened_device_identity(stale),
        Err(AmdPluginRefusal::StaleGeneration {
            expected: device.generation(),
            observed: device.generation() + 1,
        })
    );
    let unknown =
        tenta_device::plugin::repr::DeviceHandle::new(device.0.raw + 1_000, device.generation());
    assert_eq!(
        state.opened_device_identity(unknown),
        Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))
    );

    // Observation: admitted in every phase. Released and Detached have no devices left, so the
    // gate is seen to pass by the handle refusal rather than by the context refusal.
    state.begin_draining().expect("begin draining");
    assert_eq!(
        state.opened_device_identity(device),
        Err(no_context.clone())
    );
    state.quiesce().expect("quiesce with nothing outstanding");
    assert_eq!(state.opened_device_identity(device), Err(no_context));
    state.release_devices().expect("release devices");
    assert_eq!(
        state.opened_device_identity(device),
        Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))
    );
    state.detach().expect("detach");
    assert_eq!(
        state.opened_device_identity(device),
        Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))
    );
    assert!(!state.has_retained_context());
}

/// W39, through the `extern "C"` function on the process-global state: `INVALID`, the out slot
/// untouched, and still no context.
#[test]
fn the_opened_identity_function_answers_invalid_and_leaves_the_slot_without_a_context() {
    use tenta_device::plugin::api::OpenedDeviceIdentityReport;

    let _lock = super::executor::plugin_lock();
    super::executor::reset();
    let security = SecurityEnvelope {
        security_context: 7,
        tenant: 11,
    };
    let device = super::executor::backend().opened_for_a_test(48_578, security);
    let get = tables::tables()
        .opened_device_identity
        .table
        .get_opened_device_identity
        .expect("the function is offered");
    let sentinel = OpenedDeviceIdentityReport {
        struct_size: 31,
        version: 7,
        identity_kind: 9,
        identity: [0xa5; 16],
    };
    let mut slot = sentinel;
    assert_eq!(get(device, &raw mut slot), Status::INVALID);
    assert_eq!(slot, sentinel, "the out slot was written on a refusal");
    assert!(!super::executor::backend().has_retained_context());
    super::executor::reset();
}

/// The producer's source reads the retained context and nothing that can open one.
///
/// A source witness, deliberately: the mutant it is written against (asking `self.context()`,
/// `NativeContext::open_primary`, `discovery::probe`/`locate`, `running_card()` or `Device::selected`) would
/// open the device if a test ran it on this host, and no test of this module may. It also pins
/// which profile fields the pure producer reads (ADR-0030: no software version, no kernel-assigned
/// number beyond the recorded `gpu_id` comparison).
#[test]
fn the_opened_identity_producer_reads_only_the_retained_context() {
    let executor = include_str!("executor.rs");
    let start = executor
        .find("    pub fn opened_device_identity(")
        .expect("the executor method");
    let end = start
        + executor[start..]
            .find("\n    }\n")
            .expect("the end of the executor method");
    let body = &executor[start..end];
    assert!(
        body.contains("self.context.as_ref()"),
        "the method no longer reads the retained context:\n{body}"
    );
    for forbidden in [
        "self.context()",
        "open_primary",
        "NativeContext::",
        "discovery::",
        "running_card",
        "Device::selected",
        "std::env",
        "&mut self",
    ] {
        assert!(
            !body.contains(forbidden),
            "the identity method names `{forbidden}`:\n{body}"
        );
    }

    let producer = include_str!("identity.rs");
    let mut read = std::collections::BTreeSet::new();
    for line in producer
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
    {
        for (at, _) in line.match_indices("profile.") {
            let field: String = line[at + "profile.".len()..]
                .chars()
                .take_while(|character| character.is_ascii_alphanumeric() || *character == '_')
                .collect();
            read.insert(field);
        }
    }
    assert_eq!(
        read,
        [
            "bdf",
            "domain",
            "gpu_id",
            "location_id",
            "render_device_matches_bdf"
        ]
        .into_iter()
        .map(str::to_owned)
        .collect(),
        "the producer reads profile fields beyond the five ADR-0031 names"
    );
}

/// W40: software versions are neither in the report nor a precondition of it (ADR-0030).
///
/// Mutations caught: a version value mixed into the identity bytes; a refusal when a version is
/// unreported.
#[test]
fn the_opened_identity_does_not_depend_on_any_software_version() {
    let base = a_retained_profile(FIRST_FIXTURE_BDF);
    let expected = report_of(&base);
    let mut variants = Vec::new();
    for release in [None, Some("7.0.0-other".to_owned())] {
        let mut profile = base.clone();
        profile.kernel_release = release;
        variants.push(profile);
    }
    for minor in [0, 1, u32::MAX] {
        let mut profile = base.clone();
        profile.kfd_version.minor_version = minor;
        variants.push(profile);
    }
    for firmware in [None, Some(0), Some(u32::MAX)] {
        let mut profile = base.clone();
        profile.fw_version = firmware;
        variants.push(profile.clone());
        profile.sdma_fw_version = firmware;
        variants.push(profile);
    }
    for profile in &variants {
        assert_eq!(report_of(profile), expected, "{profile:?}");
    }
}

/// W41: the two new refusals cross as exactly the statuses ADR-0031 assigns, and
/// [`every_refusal`] carries each cause so `no_refusal_of_this_backend_crosses_as_unsupported`
/// covers them.
///
/// Mutations caught: an unavailable identity crossing as `DEVICE_LOST` (which would fence) or as
/// `UNSUPPORTED`; an inconsistency crossing as `INVALID`; a cause missing from `every_refusal()`.
#[test]
fn opened_identity_refusals_cross_as_invalid_or_device_lost() {
    let unavailable = [
        IdentityUnavailable::NoRetainedContext,
        IdentityUnavailable::DomainNotRepresentable,
    ];
    let inconsistent = [
        IdentityInconsistency::ContextIsNotTheOpenedDevice {
            opened: 32_448,
            context: 48_578,
        },
        IdentityInconsistency::RenderNodeNotBdf,
        IdentityInconsistency::MalformedRetainedBdf,
        IdentityInconsistency::TopologyAddressDisagreesWithBdf {
            domain: 0,
            location: 1_792,
        },
    ];
    let every = every_refusal();
    for cause in unavailable {
        // A cause added to the enum lands here as a compile error.
        match cause {
            IdentityUnavailable::NoRetainedContext
            | IdentityUnavailable::DomainNotRepresentable => {}
        }
        let refusal = AmdPluginRefusal::OpenedIdentityUnavailable(cause);
        assert_eq!(refusal.status(), Status::INVALID, "{refusal}");
        assert!(every.contains(&refusal), "every_refusal() lacks {refusal}");
    }
    for cause in inconsistent {
        match cause {
            IdentityInconsistency::ContextIsNotTheOpenedDevice { .. }
            | IdentityInconsistency::RenderNodeNotBdf
            | IdentityInconsistency::MalformedRetainedBdf
            | IdentityInconsistency::TopologyAddressDisagreesWithBdf { .. } => {}
        }
        let refusal = AmdPluginRefusal::OpenedIdentityInconsistent(cause);
        assert_eq!(refusal.status(), Status::DEVICE_LOST, "{refusal}");
        assert!(every.contains(&refusal), "every_refusal() lacks {refusal}");
    }
}

/// W42 (with the AMD half of W10): this backend declares the group and offers exactly its one
/// function, and the `extern "C"` function refuses an unwritable out slot before the executor runs.
///
/// Mutations caught: the capability without the table; the table without the capability; the
/// executor body run before the out slot is checked (a stale handle with a null slot would then
/// cross as `STALE_GENERATION` rather than `INVALID`).
#[test]
fn this_backend_declares_and_offers_the_opened_identity_group() {
    use tenta_device::plugin::api::OpenedDeviceIdentityReport;
    use tenta_device::plugin::repr::DeviceHandle;

    assert!(
        capability::declared_predicates().holds(CapabilityPredicate::OpenedDeviceIdentity),
        "bit 13 is not declared"
    );
    let tables = tables::tables();
    assert_eq!(tables.opened_device_identity.present, 1);
    assert_eq!(tables.opened_device_identity.reserved, 0);
    assert_eq!(
        tables.opened_device_identity.table.struct_size,
        std::mem::size_of::<tenta_device::plugin::api::OpenedDeviceIdentityApi>()
    );
    assert!(
        tables
            .offers(FunctionGroup::OpenedDeviceIdentity)
            .expect("valid tables")
    );
    tables
        .require(GroupFunction::GetOpenedDeviceIdentity)
        .expect("the function is present");
    let get = tables
        .opened_device_identity
        .table
        .get_opened_device_identity
        .expect("the function is offered");

    let _lock = super::executor::plugin_lock();
    super::executor::reset();
    let security = SecurityEnvelope {
        security_context: 7,
        tenant: 11,
    };
    let device = super::executor::backend().opened_for_a_test(48_578, security);
    let stale = DeviceHandle::new(device.0.raw, device.generation() + 1);
    let mut slot = OpenedDeviceIdentityReport::UNWRITTEN;
    assert_eq!(
        get(stale, &raw mut slot),
        Status::STALE_GENERATION,
        "the stale handle is refused as stale when the slot is writable"
    );
    assert_eq!(
        get(stale, std::ptr::null_mut()),
        Status::INVALID,
        "a null out slot was not refused before the executor ran"
    );
    assert_eq!(get(device, std::ptr::null_mut()), Status::INVALID);
    super::executor::reset();
}

/// W47: every number the kernel or the driver assigns may differ and the report stays
/// byte-identical (ADR-0030 point 6).
///
/// Mutations caught: `gpu_id`, the render minor, the context-save or control-stack size or the SIMD
/// geometry mixed into the identity bytes; a refusal when a kernel-assigned number differs from a
/// remembered constant; `gpu_id` compared with a constant instead of the value recorded at open.
#[test]
fn the_opened_identity_does_not_depend_on_any_kernel_assigned_number() {
    type Edit = fn(&mut crate::discovery::TargetProfile, u32);
    let base = a_retained_profile(FIRST_FIXTURE_BDF);
    let expected = report_of(&base);
    let edits: [(&str, Edit); 8] = [
        ("gpu_id", |profile, value| profile.gpu_id = value),
        ("drm_render_minor", |profile, value| {
            profile.drm_render_minor = value;
        }),
        ("cwsr_size", |profile, value| profile.cwsr_size = value),
        ("ctl_stack_size", |profile, value| {
            profile.ctl_stack_size = value;
        }),
        ("simd_count", |profile, value| profile.simd_count = value),
        ("simd_per_cu", |profile, value| profile.simd_per_cu = value),
        ("max_waves_per_simd", |profile, value| {
            profile.max_waves_per_simd = value;
        }),
        ("wave_front_size", |profile, value| {
            profile.wave_front_size = Some(value);
        }),
    ];
    // Each number alone, then all of them together, over three value sets including 0 and the
    // largest value the type holds. `report_of` pairs each profile with its own `gpu_id` as the
    // value recorded at open.
    for value in [0, 1_792, u32::MAX] {
        let mut together = base.clone();
        for (name, edit) in edits {
            let mut alone = base.clone();
            edit(&mut alone, value);
            assert_eq!(report_of(&alone), expected, "{name} = {value}");
            edit(&mut together, value);
        }
        assert_eq!(report_of(&together), expected, "all = {value}");
    }
    let mut unreported = base.clone();
    unreported.wave_front_size = None;
    assert_eq!(
        report_of(&unreported),
        expected,
        "wave_front_size unreported"
    );
}

// ---- ADR-0034 Stage 1: the model group, the step header and the card comparison ----------------

/// The step payload magics dump as their own names.
///
/// The magic and header-width constants used to be declared once in this crate and once in
/// `tenta-serving`, held together only by a test that compared the two copies through the
/// dev-dependency edge. They are now one declaration in `tenta_device::plugin::repr`, which both
/// crates import directly, so that comparison is gone — a re-export cannot drift from itself. What
/// is left worth asserting is the actual encoded byte pattern.
///
/// **Mutation.** Change either magic's byte pattern: this fails.
#[test]
fn the_step_payload_magics_dump_as_their_own_names() {
    assert_eq!(
        super::resident::STEP_PAYLOAD_MAGIC.to_le_bytes(),
        *b"TFS1",
        "the magic dumps as its own name"
    );
    assert_eq!(
        super::resident::STEP_PAYLOAD_SEAT_MAGIC.to_le_bytes(),
        *b"TFS2",
        "the seat magic dumps as its own name"
    );
}

/// Every payload the adapter writes decodes back to the tokens and the position it was given.
///
/// **Mutation.** Read the token count from bytes 0..4 instead of 4..8; take the position from
/// 4..12; drop the exact-length check: each fails.
#[test]
fn a_step_payload_round_trips_through_the_adapters_own_framing() {
    for (tokens, position) in [
        (vec![10_u32, 20, 30, 40], 0_u64),
        (vec![10, 20, 30, 40], 7),
        (vec![42], 4),
        (vec![0], 0),
        (vec![0, 0, 0], 1_000_000),
    ] {
        let payload = tenta_serving::execute::step_payload(&tokens, position);
        assert_eq!(payload.len(), 16 + 4 * tokens.len());
        let decoded = super::resident::decode_step_payload(&payload).expect("a framed step");
        assert_eq!(decoded.tokens, tokens);
        assert_eq!(decoded.first_position, position);
        assert_eq!(decoded.seat, None, "the plain framing names no seat");
        // The seat framing carries the same step and the seat.
        for seat in [0_u32, 1, 7] {
            let payload = tenta_serving::execute::seat_step_payload(
                &tokens,
                position,
                tenta_executor::slot::RequestSlotId::new(seat),
            );
            assert_eq!(payload.len(), 24 + 4 * tokens.len());
            let decoded =
                super::resident::decode_step_payload(&payload).expect("a seat-framed step");
            assert_eq!(decoded.tokens, tokens);
            assert_eq!(decoded.first_position, position);
            assert_eq!(decoded.seat, Some(seat), "the seat crosses");
        }
    }
}

/// Every malformed payload the contract names is refused, and each crosses as `INVALID`.
///
/// **Mutation.** Accept a payload shorter than the header; accept a wrong magic; accept a zero
/// token count; accept a length that is not `16 + 4n`: each fails.
#[test]
fn a_step_payload_that_is_not_the_framing_is_refused_as_invalid() {
    let good = tenta_serving::execute::step_payload(&[10, 20], 3);
    for (name, payload) in [
        ("empty", Vec::new()),
        ("short of the header", good[..12].to_vec()),
        ("wrong magic", {
            let mut bytes = good.clone();
            bytes[0] = b'X';
            bytes
        }),
        ("zero tokens", {
            let mut bytes = good.clone();
            bytes[4..8].copy_from_slice(&0_u32.to_le_bytes());
            bytes
        }),
        ("a count the length does not match", {
            let mut bytes = good.clone();
            bytes[4..8].copy_from_slice(&3_u32.to_le_bytes());
            bytes
        }),
        ("a window wider than the words", {
            let mut bytes = good.clone();
            bytes.extend_from_slice(&[0, 0, 0, 0]);
            bytes
        }),
        ("a seat framing whose reserved word is not zero", {
            let mut bytes = tenta_serving::execute::seat_step_payload(
                &[10, 20],
                3,
                tenta_executor::slot::RequestSlotId::new(1),
            );
            bytes[20] = 1;
            bytes
        }),
        ("a seat framing cut to the plain header's length", {
            let bytes = tenta_serving::execute::seat_step_payload(
                &[10, 20],
                3,
                tenta_executor::slot::RequestSlotId::new(1),
            );
            bytes[..16 + 8].to_vec()
        }),
    ] {
        let refusal =
            super::resident::decode_step_payload(&payload).expect_err("{name} is not a step");
        assert_eq!(refusal.status(), Status::INVALID, "{name}");
    }
    super::resident::decode_step_payload(&good).expect("the unmutated payload is a step");
}

/// This backend's poison byte is the rule the conforming fixture writes, at every index a row
/// reaches, and it is never the transform of a zero.
///
/// **Mutation.** Change the seed; drop the index from the mix; return `transform(0)`: each fails.
#[test]
fn the_execute_tail_is_the_rule_the_fixture_writes() {
    for index in 0..1024_usize {
        assert_eq!(
            super::resident::execute_tail(index),
            tenta_device::plugin::fixture::execute_tail(index),
            "index {index}"
        );
    }
    assert_eq!(
        super::resident::EXECUTE_TAIL_SEED,
        tenta_device::plugin::fixture::EXECUTE_TAIL_SEED
    );
    assert_ne!(
        super::resident::execute_tail(0),
        tenta_device::plugin::fixture::transform(0),
        "a poison byte is never the transform of a zero"
    );
    assert_ne!(
        super::resident::execute_tail(0),
        0x77,
        "the poison and a write past the window stay distinguishable"
    );
    assert_ne!(
        super::resident::execute_tail(0),
        super::resident::execute_tail(1),
        "the fill varies with position, so a constant tail cannot match it"
    );
}

/// **ADR-0034 D-4: the load door compares the card the caller named with the card the context
/// opened**, names both and prints the opened card's PCI address.
///
/// The comparison is exercised here rather than through `begin_model_load`, because reaching that
/// call needs a retained `NativeContext` and therefore `/dev/kfd`; the ordering that makes the
/// comparison worth anything is pinned by the census below, and the on-card refusal is root's
/// check. The PCI string is carried and never compared (ADR-0030).
///
/// **Mutation.** Make the comparison `asked == asked`; drop the `opened_bdf`; answer `Ok` on a
/// mismatch: each fails.
#[test]
fn a_model_load_for_another_card_is_refused_by_name() {
    use crate::plugin::executor::AmdBackend;
    AmdBackend::admit_model_card(48_578, 48_578, "0000:0b:00.0")
        .expect("the card the context opened is admitted");
    let refusal = AmdBackend::admit_model_card(32_448, 48_578, "0000:0b:00.0")
        .expect_err("a load for another card is refused");
    assert_eq!(refusal.status(), Status::INVALID);
    let message = refusal.to_string();
    assert!(message.contains("32448"), "{message}");
    assert!(message.contains("48578"), "{message}");
    assert!(message.contains("0000:0b:00.0"), "{message}");
    assert!(
        matches!(refusal, AmdPluginRefusal::ModelOnAnotherCard { .. }),
        "{refusal:?}"
    );
}

/// **The two card checks run before anything is allocated, and in this order.**
///
/// A census of `begin_model_load`'s own body: the session's manifest read (`PendingLoad::begin`,
/// which allocates nothing — the engine is cut at the first weights chunk), then the card the
/// device names (ADR-0061 prerequisite P1: the primary context when the record names it, the other
/// card's through `context_for` otherwise, which caches it in the backend's peer contexts; the door
/// never writes `peer_contexts` itself), then the D-4
/// comparison of the record against that context's `gpu_id`, the session handed that context, and
/// only then the event-page admission on it.
///
/// **Mutation.** Move `admit_event_page` above the card's choice; open the card before the manifest
/// is read; compare the record against the primary card for every load again; drop the D-4
/// comparison or the session's card: each fails.
#[test]
fn the_model_load_door_refuses_a_wrong_card_before_it_does_anything() {
    let sources = crate::memory::retention::tests::production_sources();
    let executor = sources
        .iter()
        .find(|(path, _)| path.ends_with("plugin/executor.rs"))
        .map(|(_, text)| text.split_whitespace().collect::<String>())
        .expect("the executor is a crate source");
    let (open, close) =
        crate::memory::retention::tests::body_after(&executor, "pubfnbegin_model_load(", 0);
    let body = executor
        .get(open..close)
        .expect("the body of begin_model_load");
    assert!(
        !body.contains("peer_contexts"),
        "the load door caches another card's context itself"
    );
    assert_eq!(body.matches("context_for(").count(), 1);
    let session = body
        .find("PendingLoad::begin(")
        .expect("the session is opened");
    let card = body
        .find(
            "letcard=ifasked==u64::from(primary.gpu_id()){primary}else{self.context_for(asked)?};",
        )
        .expect("the load opens on the card its device names");
    let compared = body
        .find("Self::admit_model_card(asked,u64::from(card.gpu_id()),&card.profile().bdf)?;")
        .expect("the record is held to the card's context");
    let held = body
        .find("pending.card=Some(card.clone());")
        .expect("the session keeps its card");
    let page = body
        .find("Self::admit_event_page(&card)")
        .expect("the event page is admitted");
    assert!(
        !body.contains("u64::from(primary.gpu_id()),&primary.profile().bdf"),
        "a load is held to the primary card again"
    );
    assert!(
        session < card,
        "the manifest is read before the card is opened"
    );
    assert!(
        card < compared && compared < held,
        "the card is compared, then kept"
    );
    assert!(held < page, "the card is chosen before the event page");
}

/// The model group is offered, complete, and its presence follows the declaration.
///
/// **Mutation.** Set `model_artifact_load` false while keeping the table; drop one function pointer
/// from the table: each fails — the first through
/// `the_declaration_admits_exactly_the_groups_the_tables_offer`, the second here.
#[test]
fn the_model_group_is_offered_with_every_function_present() {
    assert!(
        capability::amd_capabilities().model_artifact_load,
        "the declaration admits the model group"
    );
    assert!(
        capability::declared_predicates().holds(CapabilityPredicate::ModelArtifactLoad),
        "the presence predicate holds"
    );
    let tables = tables::tables();
    assert!(
        tables
            .offers(FunctionGroup::ModelArtifactLoad)
            .expect("valid tables"),
        "the group is offered"
    );
    tables.admit().expect("the offered tables are admitted");
}

/// The encodings and schedule classes this backend declares are the ones its plan builder reads.
///
/// **Mutation.** Declare `KNOWN_ENCODINGS`; drop code 6, code 5, code 2 or code 1; declare a
/// fourth schedule class: each fails. Code 5 is NVFP4, read since the `amd-qwen36-nvfp4` profile;
/// code 2 and class 2 are the Whisper engine's (TF-P02-129); code 1 is the vision tower's (ADR-0065).
#[test]
fn the_declared_model_encodings_are_the_ones_the_plan_builder_places() {
    use crate::plugin::executor::AmdBackend;
    for code in [0_u32, 3, 4, 5, 6, 7, 8] {
        assert_eq!(
            AmdBackend::AMD_SUPPORTED_ENCODINGS >> code & 1,
            1,
            "code {code} is declared"
        );
        if code != 0 {
            assert!(
                crate::kernels::plan::destination_block_bytes(code).is_some(),
                "code {code} has a block width"
            );
        }
    }
    // Code 2 (half precision, row-major) is the Whisper profile's planes, read by the Whisper
    // engine as stored (TF-P02-129), not by the plan builder.
    assert_eq!(
        AmdBackend::AMD_SUPPORTED_ENCODINGS >> 2 & 1,
        1,
        "code 2 is the Whisper planes"
    );
    // Code 1 (BF16, row-major) is the vision tower profile's planes, read by its seal into half
    // precision (ADR-0065 S3), not by the plan builder.
    assert_eq!(
        AmdBackend::AMD_SUPPORTED_ENCODINGS >> 1 & 1,
        1,
        "code 1 is the vision tower planes"
    );
    // Class 3 is the voice schedule: a Piper voice through group 34 (TF-P02-082); class 4 the
    // routed-experts schedule (ADR-0066); class 5 the routed stream (ADR-0068, a `qwen4exp` GGUF); class 6 the
    // speech-patch schedule (ADR-0071, VoxCPM2 through group 51).
    assert_eq!(AmdBackend::AMD_SUPPORTED_SCHEDULE_CLASSES, 0b111_1111);
    assert_ne!(
        AmdBackend::AMD_SUPPORTED_SCHEDULE_CLASSES
            & (1 << tenta_execution_artifact::VOX_SCHEDULE_CLASS),
        0
    );
    assert!(crate::plugin::capability::amd_capabilities().speech_patches);
    assert_eq!(
        AmdBackend::AMD_SUPPORTED_ENCODINGS
            & !tenta_device::plugin::repr::ModelArtifactLoadCapabilityRepr::KNOWN_ENCODINGS,
        0,
        "every declared code is one the ABI knows"
    );
}

/// **The registry destinations this backend declares are the ones its plan builder places**
/// (ABI 18, TF-P02-079): `Q5_K` resident, code 121, and MLX affine resident, code 185, and nothing
/// else. Each is a weight encoding the capability row may carry; `Q5_K` has the one block width
/// the plan reads, and every affine setting `amd-qwen3-dense` admits has a step its products read
/// and a product at every tile.
///
/// **Mutation.** Declare code 120 or 184, or any other registry bit; or let an affine profile row's
/// step differ from the stride the kernels read: this fails.
#[test]
fn the_declared_registry_encodings_are_the_ones_the_plan_builder_places() {
    use crate::kernels::affine::{AffineTile, affine_program};
    use crate::kernels::resident::{Kind, kernel_block_bytes};
    use crate::plugin::executor::AmdBackend;
    use tenta_core_types::encoding_code::{
        MLX_AFFINE_RESIDENT, MLX_AFFINE_SOURCE, Q5_K_RESIDENT, REGISTRY_ENCODING_BASE,
        is_weight_encoding_code,
    };
    use tenta_execution_artifact::{AffineResident, affine_format_recipes};
    let mut declared = Vec::new();
    for (word, bits) in AmdBackend::AMD_SUPPORTED_REGISTRY_ENCODINGS
        .iter()
        .enumerate()
    {
        for bit in 0..64_u32 {
            if bits >> bit & 1 == 1 {
                declared.push(REGISTRY_ENCODING_BASE + 64 * word as u32 + bit);
            }
        }
    }
    assert_eq!(
        declared,
        [
            tenta_core_types::encoding_code::BF16_RESIDENT,
            tenta_core_types::encoding_code::MXFP4_RESIDENT,
            Q5_K_RESIDENT,
            MLX_AFFINE_RESIDENT,
            tenta_core_types::encoding_code::FP8_CHANNEL_RESIDENT
        ]
    );
    for code in &declared {
        assert!(is_weight_encoding_code(*code));
    }
    assert!(crate::kernels::plan::destination_block_bytes(Q5_K_RESIDENT).is_some());
    // the FP8 channel record (TF-P02-139): a row's 256 codes a step, which the FP8 products read
    assert_eq!(
        kernel_block_bytes(Kind::Fp8),
        crate::kernels::plan::destination_block_bytes(
            tenta_core_types::encoding_code::FP8_CHANNEL_RESIDENT
        )
        .expect("a block width")
    );
    let rows = affine_format_recipes();
    assert_eq!(rows.len(), 18);
    let mut programs = std::collections::BTreeSet::new();
    for row in rows {
        assert_eq!(
            (row.source_encoding, row.destination_encoding),
            (MLX_AFFINE_SOURCE, MLX_AFFINE_RESIDENT)
        );
        let layout = AffineResident::new(
            row.value_bytes / 16,
            (1024 / row.scale_prefix_bytes) as usize,
        )
        .expect("an admitted setting");
        assert_eq!(
            kernel_block_bytes(Kind::Affine(layout)),
            row.block_bytes as usize
        );
        for tile in [
            AffineTile::Wide,
            AffineTile::Narrow,
            AffineTile::Micro,
            AffineTile::Single,
        ] {
            programs.insert((layout.bits(), affine_program(layout, tile).name()));
        }
    }
    // six widths, four tiles each, and the group is an argument rather than a program
    assert_eq!(programs.len(), 24);
}

/// **The encode word is declared and offered** (ADR-0043, TF-P02-079): the mixed engine answers
/// it, and the group's presence is the three model predicates.
#[test]
fn the_encode_group_is_declared_and_offered() {
    assert!(crate::plugin::capability::amd_capabilities().model_encode);
    let tables = crate::plugin::tables::tables();
    assert!(
        tables
            .model_encode
            .is_some()
            .expect("an admitted presence tag")
    );
}

/// **A deduplicated replay reports the length it left in the output allocation, not zero.**
///
/// A census and not a run: reaching `execute` needs allocations, and this backend's `alloc` opens
/// the retained context on a host that has a card. What the census pins is the arm itself —
/// `ExecuteRequest::confirm_outputs` refuses a result that reports no output bytes against a
/// non-empty output declaration with `ExecutionOutputUnaccounted`, so a replay that answered zero
/// would be a hard host refusal rather than a stale buffer. The host half of that rule is pinned by
/// `tenta-device`'s own session tests; this is the plugin half.
///
/// **Mutation.** Answer `output_bytes_written: 0` in the replay arm; record the event without its
/// length: each fails.
#[test]
fn a_replayed_execution_answers_the_row_length_it_left() {
    let sources = crate::memory::retention::tests::production_sources();
    let executor = sources
        .iter()
        .find(|(path, _)| path.ends_with("plugin/executor.rs"))
        .map(|(_, text)| text.split_whitespace().collect::<String>())
        .expect("the executor is a crate source");
    let (open, close) = crate::memory::retention::tests::body_after(&executor, "pubfnexecute(", 0);
    let body = executor.get(open..close).expect("the body of execute");
    assert!(
        body.contains("output_bytes_written:replay.output_bytes_written,"),
        "the replay answers the length it recorded"
    );
    assert!(
        body.contains("output_bytes_written:written,"),
        "the record keeps the length the execution wrote"
    );
}

/// **The model step and the declared byte transform are two arms of one `execute`, and which one
/// runs is decided by what the device holds.**
///
/// A census, for the same reason as above. One resident model on the executable's device means the
/// payload is the `TFS1` framing and the answer is the model's logits; no resident model is the
/// conformance arm the ABI suite and `plugin-serving-step` assert against, and ADR-0034 Stage 3
/// removes it with the direct path.
///
/// The two rules this arm applies are tested as values by
/// `more_than_one_resident_model_on_one_device_is_refused` and
/// `a_model_execute_admits_one_logits_row_and_no_other_window`; what a census can add over those is
/// that `execute` still *calls* them, which is the one mutation a value test cannot see.
///
/// **Mutation.** Drop the `the_one_resident` call from `execute`'s unbound arm; drop the
/// `admit_output_window` call; drop the `step_seat` call; run the transform arm unconditionally;
/// drop the poison from the transform arm: each fails.
#[test]
fn the_execute_chooses_its_arm_from_the_resident_model() {
    let sources = crate::memory::retention::tests::production_sources();
    let executor = sources
        .iter()
        .find(|(path, _)| path.ends_with("plugin/executor.rs"))
        .map(|(_, text)| text.split_whitespace().collect::<String>())
        .expect("the executor is a crate source");
    let (open, close) = crate::memory::retention::tests::body_after(&executor, "pubfnexecute(", 0);
    let body = executor.get(open..close).expect("the body of execute");
    let chooses = body
        .find("ExecutableModel::Unbound=>the_one_resident(")
        .expect("an unbound executable's arm is chosen from the one resident model");
    let decodes = body
        .find("resident::decode_step_payload(&input_bytes)?")
        .expect("the model arm reads the framing");
    let poison = body
        .find("resident::execute_tail(index)")
        .expect("the transform arm writes the poison past what its inputs produced");
    assert!(
        chooses < decodes,
        "the model is found before the payload is read"
    );
    assert!(
        decodes < poison,
        "the model arm precedes the conformance arm"
    );
    let window = body
        .find("admit_output_window(length,row_bytes)?")
        .expect("the model arm admits the declared output window");
    assert!(
        decodes < window && window < poison,
        "the window is admitted inside the model arm"
    );
    let seat = body
        .find("letseat=step_seat(")
        .expect("the model arm decides the seat by the rule");
    assert!(
        decodes < seat && seat < poison,
        "the seat is decided inside the model arm, off the payload it read"
    );
    assert!(
        body.contains(".step_into(seat,&request,into)"),
        "the step is taken on the seat the rule decided"
    );
}

/// **A device holding two resident models cannot answer an ABI 10 execute, and says so.**
///
/// The rule, exercised over its three answers rather than read out of the source: no model on this
/// device is the conformance arm, exactly one is the model step, and more than one is a refusal —
/// because `execute` carries no model handle and choosing for the caller would run a prompt against
/// whichever model the map happened to yield first.
///
/// It is `the_one_resident` and not `AmdBackend::resident_on` because a `LoadedModel` cannot exist
/// without an engine cut on a card; the rule is the same function `execute` calls, and the
/// end-to-end version of this needs two models on one card in one process, which the 2026-09-18
/// review makes an acceptance criterion of ADR-0034 Stage 2's `bind_model`.
///
/// **Mutation.** Delete the ambiguity branch (the second model then wins or loses silently); make
/// the refusal a `None`: each fails.
#[test]
fn more_than_one_resident_model_on_one_device_is_refused() {
    use crate::plugin::executor::the_one_resident;

    assert_eq!(
        the_one_resident([(7_u64, 2_u64), (9, 3)].into_iter(), 1).expect("no model is not a fault"),
        None,
        "a device holding no model leaves the conformance arm"
    );
    assert_eq!(
        the_one_resident([(7_u64, 1_u64), (9, 3)].into_iter(), 1).expect("one model resolves"),
        Some(7),
        "a device holding one model answers that model"
    );
    let refusal = the_one_resident([(7_u64, 1_u64), (9, 1)].into_iter(), 1)
        .expect_err("two models on one device are refused");
    match refusal {
        AmdPluginRefusal::NoResidentModel(reason) => assert!(
            reason.contains("more than one resident model"),
            "the refusal names the ambiguity: {reason}"
        ),
        other => panic!("the refusal is the ambiguity's: {other:?}"),
    }
}

/// **`execute` reads the executable's binding before it falls back to the single-resident rule.**
///
/// A source census, in the style of `the_model_load_door_refuses_a_wrong_card_before_it_does
/// _anything`, and for the same reason: the model arm of `execute` is behind a resident model,
/// which is behind an engine cut on a card, so the *ordering* of the two resolutions cannot be
/// witnessed on a host without one. What it can witness is that the ordering is written: the
/// binding is consulted, a stale one refuses before anything else is looked at, and the
/// single-resident rule is reached only for an executable with no binding.
///
/// **Mutation.** Replacing the `bound_model(..)` call with `ExecutableModel::Unbound`; answering a
/// stale binding through the fallback instead of refusing it; consulting the binding after the
/// fallback: each fails here.
#[test]
fn the_model_execute_reads_its_binding_before_the_single_resident_fallback() {
    let sources = crate::memory::retention::tests::production_sources();
    let executor = sources
        .iter()
        .find(|(path, _)| path.ends_with("plugin/executor.rs"))
        .map(|(_, text)| text.split_whitespace().collect::<String>())
        .expect("the executor is a crate source");
    let (open, close) = crate::memory::retention::tests::body_after(&executor, "pubfnexecute(", 0);
    let body = executor.get(open..close).expect("the body of execute");
    let resolved = body
        .find("letbinding=bound_model(&self.model_bindings,raw,")
        .expect("the executable's binding is what decides which model this execute is for");
    let bound = body
        .find("ExecutableModel::Bound(model)=>Some(model),")
        .expect("a bound executable runs its own model");
    let stale = body
        .find("ExecutableModel::Stale=>{returnErr(AmdPluginRefusal::NoResidentModel(")
        .expect("a stale binding is refused");
    let fallback = body
        .find("ExecutableModel::Unbound=>the_one_resident(")
        .expect("the single-resident rule is the unbound executable's");
    assert!(
        resolved < bound && bound < fallback && resolved < stale && stale < fallback,
        "the binding is consulted, and a stale one refused, before the fallback"
    );
    let stepped = body
        .find(".get_mut(&model_raw)")
        .expect("the step is taken through the model the binding decided");
    assert!(
        fallback < stepped,
        "the step names a model the resolution did not decide"
    );
}

/// **A bound executable names its own model, so one card may hold several (ADR-0034 Stage 2).**
///
/// The three answers of the resolution `execute` makes, as a value decision: a bound executable
/// whose model is still resident answers that model; a bound executable whose model was released
/// answers `Stale`, which `execute` refuses — it once answered the same `None` as an unbound one,
/// and `execute` then ran whatever other model the card held, or the conformance transform; an
/// unbound executable answers `Unbound`, which is what sends `execute` to Stage 1's
/// single-resident fallback.
///
/// **This is the half of the two-model criterion a host without a card can hold.** The other half —
/// that an execute bound to model A answers A's rows while one bound to B answers B's, with both
/// models resident on one card in one process — is
/// `two_models_on_one_card_answer_their_own_rows`, which root runs on the card.
///
/// **Mutation.** A released model still resolving; a released model answering `Unbound`; reading
/// the workspace raw instead of the model raw; answering `Bound` for an executable with no row:
/// each fails here.
#[test]
fn a_bound_executable_names_its_own_model() {
    use crate::plugin::executor::{ExecutableModel, bound_model};
    use std::collections::BTreeMap;

    let mut bindings: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    bindings.insert(11, (100, 200));
    bindings.insert(12, (101, 201));

    assert_eq!(
        bound_model(&bindings, 11, |model, _| model == 100 || model == 101),
        ExecutableModel::Bound(100),
        "a bound executable answers the model it was bound to"
    );
    assert_eq!(
        bound_model(&bindings, 12, |model, _| model == 100 || model == 101),
        ExecutableModel::Bound(101),
        "and the other executable answers the other model, on the same device"
    );
    assert_eq!(
        bound_model(&bindings, 12, |model, _| model == 100),
        ExecutableModel::Stale,
        "a binding whose model was released is stale, and never the single-resident fallback"
    );
    assert_eq!(
        bound_model(&bindings, 12, |_, workspace| workspace != 201),
        ExecutableModel::Stale,
        "a binding whose workspace is no longer live is stale though its model is resident"
    );
    assert_eq!(
        bound_model(&bindings, 13, |_, _| true),
        ExecutableModel::Unbound,
        "an executable with no binding falls back to the single-resident rule"
    );
}

/// **A binding is live only while the whole identity it was bound to stands.**
///
/// The workspace the bind named must still be held, unreleased, and hold the model; the model must
/// be resident on the executable's own device. A released workspace used to leave an executable
/// bound to it running every `execute` — every group-15 call refused it, and the ordinary step did
/// not.
///
/// **Mutation.** Dropping the `released` clause; dropping the workspace's model comparison;
/// dropping the device comparison; answering live for a workspace nobody holds: each fails here.
#[test]
fn a_binding_is_live_only_while_its_whole_identity_stands() {
    use crate::plugin::executor::binding_is_live;
    use crate::plugin::resident::WorkspaceRecord;

    let held = |model: Option<u64>, released: bool| WorkspaceRecord {
        device: 3,
        security: SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        model,
        policy: tenta_device::plugin::fixture::canonical_fixture_policy(),
        released,
    };
    assert!(
        binding_is_live(Some(&held(Some(100), false)), Some(3), 100, 3),
        "a workspace held, unreleased, holding the model resident on this device"
    );
    for (workspace, model_device, why) in [
        (Some(held(Some(100), true)), Some(3), "a released workspace"),
        (
            Some(held(Some(101), false)),
            Some(3),
            "a workspace holding another model",
        ),
        (Some(held(None, false)), Some(3), "a workspace holding none"),
        (None, Some(3), "a workspace nobody holds"),
        (
            Some(held(Some(100), false)),
            Some(4),
            "a model resident on another device",
        ),
        (
            Some(held(Some(100), false)),
            None,
            "a model no longer resident",
        ),
    ] {
        assert!(
            !binding_is_live(workspace.as_ref(), model_device, 100, 3),
            "{why} kept a binding live"
        );
    }
}

/// **A step word's destinations are one per step and each exactly one vocabulary wide** (ADR-0038).
///
/// The host's `admit_row_destinations` refuses what it can see — one destination per step, none
/// empty, all of one width — and it cannot see this model's vocabulary. A uniform width that is not
/// the vocabulary passes the host and arrives here, so this is the bound that stops a row being
/// written past the end of a caller's storage, and the only one that can.
///
/// **Mutation.** Dropping the count comparison, or the width comparison, or widening either to
/// `<=`: each fails here.
#[test]
fn a_step_words_destinations_are_one_per_step_at_the_models_vocabulary() {
    use crate::plugin::executor::admit_step_destinations;

    let vocabulary = 5_usize;
    let refusal = || {
        AmdPluginRefusal::MalformedStepPayload("a row destination that is not one vocabulary wide")
    };

    let mut first = vec![0.0_f32; vocabulary];
    let mut second = vec![0.0_f32; vocabulary];
    let mut whole: [&mut [f32]; 2] = [&mut first, &mut second];
    assert_eq!(
        admit_step_destinations(2, vocabulary, &whole),
        Ok(()),
        "two destinations of the vocabulary for two steps"
    );

    // One destination too few, and one too many.
    assert_eq!(
        admit_step_destinations(3, vocabulary, &whole),
        Err(refusal()),
        "two destinations for three steps"
    );
    assert_eq!(
        admit_step_destinations(1, vocabulary, &whole),
        Err(refusal()),
        "two destinations for one step"
    );

    // A uniform width the host admits and this model cannot use: narrower, wider, and empty.
    for width in [vocabulary - 1, vocabulary + 1, 0] {
        let mut narrow = vec![0.0_f32; width];
        let one: [&mut [f32]; 1] = [&mut narrow];
        assert_eq!(
            admit_step_destinations(1, vocabulary, &one),
            Err(refusal()),
            "a destination {width} words wide for a vocabulary of {vocabulary}"
        );
    }

    // And one of two at the wrong width, which the host's uniformity rule already refuses and this
    // one refuses again: neither layer may assume the other ran.
    let mut short = vec![0.0_f32; vocabulary - 1];
    whole[1] = &mut short;
    assert_eq!(
        admit_step_destinations(2, vocabulary, &whole),
        Err(refusal()),
        "one of two destinations at the wrong width"
    );
}

/// **A batched decode runs only on an executable bound to exactly the pair its seat names, and
/// only while that pair is still live (`binding_is_live`) — the same rule `execute` admits a bound
/// executable by, and not a second definition of it.**
///
/// The admission half of `decode_batched`: a live executable, bound by `bind_model` to the seat's
/// `(model, workspace)`, with a writable buffer for the rows to land in.
///
/// `bind_model_for_a_test` records the pair without a real workspace or a real resident model
/// behind it — `bind_model` itself needs a card — so even the pair this executable was bound to is
/// never "live" here; every case below is refused with `NoResidentModel`, and what changes between
/// them is *why*, per the review below.
///
/// **Mutation.** Dropping the pair comparison, or dropping the `binding_is_live` call entirely and
/// keeping only the pair comparison: the third case then reaches past this admission into
/// `ExecutableNotBound`, because nothing about a resident model or a device is checked any more.
#[test]
fn a_batched_decode_runs_only_on_an_executable_bound_to_the_seats_pair() {
    use tenta_device::plugin::api::BindInfoRepr;
    use tenta_device::plugin::repr::{ArtifactRepr, ContentHashRepr, ProfileRefRepr, SliceRepr};

    let security = SecurityEnvelope {
        security_context: 1,
        tenant: 1,
    };
    let mut state = crate::plugin::executor::AmdBackend::isolated();
    let device = state.opened_for_a_test(0x2f2f, security);
    let executable = state
        .compile_region(device, &ArtifactRepr::NULL)
        .expect("an executable");
    let info = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: ProfileRefRepr::new(
            "decoder",
            1,
            ContentHashRepr::ZERO,
            ContentHashRepr::ZERO,
        )
        .expect("a profile"),
        carries_exact_requirement: 0,
        security,
        allocations: SliceRepr::empty(),
    };
    state.bind(executable, &info, &[]).expect("bound");
    state.bind_model_for_a_test(executable, 7, 8);

    assert!(
        matches!(
            state.admit_batched_executable(executable, 7, 9),
            Err(AmdPluginRefusal::NoResidentModel(_))
        ),
        "an executable bound to another workspace was admitted to this seat's batch"
    );
    assert!(
        matches!(
            state.admit_batched_executable(executable, 6, 8),
            Err(AmdPluginRefusal::NoResidentModel(_))
        ),
        "an executable bound to another model was admitted to this seat's batch"
    );
    // The pair matches what `bind_model_for_a_test` recorded, but nothing registered a workspace
    // 8 or a model 7 — `binding_is_live` answers false for the same reason a released workspace or
    // a model resident on another device would, which is exactly the additional rule this test
    // guards: a matching pair alone is no longer enough.
    assert!(
        matches!(
            state.admit_batched_executable(executable, 7, 8),
            Err(AmdPluginRefusal::NoResidentModel(_))
        ),
        "an executable bound to this pair, with neither side actually live, was admitted anyway"
    );
}

/// **`bind_model` refuses to bind an executable to a model on another device.**
///
/// A source census, in the style of `the_model_execute_reads_its_binding_before_the_single_resident
/// _fallback`, and for the same reason: `bind_model` needs a model sealed on a card, through
/// `admit_seat`, to run end to end. What a host without one can witness is that the device
/// comparison is written, and that a mismatch is refused before the pair is recorded — never after,
/// which would let a later `decode_batched` or `execute` observe the cross-device binding at least
/// once.
///
/// **Mutation.** Dropping the device comparison, or moving it after `model_bindings.insert`: this
/// test fails to find it, or finds it in the wrong order.
#[test]
fn bind_model_refuses_a_model_on_another_device() {
    let sources = crate::memory::retention::tests::production_sources();
    let executor = sources
        .iter()
        .find(|(path, _)| path.ends_with("plugin/executor.rs"))
        .map(|(_, text)| text.split_whitespace().collect::<String>())
        .expect("the executor is a crate source");
    let (open, close) =
        crate::memory::retention::tests::body_after(&executor, "pubfnbind_model(", 0);
    let body = executor.get(open..close).expect("the body of bind_model");
    let checked = body
        .find("self.models.get(&model).map(|held|held.device)")
        .expect("bind_model compares the model's own device against the executable's");
    let refused = body
        .find("NoResidentModel(")
        .expect("a device mismatch is refused");
    let inserted = body
        .find("self.model_bindings.insert(")
        .expect("the binding is recorded once admitted");
    assert!(
        checked < refused && refused < inserted,
        "the device is compared, and a mismatch refused, before the binding is ever recorded"
    );
}

/// **An executable's model association goes with the executable.**
///
/// A binding left behind by `unload_region`, `abort_rebind` or a `publish_rebind` that consumed its
/// candidate names a model for a handle nothing holds; it is removed in the same body that removes
/// the executable. A publication consumes the candidate and not the target, so the target keeps the
/// pair it was bound to.
///
/// **Mutation.** Dropping the `model_bindings.remove` from any of the three: each fails here.
#[test]
fn a_model_binding_goes_with_its_executable() {
    use tenta_device::plugin::api::BindInfoRepr;
    use tenta_device::plugin::repr::{ArtifactRepr, ContentHashRepr, ProfileRefRepr};

    let mut state = super::executor::AmdBackend::isolated();
    let security = SecurityEnvelope {
        security_context: 1,
        tenant: 1,
    };
    let device = state.opened_for_a_test(48_578, security);
    let profile = ProfileRefRepr::new("decoder", 1, ContentHashRepr::ZERO, ContentHashRepr::ZERO)
        .expect("a profile");
    let info = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: profile,
        carries_exact_requirement: 0,
        security,
        allocations: tenta_device::plugin::repr::SliceRepr::empty(),
    };

    // Unloaded.
    let unloaded = state
        .compile_region(device, &ArtifactRepr::NULL)
        .expect("an executable");
    state.bind_model_for_a_test(unloaded, 7, 8);
    state.unload_region(unloaded).expect("unloaded");
    assert_eq!(state.model_binding_of(unloaded), None, "unload_region");

    // A candidate aborted.
    let target = state
        .compile_region(device, &ArtifactRepr::NULL)
        .expect("an executable");
    state.bind(target, &info, &[]).expect("bound");
    state.bind_model_for_a_test(target, 7, 8);
    let aborted = state.prepare_rebind(target, &info).expect("a candidate");
    state.bind_model_for_a_test(aborted, 9, 10);
    state.abort_rebind(aborted).expect("aborted");
    assert_eq!(state.model_binding_of(aborted), None, "abort_rebind");
    assert_eq!(state.model_binding_of(target), Some((7, 8)));

    // A candidate published: consumed, and the target keeps its own pair.
    let published = state.prepare_rebind(target, &info).expect("a candidate");
    state.bind_model_for_a_test(published, 9, 10);
    state.publish_rebind(target, published).expect("published");
    assert_eq!(
        state.model_binding_of(published),
        None,
        "the consumed candidate's binding"
    );
    assert_eq!(
        state.model_binding_of(target),
        Some((7, 8)),
        "the target keeps the pair it was bound to"
    );
}

/// **A step runs on the seat its payload names, and only a bound executable may name one.**
///
/// The seat rule of `execute`, over every combination a caller can put on the wire: a bound
/// executable's seat framing runs on that seat; a seat outside the workspace, a bound executable's
/// plain framing, and an unbound executable's seat framing are refused; an unbound executable's
/// plain framing runs on seat zero, which is Stage 1's rule and the conformance suite's.
///
/// **Mutation.** Answering seat zero for a bound step; admitting a seat at the workspace's seat
/// count; admitting the plain framing from a bound executable: each fails here.
#[test]
fn a_step_runs_on_the_seat_its_payload_names() {
    use crate::plugin::executor::step_seat;

    assert_eq!(step_seat(true, Some(1), 2).expect("a named seat"), 1);
    assert_eq!(step_seat(true, Some(0), 2).expect("seat zero"), 0);
    assert_eq!(step_seat(false, None, 2).expect("Stage 1's seat"), 0);
    for (bound, seat, why) in [
        (true, Some(2), "a seat at the workspace's seat count"),
        (true, None, "a bound executable's step that names no seat"),
        (
            false,
            Some(0),
            "an unbound executable's step that names a seat",
        ),
    ] {
        assert!(
            matches!(
                step_seat(bound, seat, 2),
                Err(AmdPluginRefusal::MalformedStepPayload(_))
            ),
            "{why} was admitted"
        );
    }
}

/// **A recurrent seat is truncated to zero or to what it holds, and to nothing between.**
///
/// The recurrent state folds every position a seat took and cannot give any of them back, so
/// keeping the first `p` positions of the cache beside it would continue text the caller believes
/// is gone. A dense seat's cache is its whole state and any truncation is true.
///
/// **Mutation.** Dropping the refusal; refusing a truncation to zero; refusing one to what the seat
/// already holds; applying the rule to a dense seat: each fails here.
#[test]
fn a_recurrent_seat_is_truncated_to_zero_or_to_what_it_holds() {
    use crate::plugin::resident::admit_truncation;

    admit_truncation(true, 1, 0, 40).expect("to zero clears the state");
    admit_truncation(true, 1, 40, 40).expect("to what it holds changes nothing");
    admit_truncation(true, 1, 64, 40).expect("above what it holds changes nothing");
    admit_truncation(false, 1, 16, 40).expect("a dense seat rewinds");
    match admit_truncation(true, 1, 16, 40) {
        Err(AmdPluginRefusal::RecurrentSeatCannotRewind {
            seat: 1,
            asked: 16,
            holds: 40,
        }) => {}
        other => panic!("a recurrent seat cut to 16 of 40 is refused by name, not {other:?}"),
    }
}

/// **A model execute writes one logits row into a window that declares exactly one logits row.**
///
/// The window rule, over the numbers a caller can put on the wire. A window that is a whole
/// multiple of the row used to be admitted and only its first row written, which left the rest of
/// the caller's buffer holding the previous step's logits and reported the row's length as though
/// the whole window had been answered.
///
/// It is `admit_output_window` and not `execute` because the model arm is behind a resident model,
/// which is behind an engine cut on a card; the rule is the same function `execute` calls, and the
/// card's own witness is `plugin-model-differential`, which binds `vocabulary * 4` exactly.
///
/// **Mutation.** `length % row_bytes != 0` in place of the equality; the guard dropped altogether;
/// `row_bytes == 0` admitted: each fails.
#[test]
fn a_model_execute_admits_one_logits_row_and_no_other_window() {
    use crate::plugin::executor::admit_output_window;

    let row = 32_128 * 4;
    admit_output_window(row, row).expect("one row is the window");
    for (length, why) in [
        (0, "an empty window"),
        (row - 4, "a window one word short of the row"),
        (row + 4, "a window one word past the row"),
        (row * 2, "a window of two whole rows"),
        (row * 3, "a window of three whole rows"),
    ] {
        match admit_output_window(length, row) {
            Err(AmdPluginRefusal::MalformedStepPayload(subject)) => {
                assert_eq!(subject, "output row width", "{why} is refused by name");
            }
            other => panic!("{why} must be refused, not {other:?}"),
        }
    }
    match admit_output_window(0, 0) {
        Err(AmdPluginRefusal::MalformedStepPayload(_)) => {}
        other => panic!("a model with no vocabulary has no window: {other:?}"),
    }
}

/// **ADR-0034 D-4 on the card: a load naming another card is refused, and allocates nothing.**
///
/// The comparison itself is exercised without a card by
/// `a_model_load_for_another_card_is_refused_by_name`, and its position in the body by
/// `the_model_load_door_refuses_a_wrong_card_before_it_does_anything`. What only the card can
/// establish is the third half: that the refusal happens **before** the door allocates, measured
/// against the retention ledger rather than against a log line.
///
/// The wrong card is forged rather than opened: `opened_for_a_test` writes a device record whose
/// `physical` is not this host's, which is exactly the state `open_device`'s own comparison cannot
/// reach once a context is retained — the ordering gap D-4 names. On a machine with a second card
/// the same holds for that real card, with a plain and with a DFlash drafter profile, and the
/// backend opens no context for it.
///
/// Root runs it alone:
///
/// ```text
/// cargo test -p tenta-backend-amd --features amd --lib -- --ignored \
///     a_model_load_for_another_card_allocates_nothing_on_the_card
/// ```
#[test]
#[ignore = "requires the designated AMD device; root runs it alone"]
fn a_model_load_for_another_card_allocates_nothing_on_the_card() {
    use crate::plugin::executor;
    use crate::submit::NativeContext;
    use tenta_device::plugin::api::BackendCreateInfo;
    use tenta_device::plugin::repr::{
        ContentHashRepr, ModelLoadContextRepr, ModelShapeRepr, ModelSnapshotRepr, ProfileRefRepr,
        WorkspacePolicyRepr,
    };
    use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

    let _lock = executor::plugin_lock();
    executor::reset();
    let context = NativeContext::open_primary().expect("the primary AMD device");
    let running = u64::from(context.gpu_id());
    let before = context.retention_report();

    let security = SecurityEnvelope {
        security_context: 1,
        tenant: 1,
    };
    let mut state = executor::backend();
    state
        .create(&BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: 1,
            security,
        })
        .expect("the backend is created");
    // A record naming a card this host is not running work on.
    let wrong = state.opened_for_a_test(running ^ 0xFFFF, security);
    let load_context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security,
        device_incarnation: wrong.generation(),
        source_operation: a_source_operation(),
    };
    let hash = |value: u8| {
        ContentHashRepr::of(&tenta_core_types::ContentHash::new(
            tenta_core_types::SchemaId::of_source("tentaforge-model-source").expect("schema"),
            [value; 32],
        ))
        .expect("a wire hash")
    };
    let snapshot = ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: hash(1),
        source_artifact_length: 4_501_556_256,
        profile: ProfileRefRepr::new("amd-dense-native", 1, hash(2), hash(3)).expect("a profile"),
        shape_hash: hash(4),
        shape: ModelShapeRepr {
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
            vocabulary: 32_128,
            recurrence_present: 0,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        },
        pinned_model_hash: hash(5),
        pinned_processors_hash: hash(6),
        pinned_configuration_hash: hash(7),
        snapshot_hash: hash(8),
    };
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 1,
        seats_reserved: 0,
        selected_context: 4096,
        prefill_chunk_tokens: crate::kernels::working::CHUNK_TOKENS as u64,
    };
    // The forged card, then — on a machine with a second card — that real card, once with a plain
    // model's profile and once with the DFlash drafter's (multi-GPU E1 review: a drafter never
    // reaches a stage cut, so the door is where it is held to the primary card).
    let mut asks = vec![(wrong, snapshot)];
    let other = crate::discovery::Device::ALL
        .into_iter()
        .find_map(|device| {
            crate::discovery::locate(device)
                .ok()
                .map(|node| u64::from(node.gpu_id))
                .filter(|gpu| *gpu != running)
        });
    if let Some(other) = other {
        let mut drafter = snapshot;
        drafter.profile = ProfileRefRepr::new(
            tenta_execution_artifact::DFLASH_PROFILE_NAME,
            tenta_execution_artifact::DFLASH_PROFILE_VERSION,
            hash(2),
            hash(3),
        )
        .expect("a drafter profile");
        for snapshot in [snapshot, drafter] {
            asks.push((state.opened_for_a_test(other, security), snapshot));
        }
    }
    for (device, snapshot) in asks {
        let load_context = ModelLoadContextRepr {
            device_incarnation: device.generation(),
            ..load_context
        };
        let refusal = state
            .begin_model_load(
                device,
                &load_context,
                b"not a manifest",
                hash(9),
                &snapshot,
                &policy,
            )
            .expect_err("a load for another card is refused");
        assert_eq!(refusal.status(), Status::INVALID, "{refusal}");
        // Since ADR-0061 prerequisite P1 the door reads the manifest before it resolves the card
        // (`the_model_load_door_refuses_a_wrong_card_before_it_does_anything`), so every ask here,
        // a plain model or a drafter, forged card or real one, is refused for its unreadable
        // manifest before any card is resolved; the card comparison itself is
        // `a_model_load_for_another_card_is_refused_by_name`'s.
        assert!(
            matches!(refusal, AmdPluginRefusal::ModelManifest(_)),
            "{refusal:?}"
        );
        assert_eq!(
            state.peer_context_count(),
            0,
            "the refusal opened another card"
        );
    }
    drop(state);
    let after = context.retention_report();
    assert_eq!(
        after.live_on_the_card(),
        before.live_on_the_card(),
        "the refusal allocated card memory"
    );
    assert_eq!(
        after.live_in_host_memory(),
        before.live_in_host_memory(),
        "the refusal allocated host memory"
    );
    assert_eq!(
        after.parked_units(),
        before.parked_units(),
        "the refusal parked something"
    );
    executor::reset();
}

/// **A real model file admitted, its manifest produced and uploaded, and sealed on an opened
/// device** — the card tests' road to a resident model through the executor's own words, shared by
/// `two_models_on_one_card_answer_their_own_rows` and
/// `a_mean_past_one_pass_of_a_causal_model_is_invalid_and_the_model_still_encodes`.
pub(super) fn snapshot_repr(
    snapshot: &tenta_serving::model::AdmittedModelSnapshot,
) -> tenta_device::plugin::repr::ModelSnapshotRepr {
    use tenta_device::plugin::repr::{
        ContentHashRepr, ModelShapeRepr, ModelSnapshotRepr, ProfileRefRepr,
    };
    let shape = snapshot.shape();
    let recurrence = shape.recurrence;
    ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: ContentHashRepr::of(snapshot.source()).expect("a source hash"),
        source_artifact_length: snapshot.source_length(),
        profile: ProfileRefRepr::new(
            &snapshot.profile().name,
            snapshot.profile().version,
            ContentHashRepr::of(&snapshot.profile().body_hash).expect("a body hash"),
            ContentHashRepr::of(&snapshot.profile().schema_ref).expect("a schema ref"),
        )
        .expect("a profile"),
        shape_hash: ContentHashRepr::of(snapshot.shape_hash()).expect("a shape hash"),
        shape: ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: shape.layers as u64,
            hidden: shape.hidden as u64,
            feed_forward: shape.feed_forward as u64,
            query_heads: shape.query_heads as u64,
            kv_heads: shape.kv_heads as u64,
            head_dim: shape.head_dim as u64,
            kv_elements: shape.kv_elements as u64,
            rotary_dim: shape.rotary_dim as u64,
            rope_base_bits: shape.rope_base.to_bits(),
            epsilon_bits: shape.epsilon.to_bits(),
            context: shape.context as u64,
            vocabulary: shape.vocabulary as u64,
            recurrence_present: u32::from(recurrence.is_some()),
            recurrence_reserved: 0,
            gdp: recurrence.and_then(|r| r.gdp).map_or([0; 4], |g| g.words()),
            recurrence_state: recurrence.map_or(0, |it| it.state as u64),
            recurrence_key_heads: recurrence.map_or(0, |it| it.key_heads as u64),
            recurrence_value_heads: recurrence.map_or(0, |it| it.value_heads as u64),
            recurrence_conv_kernel: recurrence.map_or(0, |it| it.conv_kernel as u64),
            recurrence_full_attention_interval: recurrence
                .map_or(0, |it| it.full_attention_interval as u64),
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::of(shape.moe.as_ref()),
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::of(shape.stream.as_ref()),
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::of(shape.kv_layout.as_ref()),
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        },
        pinned_model_hash: ContentHashRepr::of(snapshot.model_pin()).expect("a model pin"),
        pinned_processors_hash: ContentHashRepr::of(snapshot.processors_pin())
            .expect("a processors pin"),
        pinned_configuration_hash: ContentHashRepr::of(snapshot.configuration_pin())
            .expect("a configuration pin"),
        snapshot_hash: ContentHashRepr::of(snapshot.hash()).expect("a snapshot hash"),
    }
}

/// Seals one model on an already opened device and answers its handles and vocabulary.
fn seal(
    original: &mut tenta_serving::model::ModelAdmissionBody,
    path: &std::path::Path,
    opened: tenta_device::plugin::repr::DeviceHandle,
    security: SecurityEnvelope,
    context: u64,
) -> (
    tenta_device::plugin::repr::ModelHandle,
    tenta_device::plugin::repr::WorkspaceHandle,
    usize,
) {
    use crate::plugin::executor;
    use std::rc::Rc;
    use tenta_device::plugin::repr::{ContentHashRepr, ModelLoadContextRepr, WorkspacePolicyRepr};
    use tenta_serving::model::AdmittedModel;
    use tenta_serving::producer::ManifestProducer;
    assert!(
        AdmittedModel::admit(original, path),
        "the model is admitted: {:?}",
        original.refusal()
    );
    let model = Rc::clone(original.model().expect("the original admitted model"));
    let snapshot = model.snapshot().expect("a snapshot");
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").expect("a schema id"),
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .expect("a sealed schema");
    let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
    let manifest_bytes = produced.manifest().encode().expect("the manifest bytes");
    let artifact_hash =
        ContentHashRepr::of(produced.content_address()).expect("the content address");
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        // The pool fits itself to what the card still has, which is the whole point of the
        // placement half of the criterion: the second model is cut against free memory read
        // after the first is resident.
        pool_kind: WorkspacePolicyRepr::POOL_FIT_DEVICE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 1,
        seats_reserved: 0,
        selected_context: context,
        prefill_chunk_tokens: crate::kernels::working::CHUNK_TOKENS as u64,
    };
    let load_context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security,
        device_incarnation: opened.generation(),
        source_operation: a_source_operation(),
    };
    let pair = executor::backend()
        .begin_model_load(
            opened,
            &load_context,
            &manifest_bytes,
            artifact_hash,
            &snapshot_repr(&snapshot),
            &policy,
        )
        .expect("the load began");
    // ADR-0035: the producer's own loader cuts every component into the writes the manifest
    // describes and hands each one over with the hash the plugin checks it against.
    produced
        .upload(&model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
            executor::backend()
                .write_model_chunk(
                    pair.load,
                    &load_context,
                    chunk.component,
                    chunk.offset,
                    chunk.bytes,
                    ContentHashRepr::of(&chunk.hash)?,
                )
                .map_err(|refusal| refusal.to_string())?;
            Ok(())
        })
        .expect("every chunk was written");
    let sealed = executor::backend()
        .seal_model(pair.load, pair.workspace, &load_context)
        .expect("the model sealed");
    (sealed, pair.workspace, snapshot.shape().vocabulary)
}

/// **ADR-0034 Stage 2 on the card: two models, one card, one process, each answering its own rows.**
///
/// The acceptance criterion the 2026-09-18 Stage 1 review raised `bind_model` to. Two GGUF files
/// are sealed through the ABI 9 model group on the **same** opened device, two executables are
/// bound — one to each `(model, workspace)` pair through `bind_model` — and their steps are
/// interleaved. What the run establishes:
///
///   * the plugin no longer refuses a device that holds more than one resident model: Stage 1's
///     ambiguity refusal is reached only by an execute that names neither model, and neither of
///     these does;
///   * an execute bound to model A answers A's rows and one bound to B answers B's, compared
///     against the rows each model answers when it is the only one in the run;
///   * placement accounts for what already sits on the card: the second load reads free memory
///     after the first model is resident, so it fits itself into what is left rather than into the
///     card it would have had alone. That is asserted through the retention ledger, which must show
///     the second model's allocations on top of the first's rather than instead of them.
///
/// It is `#[ignore]`d because it opens `/dev/kfd`, allocates on the primary card and reads two real
/// model files. Root runs it alone, with the two models named in the environment:
///
/// ```text
/// TF_MODEL_A=<test models>/bench/bielik-7b-Q4_K_M.gguf \
/// TF_MODEL_B=<test models>/bench/qwen38-27b-Q4_K_M.gguf \
/// cargo test --release -p tenta-backend-amd --features amd --lib -- --ignored --nocapture \
///     two_models_on_one_card_answer_their_own_rows
/// ```
///
/// Both models must fit the card together, which is what "placement accounts for what already sits
/// on the card" means in practice; `--weights-on-card fit` is the policy below and a card that
/// cannot hold both refuses the second load by name rather than corrupting the first.
#[test]
#[ignore = "requires the designated AMD device and two model files that fit the card together, TF_MODEL_A and TF_MODEL_B (e.g. <test models>/bench/bielik-7b-Q4_K_M.gguf and <test models>/bench/qwen38-27b-Q4_K_M.gguf); root runs it alone"]
fn two_models_on_one_card_answer_their_own_rows() {
    use crate::plugin::executor;
    use std::path::PathBuf;
    use tenta_device::plugin::api::BackendCreateInfo;
    use tenta_device::plugin::repr::{
        ArtifactRepr, ContentHashRepr, DeviceHandle, ExecutableHandle, ProfileRefRepr,
        SeatContextRepr,
    };
    use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

    /// One executable, its allocations and the vocabulary of the model it was bound to.
    #[derive(Clone, Copy)]
    struct Bound {
        opened: DeviceHandle,
        executable: ExecutableHandle,
        input: u64,
        output: u64,
        vocabulary: usize,
        security: SecurityEnvelope,
    }

    /// One decode step through the ABI, answering the logits row.
    fn step(bound: Bound, token: u32, position: u64, sequence: u32) -> Vec<f32> {
        let Bound {
            opened,
            executable,
            input,
            output,
            vocabulary,
            security,
        } = bound;
        // A bound executable's step names its seat: the seat framing, as the serving adapter
        // writes it for a model-bound executor.
        let payload = tenta_serving::execute::seat_step_payload(
            &[token],
            position,
            tenta_executor::slot::RequestSlotId::new(0),
        );
        executor::backend()
            .copy_from_host(opened, input, 0, &payload)
            .expect("the payload crossed");
        let row_bytes = vocabulary * 4;
        let identity = BackendSubmitIdentity {
            struct_size: std::mem::size_of::<BackendSubmitIdentity>(),
            submission_intent: u64::from(sequence),
            snapshot_hash: ContentHashRepr::ZERO,
            attempt: tenta_device::plugin::repr::OperationAttemptKeyRepr {
                operation_kind: 1,
                sequence,
                incarnation: 1,
                recovery_domain: 1,
                portable_identity: ContentHashRepr::ZERO,
            },
            state_read_lease_ids: tenta_device::plugin::repr::SliceRepr::empty(),
            security,
        };
        let inputs = [tenta_device::plugin::repr::ExecutionBufferRepr::new(
            input,
            0,
            payload.len() as u64,
            0,
            tenta_device::plugin::repr::ExecutionBufferRepr::ACCESS_READ,
        )];
        let outputs = [tenta_device::plugin::repr::ExecutionBufferRepr::new(
            output,
            0,
            row_bytes as u64,
            1,
            tenta_device::plugin::repr::ExecutionBufferRepr::ACCESS_WRITE,
        )];
        let requirement = tenta_device::plugin::repr::StateRepresentationRequirementRepr {
            struct_size: std::mem::size_of::<
                tenta_device::plugin::repr::StateRepresentationRequirementRepr,
            >(),
            is_exact: 1,
            error_contract: 1,
            phase: 1,
            layout_class: 1,
            memory_space: 1,
            tier: 0,
            profile: ProfileRefRepr::new(
                "decoder",
                1,
                ContentHashRepr::ZERO,
                ContentHashRepr::ZERO,
            )
            .expect("a profile"),
        };
        executor::backend()
            .execute(
                executable,
                &identity,
                &[requirement],
                &[ContentHashRepr::ZERO],
                tenta_device::plugin::hosting::ExecutionBuffers {
                    inputs: &inputs,
                    outputs: &outputs,
                },
            )
            .expect("the step executed");
        let mut raw = vec![0_u8; row_bytes];
        executor::backend()
            .copy_to_host(opened, output, 0, &mut raw)
            .expect("the row came back");
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|word| {
                let mut value = [0_u8; 4];
                value.copy_from_slice(word);
                f32::from_le_bytes(value)
            })
            .collect()
    }

    let path_a =
        PathBuf::from(std::env::var("TF_MODEL_A").expect("TF_MODEL_A names the first model file"));
    let path_b =
        PathBuf::from(std::env::var("TF_MODEL_B").expect("TF_MODEL_B names the second model file"));

    let _lock = executor::plugin_lock();
    executor::reset();
    let device = crate::discovery::Device::selected();
    let card = crate::discovery::probe(device).expect("the designated card");
    let security = SecurityEnvelope {
        security_context: 1,
        tenant: 1,
    };
    let backend = executor::backend()
        .create(&BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: 1,
            security,
        })
        .expect("the backend is created");
    let opened = executor::backend()
        .open_device(backend, u64::from(card.gpu_id), security)
        .expect("the card is opened");

    // ---- one model at a time: the reference rows -------------------------------------------
    //
    // The same steps, taken with the model as the only one in the run, are what the interleaved
    // rows are compared against. They are taken first so that the comparison is against a run that
    // could not have been influenced by the second model's placement.
    let mut original_a = tenta_serving::model::ModelAdmissionBody::prepare();
    let (model_a, workspace_a, vocabulary_a) =
        seal(&mut original_a, &path_a, opened, security, 512);
    let alone_a = {
        let executable = executor::backend()
            .compile_region(opened, &ArtifactRepr::NULL)
            .expect("an executable");
        let input = executor::backend()
            .alloc(opened, 4096)
            .expect("an input allocation");
        let output = executor::backend()
            .alloc(opened, (vocabulary_a * 4) as u64)
            .expect("an output allocation");
        bind_for(executable, input, output, vocabulary_a, security);
        executor::backend()
            .bind_model(
                executable,
                &SeatContextRepr {
                    struct_size: std::mem::size_of::<SeatContextRepr>(),
                    security,
                    device_incarnation: opened.generation(),
                    model: model_a,
                    workspace: workspace_a,
                    slot: 0,
                    reserved: 0,
                },
            )
            .expect("the executable names model A");
        let rows = [
            step(
                Bound {
                    opened,
                    executable,
                    input,
                    output,
                    vocabulary: vocabulary_a,
                    security,
                },
                1,
                0,
                1,
            ),
            step(
                Bound {
                    opened,
                    executable,
                    input,
                    output,
                    vocabulary: vocabulary_a,
                    security,
                },
                2,
                1,
                2,
            ),
        ];
        (executable, input, output, rows)
    };

    let native = crate::submit::NativeContext::open_primary().expect("the primary card");
    let before_second = native.retention_report();
    let mut original_b = tenta_serving::model::ModelAdmissionBody::prepare();
    let (model_b, workspace_b, vocabulary_b) =
        seal(&mut original_b, &path_b, opened, security, 512);
    let after_second = native.retention_report();
    assert!(
        after_second.live_on_the_card() > before_second.live_on_the_card(),
        "the second model allocated on top of the first rather than instead of it: {before_second:?} -> {after_second:?}"
    );

    let executable_b = executor::backend()
        .compile_region(opened, &ArtifactRepr::NULL)
        .expect("a second executable");
    let input_b = executor::backend()
        .alloc(opened, 4096)
        .expect("a second input allocation");
    let output_b = executor::backend()
        .alloc(opened, (vocabulary_b * 4) as u64)
        .expect("a second output allocation");
    bind_for(executable_b, input_b, output_b, vocabulary_b, security);
    executor::backend()
        .bind_model(
            executable_b,
            &SeatContextRepr {
                struct_size: std::mem::size_of::<SeatContextRepr>(),
                security,
                device_incarnation: opened.generation(),
                model: model_b,
                workspace: workspace_b,
                slot: 0,
                reserved: 0,
            },
        )
        .expect("the second executable names model B");

    // ---- both resident, steps interleaved ----------------------------------------------------
    let (executable_a, input_a, output_a, alone_rows_a) = alone_a;
    // Model A's seat is taken back to nothing so the interleaved run starts where the single-model
    // run started; the comparison is of the rows and not of a continuation.
    executor::backend()
        .truncate_seat(
            &SeatContextRepr {
                struct_size: std::mem::size_of::<SeatContextRepr>(),
                security,
                device_incarnation: opened.generation(),
                model: model_a,
                workspace: workspace_a,
                slot: 0,
                reserved: 0,
            },
            0,
        )
        .expect("model A's seat is given back");

    let alone_rows_b = [
        step(
            Bound {
                opened,
                executable: executable_b,
                input: input_b,
                output: output_b,
                vocabulary: vocabulary_b,
                security,
            },
            1,
            0,
            11,
        ),
        step(
            Bound {
                opened,
                executable: executable_b,
                input: input_b,
                output: output_b,
                vocabulary: vocabulary_b,
                security,
            },
            2,
            1,
            12,
        ),
    ];
    executor::backend()
        .truncate_seat(
            &SeatContextRepr {
                struct_size: std::mem::size_of::<SeatContextRepr>(),
                security,
                device_incarnation: opened.generation(),
                model: model_b,
                workspace: workspace_b,
                slot: 0,
                reserved: 0,
            },
            0,
        )
        .expect("model B's seat is given back");

    let interleaved_a_0 = step(
        Bound {
            opened,
            executable: executable_a,
            input: input_a,
            output: output_a,
            vocabulary: vocabulary_a,
            security,
        },
        1,
        0,
        21,
    );
    let interleaved_b_0 = step(
        Bound {
            opened,
            executable: executable_b,
            input: input_b,
            output: output_b,
            vocabulary: vocabulary_b,
            security,
        },
        1,
        0,
        22,
    );
    let interleaved_a_1 = step(
        Bound {
            opened,
            executable: executable_a,
            input: input_a,
            output: output_a,
            vocabulary: vocabulary_a,
            security,
        },
        2,
        1,
        23,
    );
    let interleaved_b_1 = step(
        Bound {
            opened,
            executable: executable_b,
            input: input_b,
            output: output_b,
            vocabulary: vocabulary_b,
            security,
        },
        2,
        1,
        24,
    );

    assert_eq!(
        interleaved_a_0, alone_rows_a[0],
        "model A's first row changed when model B became resident"
    );
    assert_eq!(
        interleaved_a_1, alone_rows_a[1],
        "model A's second row changed when its steps were interleaved with model B's"
    );
    assert_eq!(
        interleaved_b_0, alone_rows_b[0],
        "model B's first row changed when its steps were interleaved with model A's"
    );
    assert_eq!(
        interleaved_b_1, alone_rows_b[1],
        "model B's second row changed when its steps were interleaved with model A's"
    );
    assert!(
        !(vocabulary_a == vocabulary_b && interleaved_a_0 == interleaved_b_0),
        "the two executables answered the same row, so one of them is not naming its own model"
    );
    println!(
        "two-models-on-one-card verdict=identical vocabulary_a={vocabulary_a} vocabulary_b={vocabulary_b} (diagnostic)"
    );
    executor::reset();
}

/// Binds one executable over its input and output allocations, as the serving adapter does.
#[cfg(test)]
fn bind_for(
    executable: tenta_device::plugin::repr::ExecutableHandle,
    input: u64,
    output: u64,
    vocabulary: usize,
    security: SecurityEnvelope,
) {
    use tenta_device::plugin::api::BindInfoRepr;
    use tenta_device::plugin::repr::{ContentHashRepr, ExecutionBufferRepr, ProfileRefRepr};

    let info = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: ProfileRefRepr::new(
            "decoder",
            1,
            ContentHashRepr::ZERO,
            ContentHashRepr::ZERO,
        )
        .expect("a profile"),
        carries_exact_requirement: 0,
        security,
        allocations: tenta_device::plugin::repr::SliceRepr::empty(),
    };
    let allocations = [
        ExecutionBufferRepr::new(input, 0, 4096, 0, ExecutionBufferRepr::ACCESS_READ),
        ExecutionBufferRepr::new(
            output,
            0,
            (vocabulary * 4) as u64,
            1,
            ExecutionBufferRepr::ACCESS_WRITE,
        ),
    ];
    crate::plugin::executor::backend()
        .bind(executable, &info, &allocations)
        .expect("the executable is bound over its allocations");
}

/// **Several backends of one incarnation, each holding up only its own teardown.**
///
/// One serving executor per resident model owns its own backend and device (ADR-0026 gives every
/// resource bundle its parents exactly once), so a second `create` naming the live generation
/// joins the incarnation. One naming another generation is still refused — it would re-stamp the
/// generation and fence every handle the first backend holds. Each backend's `destroy` is held up
/// by its own devices and executables and by nothing of the other's, in either order; and the
/// incarnation-wide lifecycle is refused while another backend is live, since `Released` would
/// take that backend's devices with it.
///
/// **Mutation.** Refusing every second create; `destroy` refusing on any device or executable of
/// the incarnation; `destroy` succeeding over its own open device or live executable; a lifecycle
/// transition admitted with two backends live: each fails here.
#[test]
fn several_backends_share_one_incarnation_and_hold_up_only_their_own_teardown() {
    use tenta_device::plugin::api::BackendCreateInfo;
    use tenta_device::plugin::repr::ArtifactRepr;
    use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

    let security = SecurityEnvelope {
        security_context: 7,
        tenant: 11,
    };
    let info = |generation: u32| BackendCreateInfo {
        struct_size: std::mem::size_of::<BackendCreateInfo>(),
        abi_version: PLUGIN_ABI_VERSION,
        generation,
        security,
    };
    for first_to_go in [0_usize, 1] {
        let mut state = super::executor::AmdBackend::isolated();
        let a = state.create(&info(5)).expect("the first backend");
        let b = state
            .create(&info(5))
            .expect("a second backend of the live generation joins it");
        assert_ne!(a, b);
        assert_eq!(
            state.create(&info(6)),
            Err(AmdPluginRefusal::StillHeld(AmdHandleKind::Backend)),
            "a create re-stamping the generation of a live backend was admitted"
        );
        assert_eq!(state.generation(), 5, "the live generation was re-stamped");

        let device_a = state.opened_on_a_test_backend(a.0.raw, 48_578, security);
        let device_b = state.opened_on_a_test_backend(b.0.raw, 48_578, security);
        let executable_a = state
            .compile_region(device_a, &ArtifactRepr::NULL)
            .expect("an executable on A's device");
        let executable_b = state
            .compile_region(device_b, &ArtifactRepr::NULL)
            .expect("an executable on B's device");
        assert_eq!(
            state.set_lifecycle_phase(a, LifecyclePhase::Draining),
            Err(AmdPluginRefusal::StillHeld(AmdHandleKind::Backend)),
            "one backend drained the incarnation another still serves"
        );

        let backends = [(a, device_a, executable_a), (b, device_b, executable_b)];
        let (backend, device, executable) = backends[first_to_go];
        let (other, other_device, other_executable) = backends[1 - first_to_go];
        assert_eq!(
            state.destroy(backend),
            Err(AmdPluginRefusal::StillHeld(AmdHandleKind::Device)),
            "a backend was destroyed over its own open device"
        );
        state.close_device(device).expect("its device closes");
        assert_eq!(
            state.destroy(backend),
            Err(AmdPluginRefusal::StillHeld(AmdHandleKind::Executable)),
            "a backend was destroyed over its own live executable"
        );
        state
            .unload_region(executable)
            .expect("its executable unloads");
        state
            .destroy(backend)
            .expect("the other backend's device and executable do not hold this one up");

        // The survivor is whole: its device and executable still resolve, and it tears down alone.
        assert!(state.device_security(other_device).is_ok());
        state
            .compile_region(other_device, &ArtifactRepr::NULL)
            .and_then(|extra| state.unload_region(extra))
            .expect("the surviving backend's device still compiles");
        state
            .set_lifecycle_phase(other, LifecyclePhase::Draining)
            .expect("the last backend owns the lifecycle again");
        state.close_device(other_device).expect("its device closes");
        state
            .unload_region(other_executable)
            .expect("its executable unloads");
        state.destroy(other).expect("the last backend is destroyed");
        assert_eq!(
            state.destroy(other),
            Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Backend))
        );
    }
}

/// **Ten thousand decode-shaped steps leave the event and replay bookkeeping where it started.**
///
/// Each step is what the serving adapter's single-row decode does to this backend's value state:
/// an `execute` under a fresh submission intent and a wait on its event, plus a submission and a
/// wait on its event. Before ADR-0034 Stage 3 S2a every event stayed in a map for the life of the
/// process and every execution stayed in its region's replay map, so the bookkeeping grew by four
/// entries a step and `execute` cloned the whole replay map on every call.
///
/// It also pins what the bounded shape must keep: a live execution still replays its original
/// event; a repeat of one whose event was waited on is refused, never run again (ADR-0018); an old
/// retired event still answers `query` and `wait`; and a raw that was never an event is still an
/// unknown handle.
///
/// **Mutation.** Drop `record.observe(key)` from `wait_event` (the replay map grows a step at a
/// time); make `EventLedger::retire` insert a run per event without joining its neighbours (the
/// ledger grows); drop the `already_observed` refusal from `execute` (the repeat runs again): each
/// fails.
#[test]
fn ten_thousand_steps_keep_the_event_and_replay_bookkeeping_bounded() {
    use tenta_device::plugin::api::BindInfoRepr;
    use tenta_device::plugin::hosting::ExecutionBuffers;
    use tenta_device::plugin::repr::{
        ArtifactRepr, ContentHashRepr, EventHandle, ProfileRefRepr,
        StateRepresentationRequirementRepr,
    };

    let (mut state, device, security) = a_state_with_a_device();
    let executable = state
        .compile_region(device, &ArtifactRepr::NULL)
        .expect("compiled region");
    let profile =
        ProfileRefRepr::new("decoder", 1, ContentHashRepr::ZERO, ContentHashRepr::ZERO).unwrap();
    state
        .bind(
            executable,
            &BindInfoRepr {
                struct_size: std::mem::size_of::<BindInfoRepr>(),
                constraint_profile: profile,
                carries_exact_requirement: 0,
                security,
                allocations: tenta_device::plugin::repr::SliceRepr::empty(),
            },
            &[],
        )
        .expect("bound");
    let preconditions = [StateRepresentationRequirementRepr {
        struct_size: std::mem::size_of::<StateRepresentationRequirementRepr>(),
        is_exact: 1,
        error_contract: 0,
        phase: 0,
        layout_class: 0,
        memory_space: 0,
        tier: 0,
        profile,
    }];
    let contracts = [ContentHashRepr::ZERO];
    let queue = state.create_queue(device, 1).expect("a queue opens");
    let requests = state.held(ActiveResource::Request);

    let mut first_event = None;
    let mut after_warmup = 0;
    for step in 0..10_000_u64 {
        let result = state
            .execute(
                executable,
                &an_identity(security, 1_000 + step),
                &preconditions,
                &contracts,
                ExecutionBuffers::default(),
            )
            .expect("a fresh intent executes");
        // The live duplicate: same identity, its event not yet waited on, answers the same event.
        if step % 997 == 0 {
            let replay = state
                .execute(
                    executable,
                    &an_identity(security, 1_000 + step),
                    &preconditions,
                    &contracts,
                    ExecutionBuffers::default(),
                )
                .expect("a live duplicate replays");
            assert_eq!(
                replay.event, result.event,
                "the replay is the original event"
            );
        }
        state.wait_event(result.event).expect("the execute wait");
        let submitted = state
            .submit(queue, &an_identity(security, 1_000 + step), &[])
            .expect("a submission");
        state.wait_event(submitted).expect("the submission wait");
        first_event.get_or_insert(result.event);
        if step == 100 {
            after_warmup = state.step_bookkeeping_entries();
        }
        if step % 1_000 == 999 {
            assert_eq!(
                state.step_bookkeeping_entries(),
                after_warmup,
                "the bookkeeping grew by step {step}"
            );
        }
    }
    assert!(
        after_warmup <= 4,
        "one run of retired events, one watermark: {after_warmup} entries"
    );
    assert_eq!(state.held(ActiveResource::Request), requests);

    // A repeat of an execution whose event was waited on is refused, not run a second time.
    let repeat = state
        .execute(
            executable,
            &an_identity(security, 1_500),
            &preconditions,
            &contracts,
            ExecutionBuffers::default(),
        )
        .expect_err("an observed execution ran again");
    assert_eq!(
        repeat,
        AmdPluginRefusal::ExecutionAlreadyObserved { intent: 1_500 }
    );
    assert_eq!(repeat.status(), Status::BUSY);

    // The first event of the run is still an event of this backend, complete and retired.
    let first = first_event.expect("an event was made");
    assert_eq!(state.query_event(first).expect("an old event answers"), 1);
    state.wait_event(first).expect("an old event waits");
    assert_eq!(
        state
            .cancel_event(first)
            .expect_err("a finished event cancelled"),
        AmdPluginRefusal::NothingToCancel
    );
    // The executable's own raw handle was never an event.
    let not_an_event = EventHandle::new(executable.0.raw, executable.generation());
    assert_eq!(
        state
            .query_event(not_an_event)
            .expect_err("an executable's handle answered as an event"),
        AmdPluginRefusal::UnknownHandle(AmdHandleKind::Event)
    );
}

/// A bound executable on a state with a device, and the precondition and contract an execute
/// needs: the shape `ten_thousand_steps_keep_the_event_and_replay_bookkeeping_bounded` builds.
fn a_bound_executable() -> (
    super::executor::AmdBackend,
    tenta_device::plugin::repr::ExecutableHandle,
    tenta_device::plugin::api::BindInfoRepr,
    [tenta_device::plugin::repr::StateRepresentationRequirementRepr; 1],
    SecurityEnvelope,
) {
    use tenta_device::plugin::api::BindInfoRepr;
    use tenta_device::plugin::repr::{
        ArtifactRepr, ContentHashRepr, ProfileRefRepr, StateRepresentationRequirementRepr,
    };

    let (mut state, device, security) = a_state_with_a_device();
    let executable = state
        .compile_region(device, &ArtifactRepr::NULL)
        .expect("compiled region");
    let profile =
        ProfileRefRepr::new("decoder", 1, ContentHashRepr::ZERO, ContentHashRepr::ZERO).unwrap();
    let info = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: profile,
        carries_exact_requirement: 0,
        security,
        allocations: tenta_device::plugin::repr::SliceRepr::empty(),
    };
    state.bind(executable, &info, &[]).expect("bound");
    let preconditions = [StateRepresentationRequirementRepr {
        struct_size: std::mem::size_of::<StateRepresentationRequirementRepr>(),
        is_exact: 1,
        error_contract: 0,
        phase: 0,
        layout_class: 0,
        memory_space: 0,
        tier: 0,
        profile,
    }];
    (state, executable, info, preconditions, security)
}

/// **The watermark is inclusive: the most recently waited intent is refused, the next one runs.**
///
/// The bounded-run test re-sends an intent far below the watermark, which an exclusive comparison
/// refuses too. This one re-sends the intent that set it.
///
/// **Mutation.** `key.intent <= highest` to `<` in `ExecutableRecord::already_observed`: the
/// re-sent intent 3 runs a second time and this fails.
#[test]
fn the_execute_watermark_refuses_its_own_intent_and_admits_the_next() {
    use tenta_device::plugin::hosting::ExecutionBuffers;
    use tenta_device::plugin::repr::ContentHashRepr;

    let (mut state, executable, _info, preconditions, security) = a_bound_executable();
    let contracts = [ContentHashRepr::ZERO];
    for intent in 1..=3_u64 {
        let result = state
            .execute(
                executable,
                &an_identity(security, intent),
                &preconditions,
                &contracts,
                ExecutionBuffers::default(),
            )
            .expect("a fresh intent executes");
        state.wait_event(result.event).expect("the execute wait");
    }
    let at_watermark = state
        .execute(
            executable,
            &an_identity(security, 3),
            &preconditions,
            &contracts,
            ExecutionBuffers::default(),
        )
        .expect_err("the intent at the watermark ran again");
    assert_eq!(
        at_watermark,
        AmdPluginRefusal::ExecutionAlreadyObserved { intent: 3 }
    );
    assert_eq!(at_watermark.status(), Status::BUSY);
    state
        .execute(
            executable,
            &an_identity(security, 4),
            &preconditions,
            &contracts,
            ExecutionBuffers::default(),
        )
        .expect("the intent just above the watermark is new work");
}

/// **An executable that goes takes its live execution entries with it.**
///
/// An execute whose event nobody waited on holds an entry in the backend's live-execution map.
/// Unloading its executable, aborting a rebind candidate that executed, and publishing one each
/// remove that executable's entries, and only those.
///
/// **Mutation.** Make `forget_executions_of` a no-op: the entries stay and this fails.
#[test]
fn unload_and_rebind_forget_the_live_executions_of_their_executable() {
    use tenta_device::plugin::hosting::ExecutionBuffers;
    use tenta_device::plugin::repr::ContentHashRepr;

    let (mut state, executable, info, preconditions, security) = a_bound_executable();
    let contracts = [ContentHashRepr::ZERO];
    let execute_unwaited = |state: &mut super::executor::AmdBackend, target, intent| {
        state
            .execute(
                target,
                &an_identity(security, intent),
                &preconditions,
                &contracts,
                ExecutionBuffers::default(),
            )
            .expect("an execute");
    };

    execute_unwaited(&mut state, executable, 1);
    let aborted = state
        .prepare_rebind(executable, &info)
        .expect("a candidate");
    execute_unwaited(&mut state, aborted, 1);
    assert_eq!(state.live_execution_entries(), 2);
    state.abort_rebind(aborted).expect("aborted");
    assert_eq!(state.live_execution_entries(), 1, "abort_rebind");

    let published = state
        .prepare_rebind(executable, &info)
        .expect("a candidate");
    execute_unwaited(&mut state, published, 1);
    assert_eq!(state.live_execution_entries(), 2);
    state
        .publish_rebind(executable, published)
        .expect("published");
    assert_eq!(state.live_execution_entries(), 1, "publish_rebind");

    state.unload_region(executable).expect("unloaded");
    assert_eq!(state.live_execution_entries(), 0, "unload_region");
}

/// **A misaligned output offset is a malformed argument, not a lost device.**
///
/// `admit_buffer` admits any byte offset inside the allocation; the `f32` view over it refused a
/// misaligned one with an I/O error, which `device_refusal` answered as `DEVICE_LOST` and the host
/// treats as uncertain. `row_window` now refuses it first, `INVALID`, before it looks at the
/// mapping; an aligned offset gets past that check to the mapping refusal of a headless allocation.
///
/// **Mutation.** Drop the alignment check from `row_window`: offset 2 answers the mapping refusal
/// and this fails.
#[test]
fn a_misaligned_output_offset_is_refused_as_malformed() {
    use super::executor::row_window_of_a_headless_allocation;

    for at in [1_usize, 2, 3, 6] {
        let refusal = row_window_of_a_headless_allocation(at, 16)
            .expect_err("a misaligned offset was admitted");
        assert_eq!(
            refusal,
            AmdPluginRefusal::MalformedStepPayload("an output offset that is not a whole f32"),
            "offset {at}"
        );
        assert_eq!(refusal.status(), Status::INVALID);
    }
    assert!(matches!(
        row_window_of_a_headless_allocation(4, 16),
        Err(AmdPluginRefusal::NoResidentModel(_))
    ));
}

/// **A host that cannot pin another allocation answers the named limit refusal, not a lost device.**
///
/// ABI allocations are pinned host memory. A KFD `ENOMEM` for one is the host's limit, and crossing
/// it as `DEVICE_LOST` made the host fence an adapter that was merely full. Any other error of the
/// allocation still crosses as the device refusal it was.
///
/// **Mutation.** Answer `device_refusal` for `ENOMEM` in `allocation_refusal`: this fails.
#[test]
fn a_host_memory_refusal_of_an_allocation_is_a_limit_not_a_lost_device() {
    use super::error::allocation_refusal;

    const ENOMEM: i32 = 12;
    const EIO: i32 = 5;
    let held = 3 * AMD_MAX_ALLOCATION_BYTES;
    let refusal = allocation_refusal(&std::io::Error::from_raw_os_error(ENOMEM), held, 4096);
    assert_eq!(
        refusal,
        AmdPluginRefusal::BeyondDeclaredLimit {
            asked: held + 4096,
            limit: held,
        }
    );
    assert_eq!(refusal.status(), Status::INVALID);
    let starved = std::io::Error::new(std::io::ErrorKind::OutOfMemory, "no pinnable memory");
    assert_eq!(
        allocation_refusal(&starved, 0, 64).status(),
        Status::INVALID
    );

    let lost = allocation_refusal(&std::io::Error::from_raw_os_error(EIO), held, 4096);
    assert!(matches!(lost, AmdPluginRefusal::Device(_)), "{lost:?}");
    assert_eq!(lost.status(), Status::DEVICE_LOST);
}

/// **The placement ledger is the placement line, figure for figure (ADR-0037).**
///
/// Every figure of the plan and of its retention report is distinct, so a figure read into the
/// wrong field, a dropped cause or two merged phases fails by value; the ledger then admits, which
/// is the derived figures agreeing with the ones they are derived from.
///
/// **Mutation.** Read `weights_in_host` off `weights`, map `UnrungDestroyEntered` to the create
/// kind, map `Idle` to `PHASE_CREATING`, or drop the errno of a destroy freeze: each fails.
#[test]
fn the_placement_ledger_carries_every_figure_of_the_placement_line() {
    use crate::kernels::chunk::Placement;
    use crate::memory::{FreezeCause, QueuePhase, QueueQuarantine, RetentionReport};
    use crate::plugin::resident::placement_ledger_of;
    use tenta_device::plugin::repr::PlacementLedgerRepr;

    let retention = |quarantine, freeze| {
        RetentionReport::for_a_test(
            101, 102, 103, 104, 3, 105, 106, 5, 107, 108, 109, 2, 4, 6, quarantine, 1, freeze,
        )
    };
    let plan = Placement::for_a_test(9001, 2003, 4007, 3001, 2017, 1009, 5021, 11);
    let ledger = placement_ledger_of(
        &plan,
        retention(
            Some(QueueQuarantine::UnrungDestroyEntered { errno: 11 }),
            Some(FreezeCause::DestroyEntered {
                errno: 16,
                was: QueuePhase::Idle,
            }),
        ),
    );
    assert_eq!(ledger.admit(0), Ok(()));
    assert_eq!(
        (
            ledger.card_before,
            ledger.card_now,
            ledger.weights,
            ledger.weights_on_card,
            ledger.weights_in_host,
            ledger.cache,
            ledger.cache_on_card,
            ledger.cache_in_host,
            ledger.working,
            ledger.host,
            ledger.on_card_total,
        ),
        (
            9001, 2003, 4007, 3001, 1006, 2017, 1009, 1008, 1011, 11, 5021
        )
    );
    assert_eq!(
        (ledger.card_says, ledger.unaccounted, ledger.consistent),
        (6998, 1977, 1)
    );
    assert_eq!(
        [
            ledger.live_card,
            ledger.live_host,
            ledger.parked_card,
            ledger.parked_host,
            ledger.parked_units,
            ledger.quarantined_card,
            ledger.quarantined_host,
            ledger.quarantined_units,
            ledger.kernel_owned_card,
            ledger.kernel_owned_host,
            ledger.retired_units,
            ledger.blocking_queues,
            ledger.queue_create_failures,
            ledger.unrung_destroy_failures,
            ledger.frozen_queues,
        ],
        [
            101, 102, 103, 104, 3, 105, 106, 5, 107, 108, 109, 2, 4, 6, 1
        ]
    );
    assert_eq!(
        (ledger.queue_quarantine_kind, ledger.queue_quarantine_errno),
        (PlacementLedgerRepr::QUARANTINE_UNRUNG_DESTROY_ENTERED, 11)
    );
    assert_eq!(
        (ledger.freeze_kind, ledger.freeze_errno, ledger.freeze_phase),
        (
            PlacementLedgerRepr::FREEZE_DESTROY_ENTERED,
            16,
            PlacementLedgerRepr::PHASE_IDLE
        )
    );

    // The other two causes, and none.
    let other = placement_ledger_of(
        &plan,
        retention(
            Some(QueueQuarantine::CreateEntered { errno: 7 }),
            Some(FreezeCause::DroppedWithoutDestroy {
                was: QueuePhase::WaitFailed,
            }),
        ),
    );
    assert_eq!(other.admit(0), Ok(()));
    assert_eq!(
        (
            other.queue_quarantine_kind,
            other.queue_quarantine_errno,
            other.freeze_kind,
            other.freeze_errno,
            other.freeze_phase
        ),
        (
            PlacementLedgerRepr::QUARANTINE_CREATE_ENTERED,
            7,
            PlacementLedgerRepr::FREEZE_DROPPED_WITHOUT_DESTROY,
            0,
            PlacementLedgerRepr::PHASE_WAIT_FAILED
        )
    );
    let none = placement_ledger_of(&plan, retention(None, None));
    assert_eq!(none.admit(0), Ok(()));
    assert_eq!(
        (
            none.queue_quarantine_kind,
            none.freeze_kind,
            none.freeze_phase
        ),
        (
            PlacementLedgerRepr::QUARANTINE_NONE,
            PlacementLedgerRepr::FREEZE_NONE,
            0
        )
    );

    // A card that gained memory keeps its sign, and an inconsistent plan says so.
    let gained = placement_ledger_of(
        &Placement::for_a_test(100, 400, 50, 50, 60, 60, 80, 0),
        RetentionReport::EMPTY,
    );
    assert_eq!(gained.admit(0), Ok(()));
    assert_eq!(
        (
            gained.card_says,
            gained.unaccounted,
            gained.consistent,
            gained.working
        ),
        (-300, -380, 0, 0)
    );
}

/// **A seat's occupancy word is the engine's step time, and unknown until a step answers it.**
///
/// The conversion is the one `step_into` and `decode_batched` write through; `u64::MAX` is kept
/// for the unknown, so a step of any length is never read back as one.
#[test]
fn the_occupancy_word_is_whole_nanoseconds_below_the_unknown() {
    use crate::plugin::resident::{OCCUPANCY_UNKNOWN, occupancy_word};
    use std::time::Duration;
    assert_eq!(OCCUPANCY_UNKNOWN, u64::MAX);
    assert_eq!(occupancy_word(Duration::from_nanos(35_000_123)), 35_000_123);
    assert_eq!(occupancy_word(Duration::ZERO), 0);
    assert_eq!(occupancy_word(Duration::MAX), u64::MAX - 1);
    assert_eq!(
        occupancy_word(Duration::from_nanos(u64::MAX)),
        u64::MAX - 1,
        "a step as long as the unknown is still a step"
    );
    let refusal = AmdPluginRefusal::PrefixesParked { bytes: 4096 };
    assert_eq!(refusal.status(), Status::BUSY);
    assert!(refusal.to_string().contains("4096 parked bytes"));
}

/// **A seat's occupancy resets to unknown on release and before any step, and a step gives every
/// seat it moved the same word.**
///
/// `LoadedModel` cannot exist without an engine cut on a card, so `apply_occupancy` is the free
/// function `step_into`, `decode_batched` and `release_seat` all write their occupancy through — the
/// reason `admit_truncation` is one, over the array it mutates rather than the whole model.
///
/// **Mutation.** Answering the batch's device time instead of [`OCCUPANCY_UNKNOWN`] for `None`
/// (release, or a step that has not dispatched or that refused); dividing the batch's duration
/// among the seats instead of giving each the same word; touching a seat `apply_occupancy` was not
/// asked to: each fails here.
#[test]
fn occupancy_resets_to_unknown_and_a_batch_gives_every_seat_its_own_time() {
    use crate::plugin::resident::{OCCUPANCY_UNKNOWN, apply_occupancy, occupancy_word};
    use std::time::Duration;

    // Before any step, and on release: every named seat is unknown, and an unnamed seat is
    // untouched.
    let mut occupancy = vec![11, 22, 33];
    apply_occupancy(&mut occupancy, &[0, 2], None);
    assert_eq!(occupancy, vec![OCCUPANCY_UNKNOWN, 22, OCCUPANCY_UNKNOWN]);

    // One dispatch's duration, given whole to every seat it moved — not divided among them.
    let mut occupancy = vec![OCCUPANCY_UNKNOWN; 3];
    let elapsed = Duration::from_nanos(9_000);
    apply_occupancy(&mut occupancy, &[0, 1], Some(elapsed));
    assert_eq!(
        occupancy,
        vec![occupancy_word(elapsed); 2]
            .into_iter()
            .chain(std::iter::once(OCCUPANCY_UNKNOWN))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        occupancy[0], occupancy[1],
        "the batch's whole time, not a share of it"
    );

    // A seat index past the array's end changes nothing and does not panic.
    apply_occupancy(&mut occupancy, &[99], Some(elapsed));
}

/// **`set_prefix_store_budget` refuses while anything is parked, and the refusal names the bytes.**
///
/// `admit_prefix_store_budget` is the rule `LoadedModel::set_prefix_store_budget` calls: the parked
/// list's emptiness decides the refusal, not the byte sum — a prefix whose size fails `prefix_bytes`
/// still holds a slot in the list.
///
/// **Mutation.** Admitting a budget change with something parked; refusing one with nothing parked:
/// each fails here.
#[test]
fn set_prefix_store_budget_refuses_while_anything_is_parked() {
    use crate::plugin::resident::admit_prefix_store_budget;

    assert_eq!(admit_prefix_store_budget(false, 0), Ok(()));
    match admit_prefix_store_budget(true, 4096) {
        Err(AmdPluginRefusal::PrefixesParked { bytes: 4096 }) => {}
        other => panic!("a budget change with something parked was admitted: {other:?}"),
    }
    // Parked, but a failed size mapped its bytes to zero: still refused, on the list and not the
    // sum.
    match admit_prefix_store_budget(true, 0) {
        Err(AmdPluginRefusal::PrefixesParked { bytes: 0 }) => {}
        other => panic!("a parked prefix with a zero-mapped size was admitted: {other:?}"),
    }
}

/// **The two call sites the ABI 12 rules are reached through, read off the source.**
///
/// The rules above are free functions precisely because `LoadedModel` cannot exist without an
/// engine cut on a card, and that is also why the *calls* had no witness: both survived a mutation
/// with the whole suite green. A lexical pin is what this tree uses for "a road exists" where there
/// is no value to read, and here there are two roads and both are orderings.
///
/// **Mutation.** Moving `apply_occupancy(…, Some(elapsed))` above the `written != steps.len()`
/// refusal — a batch the engine did not answer in full would report a device time — and asking
/// `admit_prefix_store_budget` whether the parked *bytes* are zero instead of whether anything is
/// parked: each fails here.
#[test]
fn the_abi_12_rules_are_called_where_their_own_doc_says() {
    let source = include_str!("resident.rs");

    let batched = source
        .split_once("    pub fn decode_batched(")
        .expect("the batched arm")
        .1;
    let refusal = batched
        .find("if written != steps.len() {")
        .expect("the batched arm refuses a short answer");
    let recorded = batched
        .find("apply_occupancy(&mut self.occupancy, seats, Some(elapsed));")
        .expect("the batched arm records the batch's device time");
    assert!(
        refusal < recorded,
        "the batch's device time is recorded before the refusal that says the engine did not \
         answer it in full (ADR-0037)"
    );

    let budget = source
        .split_once("    pub fn set_prefix_store_budget(")
        .expect("the budget arm")
        .1;
    let body = budget
        .split_once("\n    ///")
        .map_or(budget, |(before, _)| before);
    assert!(
        body.contains("admit_prefix_store_budget(engine.has_parked_prefixes(), used)"),
        "the budget arm no longer asks the parked list whether anything is parked"
    );
}

/// **The mixed engine says nothing about its prefill chunk, and the dense one says `HEAD_TOKENS`.**
///
/// Design Q7 (ADR-0034 Stage 3): the host charges an engine that says nothing the configured
/// prefill chunk, which is what `MixedEngine` is charged on the direct path. `HEAD_TOKENS` here
/// moved a live Qwen seat's reuse grid from 256 to 128 and shortened every served window by the
/// difference. It was a literal in a struct initialiser and no test could name it.
///
/// **Mutation.** Answering `HEAD_TOKENS` for the mixed engine, or zero for the dense one: each
/// fails here. The window it moves is `a_mixed_engine_is_padded_by_the_configured_chunk_and_not_
/// by_head_tokens` in `tenta`.
#[test]
fn the_mixed_engine_says_nothing_about_its_prefill_chunk() {
    use crate::plugin::resident::declared_prefill_chunk;
    assert_eq!(declared_prefill_chunk(true), 0);
    assert_eq!(
        declared_prefill_chunk(false),
        crate::kernels::chunk::HEAD_TOKENS
    );
    // And both construction sites read it, rather than writing a literal beside it.
    let source = include_str!("resident.rs");
    assert_eq!(
        source
            .matches("minimum_prefill_chunk: declared_prefill_chunk(")
            .count(),
        // The two engines, and each of them spanned across cards (ABI 21 group 23).
        4,
        "a `LoadedModel` names its own prefill chunk instead of the one function that decides it"
    );
}

/// **Both engines are handed the workspace policy's weight ask, decoded in one place.**
///
/// The dense arm of `plan_now` built its engine without it until TF-P02-068 phase C item 2: the
/// ask crossed the ABI in `WorkspacePolicyRepr` and was dropped here, so `--vram-budget` bound a
/// Bielik's pool and never its weights, and nothing in any suite could see it — the arms need a
/// staged model to run. So they are read: each arm hands `self.weights_on_card()?` to its engine
/// once, the dense one in the position `with_pooled_cache` takes it, and the policy's three kinds
/// are decoded by the one reader with no fixed answer beside it.
///
/// **The host tier's allowance too, since slice D2**: the same policy's `kv_in_host`, which the
/// mixed cut read and the dense arm dropped until the dense pool could spend host memory.
///
/// **Mutation.** Hand either engine a fixed ask (`WeightsOnCard::Whole` or `Fit`) or a fixed
/// allowance instead of the policy's, or answer a kind with another kind's ask: this fails.
#[test]
fn both_engines_are_handed_the_policys_weight_ask() {
    let source = include_str!("resident.rs");
    let plan_now = source
        .split_once("    fn plan_now(&mut self) -> AmdPluginResult<()> {")
        .expect("the load's planning step")
        .1
        .split_once("\n    }\n")
        .expect("the planning step ends")
        .0;
    let code: String = plan_now
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join(" ");
    let flat = code.split_whitespace().collect::<Vec<_>>().join(" ");
    assert_eq!(
        flat.matches("self.weights_on_card()?").count(),
        4,
        "an engine is cut without the policy's weight ask, or with it twice (the dense, the mixed, \
         the routed and the routed-stream cut)"
    );
    assert!(
        flat.contains(
            "NativePrefillEngine::with_pooled_cache_staged( plan.arena_bytes, plan.layer_count, \
             extent, self.weights_on_card()?, self.policy.kv_in_host, plan.rms_epsilon,"
        ),
        "the dense engine is not handed the policy's weight ask and host allowance where it takes \
         them"
    );
    // **And the diagnostic helper the examples cut a dense engine through hands on what it was
    // given**, both asks, by name (slice D2's review: a `0` there stayed green).
    let helper = include_str!("../kernels/plan.rs")
        .split_once("pub fn resident_dense_engine(")
        .expect("the dense helper")
        .1
        .split_once("\n}\n")
        .expect("the helper ends")
        .0
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        helper.contains(
            "NativePrefillEngine::with_pooled_cache( plan.arena_bytes, plan.layer_count, extent, \
             weights_on_card, kv_in_host, plan.rms_epsilon,"
        ),
        "the dense helper hands the engine something other than the asks it was given"
    );
    // **And the host allowance, once an engine** (slice D2): the dense arm dropped it until its
    // pool could spend host memory, and a fixed `0` there would drop it again in silence.
    assert_eq!(
        flat.matches("self.policy.kv_in_host").count(),
        4,
        "an engine is cut without the policy's host allowance, or with it twice"
    );
    assert!(
        !flat.contains("WeightsOnCard::"),
        "the planning step names a weight ask of its own beside the policy's"
    );
    let reader = source
        .split_once("    fn weights_on_card(&self) -> AmdPluginResult<WeightsOnCard> {")
        .expect("the policy's weight reader")
        .1
        .split_once("\n    }\n")
        .expect("the reader ends")
        .0
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(
        reader,
        "Ok(match self.policy.weights_on_card_kind { WorkspacePolicyRepr::WEIGHTS_FIT => \
         WeightsOnCard::Fit, WorkspacePolicyRepr::WEIGHTS_WHOLE => WeightsOnCard::Whole, \
         WorkspacePolicyRepr::WEIGHTS_AT_MOST => { \
         WeightsOnCard::AtMost(self.policy.weights_on_card_value) } _ => return \
         Err(AmdPluginRefusal::MalformedStruct(\"weights placement kind\")), })",
        "the policy's weight kinds are decoded to other asks"
    );
}

/// **ABI 19: both load paths refuse a prompt pass longer than this backend's, before any card is
/// touched** (TF-P02-079 review L-2): `begin_model_load` and `attach_workspace` each run
/// `admit_prefill_chunk` on the policy they are handed, so a policy asking for 257 positions is
/// refused `INVALID` at each, on a host with no card.
///
/// **Mutation.** Delete either call site: its row answers the refusal of something later (an
/// unknown model, or the card), not this one, and fails.
#[test]
fn both_load_paths_refuse_a_longer_prompt_pass() {
    use crate::plugin::error::AmdPluginRefusal;
    use crate::plugin::executor::AmdBackend;
    use tenta_device::plugin::repr::{
        ContentHashRepr, ModelHandle, ModelLoadContextRepr, ModelShapeRepr, ModelSnapshotRepr,
        ProfileRefRepr, WorkspacePolicyRepr,
    };
    let security = SecurityEnvelope {
        security_context: 1,
        tenant: 1,
    };
    let mut state = AmdBackend::isolated();
    state
        .create(&tenta_device::plugin::api::BackendCreateInfo {
            struct_size: std::mem::size_of::<tenta_device::plugin::api::BackendCreateInfo>(),
            abi_version: tenta_device::plugin::version::PLUGIN_ABI_VERSION,
            generation: 1,
            security,
        })
        .expect("a backend, which touches no card");
    let device = state.opened_for_a_test(1, security);
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security,
        device_incarnation: device.generation(),
        source_operation: a_source_operation(),
    };
    let hash = |value: u8| {
        ContentHashRepr::of(&tenta_core_types::ContentHash::new(
            tenta_core_types::SchemaId::of_source("tentaforge-model-source").expect("schema"),
            [value; 32],
        ))
        .expect("a wire hash")
    };
    let snapshot = ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: hash(1),
        source_artifact_length: 4_501_556_256,
        profile: ProfileRefRepr::new("amd-dense-native", 1, hash(2), hash(3)).expect("a profile"),
        shape_hash: hash(4),
        shape: ModelShapeRepr {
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
            vocabulary: 32_128,
            recurrence_present: 0,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        },
        pinned_model_hash: hash(5),
        pinned_processors_hash: hash(6),
        pinned_configuration_hash: hash(7),
        snapshot_hash: hash(8),
    };
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 1,
        seats_reserved: 0,
        selected_context: 4096,
        // ABI 22: one row past the longest pass a plan may name
        prefill_chunk_tokens: crate::kernels::working::longest_pass() as u64 + 1,
    };
    let refused = |refusal: AmdPluginRefusal| {
        assert!(
            matches!(&refusal, AmdPluginRefusal::PlacementUnanswered(why) if why.contains("2049")),
            "{refusal:?}"
        );
        assert_eq!(refusal.status(), tenta_device::plugin::Status::INVALID);
    };
    refused(
        state
            .begin_model_load(
                device,
                &context,
                b"not a manifest",
                hash(9),
                &snapshot,
                &policy,
            )
            .expect_err("a longer pass is refused at the load"),
    );
    refused(
        state
            .attach_workspace(ModelHandle::new(1, 1), &context, &policy)
            .expect_err("a longer pass is refused at the attach"),
    );
}

/// **A refusal an engine builds is the load's; what the driver answered is the device's**
/// (TF-P02-077 second review, LOW 2): an `io::Error` of kind invalid-input, invalid-data or
/// unsupported with no operating-system error behind it — what a cut, a weights write or a seal
/// answers for a plan its programs are not written for — crosses as `ModelManifest` (`INVALID`, no
/// fence); the same kinds coming from an operating-system error (`EINVAL` from an ioctl), any other
/// kind, and the typed tier refusal cross as `device_refusal` does.
///
/// **Mutation.** Map every engine error through `device_refusal`, or take an `EINVAL` from the
/// driver as the load's: a row fails.
#[test]
#[cfg(unix)]
fn an_engine_refusal_is_the_loads_and_a_driver_error_the_devices() {
    use super::error::load_refusal;
    use std::io::{Error, ErrorKind};
    for kind in [
        ErrorKind::InvalidInput,
        ErrorKind::InvalidData,
        ErrorKind::Unsupported,
    ] {
        let refusal = load_refusal(&Error::new(kind, "a plan this cut does not run"));
        assert!(
            matches!(refusal, AmdPluginRefusal::ModelManifest(ref why) if why.contains("a plan this cut does not run")),
            "{kind:?}: {refusal:?}"
        );
        assert_eq!(refusal.status(), Status::INVALID);
    }
    const EINVAL: i32 = 22;
    let driver = Error::from_raw_os_error(EINVAL);
    assert_eq!(driver.kind(), ErrorKind::InvalidInput);
    assert!(matches!(load_refusal(&driver), AmdPluginRefusal::Device(_)));
    assert!(matches!(
        load_refusal(&Error::other("the queue faulted")),
        AmdPluginRefusal::Device(_)
    ));
    // A disk-tier refusal is an invalid-input error built here too, and stays the tier refusal.
    assert!(
        matches!(
            load_refusal(&tenta_spill::refused("the window is too small")),
            AmdPluginRefusal::WeightTiers(_)
        ),
        "a typed tier refusal stays typed"
    );
}

/// **A load the card cannot hold is refused by name, never a lost device**: the driver's `ENOMEM`
/// for an allocation of the cut — bare, or inside the sentence the cache cut writes around it
/// (`allocate_cache` keeps the error's kind) — crosses as `LoadDoesNotFit`, `INVALID`, its sentence
/// whole and its reason code `MEMORY`, so no host fences the device and the other models on it
/// for a pool an operator wrote (Qwen 3.8 27B over 1,024 seats of 256 positions answered
/// `DEVICE_LOST` at the seal, 2026-11-05). Any other driver error still crosses as the device's.
///
/// **Mutation.** Drop the `ENOMEM` arm from `load_refusal`, or read only `raw_os_error` (the cache
/// cut's sentence carries the kind and no OS error): a row answers `DEVICE_LOST`.
#[test]
#[cfg(unix)]
fn a_load_the_card_cannot_hold_is_refused_by_name_and_fences_nothing() {
    use super::error::load_refusal;
    use std::io::Error;
    const ENOMEM: i32 = 12;
    let bare = Error::from_raw_os_error(ENOMEM);
    let worded = Error::new(
        bare.kind(),
        format!(
            "the key cache does not fit: a pool of 17408 blocks (17408 of them on the card) over \
             16 attention layers is 17.00 GiB for both halves ({bare})"
        ),
    );
    for error in [bare, worded] {
        let refusal = load_refusal(&error);
        assert!(
            matches!(refusal, AmdPluginRefusal::LoadDoesNotFit(ref why) if why == &error.to_string()),
            "{refusal:?}"
        );
        assert_eq!(refusal.status(), Status::INVALID);
        assert_eq!(
            super::reason::record_of(&refusal).map(|record| record.code),
            Some(tenta_device::plugin::repr::RefusalReasonRepr::MEMORY),
            "{refusal:?}"
        );
    }
    const EIO: i32 = 5;
    assert_eq!(
        load_refusal(&Error::from_raw_os_error(EIO)).status(),
        Status::DEVICE_LOST
    );
}

/// **On the card, a mean over a causal prompt longer than one pass is refused `INVALID` and the
/// model goes on encoding** (TF-P02-079 review MEDIUM-2).
///
/// A causal encoder (jina v5 retrieval, dense `qwen3`) loaded through the executor's own words,
/// one seat: a mean-pooled `encode` of 300 tokens — longer than the 256-row pass whose rows a
/// mean is taken over — answers `INVALID` before anything runs, where it used to reach the engine
/// and cross as `DEVICE_LOST`, which a host fences on. Afterwards the same seat answers a mean of
/// 20 tokens and a last-row encode of 300, both finite, and the refusal again: nothing was lost
/// and nothing was poisoned.
///
/// It is `#[ignore]`d because it opens `/dev/kfd` and reads a real model file. Root runs it alone:
///
/// ```text
/// TF_MODEL=<test models>/hf-embed/converted/jina-v5-small-retrieval-Q8_0.gguf \
/// cargo test --release -p tenta-backend-amd --features amd --lib -- --ignored --nocapture \
///     a_mean_past_one_pass_of_a_causal_model_is_invalid_and_the_model_still_encodes
/// ```
#[test]
#[ignore = "requires the designated AMD device and TF_MODEL naming a causal encoder file (e.g. <test models>/hf-embed/converted/jina-v5-small-retrieval-Q8_0.gguf); root runs it alone"]
fn a_mean_past_one_pass_of_a_causal_model_is_invalid_and_the_model_still_encodes() {
    use crate::plugin::executor;
    use crate::plugin::resident::EncodeRequest;
    use tenta_device::plugin::api::BackendCreateInfo;
    use tenta_device::plugin::repr::{ArtifactRepr, SeatContextRepr};
    use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

    let path = std::path::PathBuf::from(
        std::env::var("TF_MODEL").expect("TF_MODEL names a causal encoder file"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    let device = crate::discovery::Device::selected();
    let card = crate::discovery::probe(device).expect("the designated card");
    let security = SecurityEnvelope {
        security_context: 1,
        tenant: 1,
    };
    let backend = executor::backend()
        .create(&BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: 1,
            security,
        })
        .expect("the backend is created");
    let opened = executor::backend()
        .open_device(backend, u64::from(card.gpu_id), security)
        .expect("the card is opened");
    let mut original = tenta_serving::model::ModelAdmissionBody::prepare();
    let (model, workspace, vocabulary) = seal(&mut original, &path, opened, security, 1_024);
    let executable = executor::backend()
        .compile_region(opened, &ArtifactRepr::NULL)
        .expect("an executable");
    let input = executor::backend()
        .alloc(opened, 4096)
        .expect("an input allocation");
    let output = executor::backend()
        .alloc(opened, (vocabulary * 4) as u64)
        .expect("an output allocation");
    bind_for(executable, input, output, vocabulary, security);
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security,
        device_incarnation: opened.generation(),
        model,
        workspace,
        slot: 0,
        reserved: 0,
    };
    executor::backend()
        .bind_model(executable, &seat)
        .expect("the executable names the model");
    let hidden = original
        .model()
        .expect("the admitted model")
        .snapshot()
        .expect("its snapshot")
        .shape()
        .hidden;
    // The window the encode word holds this seat to: the selected context, which is past the
    // 300-token prompt below, so what refuses it is the mean's one pass and not the window.
    let window = executor::backend()
        .encode_window(executable, &seat)
        .expect("the encode window");
    assert!(
        window >= 300,
        "a window of {window} would refuse the prompt for its length"
    );
    let encode = |tokens: usize, mean: bool| {
        let mut row = vec![0.0_f32; hidden];
        executor::backend()
            .encode(
                executable,
                &seat,
                &[EncodeRequest {
                    tokens: (0..tokens)
                        .map(|index| 1_000 + (index % 50) as u32)
                        .collect(),
                    select: Vec::new(),
                    mean,
                    first: false,
                }],
                &mut [row.as_mut_slice()],
            )
            .map(|_| row)
    };
    let refused = encode(300, true).expect_err("a mean over two passes is refused");
    assert_eq!(refused.status(), Status::INVALID, "{refused}");
    eprintln!("mean over 300 tokens: {} ({refused})", refused.status().0);
    for (tokens, mean) in [(20, true), (300, false), (256, true)] {
        let row = encode(tokens, mean)
            .unwrap_or_else(|refusal| panic!("{tokens} tokens, mean {mean}: {refusal}"));
        assert!(
            row.iter().all(|value| value.is_finite()) && row.iter().any(|value| *value != 0.0),
            "{tokens} tokens, mean {mean}: the answer is not a finite row"
        );
        eprintln!(
            "{tokens} tokens, mean {mean}: answered, first value {}",
            row[0]
        );
    }
    let again = encode(300, true).expect_err("the refusal again");
    assert_eq!(again.status(), Status::INVALID);
    eprintln!("mean over 300 tokens again: {}", again.status().0);
}

/// **Prefix bytes the engine refuses for their length are the call's malformed input, not a lost
/// device** (TF-P02-077 third review, LOW 2): the engine's own refusal — invalid-input with no
/// operating-system error — crosses as `MalformedStepPayload` (`INVALID`, no fence); an `EINVAL`
/// from the driver and any other error still cross as the device's. The two words that hand the
/// host's bytes to the engine map through `prefix_bytes_refusal`, held by a source census.
///
/// **Mutation.** Map either word's error through `device_refusal` again, or take the driver's
/// `EINVAL` as the call's: this fails.
#[test]
fn prefix_bytes_the_engine_refuses_are_the_calls_and_a_driver_error_the_devices() {
    use super::error::prefix_bytes_refusal;
    use std::io::{Error, ErrorKind};
    let refused = prefix_bytes_refusal(&Error::new(
        ErrorKind::InvalidInput,
        "the bytes offered are not the size a prefix of this many positions is",
    ));
    assert!(
        matches!(refused, AmdPluginRefusal::MalformedStepPayload(_)),
        "{refused:?}"
    );
    assert_eq!(refused.status(), Status::INVALID);
    const EINVAL: i32 = 22;
    assert!(matches!(
        prefix_bytes_refusal(&Error::from_raw_os_error(EINVAL)),
        AmdPluginRefusal::Device(_)
    ));
    assert!(matches!(
        prefix_bytes_refusal(&Error::other("the copy faulted")),
        AmdPluginRefusal::Device(_)
    ));
    let source = include_str!("resident.rs");
    for word in [
        "    pub fn admit_parked_prefix(",
        "    pub fn restore_prefix_bytes(",
    ] {
        let body = source.split_once(word).expect(word).1;
        let body = &body[..body.find("\n    }\n").expect("the word's end")];
        assert!(
            body.contains("prefix_bytes_refusal(&error)") && !body.contains("device_refusal"),
            "{word} maps the engine's error through prefix_bytes_refusal"
        );
    }
}

/// The Gemma head alias grants no logits: refused ABI calls preserve pool holdings, occupancy
/// and caller storage, and the same loaded model still answers a legal mean-hidden encode.
#[test]
#[ignore = "requires the designated AMD device and TF_MODEL naming the admitted canonical Gemma Q8 file (<test models>/bench/embeddinggemma-2-Q8_0-canonical.gguf)"]
fn gemma_vocabulary_refusal_preserves_seats_and_the_model_still_embeds() {
    use crate::plugin::executor;
    use crate::plugin::resident::EncodeRequest;
    use tenta_device::plugin::api::BackendCreateInfo;
    use tenta_device::plugin::repr::{
        ArtifactRepr, BatchedStepRepr, ContentHashRepr, ExecutionBufferRepr, ProfileRefRepr,
        SeatContextRepr, StateRepresentationRequirementRepr,
    };
    use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

    let path = std::path::PathBuf::from(std::env::var("TF_MODEL").expect("canonical Gemma Q8"));
    let _lock = executor::plugin_lock();
    executor::reset();
    let card =
        crate::discovery::probe(crate::discovery::Device::selected()).expect("designated card");
    let security = SecurityEnvelope {
        security_context: 1,
        tenant: 1,
    };
    let backend = executor::backend()
        .create(&BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: 1,
            security,
        })
        .expect("backend");
    let opened = executor::backend()
        .open_device(backend, u64::from(card.gpu_id), security)
        .expect("opened card");
    let mut admission = tenta_serving::model::ModelAdmissionBody::prepare();
    let (model, workspace, vocabulary) = seal(&mut admission, &path, opened, security, 1024);
    assert_eq!(
        admission
            .model()
            .unwrap()
            .snapshot()
            .unwrap()
            .shape()
            .hidden,
        512
    );
    let executable = executor::backend()
        .compile_region(opened, &ArtifactRepr::NULL)
        .expect("executable");
    let input = executor::backend().alloc(opened, 4096).expect("input");
    let output = executor::backend()
        .alloc(opened, (vocabulary * 4) as u64)
        .expect("output");
    bind_for(executable, input, output, vocabulary, security);
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security,
        device_incarnation: opened.generation(),
        model,
        workspace,
        slot: 0,
        reserved: 0,
    };
    executor::backend()
        .bind_model(executable, &seat)
        .expect("bound model");
    let legal = || {
        let mut row = vec![0.0_f32; 512];
        executor::backend()
            .encode(
                executable,
                &seat,
                &[EncodeRequest {
                    tokens: vec![2, 1000, 1001, 1002, 3],
                    select: Vec::new(),
                    mean: true,
                    first: false,
                }],
                &mut [row.as_mut_slice()],
            )
            .expect("legal mean hidden");
        assert!(row.iter().all(|x| x.is_finite()) && row.iter().any(|x| *x != 0.0));
        row
    };
    let before = legal();
    // A nonunknown occupancy sentinel exposes a refused path that enters the ordinary step reset.
    const OCCUPANCY: u64 = 123_456_789;
    executor::backend()
        .resident_model(model.0.raw)
        .unwrap()
        .occupancy[0] = OCCUPANCY;
    let held = || {
        executor::backend()
            .get_seat_capacity(&seat)
            .unwrap()
            .0
            .held_blocks
    };
    let initial_held = held();
    assert_eq!(initial_held, 0);
    let mut selected = [7.25_f32];
    let refused = executor::backend()
        .encode(
            executable,
            &seat,
            &[EncodeRequest {
                tokens: vec![2, 1000, 3],
                select: vec![1001],
                mean: false,
                first: false,
            }],
            &mut [selected.as_mut_slice()],
        )
        .expect_err("no vocabulary head");
    assert_eq!(refused.status(), Status::INVALID);
    assert_eq!(
        refused,
        AmdPluginRefusal::NoResidentModel("this embedding schedule has no vocabulary head")
    );
    assert_eq!(held(), initial_held);
    assert_eq!(
        executor::backend().last_step_occupancy(&seat).unwrap(),
        OCCUPANCY
    );
    assert_eq!(selected, [7.25]);
    eprintln!(
        "Gemma selected-logits INVALID: held={initial_held}, occupancy={OCCUPANCY}, output untouched"
    );

    let payload = tenta_serving::execute::seat_step_payload(
        &[1000],
        0,
        tenta_executor::slot::RequestSlotId::new(0),
    );
    executor::backend()
        .copy_from_host(opened, input, 0, &payload)
        .expect("valid execute payload");
    let poison: Vec<u8> = std::iter::repeat_n(13.25_f32, vocabulary)
        .flat_map(f32::to_le_bytes)
        .collect();
    executor::backend()
        .copy_from_host(opened, output, 0, &poison)
        .expect("execute output poison");
    let inputs = [ExecutionBufferRepr::new(
        input,
        0,
        payload.len() as u64,
        0,
        ExecutionBufferRepr::ACCESS_READ,
    )];
    let outputs = [ExecutionBufferRepr::new(
        output,
        0,
        poison.len() as u64,
        1,
        ExecutionBufferRepr::ACCESS_WRITE,
    )];
    let requirement = StateRepresentationRequirementRepr {
        struct_size: std::mem::size_of::<StateRepresentationRequirementRepr>(),
        is_exact: 1,
        error_contract: 1,
        phase: 1,
        layout_class: 1,
        memory_space: 1,
        tier: 0,
        profile: ProfileRefRepr::new("decoder", 1, ContentHashRepr::ZERO, ContentHashRepr::ZERO)
            .expect("bound profile"),
    };
    let refused = executor::backend()
        .execute(
            executable,
            &an_identity(security, 89),
            &[requirement],
            &[ContentHashRepr::ZERO],
            tenta_device::plugin::hosting::ExecutionBuffers {
                inputs: &inputs,
                outputs: &outputs,
            },
        )
        .expect_err("execute has no generation head");
    assert_eq!(refused.status(), Status::INVALID);
    assert_eq!(
        refused,
        AmdPluginRefusal::NoResidentModel("this embedding schedule has no vocabulary head")
    );
    assert_eq!(held(), 0);
    assert_eq!(
        executor::backend().last_step_occupancy(&seat).unwrap(),
        OCCUPANCY
    );
    let mut unchanged = vec![0_u8; poison.len()];
    executor::backend()
        .copy_to_host(opened, output, 0, &mut unchanged)
        .expect("refused execute output");
    assert_eq!(unchanged, poison);
    eprintln!("Gemma direct execute INVALID: held=0, occupancy={OCCUPANCY}, output untouched");

    let reservation = executor::backend()
        .reserve_seat(&seat, 512)
        .expect("reserve legal input room");
    assert_eq!(reservation.granted, 1);
    assert_eq!(held(), initial_held);
    // The engine retains its encoded KV rows; the ABI encode wrapper gives them back.
    let mut retained = vec![0.0_f32; 512];
    {
        let mut backend = executor::backend();
        let loaded = backend.resident_model(model.0.raw).expect("loaded model");
        let crate::plugin::resident::ResidentEngine::Mixed(engine) = &mut loaded.engine else {
            panic!("Gemma uses the mixed schedule");
        };
        engine
            .select_seat(crate::kernels::chunk::Seat::admitted(0))
            .expect("admitted seat");
        engine
            .encode_into(&[2, 1000, 1001, 1002, 3], &[], true, &mut retained)
            .expect("legal encode retaining KV rows");
    }
    assert_eq!(
        before.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        retained.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    let reserved_held = held();
    assert!(reserved_held > initial_held);
    let steps = [BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot: 0,
        token: 1000,
        position: 0,
    }];
    let mut logits = vec![9.75_f32; vocabulary];
    let mut presence = [0xa5_u8];
    let refused = executor::step_rows_unlocked(
        executable,
        &seat,
        &steps,
        &mut [logits.as_mut_slice()],
        &mut presence,
    )
    .expect_err("no generation head");
    assert_eq!(refused.status(), Status::INVALID);
    assert_eq!(
        refused,
        AmdPluginRefusal::NoResidentModel("this embedding schedule has no vocabulary head")
    );
    assert_eq!(held(), reserved_held);
    assert_eq!(
        executor::backend().last_step_occupancy(&seat).unwrap(),
        OCCUPANCY
    );
    assert!(logits.iter().all(|x| *x == 9.75));
    assert_eq!(presence, [0xa5]);
    eprintln!(
        "Gemma generation INVALID: held={reserved_held}, occupancy={OCCUPANCY}, logits/presence untouched"
    );
    executor::backend()
        .release_seat(&seat)
        .expect("release holdings");
    let after = legal();
    assert_eq!(
        before.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        after.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    eprintln!("Gemma legal MeanHidden after all three refusals: bit-identical; verdict=pass");
}

// ---- ABI 31 group 32: the speech window (ADR-0060, TF-P02-129) ---------------------------------

/// **The speech window is declared with its three words, and each word on a seat naming no
/// workspace is refused for its ownership, never as a lost device** (conformance check 38's rule,
/// device-free): the capability is declared, the group is offered whole, and `encode_features`,
/// `get_cross_region` and `drop_cross` answer a refusal that fences nothing.
///
/// **Mutation.** Leave `speech_window` false, drop a word from `speech_window_table`, or let a
/// speech word through on a seat with no workspace: this fails.
#[test]
fn the_speech_window_is_declared_and_refuses_a_seat_with_no_workspace() {
    use tenta_device::plugin::groups::CapabilityPredicate;
    use tenta_device::plugin::repr::{ExecutableHandle, ModelHandle, WorkspaceHandle};
    assert!(crate::plugin::capability::amd_capabilities().speech_window);
    assert!(
        crate::plugin::capability::declared_predicates().holds(CapabilityPredicate::SpeechWindow)
    );
    let tables = crate::plugin::tables::tables();
    let speech = tables
        .speech_window
        .as_ref()
        .expect("valid tables")
        .expect("the speech window is offered");
    assert!(
        speech.encode_features.is_some()
            && speech.get_cross_region.is_some()
            && speech.drop_cross.is_some()
    );
    let _lock = super::executor::plugin_lock();
    super::executor::reset();
    let seat = tenta_device::plugin::repr::SeatContextRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::SeatContextRepr>(),
        security: tenta_device::plugin::repr::SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        device_incarnation: 1,
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        slot: 0,
        reserved: 0,
    };
    let encode = super::executor::encode_features_unlocked(
        ExecutableHandle::NULL,
        &seat,
        &crate::kernels::vision_model::ImageWindow {
            flags: 0,
            cut_ms: 0,
            bins: 80,
            frames: 3000,
            grid_width: 0,
            grid_height: 0,
        },
        &[0.0; 4],
    );
    let region = super::executor::backend().get_cross_region(&seat);
    let release = super::executor::backend().drop_cross(&seat);
    for status in [
        encode.expect_err("refused").status(),
        region.expect_err("refused").status(),
        release.expect_err("refused").status(),
    ] {
        assert_ne!(status, Status::OK);
        assert_ne!(
            status,
            Status::DEVICE_LOST,
            "a speech word on no seat fences nothing"
        );
    }
    super::executor::reset();
}

// ---- ABI 32/33 group 33: greedy rows (ADR-0063) ------------------------------------------------

/// **The greedy rows group is declared with its three words, and each word on a seat naming no
/// workspace is refused for its ownership, never as a lost device** (conformance checks 39 and
/// 40's rule, device-free): both predicates are declared, the group is offered whole, the registry
/// admits the declaration, and `step_greedy`, `prefill_greedy` and `verify_greedy` answer a
/// refusal that fences nothing — through the executor and through the C words.
///
/// **Mutation.** Leave `greedy_rows` or `greedy_verify` false, drop a word from
/// `greedy_rows_table`, or let a greedy word through on a seat with no workspace: this fails.
#[test]
fn the_greedy_rows_group_is_declared_and_refuses_a_seat_with_no_workspace() {
    use tenta_device::plugin::groups::CapabilityPredicate;
    use tenta_device::plugin::repr::{
        BatchedStepRepr, ExecutableHandle, GreedyPickRepr, ModelHandle, MutSliceRepr, SliceRepr,
        VerifyRunRepr, WorkspaceHandle,
    };
    let capabilities = crate::plugin::capability::amd_capabilities();
    assert!(capabilities.greedy_rows && capabilities.greedy_verify);
    let declared = crate::plugin::capability::declared_predicates();
    assert!(declared.holds(CapabilityPredicate::GreedyRows));
    assert!(declared.holds(CapabilityPredicate::GreedyVerify));
    let tables = crate::plugin::tables::tables();
    let greedy = tables
        .greedy_rows
        .as_ref()
        .expect("valid tables")
        .expect("the greedy rows group is offered");
    assert!(
        greedy.step_greedy.is_some()
            && greedy.prefill_greedy.is_some()
            && greedy.verify_greedy.is_some()
    );
    let mut registry = tenta_device::plugin::registry::AdapterRegistry::new();
    super::hosting::register(&mut registry, &tables)
        .expect("the registry admits the declaration with the group offered whole");
    let _lock = super::executor::plugin_lock();
    super::executor::reset();
    let seat = tenta_device::plugin::repr::SeatContextRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::SeatContextRepr>(),
        security: tenta_device::plugin::repr::SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        device_incarnation: 1,
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        slot: 0,
        reserved: 0,
    };
    let step = BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot: 0,
        token: 1,
        position: 0,
    };
    let mut record = [GreedyPickRepr::default()];
    let mut presence = [0_u8];
    let stepped = super::executor::step_greedy_unlocked(
        ExecutableHandle::NULL,
        &seat,
        &[step],
        &[1],
        &mut [],
        &mut record,
        &mut presence,
    );
    let prefilled = super::executor::prefill_greedy_unlocked(
        ExecutableHandle::NULL,
        &seat,
        &[super::resident::SeatPrefillChunk {
            slot: 0,
            decides: true,
            first: 0,
            tokens: vec![1, 2, 3],
            prompt_end: 3,
            cut_ms: 0,
        }],
        &[1],
        &mut [],
        &mut record,
    );
    let verified = super::executor::verify_greedy_unlocked(
        ExecutableHandle::NULL,
        &seat,
        &[(0, 1, vec![1])],
        &[1],
        &mut [],
        &mut record,
    );
    for status in [
        stepped.expect_err("refused").status(),
        prefilled.expect_err("refused").status(),
        verified.expect_err("refused").status(),
    ] {
        assert_ne!(status, Status::OK);
        assert_ne!(
            status,
            Status::DEVICE_LOST,
            "a greedy word on no seat fences nothing"
        );
    }
    // the C words: the same refusals, the out parameter untouched
    let tokens = [1_u32];
    let run = VerifyRunRepr {
        struct_size: std::mem::size_of::<VerifyRunRepr>(),
        slot: 0,
        reserved: 0,
        first_position: 1,
        tokens: SliceRepr::of(&tokens),
    };
    let flags = [1_u8];
    let mut out = u64::MAX;
    let status = (greedy.verify_greedy.expect("the word"))(
        ExecutableHandle::NULL,
        &seat,
        SliceRepr::of(std::slice::from_ref(&run)),
        SliceRepr::of(&flags),
        SliceRepr::empty(),
        MutSliceRepr::of(&mut record),
        &mut out,
    );
    assert_ne!(status, Status::OK);
    assert_ne!(status, Status::DEVICE_LOST);
    assert_eq!(out, u64::MAX, "a refused word writes no count");
    let status = (greedy.step_greedy.expect("the word"))(
        ExecutableHandle::NULL,
        &seat,
        SliceRepr::of(std::slice::from_ref(&step)),
        SliceRepr::of(&flags),
        SliceRepr::empty(),
        MutSliceRepr::of(&mut record),
        MutSliceRepr::of(&mut presence),
        &mut out,
    );
    assert_ne!(status, Status::OK);
    assert_ne!(status, Status::DEVICE_LOST);
    // a flag past one is the word's own malformed call, refused before the seat is read
    let two = [2_u8];
    let status = (greedy.step_greedy.expect("the word"))(
        ExecutableHandle::NULL,
        &seat,
        SliceRepr::of(std::slice::from_ref(&step)),
        SliceRepr::of(&two),
        SliceRepr::empty(),
        MutSliceRepr::of(&mut record),
        MutSliceRepr::of(&mut presence),
        &mut out,
    );
    assert_eq!(status, Status::INVALID);
    assert_eq!(out, u64::MAX);
    super::executor::reset();
}

/// **A greedy word's answers are its flags' order, and nothing else is admitted**: a flag of `0`
/// takes the next row, `1` the next record; a flag past one, a count that does not match, or a row
/// of another width is refused before anything moves.
///
/// **Mutation.** Swap the two arms of `greedy_answers`, or drop any clause of its admission: this
/// fails.
#[test]
fn greedy_answers_follow_the_flags_and_refuse_a_mismatch() {
    use super::executor::greedy_answers;
    use crate::kernels::schedule::RowAnswer;
    use tenta_device::plugin::repr::GreedyPickRepr;
    let mut first = vec![0.0_f32; 4];
    let mut second = vec![0.0_f32; 4];
    let mut picks = [GreedyPickRepr::default(); 2];
    {
        let mut rows: Vec<&mut [f32]> = vec![first.as_mut_slice(), second.as_mut_slice()];
        let answers =
            greedy_answers(&[1, 0, 0, 1], &mut rows, &mut picks, 4).expect("an admitted mix");
        let kinds: Vec<bool> = answers.iter().map(RowAnswer::is_pick).collect();
        assert_eq!(kinds, [true, false, false, true]);
    }
    let mut rows: Vec<&mut [f32]> = vec![first.as_mut_slice(), second.as_mut_slice()];
    assert!(greedy_answers(&[1, 0, 2, 1], &mut rows, &mut picks, 4).is_err());
    assert!(greedy_answers(&[1, 0, 1], &mut rows, &mut picks, 4).is_err());
    assert!(greedy_answers(&[1, 0, 0, 0, 1], &mut rows, &mut picks, 4).is_err());
    assert!(greedy_answers(&[1, 0, 0, 1], &mut rows, &mut picks, 5).is_err());
}

/// **A model that picks nowhere but on the host answers each pick as the scan of its row**
/// (ADR-0063 §4): `with_rows_for_picks` hands the ordinary road a row for every answer, a pick's
/// row its own scratch, and each record is then `GreedyPickRepr::of_row` of that row; a row the
/// caller asked for is written where it asked.
///
/// **Mutation.** Hand a pick's scratch row to the wrong record, or scan anything but the row the
/// road wrote: this fails.
#[test]
fn a_pick_on_the_host_road_is_the_scan_of_the_row_it_answered() {
    use crate::kernels::schedule::RowAnswer;
    use tenta_device::plugin::repr::GreedyPickRepr;
    let written = [
        vec![1.0_f32, 5.0, 5.0, -2.0],
        vec![f32::NAN, f32::NAN, f32::NAN, f32::NAN],
        vec![0.5_f32, -0.0, 3.0, 3.0],
    ];
    let mut row = vec![0.0_f32; 4];
    let mut picks = [GreedyPickRepr::default(); 2];
    {
        let (first, second) = picks.split_at_mut(1);
        let mut answers = vec![
            RowAnswer::Pick(&mut first[0]),
            RowAnswer::Row(row.as_mut_slice()),
            RowAnswer::Pick(&mut second[0]),
        ];
        let answered = super::resident::with_rows_for_picks(&mut answers, 4, |rows| {
            assert_eq!(rows.len(), 3, "a row for every answer");
            for (into, values) in rows.iter_mut().zip(&written) {
                into.copy_from_slice(values);
            }
            Ok(rows.len())
        })
        .expect("answered");
        assert_eq!(answered, 3);
    }
    assert_eq!(picks[0], GreedyPickRepr::of_row(&written[0]));
    assert_eq!(picks[1], GreedyPickRepr::of_row(&written[2]));
    assert_eq!(
        row.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        written[1]
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(picks[0].token, 1, "the lowest index of a tie");
}

/// **The pick record the card writes is the ABI's record, and its page holds every stream's**
/// (ADR-0063): `GreedyPickRepr` is sixteen bytes of four words in the order the pick program
/// stores them (token, candidates, value, reserved), and the records sit after the widest pass's
/// selection words and inside the selection's one host page.
///
/// **Mutation.** Move a field of the record, or the records' offset below the selection words or
/// past the page: this fails.
#[test]
fn the_pick_record_is_the_abi_record_and_fits_the_selection_page() {
    use crate::kernels::selection::{PICK_RECORDS, PICK_RECORDS_OFFSET};
    use tenta_device::plugin::repr::GreedyPickRepr;
    assert_eq!(std::mem::size_of::<GreedyPickRepr>(), 16);
    assert_eq!(std::mem::offset_of!(GreedyPickRepr, token), 0);
    assert_eq!(std::mem::offset_of!(GreedyPickRepr, candidates), 4);
    assert_eq!(std::mem::offset_of!(GreedyPickRepr, value), 8);
    assert_eq!(std::mem::offset_of!(GreedyPickRepr, reserved), 12);
    // the widest pass a batched step or a verify answers: the serving ceiling of 128 rows
    const {
        assert!(PICK_RECORDS >= 128);
        // after every selection word, and inside the page
        assert!(PICK_RECORDS_OFFSET >= PICK_RECORDS * 4);
        assert!(PICK_RECORDS_OFFSET + PICK_RECORDS * 16 <= 4_096);
    }
    // the record the armed word leaves is one no admission takes
    let armed = GreedyPickRepr {
        reserved: u32::MAX,
        ..GreedyPickRepr::default()
    };
    assert!(armed.admit(248_320).is_err());
}

/// **A Whisper step starts at most where its seat stands** (TF-P02-129 S2 review M1): a step past
/// the positions the seat holds would attend to rows another window wrote.
///
/// **Mutation.** Admit `first > held`, or read an unknown count as anything but zero: this fails.
#[test]
fn a_whisper_step_past_where_its_seat_stands_is_refused() {
    use super::resident::admit_speech_step;
    assert!(admit_speech_step(0, Some(0)).is_ok());
    assert!(admit_speech_step(4, Some(4)).is_ok());
    assert!(
        admit_speech_step(2, Some(4)).is_ok(),
        "a rewind within what it holds"
    );
    let refused = admit_speech_step(5, Some(4)).expect_err("past where it stands");
    assert_eq!(refused.status(), Status::INVALID);
    assert!(
        admit_speech_step(1, None).is_err(),
        "an unknown count is zero"
    );
}

/// **A Piper voice is a profile this engine runs, through group 34, declared and offered whole**
/// (ADR-0016 and ADR-0013 amendments of 2026-11-01, TF-P02-082): `piper-vits` is admitted as a
/// voice and no other name is, schedule class 3 is computed, the predicate is declared with its two
/// words, and both words on a model nobody holds are refused for the handle, never as a lost device
/// (conformance check 41's rule, device-free).
///
/// **Mutation.** Leave `speech_synthesis` false, drop a word from `speech_synthesis_table`, take
/// class 3 out of the computed schedule classes, or answer a word on an unknown handle: this fails.
#[test]
fn the_piper_voice_is_admitted_and_group_34_is_declared_whole() {
    use tenta_device::plugin::groups::CapabilityPredicate;
    use tenta_device::plugin::repr::{
        ModelHandle, ModelLoadContextRepr, MutSliceRepr, SecurityEnvelope, SliceRepr,
        SynthesisRequestRepr, VoiceInfoRepr,
    };
    assert!(crate::plugin::resident::is_voice_profile("piper-vits"));
    assert!(!crate::plugin::resident::is_voice_profile(
        "whisper-encoder-decoder"
    ));
    assert_ne!(
        super::executor::AmdBackend::AMD_SUPPORTED_SCHEDULE_CLASSES
            & (1 << tenta_execution_artifact::VOICE_SCHEDULE_CLASS),
        0
    );
    assert!(crate::plugin::capability::amd_capabilities().speech_synthesis);
    assert!(
        crate::plugin::capability::declared_predicates()
            .holds(CapabilityPredicate::SpeechSynthesis)
    );
    let tables = crate::plugin::tables::tables();
    let speech = tables
        .speech_synthesis
        .as_ref()
        .expect("valid tables")
        .expect("the speech synthesis group is offered");
    let (get_voice, synthesize) = (
        speech.get_voice.expect("get_voice"),
        speech.synthesize.expect("synthesize"),
    );
    let _lock = super::executor::plugin_lock();
    super::executor::reset();
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        device_incarnation: 1,
        source_operation: tenta_device::plugin::repr::SourceOperationContext {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::SourceOperationContext>()
                as u64,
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
    let mut info = std::mem::MaybeUninit::<VoiceInfoRepr>::zeroed();
    let ids = [1_u32, 2, 3];
    let request = SynthesisRequestRepr {
        struct_size: std::mem::size_of::<SynthesisRequestRepr>(),
        ids: SliceRepr {
            ptr: ids.as_ptr(),
            len: ids.len(),
        },
        noise_scale: 0.0,
        length_scale: 1.0,
        noise_w: 0.0,
        reserved: 0,
        seed: 1,
    };
    let mut samples = vec![0.0_f32; 1 << 16];
    let mut written = u64::MAX;
    let unknown = ModelHandle::new(0x5a5a, 1);
    let statuses = [
        get_voice(unknown, &raw const context, info.as_mut_ptr()),
        synthesize(
            unknown,
            &raw const context,
            &raw const request,
            MutSliceRepr {
                ptr: samples.as_mut_ptr(),
                len: samples.len(),
            },
            &raw mut written,
        ),
        get_voice(unknown, std::ptr::null(), info.as_mut_ptr()),
        synthesize(
            unknown,
            &raw const context,
            std::ptr::null(),
            MutSliceRepr {
                ptr: samples.as_mut_ptr(),
                len: samples.len(),
            },
            &raw mut written,
        ),
    ];
    for status in statuses {
        assert_ne!(status, Status::OK);
        assert_ne!(
            status,
            Status::DEVICE_LOST,
            "a voice word on no voice fences nothing"
        );
    }
    assert_eq!(written, u64::MAX, "nothing was answered");
    super::executor::reset();
}

/// **The host's admission of a request is the voice's own answer** (ABI 35, the hostile cases of
/// `admit_synthesize_request` against what this backend's `get_voice` states): an empty request,
/// more ids than `max_ids`, an id outside the alphabet, a length scale outside `[0.25, 4]`, a
/// negative or NaN noise scale and a destination below `ids × max_frames_per_id × hop` are refused
/// before the call; the legal request is admitted with exactly that bound.
///
/// **Mutation.** State `max_ids` above the attention's tokens, or a length-scale range the engine
/// does not admit: this fails.
#[test]
fn a_synthesis_request_is_admitted_against_what_get_voice_states() {
    use crate::kernels::piper::AmdVoiceFacts;
    use tenta_device::plugin::hosting::admit_synthesize_request;
    use tenta_device::plugin::repr::SynthesisInput;
    let facts = AmdVoiceFacts {
        sample_rate: 22_050,
        id_count: 256,
        max_frames_per_id: 64,
        hop: 256,
        noise_scale: 0.667,
        length_scale: 1.0,
        noise_w: 0.8,
        working_set_bytes: 1 << 30,
    };
    let info = super::voice::voice_info(&facts);
    info.admit().expect("the answer admits on both sides");
    assert!(info.max_ids <= crate::emitter::vits_program::VITS_ATTENTION_MAX_TOKENS / 2);
    let ids = [1_u32, 20, 0, 59, 0, 2];
    let bound = ids.len() * 64 * 256;
    let request = |ids: &'static [u32], noise_scale: f32, length_scale: f32| SynthesisInput {
        ids,
        noise_scale,
        length_scale,
        noise_w: 0.8,
        seed: 7,
    };
    let legal: &'static [u32] = Box::leak(ids.to_vec().into_boxed_slice());
    assert_eq!(
        admit_synthesize_request(&info, &request(legal, 0.667, 1.0), bound),
        Ok(bound as u64)
    );
    let long: &'static [u32] = Box::leak(vec![1_u32; info.max_ids as usize + 1].into_boxed_slice());
    let outside: &'static [u32] = Box::leak(vec![1_u32, 256].into_boxed_slice());
    let hostile = [
        admit_synthesize_request(&info, &request(&[], 0.667, 1.0), bound),
        admit_synthesize_request(&info, &request(long, 0.667, 1.0), usize::MAX),
        admit_synthesize_request(&info, &request(outside, 0.667, 1.0), bound),
        admit_synthesize_request(&info, &request(legal, 0.667, 0.2), bound),
        admit_synthesize_request(&info, &request(legal, 0.667, 4.5), bound),
        admit_synthesize_request(&info, &request(legal, -0.1, 1.0), bound),
        admit_synthesize_request(&info, &request(legal, f32::NAN, 1.0), bound),
        admit_synthesize_request(&info, &request(legal, 0.667, 1.0), bound - 1),
    ];
    for (case, answer) in hostile.iter().enumerate() {
        assert!(answer.is_err(), "hostile case {case} was admitted");
    }
}

// ---- ABI 39 group 37: shared graph weights (ADR-0013 amendment of 2026-11-01) -------------------

/// **The shared graph weights group is declared with its word, and the word on handles that name
/// no graph is refused for their ownership, never as a lost device** (conformance check 44's
/// declared half, device-free): the predicate is declared, the group is offered whole, the registry
/// admits the declaration, and `share_graph_weights` on null handles, through the C word, answers a
/// refusal that fences nothing.
///
/// **Mutation.** Leave `shared_graph_weights` false, drop the word from
/// `shared_graph_weights_table`, or let the word through on handles of no graph: this fails.
#[test]
fn the_shared_graph_weights_group_is_declared_and_refuses_handles_of_no_graph() {
    use tenta_device::plugin::repr::{ModelHandle, ModelLoadContextRepr, ModelLoadHandle};
    let capabilities = crate::plugin::capability::amd_capabilities();
    assert!(capabilities.tensor_graph && capabilities.shared_graph_weights);
    let declared = crate::plugin::capability::declared_predicates();
    assert!(declared.holds(CapabilityPredicate::SharedGraphWeights));
    let tables = crate::plugin::tables::tables();
    let shared = tables
        .shared_graph_weights
        .as_ref()
        .expect("valid tables")
        .expect("the shared graph weights group is offered");
    let word = shared
        .share_graph_weights
        .expect("share_graph_weights is offered");
    let mut registry = tenta_device::plugin::registry::AdapterRegistry::new();
    super::hosting::register(&mut registry, &tables)
        .expect("the registry admits the declaration with the group offered whole");
    let _lock = super::executor::plugin_lock();
    super::executor::reset();
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        device_incarnation: 1,
        source_operation: tenta_device::plugin::repr::SourceOperationContext {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::SourceOperationContext>()
                as u64,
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
    for (load, from) in [
        (ModelLoadHandle::NULL, ModelHandle::NULL),
        (
            ModelLoadHandle::new(u64::MAX, 1),
            ModelHandle::new(u64::MAX - 1, 1),
        ),
    ] {
        let status = word(load, from, &context);
        assert_ne!(status, Status::OK, "a load of no graph shared");
        assert_ne!(status, Status::DEVICE_LOST, "a refusal fences nothing");
        assert_ne!(status, Status::PANIC);
    }
    assert_eq!(
        word(ModelLoadHandle::NULL, ModelHandle::NULL, std::ptr::null()),
        Status::INVALID,
        "a null context is refused before anything is read"
    );
    super::executor::reset();
}

// ---- ABI 42 group 39: why a device refused ---------------------------------------------------

/// **The refusal-reason word, through the plugin's own tables, on a host with no card**: a device
/// answers `NONE` before it refused anything; a refused load (a prompt pass this backend does not
/// cut, refused before any card is touched) leaves its code and its own sentence; the next
/// refusal **overwrites** the record rather than appending to it; a poisoned load keeps the
/// record of the refusal that poisoned it; a caller's error (a stale incarnation) sets the record
/// to `NONE`, so no earlier word's sentence stands for it; every `OK` answer is one the host
/// admits, and an unknown device is refused rather than answered.
///
/// **Mutation.** Drop the `noted` call from `begin_model_load`: the record stays `NONE` and the
/// second row fails. Append instead of overwrite, clear on a poisoned load, or keep the record
/// through a caller's error: the third, the fourth or the fifth row fails. Declare the predicate
/// without the table, or the reverse: the first rows fail.
#[test]
fn the_refusal_reason_names_the_last_refused_load_of_the_device() {
    use tenta_device::plugin::repr::{
        ArtifactRepr, ContentHashRepr, ModelLoadContextRepr, ModelLoadWorkspacePairRepr,
        ModelShapeRepr, ModelSnapshotRepr, ProfileRefRepr, RefusalReasonRepr, WorkspacePolicyRepr,
    };
    let _lock = super::executor::plugin_lock();
    super::executor::reset();
    let offered = tables::tables();
    assert_eq!(
        offered.refusal_reason.is_some().expect("valid tables"),
        capability::amd_capabilities().refusal_reason,
        "the table is offered exactly when the declaration says"
    );
    assert!(capability::amd_capabilities().refusal_reason);
    let get_reason = offered
        .refusal_reason
        .table
        .get_refusal_reason
        .expect("the group's one word");
    let begin = offered
        .model_artifact_load
        .table
        .begin_model_load
        .expect("the model group's begin");

    let security = SecurityEnvelope {
        security_context: 1,
        tenant: 1,
    };
    // a backend of incarnation one, which touches no card: a load context names a nonzero one
    super::executor::backend()
        .create(&tenta_device::plugin::api::BackendCreateInfo {
            struct_size: std::mem::size_of::<tenta_device::plugin::api::BackendCreateInfo>(),
            abi_version: tenta_device::plugin::version::PLUGIN_ABI_VERSION,
            generation: 1,
            security,
        })
        .expect("a backend");
    let device = super::executor::backend().opened_for_a_test(1, security);
    let ask = |device| {
        let mut record = RefusalReasonRepr::UNWRITTEN;
        let status = get_reason(device, &mut record);
        (status, record)
    };

    // Nothing refused since the open.
    let (status, record) = ask(device);
    assert_eq!(status, Status::OK);
    assert_eq!(record.code, RefusalReasonRepr::NONE);
    assert_eq!(record.text(), Some(""));
    assert!(record.admit().is_ok());

    let hash = |value: u8| {
        ContentHashRepr::of(&tenta_core_types::ContentHash::new(
            tenta_core_types::SchemaId::of_source("tentaforge-model-source").expect("schema"),
            [value; 32],
        ))
        .expect("a wire hash")
    };
    let snapshot = ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: hash(1),
        source_artifact_length: 4_501_556_256,
        profile: ProfileRefRepr::new("amd-dense-native", 1, hash(2), hash(3)).expect("a profile"),
        shape_hash: hash(4),
        shape: ModelShapeRepr {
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
            vocabulary: 32_128,
            recurrence_present: 0,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        },
        pinned_model_hash: hash(5),
        pinned_processors_hash: hash(6),
        pinned_configuration_hash: hash(7),
        snapshot_hash: hash(8),
    };
    let policy_of = |chunk: u64| WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 1,
        seats_reserved: 0,
        selected_context: 4096,
        prefill_chunk_tokens: chunk,
    };
    let manifest = b"not a manifest";
    let artifact = ArtifactRepr {
        hash: hash(9),
        bytes: manifest.as_ptr(),
        len: manifest.len() as u64,
    };
    let load = |incarnation: u64, chunk: u64| {
        let context = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security,
            device_incarnation: incarnation,
            source_operation: a_source_operation(),
        };
        let policy = policy_of(chunk);
        let mut pair = std::mem::MaybeUninit::<ModelLoadWorkspacePairRepr>::uninit();
        begin(
            device,
            &context,
            &artifact,
            &snapshot,
            &policy,
            pair.as_mut_ptr(),
        )
    };
    let longest = crate::kernels::working::longest_pass() as u64;

    // A refused load: its code and its own sentence.
    assert_eq!(load(device.generation(), longest + 1), Status::INVALID);
    let (status, first) = ask(device);
    assert_eq!(status, Status::OK);
    assert!(first.admit().is_ok(), "{:?}", first.admit());
    // a pass length is no width, format, encoding or memory: the sentence carries it
    assert_eq!(first.code, RefusalReasonRepr::OTHER);
    let first_text = first.text().expect("UTF-8").to_owned();
    assert!(
        first_text.contains(&format!("a prompt pass of {} positions", longest + 1)),
        "{first_text}"
    );

    // The next refusal overwrites the record: a placement question for an encoding pair no
    // reader of this backend reads (it reads no card).
    let kv_block_bytes = offered
        .placement_capabilities
        .table
        .get_kv_block_bytes
        .expect("the placement group's block cost");
    let mut cost = std::mem::MaybeUninit::<tenta_device::plugin::repr::KvBlockBytesRepr>::uninit();
    assert_eq!(
        kv_block_bytes(device, &snapshot.shape, 0xdead, 0xdead, cost.as_mut_ptr()),
        Status::INVALID
    );
    let (status, second) = ask(device);
    assert_eq!(status, Status::OK);
    assert!(second.admit().is_ok(), "{:?}", second.admit());
    let second_text = second.text().expect("UTF-8");
    assert!(!second_text.is_empty());
    assert!(
        !second_text.contains("prompt pass"),
        "the record is replaced, never appended to: {second_text}"
    );
    assert_ne!(second_text, first_text);
    assert_eq!(
        second.code,
        RefusalReasonRepr::UNSUPPORTED_ENCODING,
        "{second_text}"
    );

    // A poisoned load's refusal, noted as every word's is, keeps the record of the refusal that
    // poisoned it.
    super::executor::backend()
        .note_refusal(Some(device.0.raw), &AmdPluginRefusal::ModelLoadPoisoned);
    let (_, kept) = ask(device);
    assert_eq!(kept.code, second.code);
    assert_eq!(kept.text(), second.text());

    // A caller's error has no record of its own and sets the record to NONE.
    assert_eq!(
        load(device.generation().wrapping_add(7), longest + 1),
        Status::STALE_GENERATION
    );
    let (status, cleared) = ask(device);
    assert_eq!(status, Status::OK);
    assert_eq!(cleared.code, RefusalReasonRepr::NONE);
    assert_eq!(cleared.text(), Some(""));
    assert!(cleared.admit().is_ok());

    // An unknown device is refused, never answered; an unwritable record is refused.
    let unknown = tenta_device::plugin::repr::DeviceHandle::new(0x5a5a, device.generation());
    let (status, untouched) = ask(unknown);
    assert_ne!(status, Status::OK);
    assert_eq!(
        untouched.struct_size,
        RefusalReasonRepr::UNWRITTEN.struct_size
    );
    assert_eq!(get_reason(device, std::ptr::null_mut()), Status::INVALID);

    // Another device has its own record.
    let other = super::executor::backend().opened_for_a_test(1, security);
    let (status, fresh) = ask(other);
    assert_eq!(status, Status::OK);
    assert_eq!(fresh.code, RefusalReasonRepr::NONE);
    super::executor::reset();
}
