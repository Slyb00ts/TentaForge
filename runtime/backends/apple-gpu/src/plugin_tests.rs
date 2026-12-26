// =============================================================================
// File: plugin_tests.rs
// Description: Platform-independent tests of the plugin layer: the declaration against the
//              offered tables, registration and its refusals, the status table, the placement
//              arithmetic and where the `unsafe` is. They run in the Linux workspace gate.
// Example: cargo test -p tenta-backend-apple-gpu
// =============================================================================

use crate::capability::{self, DeviceFacts};
use crate::executor::AppleSubmissionKey;
use crate::hosting;
use crate::placement::{self, MetalPlacementFigures};
use crate::plugin;
use crate::refusal::AppleRefusal;
use std::fs;
use std::path::Path;
use tenta_device::plugin::error::RefusalCode;
use tenta_device::plugin::groups::{CapabilityPredicate, FunctionGroup, PLUGIN_FUNCTION_GROUPS};
use tenta_device::plugin::registry::{AdapterRegistry, PluginDeclaration};
use tenta_device::plugin::repr::{
    BackendSubmitIdentity, ContentHashRepr, OperationAttemptKeyRepr, PlacementCapabilitiesRepr,
    SecurityEnvelope, SliceRepr,
};
use tenta_device::plugin::status::Status;

/// An M4, as its device reported itself on 2026-10-03 (`evidence/TF-P02-074`).
const M4: DeviceFacts = DeviceFacts {
    registry_id: 0x1_0000_0444,
    apple_family: 9,
    unified_memory: true,
    recommended_working_set_bytes: 12_713_115_648,
    max_buffer_bytes: 9_534_832_640,
};

/// **The declaration and the offered groups are one statement**, over every row of chapter 34's
/// table and with the ABI's own evaluator: for a unified-memory device exactly core, telemetry,
/// memory, queues/events, the executable group (PM answer Q4: `CoreInference` confirmed), the model
/// artifact load group, placement capabilities, weight streaming, the seat group (15) and serving
/// support (16, both TF-P02-077 slice S2) and speculative verification (22, TF-P02-096), cache sharing (28, ADR-0052) the speech window (32, ADR-0060), greedy rows (33, ADR-0063) and speech synthesis (34, ADR-0013 amendment of 2026-11-01) and tower attachment (36, ADR-0065) and the refusal reason (39, ABI 42) and the chained greedy rounds (41, ABI 44) and the sampled rows (42, ABI 45) and the seat images (43, ABI 49) and the asynchronous transfers (44, ABI 54) and the disk directory (46, ABI 66) and the graph calls in flight (47, ABI 67) and the prompt chunk run (48, ABI 72) and the step side rows (50, ABI 78) are all
/// admitted and offered.
///
/// **Mutation.** Offer the shared-graph-weights group, withdraw the seat group, or stop confirming
/// `CoreInference`: this fails.
#[test]
fn the_declaration_and_the_offered_groups_are_one_statement() {
    let tables = plugin::tables();
    let declared = capability::declared_predicates(Some(&M4));
    let mut offered = Vec::new();
    for entry in PLUGIN_FUNCTION_GROUPS {
        let admitted = entry
            .presence()
            .holds_for(|predicate| declared.holds(predicate));
        assert_eq!(
            tables.offers(entry.group()).expect("valid tables"),
            admitted,
            "{} ({})",
            entry.group(),
            entry.presence().describe()
        );
        if admitted {
            offered.push(entry.group());
        }
    }
    assert_eq!(
        offered,
        [
            FunctionGroup::Core,
            FunctionGroup::Memory,
            FunctionGroup::QueuesEvents,
            FunctionGroup::Executable,
            FunctionGroup::TelemetryHealth,
            FunctionGroup::ModelArtifactLoad,
            FunctionGroup::OpenedDeviceIdentity,
            FunctionGroup::ModelExecutionState,
            FunctionGroup::ServingSupport,
            FunctionGroup::ModelStepRows,
            FunctionGroup::PlacementCapabilities,
            FunctionGroup::WeightStreaming,
            FunctionGroup::ModelEncode,
            FunctionGroup::TensorGraph,
            FunctionGroup::SpeculativeVerify,
            FunctionGroup::ComputePrecision,
            FunctionGroup::CacheSharing,
            FunctionGroup::RecurrentSnapshots,
            FunctionGroup::PrefixTransfer,
            FunctionGroup::BatchedPrefill,
            FunctionGroup::SpeechWindow,
            FunctionGroup::GreedyRows,
            FunctionGroup::SpeechSynthesis,
            FunctionGroup::AsyncStep,
            FunctionGroup::TowerAttachment,
            FunctionGroup::SharedGraphWeights,
            FunctionGroup::SeatLifecycle,
            FunctionGroup::RefusalReason,
            FunctionGroup::ChainedGreedy,
            FunctionGroup::SampledRows,
            FunctionGroup::SeatImage,
            FunctionGroup::PrefixTransferAsync,
            FunctionGroup::DiskDirectory,
            FunctionGroup::TensorGraphAsync,
            FunctionGroup::PromptChunkRun,
            FunctionGroup::StepSideRows,
            FunctionGroup::SpeechPatches,
        ]
    );
}

/// **A Gemma 4 seat of ring lanes shares at its own end** (ABI 73, ADR-0013 amendment of 2026-12-05): the device declares
/// `prefix-at-own-end` beside the cache sharing it qualifies, and nowhere it shares nothing.
#[test]
fn a_device_that_shares_declares_its_handles_at_their_own_end() {
    assert!(capability::declared_predicates(Some(&M4)).holds(CapabilityPredicate::PrefixAtOwnEnd));
    assert!(!capability::declared_predicates(None).holds(CapabilityPredicate::PrefixAtOwnEnd));
}

/// **A device's facts are what is declared**: the limits are the device's working set and buffer
/// maximum, and nothing the device does not have is claimed.
#[test]
fn the_capabilities_are_the_devices_own_figures() {
    let capabilities = capability::apple_capabilities(Some(&M4));
    assert_eq!(
        capabilities.limits.total_memory_bytes,
        M4.recommended_working_set_bytes
    );
    assert_eq!(
        capabilities.limits.max_allocation_bytes,
        M4.max_buffer_bytes
    );
    assert!(capabilities.placement_capabilities);
    assert!(!capabilities.async_copy);
    assert!(capabilities.model_artifact_load);
    // Groups 15 and 16 (TF-P02-077 slice S2); 17 is not.
    assert!(capabilities.model_execution_state && capabilities.model_step_rows);
    assert!(capabilities.serving_support);
    // Group 19 on one memory (TF-P02-077 Q9): the top layers of a model past it stream from disk.
    assert!(capabilities.weight_streaming);
    assert!(capabilities.opened_device_identity);
    // A buffer limit above the working set is bounded by it.
    let roomy = DeviceFacts {
        max_buffer_bytes: u64::MAX,
        ..M4
    };
    assert_eq!(
        capability::apple_capabilities(Some(&roomy))
            .limits
            .max_allocation_bytes,
        M4.recommended_working_set_bytes
    );
}

/// **The registry admits this backend's tables with a device's declaration**, and only the
/// groups the device admits.
#[test]
fn registration_admits_the_tables_of_a_unified_memory_device() {
    let tables = plugin::tables();
    let admitted = AdapterRegistry::new()
        .register(&hosting::declaration_for(&tables, Some(&M4)))
        .expect("registers");
    assert!(admitted.generation() > 0);
    for group in [
        FunctionGroup::Memory,
        FunctionGroup::QueuesEvents,
        FunctionGroup::PlacementCapabilities,
        FunctionGroup::ModelArtifactLoad,
        FunctionGroup::Executable,
        FunctionGroup::WeightStreaming,
        FunctionGroup::ModelExecutionState,
        FunctionGroup::ServingSupport,
        FunctionGroup::ModelStepRows,
        FunctionGroup::OpenedDeviceIdentity,
        FunctionGroup::ModelEncode,
        FunctionGroup::TensorGraph,
        FunctionGroup::SharedGraphWeights,
        FunctionGroup::RefusalReason,
    ] {
        assert!(admitted.admits(group), "{group}");
    }
    assert!(!admitted.admits(FunctionGroup::State), "State");
}

/// **Fail-closed without a device**: no Metal device, or one whose memory is not unified, declares
/// less than the tables offer, and the registry refuses the tables rather than admitting a path
/// with nothing behind it.
///
/// **Mutation.** Declare `MemoryAndCopy` without facts, or placement for a discrete device: this
/// fails.
#[test]
fn registration_refuses_the_tables_where_no_device_stands_behind_them() {
    let tables = plugin::tables();
    let discrete = DeviceFacts {
        unified_memory: false,
        ..M4
    };
    for facts in [None, Some(&discrete)] {
        let refusal = AdapterRegistry::new()
            .register(&hosting::declaration_for(&tables, facts))
            .expect_err("a group without its capability is refused");
        assert_eq!(refusal.code(), RefusalCode::GROUP_WITHOUT_CAPABILITY);
    }
    assert!(!capability::declared_predicates(None).holds(CapabilityPredicate::MemoryAndCopy));
}

/// **Weight streaming is declared on one memory only** (the ADR-0040 amendment of 2026-10-06,
/// point 5; TF-P02-077 Q9 review L-3): a device whose memory is not unified has a host tier this
/// backend does not describe, so it declares no group 19, and neither does no device.
///
/// **Mutation.** Declare `weight_streaming` without asking `unified_memory`: this fails.
#[test]
fn weight_streaming_is_declared_on_unified_memory_only() {
    let discrete = DeviceFacts {
        unified_memory: false,
        ..M4
    };
    assert!(capability::apple_capabilities(Some(&M4)).weight_streaming);
    assert!(!capability::apple_capabilities(Some(&discrete)).weight_streaming);
    assert!(!capability::apple_capabilities(None).weight_streaming);
    assert!(
        !capability::declared_predicates(Some(&discrete))
            .holds(CapabilityPredicate::WeightStreaming)
    );
}

/// **The disk directory (group 46, predicate bit 54) is declared with the model artifact load, on one memory**: the
/// directory a load's own unnamed disk files are made in (ADR-0013 amendment of 2026-11-22), so a device that loads no
/// model declares no group 46.
///
/// **Mutation.** Declare `disk_directory` without asking `unified_memory`, or drop it: this fails.
#[test]
fn the_disk_directory_is_declared_with_the_model_load_on_unified_memory() {
    let discrete = DeviceFacts {
        unified_memory: false,
        ..M4
    };
    assert_eq!(CapabilityPredicate::DiskDirectory.bit(), 54);
    let declared = capability::declared_predicates(Some(&M4));
    assert!(declared.holds(CapabilityPredicate::DiskDirectory));
    assert!(declared.holds(CapabilityPredicate::ModelArtifactLoad));
    assert_ne!(declared.bits() & (1 << 54), 0, "bit 54 is set");
    assert!(
        !capability::declared_predicates(Some(&discrete)).holds(CapabilityPredicate::DiskDirectory)
    );
    assert!(!capability::declared_predicates(None).holds(CapabilityPredicate::DiskDirectory));
    assert!(
        plugin::tables()
            .offers(FunctionGroup::DiskDirectory)
            .expect("valid tables")
    );
    assert!(plugin::disk_directory_table().set_disk_directory.is_some());
}

/// **On a build without Metal, this machine's registration is refused**: there is no device to
/// read a declaration from. Below the registry, the plugin opens no device. (Its probe is refused
/// too, and the host fences a plugin whose probe is refused — one more reason the registration
/// refusal comes first.)
#[cfg(not(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
)))]
#[test]
fn a_build_without_metal_registers_nothing_and_opens_nothing() {
    use tenta_device::plugin::hosting::BackendAdapter;
    let refusal =
        hosting::register(&mut AdapterRegistry::new(), &plugin::tables()).expect_err("refused");
    assert_eq!(refusal.code(), RefusalCode::GROUP_WITHOUT_CAPABILITY);
    assert!(hosting::default_physical_device().is_err());

    let _lock = crate::executor::plugin_lock();
    crate::executor::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the adapter takes the tables");
    let backend = adapter
        .create(tenta_device::plugin::conformance::ConformanceWorld::fixed().create_info(1))
        .expect("created");
    let security = SecurityEnvelope {
        security_context: 11,
        tenant: 23,
    };
    let refusal = adapter
        .open_device(backend, 1, security)
        .expect_err("no device opens");
    assert_eq!(refusal.status(), Status::INVALID);
    adapter.destroy(backend).expect("destroyed");
    crate::executor::reset();
}

/// The encoder and tensor-graph declarations follow device admission.
#[test]
fn the_encode_group_follows_device_admission_and_has_a_real_table() {
    assert!(!capability::apple_capabilities(None).model_encode);
    assert!(!capability::apple_capabilities(None).model_encode_mean);
    assert!(capability::apple_capabilities(Some(&M4)).model_encode);
    assert!(capability::apple_capabilities(Some(&M4)).model_encode_mean);
    // ABI 68: the post-norm encoder lays out the first position, so the device declares it
    assert!(!capability::apple_capabilities(None).model_encode_first);
    assert!(
        capability::declared_predicates(Some(&M4)).holds(CapabilityPredicate::ModelEncodeFirst)
    );
    assert!(capability::declared_predicates(Some(&M4)).holds(CapabilityPredicate::ModelEncode));
    assert!(capability::declared_predicates(Some(&M4)).holds(CapabilityPredicate::TensorGraph));
    assert!(!capability::declared_predicates(None).holds(CapabilityPredicate::TensorGraph));
    assert!(
        plugin::tables()
            .model_encode
            .is_some()
            .expect("an admitted presence tag")
    );
    assert!(
        plugin::tables()
            .tensor_graph
            .is_some()
            .expect("an admitted presence tag")
    );
}

/// A declaration wider than the tables is refused: a capability with no path behind it.
#[test]
fn registration_refuses_a_capability_without_its_group() {
    let tables = plugin::tables();
    let widened =
        capability::declared_predicates(Some(&M4)).with(CapabilityPredicate::StateBinding);
    let refusal = AdapterRegistry::new()
        .register(&PluginDeclaration::new(&tables, widened, &[]))
        .expect_err("refused");
    assert_eq!(refusal.code(), RefusalCode::CAPABILITY_WITHOUT_GROUP);
}

/// A null function in an offered group is refused, and the declared layout is this build's.
#[test]
fn registration_refuses_a_missing_function_and_admits_the_layout() {
    let mut tables = plugin::tables();
    tables.admit().expect("the declared layout is this build's");
    if let Some(memory) = tables.memory.as_mut().expect("valid tables") {
        memory.copy_to_host = None;
    }
    let refusal = AdapterRegistry::new()
        .register(&hosting::declaration_for(&tables, Some(&M4)))
        .expect_err("refused");
    assert_eq!(refusal.code(), RefusalCode::CAPABILITY_WITHOUT_FUNCTION);
}

/// No refusal answers `Unsupported` or `Ok`, over every variant.
#[test]
fn no_refusal_answers_unsupported_or_success() {
    let shapes = AppleRefusal::all_shapes();
    assert!(shapes.len() > 25);
    for refusal in shapes {
        assert_ne!(refusal.status(), Status::UNSUPPORTED, "{refusal}");
        assert_ne!(refusal.status(), Status::OK, "{refusal}");
    }
    assert_eq!(
        AppleRefusal::OutOfDeviceMemory {
            charged: 2,
            free: 1
        }
        .status(),
        Status::BUSY
    );
    assert_eq!(
        AppleRefusal::Device(crate::error::MetalError::Execution(String::new())).status(),
        Status::DEVICE_LOST
    );
}

fn base_identity() -> BackendSubmitIdentity {
    BackendSubmitIdentity {
        struct_size: std::mem::size_of::<BackendSubmitIdentity>(),
        submission_intent: 7,
        snapshot_hash: ContentHashRepr {
            digest: [1; 32],
            schema_name: [2; 32],
            schema_version: 3,
            schema_name_len: 4,
        },
        attempt: OperationAttemptKeyRepr {
            operation_kind: 5,
            sequence: 6,
            incarnation: 7,
            recovery_domain: 8,
            portable_identity: ContentHashRepr {
                digest: [9; 32],
                schema_name: [10; 32],
                schema_version: 11,
                schema_name_len: 12,
            },
        },
        state_read_lease_ids: SliceRepr::empty(),
        security: SecurityEnvelope {
            security_context: 13,
            tenant: 14,
        },
    }
}

/// The owned submission key means what the ABI's `same_submission` means, field by field.
#[test]
fn the_submission_key_agrees_with_same_submission() {
    let base = base_identity();
    let mutations: [fn(&mut BackendSubmitIdentity); 15] = [
        |identity| identity.submission_intent += 1,
        |identity| identity.snapshot_hash.digest[0] ^= 1,
        |identity| identity.snapshot_hash.schema_name[0] ^= 1,
        |identity| identity.snapshot_hash.schema_version += 1,
        |identity| identity.snapshot_hash.schema_name_len += 1,
        |identity| identity.attempt.operation_kind += 1,
        |identity| identity.attempt.sequence += 1,
        |identity| identity.attempt.incarnation += 1,
        |identity| identity.attempt.recovery_domain += 1,
        |identity| identity.attempt.portable_identity.digest[31] ^= 1,
        |identity| identity.attempt.portable_identity.schema_name[31] ^= 1,
        |identity| identity.attempt.portable_identity.schema_version += 1,
        |identity| identity.attempt.portable_identity.schema_name_len += 1,
        |identity| identity.security.security_context += 1,
        |identity| identity.security.tenant += 1,
    ];
    for (index, mutate) in mutations.iter().enumerate() {
        let mut changed = base;
        mutate(&mut changed);
        assert!(!base.same_submission(&changed), "mutation {index}");
        assert_ne!(
            AppleSubmissionKey::of(&base),
            AppleSubmissionKey::of(&changed),
            "mutation {index}"
        );
    }
    let leases = [1_u64, 2];
    let mut relocated = base;
    relocated.state_read_lease_ids = SliceRepr::of(&leases);
    assert!(base.same_submission(&relocated));
    assert_eq!(
        AppleSubmissionKey::of(&base),
        AppleSubmissionKey::of(&relocated)
    );
}

fn figures() -> MetalPlacementFigures {
    MetalPlacementFigures {
        working_set: Some(M4.recommended_working_set_bytes),
        allocated: 3 << 20,
        page: Some(16_384),
        kernel_reserve: Some(4_000 * 16_384),
    }
}

/// **The report is the device's figures, placed where ADR-0039 says**: one tier, free the working
/// set less what the device counts as allocated, the page as granule and alignment, the kernel's
/// free target as headroom, no pool — and the host admits it.
///
/// **Mutation.** Report a second tier, free that ignores the allocated count, or a granule other
/// than the page: this fails.
#[test]
fn the_report_is_the_devices_figures() {
    let report = placement::report(&figures()).expect("a report");
    assert_eq!(report.admit(), Ok(()));
    assert_eq!(report.tier_count, PlacementCapabilitiesRepr::ONE_TIER);
    assert_eq!((report.host_free, report.host_total), (0, 0));
    assert_eq!(report.device_total, M4.recommended_working_set_bytes);
    assert_eq!(
        report.device_free,
        M4.recommended_working_set_bytes - (3 << 20)
    );
    assert_eq!(
        (report.allocation_granule, report.alignment),
        (16_384, 16_384)
    );
    assert_eq!(report.driver_headroom, 4_000 * 16_384);
    assert_eq!(
        report.driver_headroom % report.allocation_granule,
        0,
        "the headroom is whole pages, in bytes"
    );
    // ABI 19: the Metal engine's block and prompt pass, a whole number of blocks.
    assert_eq!(report.block_positions, 16);
    assert_eq!(report.prefill_chunk_positions, 512);
    report.admit().expect("the report admits itself");
    let row = placement::cache_encodings();
    row.admit().expect("the row admits itself");
    row.admit_beside(&report).expect("pairs beside a pool");
    assert_eq!(row.pairs, 1 | (1 << 8), "fp16/fp16 and fp8-e4m3/fp8-e4m3");
    // What is held is what drops: one more mebibyte allocated is one less free.
    let more = MetalPlacementFigures {
        allocated: 4 << 20,
        ..figures()
    };
    assert_eq!(
        report.device_free - placement::report(&more).expect("a report").device_free,
        1 << 20
    );
    // Allocated past the working set leaves nothing free, never a wrapped figure.
    let full = MetalPlacementFigures {
        allocated: u64::MAX,
        ..figures()
    };
    assert_eq!(full.free(), 0);
    assert_eq!(placement::charged(1, 16_384), 16_384);
    assert_eq!(placement::charged(16_385, 16_384), 32_768);
}

/// **`alloc` refuses what the device cannot serve, with the report's arithmetic**: nothing, more
/// than one buffer may hold, or more whole pages than the working set has free — and serves
/// exactly what is free.
///
/// **Mutation.** Let `alloc` ignore the working set, or charge bytes rather than pages: this fails.
#[test]
fn an_allocation_past_the_working_set_is_refused_in_pages() {
    let tight = MetalPlacementFigures {
        allocated: M4.recommended_working_set_bytes - 3 * 16_384,
        ..figures()
    };
    let admit =
        |bytes| placement::admit_allocation(bytes, M4.max_buffer_bytes, &tight, tight.free());
    assert_eq!(admit(3 * 16_384), Ok(3 * 16_384));
    assert_eq!(
        admit(2 * 16_384 + 1),
        Ok(2 * 16_384 + 1),
        "three pages, which are free"
    );
    assert_eq!(
        admit(3 * 16_384 + 1),
        Err(AppleRefusal::OutOfDeviceMemory {
            charged: 4 * 16_384,
            free: 3 * 16_384
        })
    );
    assert_eq!(admit(0), Err(AppleRefusal::EmptyAllocation));
    // Larger than the working set, though under the buffer maximum: a request the device can
    // never serve is `INVALID`, not a full device (`BUSY`).
    let refused = placement::admit_allocation(
        M4.recommended_working_set_bytes + 1,
        u64::MAX,
        &figures(),
        figures().free(),
    )
    .expect_err("above the working set");
    assert!(
        matches!(refused, AppleRefusal::AllocationTooLarge { maximum, .. }
        if maximum == M4.recommended_working_set_bytes)
    );
    assert_eq!(refused.status(), Status::INVALID);
    // Free past a page boundary: the bytes fit, the pages they are charged in do not.
    let ragged = MetalPlacementFigures {
        allocated: M4.recommended_working_set_bytes - (3 * 16_384 + 100),
        ..figures()
    };
    assert!(matches!(
        placement::admit_allocation(3 * 16_384 + 1, M4.max_buffer_bytes, &ragged, ragged.free()),
        Err(AppleRefusal::OutOfDeviceMemory { .. })
    ));
    assert!(matches!(
        placement::admit_allocation(
            M4.max_buffer_bytes + 1,
            M4.max_buffer_bytes,
            &figures(),
            figures().free(),
        ),
        Err(AppleRefusal::AllocationTooLarge { .. })
    ));
}

/// **What the system did not say is refused by name, not defaulted.**
#[test]
fn a_figure_the_system_did_not_give_is_refused() {
    let base = figures();
    for (case, figures) in [
        (
            "no working set",
            MetalPlacementFigures {
                working_set: None,
                ..base
            },
        ),
        (
            "a zero working set",
            MetalPlacementFigures {
                working_set: Some(0),
                ..base
            },
        ),
        ("no page", MetalPlacementFigures { page: None, ..base }),
        (
            "a page that is not a power of two",
            MetalPlacementFigures {
                page: Some(12_000),
                ..base
            },
        ),
        (
            "no reserve",
            MetalPlacementFigures {
                kernel_reserve: None,
                ..base
            },
        ),
        (
            "a zero reserve",
            MetalPlacementFigures {
                kernel_reserve: Some(0),
                ..base
            },
        ),
    ] {
        assert!(
            matches!(
                placement::report(&figures),
                Err(AppleRefusal::PlacementUnanswered(_))
            ),
            "{case}"
        );
    }
}

/// The page counters of the M4 at a moment of file-cache fill (the shape of the 2026-10-08
/// refusal: the free list at the kernel's target, most of memory clean file cache).
const CACHE_FULL: placement::OsPageCounts = placement::OsPageCounts {
    free: 4_081,
    pageable_external: 600_000,
    purgeable: 0,
    purgeable_wired: 0,
    free_target: 4_000,
};

/// The six resident tables' page charge on the M4 (`apple-terminal-slot-reclamation-m4-20261008`).
const CONTROL_CHARGE: u64 = 6_045_696;

/// **The control room counts what the kernel reclaims without compressing**: with the free list
/// at the kernel's target and 600,000 file-backed pages, the free-pages-only rule left 81 pages and
/// refused the 369-page control charge; the reclaimable room is the free pages plus every pageable
/// file-backed page plus the unwired purgeable pages, less the target.
///
/// **Mutation.** Drop the file-backed term (the old rule), drop the conservative wired-purgeable
/// deduction, or forget the free target: an exact figure fails.
#[test]
fn file_cache_is_room_for_the_controls() {
    let page = 16_384;
    let room = placement::reclaimable_room(&CACHE_FULL, page).expect("a room");
    assert_eq!(room, (4_081 + 600_000 - 4_000) * page);
    assert!(room >= CONTROL_CHARGE, "the controls are admitted");
    let free_only = (CACHE_FULL.free - CACHE_FULL.free_target) * page;
    assert!(free_only < CONTROL_CHARGE, "the old rule refused here");
    // Unwired volatile purgeable pages count; the kernel's separate wired-purgeable count is
    // deducted conservatively.
    let purgeable = placement::OsPageCounts {
        purgeable: 500,
        purgeable_wired: 120,
        ..CACHE_FULL
    };
    assert_eq!(
        placement::reclaimable_room(&purgeable, page).expect("a room") - room,
        380 * page
    );
    // The M4 reading at a refused Begin of 2026-10-09 under a foreign 10 GB compile: the free
    // list below its target and file cache at the kernel's preferred floor
    // (`vm.vm_page_filecache_min` 204,880). That floor is not subtracted: the file pages remain
    // reclaimable without compressing anything.
    let pressed = placement::OsPageCounts {
        free: 1_043,
        pageable_external: 204_913,
        purgeable: 1_806,
        purgeable_wired: 0,
        free_target: 4_000,
    };
    assert_eq!(
        placement::reclaimable_room(&pressed, page).expect("a room"),
        203_762 * page
    );
    // No file cache and an empty free list: a true refusal, retryable as `BUSY`.
    let empty = placement::OsPageCounts {
        free: 4_300,
        pageable_external: 0,
        purgeable: 68,
        purgeable_wired: 0,
        free_target: 4_000,
    };
    assert_eq!(
        placement::reclaimable_room(&empty, page).expect("a room"),
        368 * page
    );
    assert!(368 * page < CONTROL_CHARGE, "one page short of the charge");
}

/// **Counters that disagree saturate, counters past sixty-four bits are refused**: more wired
/// purgeable pages than purgeable ones and less than the free target each give no room rather
/// than a wrapped one; a sum or a byte figure past `u64`, or a page that is not a power of two,
/// is `PlacementUnanswered`.
///
/// **Mutation.** Use wrapping or unchecked subtraction, or saturate the overflowing sum to
/// `u64::MAX`: this fails.
#[test]
fn the_control_room_saturates_and_refuses_overflow() {
    let page = 16_384;
    let nothing = placement::OsPageCounts {
        free: 3_989,
        pageable_external: 10,
        purgeable: 5,
        purgeable_wired: 9,
        free_target: 4_000,
    };
    assert_eq!(placement::reclaimable_room(&nothing, page), Ok(0));
    let exact = placement::OsPageCounts {
        free: 3_991,
        ..nothing
    };
    assert_eq!(placement::reclaimable_room(&exact, page), Ok(page));
    let unanswered = |counts: &placement::OsPageCounts, page| {
        matches!(
            placement::reclaimable_room(counts, page),
            Err(AppleRefusal::PlacementUnanswered(_))
        )
    };
    let summed = placement::OsPageCounts {
        free: u64::MAX - 9,
        ..nothing
    };
    assert!(unanswered(&summed, page), "free plus file cache");
    let purged = placement::OsPageCounts {
        free: u64::MAX - 10,
        purgeable: 1,
        purgeable_wired: 0,
        ..nothing
    };
    assert!(unanswered(&purged, page), "free plus purgeable");
    let bytes = placement::OsPageCounts {
        free: u64::MAX / page + 3_991,
        ..nothing
    };
    assert!(unanswered(&bytes, page), "pages times the page");
    assert!(unanswered(&CACHE_FULL, 12_000), "a page not a power of two");
    assert!(unanswered(&CACHE_FULL, 0), "no page");
    let largest = placement::OsPageCounts {
        free: u64::MAX / page + 3_990,
        ..nothing
    };
    assert_eq!(
        placement::reclaimable_room(&largest, page),
        Ok((u64::MAX / page) * page)
    );
}

/// **The `unsafe` is where the crate says it is** (TF-P02-074's invariant): every block is in
/// `ffi.rs` — the Metal messages and the callee half of the plugin ABI — and the two other unsafe
/// items are contracts in `device.rs`: `MetalDispatch::unchecked`, whose single test caller in
/// `device_tests.rs` is one `SAFETY:`-commented block, and `MetalBatch::detach` (ABI 67, a batch
/// committed without a wait), whose body forwards its contract to `ffi.rs` in one block and whose
/// callers here are one block in `graph_engine.rs`, the enqueued graph call, and one in `hybrid.rs`, the
/// replay a verify leaves on the device. Every block in `ffi.rs` carries a `SAFETY:` comment. The walk
/// reads the files of `src` itself; the engines' own folders detach their chained rounds and follows.
///
/// **Mutation.** Add an `unsafe` block in any other file, a second one in `device_tests.rs`,
/// `graph_engine.rs`, `hybrid.rs` or `device.rs`, or one without its `SAFETY:` comment in `ffi.rs`: this fails.
#[test]
fn unsafe_lives_in_ffi_and_one_contract() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut ffi_seen = false;
    for entry in fs::read_dir(&source).expect("the source directory") {
        let path = entry.expect("an entry").path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("rs") {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .expect("a name")
            .to_owned();
        let text = fs::read_to_string(&path).expect("readable");
        let code: Vec<&str> = text
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect();
        let count = |needle: &str| code.iter().filter(|line| line.contains(needle)).count();
        let blocks = count(concat!("unsafe", " {")) + count(concat!("unsafe", " impl"));
        let allowances = count(concat!("allow(", "unsafe_code)"));
        match name.as_str() {
            "ffi.rs" => {
                ffi_seen = true;
                assert!(
                    text.matches("SAFETY:").count() >= blocks,
                    "ffi.rs: a block without its SAFETY comment"
                );
            }
            "device.rs" => {
                assert_eq!(blocks, 1, "device.rs: the detach forwarding its contract");
                assert_eq!(allowances, 2, "device.rs: the two `unsafe fn` contracts");
            }
            "graph_engine.rs" => {
                assert_eq!(blocks, 1, "graph_engine.rs: the one call of the detach");
                assert_eq!(allowances, 1);
            }
            "hybrid.rs" => {
                assert_eq!(blocks, 1, "hybrid.rs: the replay left on the device");
                assert_eq!(allowances, 1);
            }
            "device_tests.rs" => {
                assert_eq!(blocks, 1, "device_tests.rs: the one call of the contract");
                assert_eq!(allowances, 1);
            }
            _ => {
                assert_eq!(blocks, 0, "{name} holds unsafe code");
                assert_eq!(allowances, 0, "{name} allows unsafe code");
            }
        }
    }
    assert!(ffi_seen, "the walk did not read ffi.rs");
}

/// **The two envelope rules, as values**: one security context per process at `open_device`, and
/// every model call held to its record's context and tenant. Their call sites are held by
/// `model_device_tests::another_context_or_tenant_cannot_reach_a_load` on the device.
///
/// **Mutation.** Compare only the context in `same_envelope`, or let `admit_single_context` pass a
/// second context: this fails.
#[test]
fn the_envelope_rules_refuse_another_context_and_another_tenant() {
    use crate::executor::AppleBackend;
    use tenta_device::plugin::repr::ModelLoadContextRepr;
    let owner = SecurityEnvelope {
        security_context: 11,
        tenant: 23,
    };
    let carrying = |security_context, tenant| ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: SecurityEnvelope {
            security_context,
            tenant,
        },
        device_incarnation: 1,
        source_operation: tenta_device::plugin::repr::SourceOperationContext {
            struct_size: 0,
            revision: 0,
            reserved: 0,
            endpoint_id: 0,
            parent_incarnation: 0,
            row_id: 0,
            row_incarnation: 0,
            transport_incarnation: 0,
            operation_nonce: 0,
        },
    };
    assert!(AppleBackend::same_envelope(owner, &carrying(11, 23)).is_ok());
    for (context, tenant) in [(12, 23), (11, 24)] {
        assert_eq!(
            AppleBackend::same_envelope(owner, &carrying(context, tenant))
                .map_err(|refusal| refusal.status()),
            Err(Status::DENIED)
        );
    }
    assert!(AppleBackend::admit_single_context([owner].into_iter(), owner).is_ok());
    assert!(
        AppleBackend::admit_single_context(std::iter::empty(), owner).is_ok(),
        "the first device"
    );
    let other = SecurityEnvelope {
        security_context: 12,
        tenant: 23,
    };
    assert_eq!(
        AppleBackend::admit_single_context([owner].into_iter(), other)
            .map_err(|refusal| refusal.status()),
        Err(Status::DENIED)
    );
}

/// One of the two closed Qwen3.5 shapes, as the placement words receive it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qwen35_shape(
    layers: u64,
    hidden: u64,
    feed_forward: u64,
    query_heads: u64,
    kv_heads: u64,
    value_heads: u64,
) -> tenta_device::plugin::repr::ModelShapeRepr {
    tenta_device::plugin::repr::ModelShapeRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::ModelShapeRepr>(),
        layers,
        hidden,
        feed_forward,
        query_heads,
        kv_heads,
        head_dim: 256,
        kv_elements: kv_heads * 256,
        rotary_dim: 64,
        rope_base_bits: 10_000_000.0_f32.to_bits(),
        epsilon_bits: 1e-6_f32.to_bits(),
        context: 262_144,
        vocabulary: 248_320,
        recurrence_present: 1,
        recurrence_reserved: 0,
        gdp: [0; 4],
        recurrence_state: 128,
        recurrence_key_heads: 16,
        recurrence_value_heads: value_heads,
        recurrence_conv_kernel: 4,
        recurrence_full_attention_interval: 4,
        moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
        stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
        kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
        suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
    }
}

/// **A recurrent shape's placement answers are the hybrid engine's own figures, to the byte**
/// (TF-P02-077 review M-3): a pool block caches the attention layers alone (6 of the 0.8B's 24, 8 of
/// the 4B's 32), and one seat of 1024 positions in passes of 512 at the M4's 16 KiB page is the 4B's
/// non-KV prediction excludes the independently counted cache half-buffers from the complete
/// 4B list (275 988 480 bytes / 93 allocations) and 0.8B list (128 483 328 bytes / 77), the two
/// persistent pick buffers (a page each) among them. Beside the cut's list the working set prices
/// the seat's verify checkpoint, which the engine makes at the seat's first verify: per recurrent
/// layer a copy of its state (half precision) and window, 32 rows of the convolution channels and two
/// gate rows of a page each (0.8B: 18 layers of 524,288 + 81,920 + 786,432 + 32,768 bytes; 4B: 24 of
/// 1,048,576 + 98,304 + 1,048,576 + 32,768). And the pass's kept scratch at its widest (the memory contract's C1.3): the
/// last normed rows and the logits at 128 answers (a batched step of the pass bound; 128 x 248,320 x 4 = 127,139,840 bytes
/// of logits) instead of one, the half copy of the widest product input and the post-norm rows at the 512-row pass (0.8B:
/// +507,904 + 126,140,416 + 3,670,016 + 2,097,152 bytes; 4B: +1,294,336 + 126,140,416 + 9,437,184 + 5,242,880; two
/// allocations more). And what a prompt pass cut by its layers keeps (ABI 80): two spares of the pass's residual rows
/// (0.8B: 2 x 2,097,152 bytes; 4B: 2 x 5,242,880) and one record of the recurrent state its segments walk (a state and a
/// window a recurrent layer, 0.8B: 18 of 524,288 + 81,920; 4B: 24 of 1,048,576 + 98,304).
///
/// **Mutation.** Cache every layer of a recurrent shape, drop a pass buffer, size the state by
/// the key heads, or leave the checkpoint out: a figure moves and this fails.
#[test]
fn the_recurrent_placement_figures_are_the_hybrid_engines_own() {
    use tenta_device::plugin::repr::KvBlockBytesRepr as Kv;
    // the split attention's partials at their kept bound and a page for each of the six placeholders (the capture, the
    // W8A8 scratch's three roles, the image map and rows): seven allocations more, so a decode step makes none
    const KEPT_PER_PASS: u64 = (4 << 20) + 6 * 16_384;
    for (name, shape, cache_layers, half, bytes, allocations, (verify, cut)) in [
        (
            "0.8B",
            qwen35_shape(24, 1_024, 3_584, 8, 2, 16),
            6,
            16_384,
            119_046_144 + 507_904 + 126_140_416 + 3_670_016 + 2_097_152 + KEPT_PER_PASS,
            77 + 2 + 7,
            (18 * 1_425_408, 2 * 2_097_152 + 18 * (524_288 + 81_920)),
        ),
        (
            "4B",
            qwen35_shape(32, 2_560, 9_216, 16, 4, 32),
            8,
            32_768,
            250_822_656 + 1_294_336 + 126_140_416 + 9_437_184 + 5_242_880 + KEPT_PER_PASS,
            93 + 2 + 7,
            (24 * 2_228_224, 2 * 5_242_880 + 24 * (1_048_576 + 98_304)),
        ),
    ] {
        let blocks = placement::kv_block_bytes(&shape, Kv::ENCODING_FP16, Kv::ENCODING_FP16)
            .expect("a pool block");
        assert_eq!(blocks.cache_layers, cache_layers, "{name}: cached layers");
        assert_eq!(blocks.key_bytes_per_block, half, "{name}: keys");
        assert_eq!(blocks.value_bytes_per_block, half, "{name}: values");
        assert_eq!(blocks.block_positions, placement::METAL_BLOCK_POSITIONS);
        let working = placement::working_set(
            crate::placement::PoolMode::Seats,
            &shape,
            1,
            1_024,
            512,
            16_384,
        )
        .expect("a working set");
        let non_kv = bytes - 2 * cache_layers * half * 64 + verify + cut;
        // `budgeted` is what the buffers take on the device in whole pages, `bytes` what they hold
        assert!(
            working.bytes <= working.budgeted,
            "{name}: the bytes within the pages"
        );
        // the one seat's verify checkpoint is five buffers a recurrent layer (its state and window again, the
        // convolution rows and the two gates), each an allocation; a cut pass keeps two spares and a state and a window a
        // recurrent layer
        let recurrent_layers = shape.layers - cache_layers;
        assert_eq!(
            working.allocations,
            allocations - 2 * cache_layers + 5 * recurrent_layers + 2 + 2 * recurrent_layers,
            "{name}: non-KV allocations"
        );
        assert_eq!(working.budgeted, non_kv, "{name}: budgeted");
    }
    let mut no_interval = qwen35_shape(24, 1_024, 3_584, 8, 2, 16);
    no_interval.recurrence_full_attention_interval = 0;
    assert!(
        placement::kv_block_bytes(&no_interval, Kv::ENCODING_FP16, Kv::ENCODING_FP16).is_err(),
        "a recurrence with no attention interval has no cached layer to count"
    );
}

/// **What a streamed load's fit reads as the free memory before its arena** (`free_without`), row by row.
///
/// **Mutation.** Answer the report plus the arena (`baseline.saturating_sub(backed + promised) + placed`): the
/// saturated row answers the arena, 742 MB more than the host read.
#[test]
fn the_free_figure_before_an_arena_is_the_baseline_less_the_other_holdings() {
    use crate::placement::free_without;
    let gib = 1_u64 << 30;
    // nothing saturated: the report plus the arena
    assert_eq!(free_without(100 * gib, 10 * gib, gib, 4 * gib), 93 * gib);
    assert_eq!(
        free_without(100 * gib, 10 * gib, gib, 4 * gib),
        (100 - 11 + 4) * gib
    );
    // the case that broke: holdings past the baseline once the arena stands (the report reads nothing)
    let (baseline, others, arena) = (99_731_783_680_u64, 95_973_687_296_u64, 4_500_914_176_u64);
    assert_eq!(baseline.saturating_sub(others + arena), 0);
    assert_eq!(
        free_without(baseline, others + arena, 0, arena),
        baseline - others
    );
    // a streamed load placed nothing whole: the report itself
    assert_eq!(free_without(100 * gib, 10 * gib, gib, 0), 89 * gib);
    // another model's arena stands and stays counted
    assert_eq!(
        free_without(100 * gib, (20 + 4) * gib, 0, 4 * gib),
        80 * gib
    );
    // promises stand
    assert_eq!(free_without(100 * gib, 4 * gib, 3 * gib, 4 * gib), 97 * gib);
    // holdings past the baseline even without the arena: nothing
    assert_eq!(free_without(10 * gib, 16 * gib, gib, 4 * gib), 0);
}

#[test]
fn encoder_destinations_refuse_aliases_and_invalid_ranges_before_writes() {
    use tenta_device::plugin::repr::MutSliceRepr;

    let mut values = [13.25_f32; 8];
    let pointer = values.as_mut_ptr();
    let descriptor = |ptr, len| MutSliceRepr { ptr, len };
    let mut entered = false;
    for rows in [
        vec![descriptor(pointer, 4), descriptor(pointer, 2)],
        vec![
            descriptor(pointer, 4),
            descriptor(pointer.wrapping_add(3), 2),
        ],
        vec![descriptor(std::ptr::null_mut(), 1)],
        vec![descriptor(pointer.cast::<u8>().wrapping_add(1).cast(), 1)],
        vec![descriptor(pointer, usize::MAX)],
        vec![descriptor((usize::MAX - 3) as *mut f32, 2)],
    ] {
        assert!(crate::ffi::with_out_rows(&rows, |_| entered = true).is_none());
        assert!(!entered);
        assert_eq!(values, [13.25; 8]);
    }
    let rows = [
        descriptor(pointer, 4),
        descriptor(pointer.wrapping_add(4), 4),
    ];
    crate::ffi::with_out_rows(&rows, |destinations| {
        destinations[0].fill(1.0);
        destinations[1].fill(2.0);
    })
    .expect("adjacent destinations are disjoint");
    assert_eq!(values, [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]);
}
