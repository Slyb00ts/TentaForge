// =============================================================================
// File: weight_streaming_tests.rs
// Description: ADR-0040's witnesses at the host: every refusal of the streaming window report and
//              of a load's weight tiers, one broken at a time, and what a malformed value is
//              refused as.
// Example: cargo test -p tenta-device --features fixture weight_streaming_tests
// =============================================================================

use super::error::PluginRefusal;
use super::groups::GroupFunction;
use super::repr::{StreamingWindowRepr, WeightTiersRepr};

fn a_window() -> StreamingWindowRepr {
    StreamingWindowRepr {
        struct_size: std::mem::size_of::<StreamingWindowRepr>(),
        slots: 2,
        unit_bytes: 300 << 20,
        window_bytes: 600 << 20,
        units: 64,
        resident_bytes: 1_758_105_600,
    }
}

/// **Every rule of the window report, one broken at a time** (ADR-0040): the slot count asked, a
/// slot of some bytes, a window at least its slots, and at least one unit and no more than the
/// shape's layers.
///
/// **Mutation.** Delete any clause of `StreamingWindowRepr::admit`: its row fails.
#[test]
fn a_window_report_is_refused_for_every_figure_it_cannot_have() {
    assert_eq!(a_window().admit(2, 64), Ok(()));
    let refused = Err(PluginRefusal::MalformedBuffer {
        function: GroupFunction::StreamingWindowBytes,
    });
    let base = a_window();
    for (case, report, slots, layers) in [
        (
            "a wrong size",
            StreamingWindowRepr {
                struct_size: 32,
                ..base
            },
            2,
            64,
        ),
        ("another slot count", base, 3, 64),
        (
            "a slot of nothing",
            StreamingWindowRepr {
                unit_bytes: 0,
                ..base
            },
            2,
            64,
        ),
        (
            "a window smaller than its slots",
            StreamingWindowRepr {
                window_bytes: (600 << 20) - 1,
                ..base
            },
            2,
            64,
        ),
        (
            "a window past sixty-four bits",
            StreamingWindowRepr {
                unit_bytes: u64::MAX,
                window_bytes: u64::MAX,
                ..base
            },
            2,
            64,
        ),
        ("no unit", StreamingWindowRepr { units: 0, ..base }, 2, 64),
        ("more units than layers", base, 2, 63),
    ] {
        assert_eq!(report.admit(slots, layers), refused, "{case}");
    }
}

/// **Every rule of a load's tiers, one broken at a time** (ADR-0040): the size, the reserved word,
/// a directory's bounds and its zero tail; a disk tier needs a directory and some host room; no
/// disk tier has no directory; the directory is absolute, UTF-8 and free of NUL. The constructor
/// holds a value to the same rule.
///
/// **Mutation.** Delete any clause of `WeightTiersRepr::admit`: its row fails.
#[test]
fn weight_tiers_are_refused_for_every_value_they_cannot_have() {
    let good = WeightTiersRepr::with_disk(8 << 30, 1 << 40, "/srv/spill").expect("tiers");
    assert_eq!(good.admit(), Ok(()));
    assert_eq!(good.spill_dir(), Ok(Some("/srv/spill")));
    let host_only = WeightTiersRepr::host_only(8 << 30);
    assert_eq!(host_only.admit(), Ok(()));
    assert_eq!(host_only.spill_dir(), Ok(None));
    let refused = Err(PluginRefusal::MalformedBuffer {
        function: GroupFunction::SetWeightTiers,
    });
    let with_path = |path: &[u8]| {
        let mut tiers = good;
        tiers.spill_dir = [0; WeightTiersRepr::SPILL_DIR_CAPACITY];
        tiers.spill_dir[..path.len()].copy_from_slice(path);
        tiers.spill_dir_len = path.len() as u32;
        tiers
    };
    let mut trailing = good;
    trailing.spill_dir[WeightTiersRepr::SPILL_DIR_CAPACITY - 1] = b'x';
    let mut past = good;
    past.spill_dir_len = WeightTiersRepr::SPILL_DIR_CAPACITY as u32 + 1;
    for (case, tiers) in [
        (
            "a wrong size",
            WeightTiersRepr {
                struct_size: 1048,
                ..good
            },
        ),
        (
            "a nonzero reserved word",
            WeightTiersRepr {
                reserved: 1,
                ..good
            },
        ),
        ("a length past the array", past),
        ("bytes past the length", trailing),
        ("a disk tier with no directory", with_path(b"")),
        (
            "a disk tier with no host room",
            WeightTiersRepr {
                host_bytes: 0,
                ..good
            },
        ),
        (
            "a directory with no disk tier",
            WeightTiersRepr {
                disk_bytes: 0,
                ..good
            },
        ),
        ("a relative directory", with_path(b"spill")),
        ("a directory that is not UTF-8", with_path(b"/spill/\xff")),
        ("a directory holding a NUL", with_path(b"/spill\0/x")),
    ] {
        assert_eq!(tiers.admit(), refused, "{case}");
    }
    assert_eq!(
        WeightTiersRepr::with_disk(1, 1, "relative").map(|_| ()),
        refused
    );
    assert_eq!(
        WeightTiersRepr::with_disk(1, 1, &"/x".repeat(600)).map(|_| ()),
        refused,
        "a directory longer than the array is refused, not truncated"
    );
}

static TIER_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A tiers word that takes whatever it is handed and counts the calls: what a backend that forgot
/// the rule would be.
extern "C" fn counted_set_weight_tiers(
    _load: super::repr::ModelLoadHandle,
    _context: *const super::repr::ModelLoadContextRepr,
    _tiers: *const WeightTiersRepr,
) -> super::status::Status {
    TIER_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    super::status::Status::OK
}

/// **The host refuses tiers after a write, and a second time, before the backend is reached**
/// (ADR-0040): against a plugin that would take them, the refusal is the host's own `INVALID` and
/// the plugin is called once — for the first tiers of a load nothing was written to.
///
/// **Mutation.** Drop the write's closing of the tiers, or the closed check: the plugin is called
/// again and a row answers `Ok`.
#[test]
fn the_host_refuses_late_tiers_before_the_backend_is_reached() {
    use super::conformance::ConformanceWorld;
    use super::fixture::{self, Behaviour};
    use super::hosting::{BackendAdapter, InProcessAdapter, TrustedModelTransport};
    use super::repr::ModelLoadContextRepr;
    use super::status::Status;
    use std::sync::atomic::Ordering;
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    TIER_CALLS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.weight_streaming.table.set_weight_tiers = Some(counted_set_weight_tiers);
    let mut adapter = InProcessAdapter::new(tables, 1).expect("admitted");
    let world = ConformanceWorld::fixed();
    let backend = adapter.create(world.create_info(1)).expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: world.security,
        device_incarnation: device.generation(),
        source_operation: crate::plugin::repr::SourceOperationContext {
            struct_size: std::mem::size_of::<crate::plugin::repr::SourceOperationContext>() as u64,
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
    let begin = |adapter: &mut InProcessAdapter| {
        let mut raw_begin_reply_0 = None;
        let manifest = fixture::canonical_fixture_manifest();
        let result = adapter.begin_model_load(
            device,
            &context,
            &manifest,
            fixture::canonical_fixture_hash(&manifest),
            &fixture::canonical_fixture_snapshot(),
            &fixture::canonical_fixture_policy(),
            &mut raw_begin_reply_0,
        );
        (result, raw_begin_reply_0)
    };
    let tiers = WeightTiersRepr::host_only(1 << 30);
    let late = Err(PluginRefusal::PluginRefused {
        function: GroupFunction::SetWeightTiers,
        status: Status::INVALID,
    });
    let (first_result, _first_original_reply) = begin(&mut adapter);
    let first = first_result.expect("began");
    assert_eq!(
        adapter.set_weight_tiers(first.load, &context, &tiers),
        Ok(())
    );
    assert_eq!(adapter.set_weight_tiers(first.load, &context, &tiers), late);
    let (second_result, _second_original_reply) = begin(&mut adapter);
    let second = second_result.expect("began");
    let payload = fixture::canonical_fixture_payload();
    adapter
        .write_model_chunk(
            second.load,
            &context,
            0,
            0,
            &payload,
            fixture::canonical_fixture_chunk_hash(&payload),
        )
        .expect("written");
    assert_eq!(
        adapter.set_weight_tiers(second.load, &context, &tiers),
        late
    );
    assert_eq!(TIER_CALLS.load(Ordering::SeqCst), 1);
    // A load nobody began is refused as a malformed handle, and reaches nothing either.
    assert_eq!(
        adapter.set_weight_tiers(super::repr::ModelLoadHandle::NULL, &context, &tiers),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::SetWeightTiers
        })
    );
    assert_eq!(TIER_CALLS.load(Ordering::SeqCst), 1);
    fixture::configure(Behaviour::conforming());
}

/// **The placement ledger is held to the byte with its disk share** (ADR-0040 §4, restored to the
/// strictness every ledger had before ABI 15): the weights in host memory are exactly the arena
/// less the card's part less the bytes a disk tier streams — one byte either way in either figure
/// is refused, a disk share past the rest of the arena is refused rather than saturated, and a
/// ledger with no disk share is held to the rule it always was.
///
/// **Mutation.** Loosen the rule back to "at most the rest", drop the disk share from it, or
/// saturate the subtraction: a row is admitted.
#[test]
fn the_ledger_is_held_to_the_byte_with_its_disk_share() {
    use super::fixture::{fixture_placement_ledger, fixture_placement_ledger_streaming};
    let refused = Err(PluginRefusal::MalformedBuffer {
        function: GroupFunction::GetPlacementLedger,
    });
    let resident = fixture_placement_ledger();
    assert_eq!(resident.admit(0), Ok(()));
    let streaming = fixture_placement_ledger_streaming(4);
    assert_eq!(
        (
            streaming.weights,
            streaming.weights_on_card,
            streaming.weights_in_host
        ),
        (8, 0, 4)
    );
    assert_eq!(streaming.admit(4), Ok(()));
    let bent = |edit: fn(&mut super::repr::PlacementLedgerRepr)| {
        let mut ledger = streaming;
        edit(&mut ledger);
        ledger
    };
    // Every byte of the arena on disk and none in either memory: the whole arena is the most a
    // disk can hold, and a byte past it is no share, however the ledger's host part reads zero.
    let all_on_disk = fixture_placement_ledger_streaming(8);
    assert_eq!(
        (all_on_disk.weights_on_card, all_on_disk.weights_in_host),
        (0, 0)
    );
    assert_eq!(all_on_disk.admit(8), Ok(()));
    for (case, ledger, on_disk) in [
        ("a disk share past the whole arena", all_on_disk, 9),
        ("a resident ledger with a disk share", resident, 1),
        ("a streaming ledger with none", streaming, 0),
        ("a disk share under-reported", streaming, 3),
        ("a disk share over-reported", streaming, 5),
        ("a disk share past the rest of the arena", streaming, 9),
        ("a disk share of every byte", streaming, u64::MAX),
        (
            "host weights over-reported",
            bent(|l| l.weights_in_host += 1),
            4,
        ),
        (
            "host weights under-reported",
            bent(|l| l.weights_in_host -= 1),
            4,
        ),
        (
            "the disk share counted as host memory",
            bent(|l| l.weights_in_host += 4),
            4,
        ),
    ] {
        assert_eq!(ledger.admit(on_disk), refused, "{case}");
    }
}

/// **A disk share is a report of a size, admitted against the load's ceiling by the host** (ADR-0040
/// §4): a wrong size is refused on its own, and a share past the ceiling — zero for a load no disk
/// tier was set on — is refused by the one rule both hosting modes call.
///
/// **Mutation.** Drop the size check, or compare the share with the ceiling the wrong way round:
/// a row fails.
#[test]
fn a_disk_share_is_held_to_its_size_and_its_load_s_ceiling() {
    use super::hosting::admit_weights_on_disk;
    use super::repr::WeightsOnDiskRepr;
    let function = GroupFunction::GetWeightsOnDisk;
    let refused = Err(PluginRefusal::MalformedBuffer { function });
    let share = |weights_on_disk| WeightsOnDiskRepr {
        struct_size: std::mem::size_of::<WeightsOnDiskRepr>(),
        weights_on_disk,
    };
    assert_eq!(admit_weights_on_disk(&share(0), 0, function), Ok(()));
    assert_eq!(admit_weights_on_disk(&share(7), 7, function), Ok(()));
    assert_eq!(admit_weights_on_disk(&share(1), 0, function), refused);
    assert_eq!(admit_weights_on_disk(&share(8), 7, function), refused);
    assert_eq!(
        admit_weights_on_disk(&WeightsOnDiskRepr::UNWRITTEN, u64::MAX, function),
        refused
    );
}

/// **The manifest a window is asked about is refused before any backend is reached** (ADR-0040):
/// none, one past the 64 MiB a load's manifest may be, and a content address that is not canonical.
///
/// **Mutation.** Drop any clause of `admit_window_manifest`: its row is admitted.
#[test]
fn a_window_asked_about_no_manifest_is_refused_by_the_host() {
    use super::hosting::admit_window_manifest;
    let manifest = super::fixture::canonical_fixture_manifest();
    let address = super::fixture::canonical_fixture_hash(&manifest);
    assert_eq!(admit_window_manifest(&manifest, address), Ok(()));
    let refused = Err(PluginRefusal::MalformedBuffer {
        function: GroupFunction::StreamingWindowBytes,
    });
    assert_eq!(admit_window_manifest(&[], address), refused, "no manifest");
    assert_eq!(
        admit_window_manifest(&vec![0; 64 * 1024 * 1024 + 1], address),
        refused,
        "a manifest past the cap"
    );
    let mut bent = address;
    bent.schema_name[super::repr::ContentHashRepr::SCHEMA_NAME_CAPACITY - 1] = b'x';
    assert_eq!(
        admit_window_manifest(&manifest, bent),
        refused,
        "an address that is not canonical"
    );
}
