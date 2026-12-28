// =============================================================================
// File: placement_capabilities_tests.rs
// Description: ADR-0039's witnesses at the host: every refusal of the three placement reports, the
//              requests the host refuses before a backend is reached, the fence an inadmissible
//              report leaves, and check 24's classifier.
// Example: cargo test -p tenta-device --features fixture placement_capabilities_tests
// =============================================================================

use super::conformance::{
    self, CheckOutcome, ConformanceCheck, ConformanceWorld,
    placement_capabilities_follow_declaration,
};
use super::error::{PluginRefusal, RefusalCode};
use super::fixture::{self, Behaviour};
use super::groups::GroupFunction;
use super::hosting::{BackendAdapter, InProcessAdapter};
use super::repr::{DeviceHandle, KvBlockBytesRepr, PlacementCapabilitiesRepr, WorkingSetRepr};
use super::status::Status;

/// A report every rule admits: two tiers, a two-mebibyte granule over a four-kibibyte alignment,
/// half a gibibyte of headroom, sixteen positions a block.
fn admissible() -> PlacementCapabilitiesRepr {
    PlacementCapabilitiesRepr {
        struct_size: std::mem::size_of::<PlacementCapabilitiesRepr>(),
        tier_count: PlacementCapabilitiesRepr::TWO_TIERS,
        reserved: 0,
        device_free: 30 << 30,
        device_total: 32 << 30,
        host_free: 60 << 30,
        host_total: 64 << 30,
        allocation_granule: 2 << 20,
        alignment: 4096,
        driver_headroom: 512 << 20,
        block_positions: 16,
        prefill_chunk_positions: 256,
    }
}

/// **Every rule of the placement report, one broken at a time** (ADR-0039). A zero granule,
/// alignment or headroom is refused, not defaulted (the disposition's point 3); so is a tier that
/// has more free than it has, and one tier that carries host figures.
///
/// **Mutation.** Delete any clause of `PlacementCapabilitiesRepr::admit`: its row fails.
#[test]
fn a_placement_report_is_refused_for_every_figure_it_cannot_have() {
    assert_eq!(admissible().admit(), Ok(()));
    let unified = PlacementCapabilitiesRepr {
        tier_count: PlacementCapabilitiesRepr::ONE_TIER,
        host_free: 0,
        host_total: 0,
        ..admissible()
    };
    assert_eq!(unified.admit(), Ok(()), "a unified device reports one tier");
    let refused = PluginRefusal::MalformedBuffer {
        function: GroupFunction::GetPlacementCapabilities,
    };
    let base = admissible();
    for (case, report) in [
        (
            "a wrong size",
            PlacementCapabilitiesRepr {
                struct_size: 72,
                ..base
            },
        ),
        (
            "no tier",
            PlacementCapabilitiesRepr {
                tier_count: 0,
                ..base
            },
        ),
        (
            "three tiers",
            PlacementCapabilitiesRepr {
                tier_count: 3,
                ..base
            },
        ),
        (
            "a reserved word",
            PlacementCapabilitiesRepr {
                reserved: 1,
                ..base
            },
        ),
        (
            "one tier with a host free figure",
            PlacementCapabilitiesRepr {
                host_free: 1,
                ..unified
            },
        ),
        (
            "one tier with a host total",
            PlacementCapabilitiesRepr {
                host_total: 1,
                ..unified
            },
        ),
        (
            "two tiers and no host memory",
            PlacementCapabilitiesRepr {
                host_total: 0,
                host_free: 0,
                ..base
            },
        ),
        (
            "more host free than host",
            PlacementCapabilitiesRepr {
                host_free: base.host_total + 1,
                ..base
            },
        ),
        (
            "a device with no memory",
            PlacementCapabilitiesRepr {
                device_total: 0,
                device_free: 0,
                ..base
            },
        ),
        (
            "more device free than device",
            PlacementCapabilitiesRepr {
                device_free: base.device_total + 1,
                ..base
            },
        ),
        (
            "a zero granule",
            PlacementCapabilitiesRepr {
                allocation_granule: 0,
                ..base
            },
        ),
        (
            "a zero alignment",
            PlacementCapabilitiesRepr {
                alignment: 0,
                ..base
            },
        ),
        (
            "an alignment that is not a power of two",
            PlacementCapabilitiesRepr {
                alignment: 3 * 1024,
                allocation_granule: 3 << 20,
                ..base
            },
        ),
        (
            "a granule the alignment does not divide",
            PlacementCapabilitiesRepr {
                allocation_granule: (2 << 20) + 2048,
                ..base
            },
        ),
        (
            "a zero headroom",
            PlacementCapabilitiesRepr {
                driver_headroom: 0,
                ..base
            },
        ),
        (
            "a headroom larger than the device",
            PlacementCapabilitiesRepr {
                driver_headroom: base.device_total + 1,
                ..base
            },
        ),
    ] {
        assert_eq!(report.admit(), Err(refused.clone()), "{case}");
    }
    // **A device that cuts no key and value pool says so with a zero** (slice S6, ADR-0039's
    // amendment): `tenta-backend-cpu` has no pool, and a positive block would be the block of a
    // pool nobody cuts. It is the device report's alone — a block-cost report of no positions is
    // still refused (`a_block_cost_report_answers_the_pair_it_was_asked_for`).
    assert_eq!(
        PlacementCapabilitiesRepr {
            block_positions: 0,
            prefill_chunk_positions: 0,
            ..unified
        }
        .admit(),
        Ok(()),
        "a device with no pool reports a block of no positions"
    );
    assert_eq!(
        PlacementCapabilitiesRepr::UNWRITTEN.admit(),
        Err(refused),
        "the witness an out-parameter is armed with never admits"
    );
}

/// **A pool's reach is a bound a pool of one block passes, or none** (ABI 74): zero admits, a reach of one block over
/// the cache layers admits, a byte less is refused; `within_reach` cuts a pool to it and leaves one inside it whole.
///
/// **Mutation caught:** the reach left out of `admit`, or `within_reach` ignoring it.
#[test]
fn a_pool_reach_is_at_least_one_block_and_cuts_a_pool_past_it() {
    use KvBlockBytesRepr as Kv;
    let base = KvBlockBytesRepr {
        struct_size: std::mem::size_of::<KvBlockBytesRepr>(),
        key_encoding: Kv::ENCODING_FP16,
        value_encoding: Kv::ENCODING_FP16,
        block_positions: 16,
        cache_layers: 9,
        key_bytes_per_block: 16_384,
        value_bytes_per_block: 16_384,
        key_slack_bytes: 0,
        value_slack_bytes: 0,
        most_pool_bytes: 0,
    };
    let one_block = 9 * 2 * 16_384;
    assert_eq!(base.one_block_bytes(), one_block);
    let fp16 = Kv::ENCODING_FP16;
    assert_eq!(base.admit(fp16, fp16, 9), Ok(()));
    let at = |reach| Kv {
        most_pool_bytes: reach,
        ..base
    };
    assert_eq!(at(one_block).admit(fp16, fp16, 9), Ok(()));
    assert_eq!(
        at(one_block - 1).admit(fp16, fp16, 9),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetKvBlockBytes,
        })
    );
    assert_eq!(base.within_reach(u64::MAX), u64::MAX, "no reach, no cut");
    assert_eq!(
        at(10 * one_block).within_reach(26_000_000_000),
        10 * one_block
    );
    assert_eq!(at(10 * one_block).within_reach(one_block), one_block);
}

/// **A block-cost report answers what was asked, and costs something.**
///
/// **Mutation.** Drop the echo of either encoding, the layer bound, or any zero test: its row
/// fails.
#[test]
fn a_block_cost_report_answers_the_pair_it_was_asked_for() {
    use KvBlockBytesRepr as Kv;
    let base = KvBlockBytesRepr {
        struct_size: std::mem::size_of::<KvBlockBytesRepr>(),
        key_encoding: Kv::ENCODING_INT4,
        value_encoding: Kv::ENCODING_FP8_E4M3,
        block_positions: 16,
        cache_layers: 16,
        key_bytes_per_block: 9216,
        value_bytes_per_block: 16384,
        key_slack_bytes: 9216,
        value_slack_bytes: 16384,
        most_pool_bytes: 0,
    };
    assert_eq!(
        base.admit(Kv::ENCODING_INT4, Kv::ENCODING_FP8_E4M3, 64),
        Ok(())
    );
    let refused = Err(PluginRefusal::MalformedBuffer {
        function: GroupFunction::GetKvBlockBytes,
    });
    for (case, report, layers) in [
        (
            "a wrong size",
            Kv {
                struct_size: 8,
                ..base
            },
            64,
        ),
        (
            "another key encoding",
            Kv {
                key_encoding: Kv::ENCODING_FP16,
                ..base
            },
            64,
        ),
        (
            "another value encoding",
            Kv {
                value_encoding: Kv::ENCODING_FP16,
                ..base
            },
            64,
        ),
        (
            "a block of no positions",
            Kv {
                block_positions: 0,
                ..base
            },
            64,
        ),
        (
            "no cache layer",
            Kv {
                cache_layers: 0,
                ..base
            },
            64,
        ),
        ("more cache layers than the shape has", base, 15),
        (
            "a free key block",
            Kv {
                key_bytes_per_block: 0,
                ..base
            },
            64,
        ),
        (
            "a free value block",
            Kv {
                value_bytes_per_block: 0,
                ..base
            },
            64,
        ),
    ] {
        assert_eq!(
            report.admit(Kv::ENCODING_INT4, Kv::ENCODING_FP8_E4M3, layers),
            refused,
            "{case}"
        );
    }
    // Explicit tags (ADR-0013): three defined, and zero and the next value are not.
    for tag in [Kv::ENCODING_FP16, Kv::ENCODING_INT4, Kv::ENCODING_FP8_E4M3] {
        assert!(Kv::defines(tag));
    }
    assert!(!Kv::defines(0));
    assert!(!Kv::defines(4));
}

/// **A working set is some allocations, of at least their count in bytes.** What a budget is
/// charged for it may be more (the granule) or less (what an engine opens before its baseline), and
/// is held against the granule where the granule is known — the serving core's floor door.
///
/// **Mutation.** Drop either comparison: its row fails.
#[test]
fn a_working_set_report_is_refused_when_it_is_no_working_set() {
    let base = WorkingSetRepr {
        struct_size: std::mem::size_of::<WorkingSetRepr>(),
        allocations: 35,
        bytes: 512_950_272,
        budgeted: 513_802_240,
        host_resident_weight_bytes: 0,
        host_held_bytes: 0,
        ..WorkingSetRepr::UNWRITTEN
    };
    assert_eq!(base.admit(), Ok(()));
    assert_eq!(
        WorkingSetRepr {
            budgeted: 0,
            ..base
        }
        .admit(),
        Ok(())
    );
    let refused = Err(PluginRefusal::MalformedBuffer {
        function: GroupFunction::WorkingSetBytes,
    });
    for (case, report) in [
        (
            "a wrong size",
            WorkingSetRepr {
                struct_size: 16,
                ..base
            },
        ),
        (
            "no allocation",
            WorkingSetRepr {
                allocations: 0,
                ..base
            },
        ),
        (
            "fewer bytes than allocations",
            WorkingSetRepr { bytes: 34, ..base },
        ),
    ] {
        assert_eq!(report.admit(), refused, "{case}");
    }
}

/// An adapter over the conforming tables and a device it opened.
fn opened() -> (InProcessAdapter, DeviceHandle) {
    let world = ConformanceWorld::fixed();
    let mut adapter =
        InProcessAdapter::new(fixture::conforming_tables(), 1).expect("the tables are admitted");
    let backend = adapter.create(world.create_info(1)).expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    (adapter, device)
}

/// **The host refuses a malformed placement question before the backend is reached, and with no
/// effect** (ADR-0039, ADR-0012).
///
/// The plugin is told to answer every word `BUSY`: a question that reached it would come back as
/// the plugin's refusal, so a `MalformedBuffer` here is the host's, made first. None of them
/// fences, and the same questions asked well formed reach the plugin.
///
/// **Mutation.** Delete the tag check, the zero checks or the shape admission from the in-process
/// adapter: the row comes back `PLUGIN_REFUSED`, and fails.
#[test]
fn a_malformed_placement_question_is_refused_before_the_backend_is_reached() {
    use KvBlockBytesRepr as Kv;
    let _lock = fixture::behaviour_lock();
    let shape = conformance::conformance_shape();
    let mut odd = shape;
    odd.rotary_dim = odd.head_dim + 2;
    for function in [
        GroupFunction::GetKvBlockBytes,
        GroupFunction::WorkingSetBytes,
    ] {
        fixture::configure(Behaviour::refusing(function));
        let (mut adapter, device) = opened();
        let malformed = Err(PluginRefusal::MalformedBuffer { function });
        let asked: Vec<Result<(), PluginRefusal>> = if function == GroupFunction::GetKvBlockBytes {
            vec![
                adapter
                    .kv_block_bytes(device, &shape, 0, Kv::ENCODING_FP16)
                    .map(|_| ()),
                adapter
                    .kv_block_bytes(device, &shape, Kv::ENCODING_FP16, 0)
                    .map(|_| ()),
                adapter
                    .kv_block_bytes(device, &shape, 9, Kv::ENCODING_FP16)
                    .map(|_| ()),
                adapter
                    .kv_block_bytes(device, &odd, Kv::ENCODING_FP16, Kv::ENCODING_FP16)
                    .map(|_| ()),
            ]
        } else {
            vec![
                adapter.working_set(device, &shape, 0, 256, 256).map(|_| ()),
                adapter.working_set(device, &shape, 1, 0, 256).map(|_| ()),
                adapter.working_set(device, &shape, 1, 256, 0).map(|_| ()),
                adapter.working_set(device, &odd, 1, 256, 256).map(|_| ()),
            ]
        };
        for (index, answer) in asked.into_iter().enumerate() {
            assert_eq!(answer, malformed, "{function}, question {index}");
        }
        assert!(
            !adapter.terminally_fenced(),
            "{function}: a refused question fenced"
        );
        let reached = if function == GroupFunction::GetKvBlockBytes {
            adapter
                .kv_block_bytes(device, &shape, Kv::ENCODING_FP16, Kv::ENCODING_FP16)
                .map(|_| ())
        } else {
            adapter.working_set(device, &shape, 1, 256, 256).map(|_| ())
        };
        assert_eq!(
            reached,
            Err(PluginRefusal::PluginRefused {
                function,
                status: Status::BUSY
            }),
            "{function}: the well-formed question did not reach the plugin"
        );
    }
    // A device this adapter never opened is refused before the table is read.
    fixture::configure(Behaviour::conforming());
    let (mut adapter, device) = opened();
    let mut stranger = device;
    stranger.0.raw ^= 0x5a5a;
    assert_eq!(
        adapter.placement_capabilities(stranger),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetPlacementCapabilities
        })
    );
    fixture::configure(Behaviour::conforming());
}

/// **A zero granule is refused where the report enters, and the adapter is fenced** — the
/// descriptor rule ADR-0031 set for the identity report, applied to the disposition's point 3. So
/// is a report with more free than total. The conforming plugin's report is admitted and names the
/// fixture's own figures.
///
/// **Mutation.** Default a zero granule instead of refusing it, or skip the admission in the
/// in-process adapter: the first two rows answer `Ok`, and fail.
#[test]
fn an_inadmissible_placement_report_is_refused_and_fences() {
    let _lock = fixture::behaviour_lock();
    for behaviour in [
        Behaviour {
            placement_zero_granule: true,
            ..Behaviour::conforming()
        },
        Behaviour {
            placement_free_exceeds_total: true,
            ..Behaviour::conforming()
        },
    ] {
        fixture::configure(behaviour);
        let (mut adapter, device) = opened();
        assert_eq!(
            adapter.placement_capabilities(device),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetPlacementCapabilities
            }),
            "{behaviour:?}"
        );
        assert!(
            adapter.terminally_fenced(),
            "{behaviour:?} left the adapter serving"
        );
    }
    fixture::configure(Behaviour::conforming());
    let (mut adapter, device) = opened();
    let report = adapter.placement_capabilities(device).expect("admitted");
    assert_eq!(
        report.allocation_granule,
        fixture::FIXTURE_ALLOCATION_GRANULE
    );
    assert_eq!(report.driver_headroom, fixture::FIXTURE_DRIVER_HEADROOM);
    assert_eq!(report.device_total, fixture::FIXTURE_DEVICE_BYTES);
    assert!(!adapter.terminally_fenced());
}

/// **The fixture's working set is the figure its own ledger reports as `working`** — the property
/// ADR-0039 asks of every backend, held here on the plugin every host test runs against.
#[test]
fn the_fixture_predicts_the_working_set_its_ledger_reports() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let (mut adapter, device) = opened();
    let predicted = adapter
        .working_set(device, &conformance::conformance_shape(), 2, 4096, 256)
        .expect("a working set");
    assert_eq!(predicted.bytes, fixture::fixture_placement_ledger().working);
}

/// **Check 24's classifier, row by row.**
///
/// **Mutation.** Let the held-allocation comparison pass a report that counts nothing, accept a
/// fenced answer, or let an undefined tag through: its row fails.
#[test]
fn the_check_24_classifier_follows_the_declaration_and_the_ledger() {
    let report = Ok(admissible());
    let wholly_free = Ok(PlacementCapabilitiesRepr {
        device_free: admissible().device_total,
        host_free: admissible().host_total,
        ..admissible()
    });
    let answered: [Result<(), PluginRefusal>; 2] = [Ok(()), Ok(())];
    let refused_malformed = Err(PluginRefusal::MalformedBuffer {
        function: GroupFunction::GetKvBlockBytes,
    });
    let undeclared = Err(PluginRefusal::CapabilityWithoutFunction {
        group: super::groups::FunctionGroup::PlacementCapabilities,
        function: GroupFunction::GetPlacementCapabilities,
        capability: "placement-capabilities",
    });
    let invalid = Err(PluginRefusal::PluginRefused {
        function: GroupFunction::WorkingSetBytes,
        status: Status::INVALID,
    });
    let busy = Err(PluginRefusal::PluginRefused {
        function: GroupFunction::WorkingSetBytes,
        status: Status::BUSY,
    });
    let classify = placement_capabilities_follow_declaration;
    let holding = Ok(PlacementCapabilitiesRepr {
        device_free: admissible().device_free - (1 << 20),
        ..admissible()
    });
    let in_host = Ok(PlacementCapabilitiesRepr {
        host_free: admissible().host_free - (1 << 20),
        ..admissible()
    });
    for while_held in [&holding, &in_host] {
        assert_eq!(
            classify(
                true,
                &report,
                Some((1 << 20, while_held)),
                &answered,
                &refused_malformed,
                false
            ),
            CheckOutcome::Held,
            "the held bytes are counted, on either tier"
        );
    }
    // **The same report read twice is a report that ignores what the adapter holds**, however
    // much of either tier it says is in use (slice S5's review: a host tier other clients share is
    // never wholly free, so a level passed every two-tier backend).
    assert_eq!(
        classify(
            true,
            &report,
            Some((1 << 20, &report)),
            &answered,
            &refused_malformed,
            false
        ),
        CheckOutcome::Unrefused
    );
    assert_eq!(
        classify(
            true,
            &report,
            None,
            &[Ok(()), invalid.clone()],
            &refused_malformed,
            false
        ),
        CheckOutcome::Held,
        "a shape a backend does not run is refused INVALID, and that is an answer"
    );
    assert_eq!(
        classify(
            true,
            &report,
            Some((1 << 20, &wholly_free)),
            &answered,
            &refused_malformed,
            false
        ),
        CheckOutcome::Unrefused,
        "a report that counts none of what this adapter holds contradicts the backend's ledger"
    );
    assert_eq!(
        classify(true, &report, None, &answered, &Ok(()), false),
        CheckOutcome::Unrefused,
        "an undefined tag was answered"
    );
    assert_eq!(
        classify(true, &report, None, &answered, &refused_malformed, true),
        CheckOutcome::Violated(RefusalCode::WORKER_LOST)
    );
    assert_eq!(
        classify(
            true,
            &report,
            None,
            &[Ok(()), busy],
            &refused_malformed,
            false
        ),
        CheckOutcome::Violated(RefusalCode::PLUGIN_REFUSED)
    );
    assert_eq!(
        classify(
            false,
            &undeclared,
            None,
            &answered,
            &refused_malformed,
            false
        ),
        CheckOutcome::Held
    );
    assert_eq!(
        classify(false, &report, None, &answered, &refused_malformed, false),
        CheckOutcome::Unrefused
    );
    let malformed_report = Err(PluginRefusal::MalformedBuffer {
        function: GroupFunction::GetPlacementCapabilities,
    });
    assert_eq!(
        classify(
            true,
            &malformed_report,
            None,
            &answered,
            &refused_malformed,
            true
        ),
        CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER)
    );
    // Check 24 was last until ABI 15 appended check 25 after it (ADR-0040), ABI 17 check 26
    // (ADR-0043), ABI 18 check 27 (ADR-0045), ABI 20 check 28, ABI 21 check 29, ABI 22 check 30,
    // ABI 23 check 31, ABI 24 check 32, ABI 25 check 33, ABI 26 check 34, ABI 27 check 35 and
    // ABI 28 check 36, ABI 30 check 37, ABI 31 check 38, ABI 32 check 39, ABI 33 check 40, ABI 35 check 41, ABI 36 check 42 and
    // ABI 38 check 43, ABI 39 check 44, ABI 41 check 45, ABI 42 check 46, ABI 43 check 47, ABI 44 check 48, ABI 45 check 49, ABI 46 check 50, ABI 47 check 51, ABI 49 check 52, ABI 54 check 53, ABI 56 check 54, ABI 59 check 55, ABI 66 check 56, ABI 67 checks 57 and 58, ABI 70 check 59, ABI 72 checks 60 and 61, ABI 75 check 62, ABI 79 check 65, ABI 84 check 66, ABI 85 check 67, ABI 86 check 68, ABI 87 checks 69 and 70, ABI 88 check 71, ABI 89 check 72, ABI 91 check 73 and
    // ABI 93 check 75, ABI 95 check 76.
    assert_eq!(
        ConformanceCheck::ALL[ConformanceCheck::ALL.len() - 53],
        ConformanceCheck::PlacementCapabilitiesFollowDeclaration
    );
}

/// **ABI 19: every rule of the prompt pass and of the cache-encoding row, one broken at a time**
/// (ADR-0039 amendment of 2026-10-06).
///
/// **Mutation.** Delete any clause of the pass's admission or of `CacheEncodingRowRepr::admit`
/// or `admit_beside`: its row fails.
#[test]
fn the_prompt_pass_and_the_cache_row_refuse_every_figure_they_cannot_have() {
    use super::repr::CacheEncodingRowRepr as Row;
    let report = admissible();
    let placement = super::error::PluginRefusal::MalformedBuffer {
        function: super::groups::GroupFunction::GetPlacementCapabilities,
    };
    for (case, broken) in [
        (
            "a block with no pass",
            PlacementCapabilitiesRepr {
                prefill_chunk_positions: 0,
                ..report
            },
        ),
        (
            "a pass with no block",
            PlacementCapabilitiesRepr {
                block_positions: 0,
                ..report
            },
        ),
        (
            "a pass that is not whole blocks",
            PlacementCapabilitiesRepr {
                prefill_chunk_positions: 250,
                ..report
            },
        ),
    ] {
        assert_eq!(broken.admit(), Err(placement.clone()), "{case}");
    }
    let row = Row {
        struct_size: std::mem::size_of::<Row>(),
        pairs: 1,
        reserved: 0,
    };
    assert_eq!(row.admit_beside(&report), Ok(()));
    let malformed = super::error::PluginRefusal::MalformedBuffer {
        function: super::groups::GroupFunction::GetCacheEncodings,
    };
    let no_pool = PlacementCapabilitiesRepr {
        block_positions: 0,
        prefill_chunk_positions: 0,
        ..report
    };
    for (case, broken, beside) in [
        (
            "a wrong size",
            Row {
                struct_size: 16,
                ..row
            },
            report,
        ),
        ("a set reserved word", Row { reserved: 1, ..row }, report),
        (
            "a bit past the nine pairs",
            Row {
                pairs: 1 | (1 << 9),
                ..row
            },
            report,
        ),
        ("no pair for a pool", Row { pairs: 0, ..row }, report),
        ("a pair for no pool", row, no_pool),
    ] {
        assert_eq!(
            broken.admit_beside(&beside),
            Err(malformed.clone()),
            "{case}"
        );
    }
    assert_eq!(Row { pairs: 0, ..row }.admit_beside(&no_pool), Ok(()));
    // The bit of each pair is `(key - 1) * 3 + (value - 1)` over the three tags.
    assert_eq!(Row::bit(1, 1), Some(1));
    assert_eq!(Row::bit(2, 1), Some(1 << 3));
    assert_eq!(Row::bit(2, 3), Some(1 << 5));
    assert_eq!(Row::bit(3, 3), Some(1 << 8));
    assert_eq!(Row::bit(0, 1), None);
    assert_eq!(Row::bit(1, 4), None);
}
