// =============================================================================
// File: graph_tests.rs
// Description: The S6-AMD-2 controls of TF-P02-080 (group 21 on gfx1201): device-free checks of
//              the plan, the answered arena, the capability row and the refusals made before any
//              card is touched; and the on-card controls (ignored by the gate) through
//              GraphSession in this process and in a worker process — C2–C5, C8–C12, C14–C17,
//              C21, C24, C32, C33 and C35 of the S6 packet (the on-card half in graph_card_tests.rs).
// Example: cargo test -p tenta-backend-amd
//          --lib plugin::graph_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **The truth is the CPU reference** (`tenta_reference::onnx`, ADR-0002 tensor-graph amendment),
//! and the fixtures are the S3/S6 byte copies the reference and schedule crates pin in their
//! `MANIFEST.sha256`. An on-card control opens `/dev/kfd` and is `#[ignore]`d; each prints one line
//! per figure it checks, which is what the S6-AMD-2 evidence quotes.

use super::graph::{self, CardGraphError};
use crate::aql::FenceScope;
use crate::emitter::graph_program::{GRAPH_CODE_BYTES, GraphKernel};
use std::path::PathBuf;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    ExecutionManifest, OnnxGraphHead, OnnxGraphParseLimits, ProfileDescriptor,
    decode_onnx_graph_head, onnx_graph_body_hash,
};
use tenta_schedule::graph::{
    FusionSite, GPU_F32_REALIZATIONS, GraphProgram, StagingLayout, admit, dispatch_access,
    dispatch_order, fuse, program_host_staging_bytes,
};

// ---- fixtures ----------------------------------------------------------------------------------

pub(super) fn s3(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/reference/tests/fixtures/s3-onnx")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn profile() -> ProfileDescriptor {
    ProfileDescriptor {
        name: "onnx-graph".into(),
        version: 1,
        body_hash: onnx_graph_body_hash().expect("body"),
        schema_ref: ContentHash::new(
            SchemaId::new("onnx-schema-table", 1).expect("id"),
            tenta_device::plugin::conformance::onnx_graph_schema_table_digest(1)
                .expect("profile 1"),
        ),
    }
}

pub(super) fn decode(bytes: &[u8]) -> OnnxGraphHead {
    decode_onnx_graph_head(bytes, &profile(), &OnnxGraphParseLimits::FIXED)
        .expect("the fixtures parse")
        .0
}

/// The entries of a `TFS3PACK` file: label, head, weights.
pub(super) fn unpack(bytes: &[u8]) -> Vec<(String, Vec<u8>, Vec<Vec<u8>>)> {
    let mut at = 0_usize;
    let mut take = |n: usize| {
        let slice = bytes[at..at + n].to_vec();
        at += n;
        slice
    };
    assert_eq!(take(8), b"TFS3PACK");
    let count = u32::from_le_bytes(take(4).try_into().expect("u32"));
    (0..count)
        .map(|_| {
            let n = u16::from_le_bytes(take(2).try_into().expect("u16")) as usize;
            let label = String::from_utf8(take(n)).expect("label");
            let n = u64::from_le_bytes(take(8).try_into().expect("u64")) as usize;
            let head = take(n);
            let weights = u32::from_le_bytes(take(4).try_into().expect("u32"));
            let weights = (0..weights)
                .map(|_| {
                    let n = u64::from_le_bytes(take(8).try_into().expect("u64")) as usize;
                    take(n)
                })
                .collect();
            (label, head, weights)
        })
        .collect()
}

fn yunet_program() -> (OnnxGraphHead, GraphProgram) {
    let head = decode(&s3("heads/yunet.bin"));
    let program = admit(1, &head, &GPU_F32_REALIZATIONS, 1).expect("YuNet is all f32");
    (head, program)
}

fn weight_offsets(head: &OnnxGraphHead) -> Vec<u64> {
    let manifest = ExecutionManifest::decode(&head.manifest).expect("manifest");
    let mut offsets = vec![0; head.weight_count as usize];
    for binding in &head.bindings {
        offsets[(binding.value - head.input_count) as usize] =
            manifest.tensors[binding.tensor as usize].offset;
    }
    offsets
}

// ---- device-free -------------------------------------------------------------------------------

/// **C12's backend half and the kernel selection**: YuNet's fused plan is 71 dispatches — 26
/// pointwise Conv (all on the pointwise program, the wave product), 26 depthwise (the 20 depthwise layers and the six 1 → 1 score heads, whose group
/// is their one channel), the stem on the tiled direct walk of stride two, 4 MaxPool, 2 Add
/// with the F2 gather and 12 strided port copies — with F1 ×15, F2 ×2 and F3 ×12 (6 with a
/// Sigmoid), every barrier the shared `dispatch_order` derives (52) and the last dispatch, which
/// carries the completion signal.
///
/// **Mutation.** Select the direct program for every Conv, drop a barrier the shared function
/// derives, or leave the last packet without one: a figure below changes.
#[test]
fn yunet_plans_into_the_shared_fused_program_with_its_kernels_and_barriers() {
    // the kernel selection reads a test's switch (`graph::TiledProducts`)
    let _lock = crate::plugin::executor::plugin_lock();
    let (head, program) = yunet_program();
    let plan = graph::card_plan(&program, weight_offsets(&head), 1, true).expect("planned");
    assert_eq!(plan.dispatches(), 71);
    let mut counts = std::collections::BTreeMap::new();
    for kernel in plan.kernels() {
        *counts.entry(kernel).or_insert(0) += 1;
    }
    assert_eq!(
        counts.into_iter().collect::<Vec<_>>(),
        [
            // eight of the 1x1 Convs answer 204,800 elements or more and keep the wide wave
            (GraphKernel::ConvPointwise, 8),
            (GraphKernel::ConvDepthwise3, 26),
            (GraphKernel::MaxPool, 4),
            (GraphKernel::Add, 2),
            (GraphKernel::CopyStrided, 12),
            (GraphKernel::ConvDirectTileStrided, 1),
            (GraphKernel::ConvPointwiseNarrow, 18),
        ]
    );
    let sites = plan.sites();
    let f1 = sites
        .iter()
        .filter(|s| matches!(s, FusionSite::ConvRelu { .. }))
        .count();
    let f2 = sites
        .iter()
        .filter(|s| matches!(s, FusionSite::ResizeAdd { .. }))
        .count();
    let f3 = sites
        .iter()
        .filter(|s| matches!(s, FusionSite::TransposePort { .. }))
        .count();
    assert_eq!((f1, f2, f3), (15, 2, 12));
    let fused = fuse(&program, true).expect("fused");
    let layout = StagingLayout::of(&program).expect("layout");
    let derived: Vec<usize> =
        dispatch_order(&dispatch_access(&program, &layout, &fused).expect("access"))
            .into_iter()
            .map(|barrier| barrier.dispatch)
            .collect();
    assert_eq!(derived.len(), 52);
    let mut expected = derived.clone();
    if !expected.contains(&70) {
        expected.push(70);
    }
    assert_eq!(
        plan.barriers(),
        expected,
        "the shared barriers and the last packet"
    );
}

/// **The figures a YuNet load holds** (packet §8, erratum E6-1, PM decisions (1), (3), (4)): one
/// seat's arena is the fused program's own plan, 16,384,000 bytes (never the unfused 13,107,200);
/// the pinned staging is the host's figure, 5,472,256 bytes at one seat and twice that at two (a
/// staging pair and an argument block a seat); the geometry blocks are 4,544 bytes (twelve port copies of 256 bytes and the two F2
/// Adds with their Resize maps). Unfused (C32's build) the arena is plan v1's and the argument
/// block counts 106 dispatches.
#[test]
fn a_yunet_load_holds_the_fused_arena_and_the_hosts_staging_and_geometry() {
    let (head, program) = yunet_program();
    let one = graph::card_plan(&program, weight_offsets(&head), 1, true).expect("one seat");
    assert_eq!(one.arena(), 16_384_000);
    assert_eq!(one.seat_device_bytes(), 16_384_000 + 4_915_200 + 4_096);
    assert_eq!(one.staging_bytes(), 5_472_256);
    assert_eq!(
        Some(one.staging_bytes()),
        program_host_staging_bytes(&program, 1, true)
    );
    assert_eq!(one.geometry_bytes(), 12 * 256 + (256 + 320) + (256 + 640));
    let two = graph::card_plan(&program, weight_offsets(&head), 2, true).expect("two seats");
    assert_eq!(two.staging_bytes(), 2 * 5_472_256);
    let unfused = graph::card_plan(&program, weight_offsets(&head), 1, false).expect("unfused");
    assert_eq!(unfused.dispatches(), 106);
    assert_eq!(unfused.arena(), 13_107_200);
    assert_eq!(unfused.staging_bytes(), 5_472_256 - 16_384 + 20_480);
}

/// **A batch over several seats keeps every seat's own order** (the ADR-0045 note of 2026-11-30): the
/// seats' input copies first, then dispatch by dispatch a packet a seat; the barrier of a dispatch is
/// on its first seat's packet alone, so for every seat a barrier packet lies in the queue between its
/// packet of a dispatch the plan orders and its packet of the dispatch before, exactly as in its
/// batch alone, while no packet waits for another seat's packet of the same dispatch. One seat is
/// the plan's own list.
///
/// **Mutation.** The barrier on a dispatch's last seat instead of its first: the earlier seats'
/// packets of an ordered dispatch precede the barrier.
#[test]
fn a_batch_over_seats_keeps_each_seats_order() {
    use graph::BatchPlace;
    let (head, program) = yunet_program();
    let plan = graph::card_plan(&program, weight_offsets(&head), 4, true).expect("four seats");
    let steps = plan.dispatches();
    let planned = plan.barriers();
    assert!(planned.len() > 10 && planned.len() < steps);
    for seats in 1..=4_usize {
        let order = graph::batch_order(&plan, 0..steps, seats, 1, true);
        assert_eq!(order.len(), seats * (steps + 1));
        for (seat, place) in order[..seats].iter().enumerate() {
            assert_eq!(*place, BatchPlace::Copy { seat, port: 0 });
        }
        let at = |seat: usize, index: usize| seats + index * seats + seat;
        for index in 0..steps {
            for seat in 0..seats {
                let ordered = planned.contains(&index) || index == 0;
                assert_eq!(
                    order[at(seat, index)],
                    BatchPlace::Dispatch {
                        seat,
                        index,
                        barrier: seat == 0 && ordered,
                    },
                    "seats {seats} dispatch {index} seat {seat}"
                );
                if ordered && index > 0 {
                    // a barrier packet between this seat's packet of the dispatch before and this one
                    let between = &order[at(seat, index - 1) + 1..=at(seat, index)];
                    assert!(
                        between.iter().any(|place| matches!(
                            place,
                            BatchPlace::Dispatch { barrier: true, .. }
                        )),
                        "seats {seats} dispatch {index} seat {seat}"
                    );
                }
            }
        }
    }
    // as published, a packet that waits acquires for the packets beside it, which acquire nothing
    let order = graph::batch_order(&plan, 0..steps, 4, 1, true);
    let barrier = |place: &BatchPlace| matches!(place, BatchPlace::Dispatch { barrier: true, .. });
    let orders = graph::packet_orders(order.iter().map(barrier));
    let last = orders.len() - 1;
    for (position, (order, place)) in orders.iter().zip(&order).enumerate() {
        assert_eq!(
            order.waits,
            position == 0 || position == last || barrier(place)
        );
        let scope = match (position, order.waits) {
            (0, _) => FenceScope::System,
            (_, true) => FenceScope::Agent,
            (_, false) => FenceScope::None,
        };
        assert_eq!(order.acquire, scope, "packet {position}");
    }
    assert_eq!(orders[last].release, FenceScope::System);
    // a call is one batch only within half the queue's ring
    assert!(graph::call_fits_one_batch(4, steps + 1));
    assert!(graph::call_fits_one_batch(2, 32_768));
    assert!(!graph::call_fits_one_batch(2, 32_769));
    assert!(!graph::call_fits_one_batch(256, 257));
    assert!(!graph::call_fits_one_batch(usize::MAX, 2));
    // without the copies the first dispatch carries only the plan's barrier, and a part of the list
    // starts where it is asked to
    let part = graph::batch_order(&plan, 3..5, 2, 1, false);
    assert_eq!(
        part,
        [(0, 3), (1, 3), (0, 4), (1, 4)].map(|(seat, index)| BatchPlace::Dispatch {
            seat,
            index,
            barrier: seat == 0 && planned.contains(&index),
        })
    );
}

/// **The answered arena is the backend's whole per-seat cost** (PM decision (3), the ADR-0045 note
/// of 2026-10-13): one seat's granule-charged fused arena plus its share of what the begin charged
/// beside the arenas — the geometry buffer, and the card's graph executor (code buffer, the queue's
/// EOP and context-save areas) only for the load that finds the card without one (the ADR-0039
/// amendment of 2026-11-02) — a seat's buffer being its arena, its device copy of the request input
/// and that copy's argument page, so the host's `seats × answer` covers every device byte the begin
/// charged. At one seat it is the sum exactly; at two the share is rounded up to the granule.
#[test]
fn the_answered_arena_carries_the_per_load_device_bytes() {
    const G: u64 = 2 * 1024 * 1024;
    // A context-save area of 30 MiB (the R9700 reports its own; this is arithmetic).
    let cwsr = 30 * 1024 * 1024;
    let executor = G /* code, 1,069,056 B */ + G /* EOP */ + (30 * G / 2 + G);
    let geometry = G;
    assert_eq!(GRAPH_CODE_BYTES, 1_069_056);
    // YuNet's seat buffer: the arena, the input copy and one copy's tail page — 21,303,296 bytes,
    // 23,068,672 granule-charged (eleven granules).
    let seat = 16_384_000 + 4_915_200 + 4_096;
    assert_eq!(
        graph::answered_arena_for_a_test(seat, 4_544, cwsr, 1, true),
        Some(23_068_672 + geometry + executor)
    );
    assert_eq!(
        graph::answered_arena_for_a_test(seat, 4_544, cwsr, 2, true),
        Some(23_068_672 + ((geometry + executor) / 2).div_ceil(G) * G)
    );
    // A load that joins the card's executor answers its geometry and arena only.
    assert_eq!(
        graph::answered_arena_for_a_test(seat, 4_544, cwsr, 1, false),
        Some(23_068_672 + geometry)
    );
    // 36 MiB for this arithmetic's 30 MiB context save (32 MiB with its extra pages, granule-charged);
    // the R9700's own report charges 34 MiB.
    assert_eq!(executor, 36 * 1024 * 1024);
}

/// **The capability row** (packet §7): the `onnx-graph` v1 profile answers fixed code 0 (`f32`)
/// only, no registry code, schedule class 1; any other profile is not this row.
#[test]
fn the_graph_capability_row_is_f32_only() {
    let v1 = graph::profile_for_a_test(1).expect("version 1");
    let row = graph::capability(&v1).expect("the row");
    assert_eq!(row.supported_encodings, 1);
    assert_eq!(row.supported_schedule_classes, 1);
    assert!(
        row.supported_registry_encodings
            .iter()
            .all(|word| *word == 0)
    );
    assert!(graph::is_graph_profile(&row.profile));
    let mut other = row.profile;
    other.version = 2;
    assert!(!graph::is_graph_profile(&other));
    // Versions 2 (Concat, Mul and Slice), 3 (BatchNormalization, ConvTranspose,
    // GlobalAveragePool, HardSigmoid), 4 (AveragePool, Div, MatMul, Pow, ReduceMean, Softmax-11,
    // Sqrt, Squeeze, Sub, Unsqueeze), 5 (Softmax-13, Split) and 6 (the Supertonic-3 elementwise
    // operators and the wider Conv-11) and 7 (the structural operators) are rows of their own, with
    // their own schema tables, and so is 8 (the linear Resize); version 9 is not known.
    let v2 = graph::profile_for_a_test(2).expect("version 2");
    assert_ne!(v1, v2);
    let row = graph::capability(&v2).expect("the version 2 row");
    assert_eq!(row.profile, v2);
    assert_eq!(row.supported_encodings, 1);
    assert!(graph::is_graph_profile(&v2));
    let v3 = graph::profile_for_a_test(3).expect("version 3");
    assert!(v3 != v1 && v3 != v2);
    let row = graph::capability(&v3).expect("the version 3 row");
    assert_eq!(row.profile, v3);
    assert_eq!(row.supported_encodings, 1);
    assert!(graph::is_graph_profile(&v3));
    let v4 = graph::profile_for_a_test(4).expect("version 4");
    let v5 = graph::profile_for_a_test(5).expect("version 5");
    let v6 = graph::profile_for_a_test(6).expect("version 6");
    let v7 = graph::profile_for_a_test(7).expect("version 7");
    // version 8: the linear Resize (ADR-0045 amendment of 2026-12-01), loaded since this backend's kernel holds
    // the definition's bits
    let v8 = graph::profile_for_a_test(8).expect("version 8");
    for (version, row_profile) in [(4, v4), (5, v5), (6, v6), (7, v7), (8, v8)] {
        assert!([v1, v2, v3].iter().all(|other| *other != row_profile));
        let row = graph::capability(&row_profile).expect("the row");
        assert_eq!(row.profile, row_profile, "version {version}");
        assert_eq!(row.supported_encodings, 1);
        assert!(graph::is_graph_profile(&row_profile));
    }
    assert_ne!(v4, v5);
    assert!(v6 != v4 && v6 != v5);
    assert!(v7 != v6 && v7 != v5);
    assert_ne!(v8, v7);
    assert!(graph::profile_for_a_test(9).is_none());
    // a version's number over another version's table is no profile
    let mut nine = v8;
    nine.version = 9;
    assert!(!graph::is_graph_profile(&nine));
    assert!(graph::capability(&nine).is_err());
    let mut eight = v7;
    eight.version = 8;
    assert!(!graph::is_graph_profile(&eight));
    assert!(graph::capability(&eight).is_err());
    assert!(graph::capability(&other).is_err());
}

/// **C2's integer half and C7 at the backend, before any card**: on a backend with a test device
/// and no context, `begin_graph_load` refuses each of the eleven integer S3 cases `UNSUPPORTED`
/// (`DtypeNotRealized`), and every hostile S3 head with its golden status — Constant
/// (`NotExecutable`), dilations 2 and MaxPool pads reaching the kernel (`RecordNotAdmitted`,
/// `RecordValue`), a head past the work cap — and the card's context is never opened, so no device
/// memory was taken. h32, a head past the CPU's 1 GiB graph budget, is no refusal of AMD's plan since
/// the ADR-0047 amendment of 2026-12-01 (a card's graphs have no class cap: its room decides, at
/// the card), so it is left to the CPU's run of the goldens.
///
/// **Mutation.** Admit with the CPU's table: a head is admitted and the begin opens the card, which
/// this test sees.
#[test]
fn integer_and_hostile_heads_are_refused_before_the_card_is_touched() {
    use tenta_device::plugin::status::Status;
    const INTEGER: [&str; 11] = [
        "add06_int32_wraps",
        "add07_int64_wraps",
        "identity02_int64",
        "identity03_uint8",
        "reshape03_int32",
        "reshape04_uint8",
        "resize04_uint8",
        "resize05_int32",
        "resize06_int64",
        "transpose05_uint8",
        "transpose06_int64",
    ];
    let _lock = super::executor::plugin_lock();
    let mut backend = super::executor::AmdBackend::isolated();
    let security = tenta_device::plugin::repr::SecurityEnvelope {
        security_context: 11,
        tenant: 23,
    };
    let created = backend
        .create(&tenta_device::plugin::api::BackendCreateInfo {
            struct_size: std::mem::size_of::<tenta_device::plugin::api::BackendCreateInfo>(),
            abi_version: tenta_device::plugin::version::PLUGIN_ABI_VERSION,
            generation: 1,
            security,
        })
        .expect("created");
    let device = backend.opened_on_a_test_backend(created.0.raw, 1, security);
    for name in INTEGER {
        let refused = raw_begin(
            &mut backend,
            device,
            security,
            &s3(&format!("cases/{name}.head")),
        );
        assert!(
            matches!(
                refused,
                Err(CardGraphError::Admission(
                    tenta_schedule::graph::GraphRefusal::DtypeNotRealized { .. }
                ))
            ),
            "{name}: {refused:?}"
        );
        assert_eq!(refused.expect_err("refused").status(), Status::UNSUPPORTED);
    }
    let goldens = String::from_utf8(s3("s3-goldens.txt")).expect("utf8");
    let mut hostile = 0;
    for line in goldens.lines().filter(|l| l.starts_with("hostile ")) {
        let words: Vec<&str> = line.split_whitespace().collect();
        let (name, outcome) = (words[1], words[5]);
        if outcome == "Ok" || name == "h32_arena_past_budget" {
            continue;
        }
        let want = match outcome {
            "UNSUPPORTED" => Status::UNSUPPORTED,
            "INVALID" => Status::INVALID,
            other => panic!("{name}: {other}"),
        };
        let refused = raw_begin(
            &mut backend,
            device,
            security,
            &s3(&format!("hostile/{name}.head")),
        )
        .expect_err(name);
        assert_eq!(refused.status(), want, "{name}: {refused:?}");
        println!(
            "s6-amd-2 c7 {name} {:?} status={}",
            refused,
            refused.status().0
        );
        hostile += 1;
    }
    assert_eq!(hostile, 45);
    assert!(!backend.has_retained_context(), "no card was opened");
    assert_eq!(backend.graphs().charged(), 0);
}

/// `begin_graph_load` straight on a backend, with the head's own ports.
fn raw_begin(
    backend: &mut super::executor::AmdBackend,
    device: tenta_device::plugin::repr::DeviceHandle,
    security: tenta_device::plugin::repr::SecurityEnvelope,
    head_bytes: &[u8],
) -> Result<tenta_device::plugin::repr::GraphLoadAnswerRepr, CardGraphError> {
    with_graph_load(
        device,
        security,
        head_bytes,
        |context, identity, load, inputs, outputs| {
            graph::begin(
                backend, device, context, identity, head_bytes, load, inputs, outputs,
            )
        },
    )
}

/// The arguments of a `begin_graph_load` of `head_bytes` with the head's own ports, lent to
/// `body`: the load context, the artifact identity, the load and its ports.
fn with_graph_load<R>(
    device: tenta_device::plugin::repr::DeviceHandle,
    security: tenta_device::plugin::repr::SecurityEnvelope,
    head_bytes: &[u8],
    body: impl FnOnce(
        &tenta_device::plugin::repr::ModelLoadContextRepr,
        &tenta_device::plugin::repr::ContentHashRepr,
        &tenta_device::plugin::repr::GraphLoadRepr,
        &[tenta_device::plugin::repr::GraphPortRepr],
        &[tenta_device::plugin::repr::GraphPortRepr],
    ) -> R,
) -> R {
    use tenta_device::plugin::graph::{graph_signature_hash, graph_snapshot_hash};
    use tenta_device::plugin::repr::{
        ContentHashRepr, GraphLoadRepr, GraphPortRepr, ModelLoadContextRepr, SliceRepr,
        SourceOperationContext,
    };
    let head = decode(head_bytes);
    let port = |row: &tenta_execution_artifact::OnnxGraphPortRow| GraphPortRepr {
        struct_size: std::mem::size_of::<GraphPortRepr>(),
        role: row.role,
        pair: row.pair,
        dtype: row.dtype,
        rank: row.rank,
        min: row.min,
        max: row.max,
        symbol: row.symbol,
        value_dependent: row.value_dependent,
        reserved: 0,
    };
    let inputs: Vec<GraphPortRepr> = head.inputs.iter().map(port).collect();
    let outputs: Vec<GraphPortRepr> = head.outputs.iter().map(|(row, _)| port(row)).collect();
    let identity = ContentHashRepr::of(
        &tenta_execution_artifact::onnx_graph_identity(head_bytes).expect("identity"),
    )
    .expect("repr");
    let own = tenta_device::plugin::repr::ProfileRefRepr::new(
        "onnx-graph",
        1,
        ContentHashRepr::of(&onnx_graph_body_hash().expect("body")).expect("repr"),
        ContentHashRepr::of(&profile().schema_ref).expect("repr"),
    )
    .expect("profile");
    let signature = graph_signature_hash(&inputs, &outputs);
    let load = GraphLoadRepr {
        struct_size: std::mem::size_of::<GraphLoadRepr>(),
        source_artifact_hash: identity,
        source_artifact_length: head_bytes.len() as u64,
        profile: own,
        signature_hash: signature,
        snapshot_hash: graph_snapshot_hash(&identity, head_bytes.len() as u64, &own, &signature),
        seats: 1,
        max_requests: 1,
        weights_on_card_kind: tenta_device::plugin::repr::WorkspacePolicyRepr::WEIGHTS_FIT,
        reserved: 0,
        weights_on_card_value: 0,
        inputs: SliceRepr {
            ptr: inputs.as_ptr(),
            len: inputs.len(),
        },
        outputs: SliceRepr {
            ptr: outputs.as_ptr(),
            len: outputs.len(),
        },
    };
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security,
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
    body(&context, &identity, &load, &inputs, &outputs)
}

/// **A refused graph load names its rule in the device's refusal record** (ABI 42 group 39),
/// through the plugin's own tables, before any card is touched: an integer head the AMD graph
/// programs do not realise is refused `UNSUPPORTED` and leaves `unsupported-format` with the
/// admission's own words; the device answered `NONE` before it.
///
/// **Mutation.** Drop the `noted_graph` call from `begin_graph_load`: the record stays `NONE`.
#[test]
fn a_refused_graph_load_names_its_rule_in_the_refusal_record() {
    use tenta_device::plugin::repr::{ArtifactRepr, GraphLoadAnswerRepr, RefusalReasonRepr};
    use tenta_device::plugin::status::Status;
    let _lock = super::executor::plugin_lock();
    super::executor::reset();
    let security = tenta_device::plugin::repr::SecurityEnvelope {
        security_context: 11,
        tenant: 23,
    };
    let device = {
        let mut backend = super::executor::backend();
        let created = backend
            .create(&tenta_device::plugin::api::BackendCreateInfo {
                struct_size: std::mem::size_of::<tenta_device::plugin::api::BackendCreateInfo>(),
                abi_version: tenta_device::plugin::version::PLUGIN_ABI_VERSION,
                generation: 1,
                security,
            })
            .expect("created");
        backend.opened_on_a_test_backend(created.0.raw, 1, security)
    };
    let offered = super::tables::tables();
    let get_reason = offered
        .refusal_reason
        .table
        .get_refusal_reason
        .expect("the group's one word");
    let begin = offered
        .tensor_graph
        .table
        .begin_graph_load
        .expect("the graph group's begin");
    let ask = || {
        let mut record = RefusalReasonRepr::UNWRITTEN;
        assert_eq!(get_reason(device, &mut record), Status::OK);
        assert!(record.admit().is_ok(), "{:?}", record.admit());
        record
    };
    assert_eq!(ask().code, RefusalReasonRepr::NONE);

    let head = s3("cases/identity03_uint8.head");
    let status = with_graph_load(device, security, &head, |context, identity, load, _, _| {
        let artifact = ArtifactRepr {
            hash: *identity,
            bytes: head.as_ptr(),
            len: head.len() as u64,
        };
        let mut answer = std::mem::MaybeUninit::<GraphLoadAnswerRepr>::uninit();
        begin(device, context, &artifact, load, answer.as_mut_ptr())
    });
    assert_eq!(status, Status::UNSUPPORTED);
    let record = ask();
    assert_eq!(record.code, RefusalReasonRepr::UNSUPPORTED_FORMAT);
    let text = record.text().expect("UTF-8");
    assert!(text.contains("DtypeNotRealized"), "{text}");
    assert!(
        !super::executor::backend().has_retained_context(),
        "no card was opened"
    );
    super::executor::reset();
}

/// **The ABI's statuses of the graph refusals** (ADR-0045): `UNSUPPORTED` only for what a load
/// cannot run — never for a run's refusal, which is `INVALID`, `BUSY` or `DEVICE_LOST`.
#[test]
fn only_a_loads_refusals_cross_as_unsupported() {
    use tenta_device::plugin::status::Status;
    assert_eq!(
        CardGraphError::Unsupported("x").status(),
        Status::UNSUPPORTED
    );
    for run_refusal in [
        CardGraphError::Invalid("request"),
        CardGraphError::Busy("a run holds the load's argument block"),
        CardGraphError::Device("fenced".to_owned()),
    ] {
        assert_ne!(run_refusal.status(), Status::UNSUPPORTED, "{run_refusal:?}");
    }
}

// ---- the Conv lowering to a patch matrix and the tiled product (TF-P02-080, YOLOX) -------------

/// An ONNX file's admitted program and its weights' offsets, as a load plans it (one seat).
fn onnx_program(file: &[u8], bindings: &[(&str, u64)]) -> (GraphProgram, Vec<u64>) {
    use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};
    let bindings = bindings
        .iter()
        .map(|(name, extent)| ((*name).to_owned(), *extent))
        .collect();
    let mut construction =
        prepare_onnx_graph(file, bindings, &OnnxGraphAllowance::DEFAULT).expect("a graph");
    build_onnx_graph(&mut construction).expect("built");
    let artifact = construction.result().expect("an artifact");
    let profile = artifact.profile().clone();
    let (head, _) = decode_onnx_graph_head(artifact.head(), &profile, &OnnxGraphParseLimits::FIXED)
        .expect("a head");
    let program = admit(profile.version, &head, &GPU_F32_REALIZATIONS, 1).expect("admitted");
    (program, weight_offsets(&head))
}

/// A 2-D Conv node's attributes: a square kernel, symmetric padding, a stride and a group.
fn conv2d(kernel: i64, pad: i64, stride: i64, group: i64) -> Vec<Vec<u8>> {
    use super::graph_card_tests::onnx_writer::{int_attribute, ints_attribute};
    vec![
        ints_attribute("kernel_shape", &[kernel, kernel]),
        ints_attribute("pads", &[pad, pad, pad, pad]),
        ints_attribute("strides", &[stride, stride]),
        int_attribute("group", group),
    ]
}

fn page(bytes: u64) -> u64 {
    bytes.div_ceil(4_096) * 4_096
}

/// **A written graph of HardSwish blocks** (TF-P02-080, the PP-OCR detector's PP-LCNet pattern): `x`
/// `[1, 8, 16, 16]` through three branches, each an affine `(x + b) · s + a` (broadcast `[1, 8, 1, 1]` and
/// scalar operands), a HardSigmoid of it (`t`, `h`), then:
/// - `t · h`, then `· s2 + a2` (a chain tail, the Mul naming `t` first);
/// - `h · t` (a plain Mul, the HardSigmoid first);
/// - `t · h + t`: `t` has a third reader, so this HardSigmoid and its Mul stay their own dispatches.
///
/// The three results are summed into `y`. Folded, the first two branches lose two dispatches each.
pub(super) fn hardswish_graph() -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{float_attribute, floats, model, node, value_info};
    let values = |count: usize, salt: usize| -> Vec<f32> {
        (0..count)
            .map(|k| ((k * 13 + salt) % 29) as f32 / 9.0 - 1.5)
            .collect()
    };
    let hard = || {
        vec![
            float_attribute("alpha", 1.0 / 6.0),
            float_attribute("beta", 0.5),
        ]
    };
    let mut nodes = Vec::new();
    for (k, tail) in ["chain", "mul", "reader"].iter().enumerate() {
        let n = |s: &str| format!("{s}{k}");
        nodes.push(node("Add", &["x", &n("b")], &[&n("p")], &[]));
        nodes.push(node("Mul", &[&n("p"), &n("s")], &[&n("q")], &[]));
        nodes.push(node("Add", &[&n("q"), &n("a")], &[&n("t")], &[]));
        nodes.push(node("HardSigmoid", &[&n("t")], &[&n("h")], &hard()));
        match *tail {
            "chain" => {
                nodes.push(node("Mul", &[&n("t"), &n("h")], &[&n("u")], &[]));
                nodes.push(node("Mul", &[&n("u"), &n("s2")], &[&n("v")], &[]));
                nodes.push(node("Add", &[&n("v"), &n("a2")], &[&n("r")], &[]));
            }
            "mul" => nodes.push(node("Mul", &[&n("h"), &n("t")], &[&n("r")], &[])),
            _ => {
                nodes.push(node("Mul", &[&n("t"), &n("h")], &[&n("u")], &[]));
                nodes.push(node("Add", &[&n("u"), &n("t")], &[&n("r")], &[]));
            }
        }
    }
    nodes.push(node("Add", &["r0", "r1"], &["r01"], &[]));
    nodes.push(node("Add", &["r01", "r2"], &["y"], &[]));
    let mut initializers = Vec::new();
    for k in 0..3 {
        initializers.push(floats(&format!("b{k}"), &[1, 8, 1, 1], &values(8, 1 + k)));
        initializers.push(floats(&format!("s{k}"), &[1], &values(1, 4 + k)));
        initializers.push(floats(&format!("a{k}"), &[1], &values(1, 7 + k)));
        initializers.push(floats(&format!("s2{k}"), &[1], &values(1, 10 + k)));
        initializers.push(floats(&format!("a2{k}"), &[1], &values(1, 13 + k)));
    }
    model(
        &nodes,
        &initializers,
        &[value_info("x", &[1, 8, 16, 16])],
        &value_info("y", &[1, 8, 16, 16]),
    )
}

/// **A written graph of squeeze-excitation gates** (TF-P02-080, the PP-OCR detector's pattern): `x` `[1, 8, 16, 16]`
/// and a gate `[1, 8, 1, 1]` made by a chain of three elementwise steps over two `[1, 8, 1, 1]` inputs (`(g + b) · s + a`),
/// then its HardSigmoid, then `x` times the gate (broadcast) plus `x`. The gate's HardSigmoid rides the chain before it.
pub(super) fn gate_graph() -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{float_attribute, floats, model, node, value_info};
    let values = |count: usize, salt: usize| -> Vec<f32> {
        (0..count)
            .map(|k| ((k * 11 + salt) % 31) as f32 / 7.0 - 2.0)
            .collect()
    };
    model(
        &[
            node("Add", &["g", "b"], &["p"], &[]),
            node("Mul", &["p", "s"], &["q"], &[]),
            node("Add", &["q", "a"], &["t"], &[]),
            node(
                "HardSigmoid",
                &["t"],
                &["h"],
                &[float_attribute("alpha", 0.2), float_attribute("beta", 0.5)],
            ),
            node("Mul", &["x", "h"], &["u"], &[]),
            node("Add", &["u", "x"], &["y"], &[]),
        ],
        &[
            floats("b", &[1, 8, 1, 1], &values(8, 1)),
            floats("s", &[1], &values(1, 2)),
            floats("a", &[1], &values(1, 3)),
        ],
        &[
            value_info("x", &[1, 8, 16, 16]),
            value_info("g", &[1, 8, 1, 1]),
        ],
        &value_info("y", &[1, 8, 16, 16]),
    )
}

/// **A squeeze-excitation gate's HardSigmoid rides the chain of its producer**: in [`gate_graph`] the three
/// elementwise steps and the HardSigmoid are one chain (one dispatch fewer than with every HardSigmoid its own,
/// `graph::SeparateHardSigmoids`; the gate's Mul and Add are a chain of their own), and [`hardswish_graph`] leaves
/// no HardSigmoid its own dispatch; no pair of either plan is left unordered.
#[test]
fn a_gates_hardsigmoid_rides_the_chain_before_it() {
    let lock = crate::plugin::executor::plugin_lock();
    let (program, offsets) = onnx_program(&gate_graph(), &[]);
    let plan = graph::card_plan(&program, offsets.clone(), 1, true).expect("planned");
    let separate = {
        let _switch = graph::SeparateHardSigmoids::for_a_test(&lock);
        graph::card_plan(&program, offsets, 1, true).expect("planned")
    };
    println!(
        "gate plan kernels={:?} separate={:?}",
        plan.kernels(),
        separate.kernels()
    );
    assert_eq!(count_of(&plan, GraphKernel::Unary), 0);
    assert_eq!(count_of(&separate, GraphKernel::Unary), 1);
    assert_eq!(plan.dispatches(), separate.dispatches() - 1);
    assert_eq!(plan.unordered_hazards(&program), Vec::new());
    let (program, offsets) = onnx_program(&hardswish_graph(), &[]);
    let swish = graph::card_plan(&program, offsets, 1, true).expect("planned");
    assert_eq!(count_of(&swish, GraphKernel::Unary), 0);
}

/// **A HardSigmoid and its Mul ride the chain before them**: in [`hardswish_graph`] the first two branches
/// fold into the chain before them, and the third (a third reader of `t`, which stays stored) is a chain of
/// its own that reads `t` from memory (the HardSigmoid, the Mul and the Add): four chains in all with the
/// sum; the plan with the fold held off (`graph::ChainedHardSwish`) has every HardSigmoid as its own Unary
/// dispatch; no pair of either plan is left unordered.
#[test]
fn a_hardswish_rides_the_chain_before_it() {
    let lock = crate::plugin::executor::plugin_lock();
    let (program, offsets) = onnx_program(&hardswish_graph(), &[]);
    let plan = graph::card_plan(&program, offsets.clone(), 1, true).expect("planned");
    let chained = {
        let _switch = graph::ChainedHardSwish::for_a_test(&lock);
        graph::card_plan(&program, offsets, 1, true).expect("planned")
    };
    println!(
        "hardswish plan kernels={:?} chained={:?}",
        plan.kernels(),
        chained.kernels()
    );
    assert_eq!(count_of(&chained, GraphKernel::Unary), 3);
    assert_eq!(count_of(&plan, GraphKernel::Unary), 0);
    assert_eq!(plan.kernels(), [GraphKernel::Chain; 4]);
    assert_eq!(plan.unordered_hazards(&program), Vec::new());
    assert_eq!(chained.unordered_hazards(&program), Vec::new());
}

/// **A written graph of 3x3 Convs the tiled direct walks take** (TF-P02-080, TF-P02-104): `x`
/// `[1, 6, 24, 24]` into two 6 → 8 Convs of group one and stride one (54 patch rows each, under the
/// lowering's 64: the direct program's without the walk): `a` with a bias, its padding on every side and
/// its SiLU (`σ · x`), `b` without a bias and with uneven padding (`[1, 0, 1, 2]`). Each feeds an 8 → 8
/// Conv of stride two (72 patch rows: the lowering's without the walk), `c` with a bias and `d` with its
/// SiLU (`x · σ`); their sum is `y` `[1, 8, 12, 12]`.
pub(super) fn direct_tile_graph() -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{floats, ints_attribute, model, node, value_info};
    let values = |count: u64, salt: u64| -> Vec<f32> {
        (0..count)
            .map(|k| ((k * 7 + salt) % 23) as f32 / 11.0 - 1.0)
            .collect()
    };
    let uneven = vec![
        ints_attribute("kernel_shape", &[3, 3]),
        ints_attribute("pads", &[1, 0, 1, 2]),
        ints_attribute("strides", &[1, 1]),
    ];
    model(
        &[
            node("Conv", &["x", "wa", "ba"], &["a"], &conv2d(3, 1, 1, 1)),
            node("Sigmoid", &["a"], &["sa"], &[]),
            node("Mul", &["sa", "a"], &["a2"], &[]),
            node("Conv", &["x", "wb"], &["b"], &uneven),
            node("Conv", &["a2", "wc", "bc"], &["c"], &conv2d(3, 1, 2, 1)),
            node("Conv", &["b", "wd"], &["d"], &conv2d(3, 1, 2, 1)),
            node("Sigmoid", &["d"], &["sd"], &[]),
            node("Mul", &["d", "sd"], &["d2"], &[]),
            node("Add", &["c", "d2"], &["y"], &[]),
        ],
        &[
            floats("wa", &[8, 6, 3, 3], &values(8 * 6 * 9, 1)),
            floats("ba", &[8], &values(8, 2)),
            floats("wb", &[8, 6, 3, 3], &values(8 * 6 * 9, 3)),
            floats("wc", &[8, 8, 3, 3], &values(8 * 8 * 9, 4)),
            floats("bc", &[8], &values(8, 5)),
            floats("wd", &[8, 8, 3, 3], &values(8 * 8 * 9, 6)),
        ],
        &[value_info("x", &[1, 6, 24, 24])],
        &value_info("y", &[1, 8, 12, 12]),
    )
}

/// **The written 3x3 Convs run the tiled direct walks**: the Convs of [`direct_tile_graph`] run the
/// narrow walk of their stride (their planes are small), two of each, and each SiLU is its walk's
/// epilogue; with the walks held off (`graph::DirectWalks`) the two of 54 patch rows are `ConvDirect`
/// and the two of 72 are lowered to their patch matrix and the product, two dispatches more.
#[test]
fn written_3x3_convs_run_the_tiled_direct_walk() {
    let lock = crate::plugin::executor::plugin_lock();
    let (program, offsets) = onnx_program(&direct_tile_graph(), &[]);
    let plan = graph::card_plan(&program, offsets.clone(), 1, true).expect("planned");
    let direct = {
        let _switch = graph::DirectWalks::for_a_test(&lock);
        graph::card_plan(&program, offsets, 1, true).expect("planned")
    };
    println!(
        "direct-tile plan kernels={:?} direct={:?}",
        plan.kernels(),
        direct.kernels()
    );
    assert_eq!(count_of(&plan, GraphKernel::ConvDirectTileNarrow), 2);
    assert_eq!(count_of(&plan, GraphKernel::ConvDirectTileStridedNarrow), 2);
    assert_eq!(count_of(&plan, GraphKernel::Chain), 0);
    assert_eq!(count_of(&direct, GraphKernel::ConvDirect), 2);
    assert_eq!(count_of(&direct, GraphKernel::ConvPatches), 2);
    assert_eq!(count_of(&direct, GraphKernel::Chain), 0);
    assert_eq!(plan.dispatches() + 2, direct.dispatches());
    assert_eq!(plan.patches_bytes(), 0);
    assert_eq!(plan.unordered_hazards(&program), Vec::new());
    assert_eq!(direct.unordered_hazards(&program), Vec::new());
    // the plan's choice between the two walks of a stride is by the Conv's own output plane
    let chosen = |stride: u64, side: u64| {
        graph::direct_tile_of(
            &crate::emitter::graph_program::GraphConvShape {
                group: 1,
                kernel: [3, 3],
                pads: [1; 4],
                strides: [stride, stride],
                dilations: [1, 1],
            },
            &[1, 16, side * stride, side * stride],
            &[16, 16, 3, 3],
        )
    };
    assert_eq!(chosen(1, 199), Some(GraphKernel::ConvDirectTileNarrow));
    assert_eq!(chosen(1, 200), Some(GraphKernel::ConvDirectTile));
    assert_eq!(
        chosen(2, 51),
        Some(GraphKernel::ConvDirectTileStridedNarrow)
    );
    assert_eq!(chosen(2, 52), Some(GraphKernel::ConvDirectTileStrided));
    assert_eq!(chosen(3, 52), None);
}

/// **A Conv the direct program ran becomes its patch matrix and the product over it**: in a written
/// graph, the 5x5 Convs of `32 · 25 = 800` and `40 · 25 = 1000` patch rows (one with a bias, one of
/// stride two without; no tiled direct walk takes a 5x5) each run as two dispatches, `ConvPatches` then
/// the pointwise program (the wave product), both with the barrier bit; the 3x3 Conv of group one runs
/// its tiled direct walk, and the grouped Conv stays on the direct program. The seat's buffer grows by
/// one patch region, the largest matrix (`800 × 24 × 24` floats), after the input copy's tail; the
/// staging stays the host's figure.
///
/// **Mutation.** Lower a Conv under 64 patch rows or a grouped one, drop a barrier, size the region
/// by the last matrix instead of the largest, or charge the region nowhere: a figure below changes.
#[test]
fn written_wide_convs_run_as_their_patch_matrix_and_the_product() {
    // the card controls switch the lowering off under this lock (`graph::DirectConvs`)
    let _lock = crate::plugin::executor::plugin_lock();
    use super::graph_card_tests::onnx_writer::{floats, model, node, value_info};
    let values = |count: u64| vec![0.25_f32; count as usize];
    let bytes = model(
        &[
            node("Conv", &["x", "wa", "ba"], &["a"], &conv2d(5, 2, 1, 1)),
            node("Conv", &["a", "wb"], &["b"], &conv2d(5, 2, 2, 1)),
            node("Conv", &["b", "wc"], &["c"], &conv2d(3, 1, 1, 1)),
            node("Conv", &["c", "wd"], &["y"], &conv2d(3, 1, 1, 2)),
        ],
        &[
            floats("wa", &[40, 32, 5, 5], &values(40 * 32 * 25)),
            floats("ba", &[40], &values(40)),
            floats("wb", &[6, 40, 5, 5], &values(6 * 40 * 25)),
            floats("wc", &[8, 6, 3, 3], &values(8 * 6 * 9)),
            floats("wd", &[8, 4, 3, 3], &values(8 * 4 * 9)),
        ],
        &[value_info("x", &[1, 32, 24, 24])],
        &value_info("y", &[1, 8, 12, 12]),
    );
    let (program, offsets) = onnx_program(&bytes, &[]);
    let plan = graph::card_plan(&program, offsets, 1, true).expect("planned");
    let kernels = plan.kernels();
    println!(
        "lowered-conv plan kernels={kernels:?} barriers={:?}",
        plan.barriers()
    );
    assert_eq!(
        kernels[..6],
        [
            GraphKernel::ConvPatches,
            GraphKernel::ConvPointwiseNarrow,
            GraphKernel::ConvPatches,
            GraphKernel::ConvPointwiseNarrow,
            GraphKernel::ConvDirectTileNarrow,
            GraphKernel::ConvDirect,
        ]
    );
    assert!(kernels[6..].iter().all(|k| *k == GraphKernel::CopyStrided));
    let barriers = plan.barriers();
    assert!((0..4).all(|index| barriers.contains(&index)));
    assert_eq!(plan.patches_bytes(), 800 * 24 * 24 * 4);
    let input = 32 * 24 * 24 * 4;
    assert_eq!(
        plan.seat_device_bytes(),
        page(plan.arena()) + page(input) + 4_096 + page(800 * 24 * 24 * 4)
    );
    assert_eq!(
        Some(plan.staging_bytes()),
        program_host_staging_bytes(&program, 1, true)
    );
}

/// **The lowering takes only the kernel-argument blocks the host's staging holds**: a chain of twelve
/// 5x5 Convs of `8 · 25 = 200` patch rows is twelve dispatches and its port copies on the host's figure
/// (one 4 KiB page of 192-byte blocks: 21), so only the first `21 − dispatches` Convs are lowered and
/// the rest keep the direct program; the plan's argument blocks still fit the staging.
#[test]
fn the_lowering_stops_where_the_hosts_argument_page_ends() {
    // the card controls switch the lowering off under this lock (`graph::DirectConvs`)
    let _lock = crate::plugin::executor::plugin_lock();
    use super::graph_card_tests::onnx_writer::{floats, model, node, value_info};
    const CONVS: usize = 12;
    let names: Vec<String> = (0..=CONVS).map(|k| format!("v{k}")).collect();
    let weights: Vec<String> = (0..CONVS).map(|k| format!("w{k}")).collect();
    let mut nodes = Vec::new();
    for k in 0..CONVS {
        let output = if k + 1 == CONVS {
            "y"
        } else {
            names[k + 1].as_str()
        };
        nodes.push(node(
            "Conv",
            &[names[k].as_str(), weights[k].as_str()],
            &[output],
            &conv2d(5, 2, 1, 1),
        ));
    }
    let initializers: Vec<Vec<u8>> = weights
        .iter()
        .map(|name| floats(name, &[8, 8, 5, 5], &vec![0.125_f32; 8 * 8 * 25]))
        .collect();
    let bytes = model(
        &nodes,
        &initializers,
        &[value_info("v0", &[1, 8, 16, 16])],
        &value_info("y", &[1, 8, 16, 16]),
    );
    let (program, offsets) = onnx_program(&bytes, &[]);
    let hosts = fuse(&program, true).expect("fused").steps.len();
    let plan = graph::card_plan(&program, offsets, 1, true).expect("planned");
    let kernels = plan.kernels();
    let lowered = kernels
        .iter()
        .filter(|k| **k == GraphKernel::ConvPatches)
        .count();
    // a Conv the lowering leaves runs the direct program
    let direct = kernels
        .iter()
        .filter(|k| **k == GraphKernel::ConvDirect)
        .count();
    println!("argument-page lowering host_dispatches={hosts} lowered={lowered} direct={direct}");
    assert_eq!(lowered, 4_096 / 192 - hosts);
    assert_eq!(lowered + direct, CONVS);
    assert!(plan.dispatches() as u64 * 192 <= 4_096);
}

/// The real detectors' plans (the files under `<test models>/onnx`; skipped where absent): the
/// dispatch count, each program's count and the patch region.
fn detector_plan(path: &str, bindings: &[(&str, u64)]) -> Option<graph::CardPlan> {
    // the card controls switch the lowering off under this lock (`graph::DirectConvs`)
    let _lock = crate::plugin::executor::plugin_lock();
    let Ok(file) = std::fs::read(path) else {
        println!("{path} is not on this machine; skipped");
        return None;
    };
    let (program, offsets) = onnx_program(&file, bindings);
    let plan = graph::card_plan(&program, offsets, 1, true).expect("planned");
    let mut counts = std::collections::BTreeMap::new();
    for kernel in plan.kernels() {
        *counts.entry(format!("{kernel:?}")).or_insert(0) += 1;
    }
    println!(
        "detector-plan {path} dispatches={} barriers={} patches_bytes={} arena={} seat_device_bytes={} staging={} counts={counts:?}",
        plan.dispatches(),
        plan.barriers().len(),
        plan.patches_bytes(),
        plan.arena(),
        plan.seat_device_bytes(),
        plan.staging_bytes()
    );
    assert_eq!(
        Some(plan.staging_bytes()),
        program_host_staging_bytes(&program, 1, true)
    );
    Some(plan)
}

/// The plan's dispatches by operation name, for a test's printed line.
fn histogram(plan: &graph::CardPlan) -> std::collections::BTreeMap<String, usize> {
    let mut counts = std::collections::BTreeMap::new();
    for operation in plan.operations() {
        *counts.entry(operation.to_string()).or_default() += 1;
    }
    counts
}

fn count_of(plan: &graph::CardPlan, kernel: GraphKernel) -> usize {
    plan.kernels().iter().filter(|k| **k == kernel).count()
}

/// **YOLOX-tiny's plan** (`yolox_tiny.onnx`, SHA-256 `427cc366…`): its 31 group-one 3x3 Convs each run
/// a tiled direct walk (25 of stride one, the stem's at `208²` on the wide walk; 6 of stride two, the
/// two whose output plane is `52²` or more on the wide one), so no patch matrix and no direct Conv is
/// left and the direct plan's 221 dispatches are not added to. Every one of its 74 SiLUs is its Conv's
/// epilogue (the planner plans the grouped list, so a SiLU's result never takes the bytes of its Conv's
/// input); the 7 that run on into an Add leave that Add a dispatch, so 67 dispatches go and no chain is
/// left. Its Focus (eight Slices and four Concat parts) is one strided view (−11); one level of its head
/// writes its three Concat parts straight into the `[1, 85, 3549]` Concat, whose own part for it goes
/// (−1; the other levels' results share bytes with values still in use and keep their parts); 32 parts
/// of its Concats each land as one run of their result, so the dispatch that computes the operand
/// writes it there (`place_steps`, −32); the six Sigmoids of its head (the objectness and the class scores of
/// the three levels) are their Convs' tails (−6): 104 dispatches, 8 copies as before, six of them now parts
/// written straight into the outer Concat (three before: a level whose scores were Sigmoid dispatches kept its
/// own parts).
#[test]
fn the_yolox_plan_walks_every_3x3_conv() {
    let Some(plan) = detector_plan(
        tenta_test_models::path("onnx/yolox-tiny/yolox_tiny.onnx"),
        &[],
    ) else {
        return;
    };
    println!(
        "yolox plan dispatches={} {:?}",
        plan.dispatches(),
        histogram(&plan)
    );
    assert_eq!(count_of(&plan, GraphKernel::ConvPatches), 0);
    assert_eq!(count_of(&plan, GraphKernel::ConvDirectTile), 1);
    assert_eq!(count_of(&plan, GraphKernel::ConvDirectTileNarrow), 24);
    assert_eq!(count_of(&plan, GraphKernel::ConvDirectTileStrided), 2);
    assert_eq!(count_of(&plan, GraphKernel::ConvDirectTileStridedNarrow), 4);
    assert_eq!(count_of(&plan, GraphKernel::ConvDirect), 0);
    assert_eq!(count_of(&plan, GraphKernel::Chain), 0);
    let operations = plan.operations();
    let named = |name: &str| operations.iter().filter(|op| *op == name).count();
    assert_eq!(named("StridedView"), 1);
    assert_eq!(named("Slice"), 0);
    assert_eq!(named("ConcatInto"), 6);
    assert_eq!(named("Add"), 7);
    assert_eq!(count_of(&plan, GraphKernel::CopyStrided), 52 - 11 - 1 - 32);
    assert_eq!(count_of(&plan, GraphKernel::Unary), 0);
    assert_eq!(plan.dispatches(), 221 - 67 - 11 - 1 - 32 - 6);
    assert_eq!(plan.patches_bytes(), 0);
}

/// **The PP-OCR detector's plan** (`ppocrv5_det.onnx`, SHA-256 `1eb7b4f7…`, at its served 960 canvas):
/// its five 96 → 24 3x3 Convs run a tiled direct walk, the two at `240²` the wide one and those at
/// `30²`, `60²` and `120²` the narrow one (24 output channels: three tiles of eight or six of four), and
/// the stem (stride two, `480²`) the wide walk of stride two. No Conv is lowered and none keeps the
/// direct program, so the plan holds no patch region.
#[test]
fn the_ppocr_detector_plan_walks_its_3x3_convs() {
    let Some(plan) = detector_plan(
        tenta_test_models::path("onnx/ppocrv5/ppocrv5_det.onnx"),
        &[
            ("DynamicDimension.0", 1),
            ("DynamicDimension.1", 960),
            ("DynamicDimension.2", 960),
        ],
    ) else {
        return;
    };
    println!(
        "ppocr-det plan dispatches={} {:?}",
        plan.dispatches(),
        histogram(&plan)
    );
    assert_eq!(count_of(&plan, GraphKernel::ConvPatches), 0);
    assert_eq!(count_of(&plan, GraphKernel::ConvDirectTile), 2);
    assert_eq!(count_of(&plan, GraphKernel::ConvDirectTileNarrow), 3);
    assert_eq!(count_of(&plan, GraphKernel::ConvDirectTileStrided), 1);
    assert_eq!(count_of(&plan, GraphKernel::ConvDirect), 0);
    // 48 of the 57 chains a Conv was followed by are its tail (`tail_of`): the 24 PP-LCNet blocks'
    // bias, scale, HardSwish and scale again, the squeeze-excitation gates' Add and Relu and their
    // Add and HardSigmoid, the scales behind the head's Convs. Nine chains are left (behind a
    // ConvTranspose, a BatchNorm or a sum of two tensors), and 2 HardSigmoids of their own
    assert_eq!(count_of(&plan, GraphKernel::Chain), 9);
    assert_eq!(count_of(&plan, GraphKernel::Unary), 2);
    assert_eq!(plan.dispatches(), 97);
    {
        let lock = crate::plugin::executor::plugin_lock();
        let _switch = graph::ChainedTails::for_a_test(&lock);
        let file = std::fs::read(tenta_test_models::path("onnx/ppocrv5/ppocrv5_det.onnx"))
            .expect("the model was read once already");
        let (program, offsets) = onnx_program(
            &file,
            &[
                ("DynamicDimension.0", 1),
                ("DynamicDimension.1", 960),
                ("DynamicDimension.2", 960),
            ],
        );
        let chained = graph::card_plan(&program, offsets, 1, true).expect("planned");
        assert_eq!(count_of(&chained, GraphKernel::Chain), 57);
        assert_eq!(chained.dispatches(), 149);
        println!(
            "ppocr-det arena tails={} chained={}",
            plan.arena(),
            chained.arena()
        );
    }
    assert_eq!(plan.patches_bytes(), 0);
}

// ---- a Conv's tail (TF-P02-104, the PP-OCR detector) -------------------------------------------

/// **A written graph of every Conv program that runs a tail, each followed by elementwise
/// operations a chain dispatch ran** (TF-P02-104), three branches summed into `y` `[1, 6, 50, 50]`:
/// - `xa` `[1, 6, 400, 400]`: a 3x3 Conv of stride two (the wide strided walk, `200²`) then `· s`
///   (one value) `+ b` (a value a channel); a 3x3 Conv (the wide walk) then `+ b`, a HardSigmoid and
///   the Mul naming it first; a MaxPool down to `50²`;
/// - `xb` `[1, 6, 100, 100]`: a 3x3 Conv of stride two (the narrow strided walk) then `b +` (the
///   stream the second operand) and a HardSigmoid; a 3x3 Conv (the narrow walk) then the PP-OCR
///   blocks' six operations: `+ b`, `s ·`, `+ a`, a HardSwish, `s2 ·`, `+ a2`;
/// - `xc` `[1, 6, 50, 50]`: a pointwise Conv `6 → 11` (a ragged last tile of the wave) then `s ·`
///   (a value a channel, the stream second) and `+ a`; a 3x3 depthwise Conv with a bias then `+ b`
///   and a Relu; a 5x5 depthwise Conv then a HardSigmoid alone (a tail with no operand); a
///   pointwise Conv `11 → 6` with a bias and its Relu, then `+ a`, `· m` and `a2 +`.
///
/// **Both operands a NaN, in each of the four binary forms**: an operand holds a NaN of its own
/// payload in one channel where the stream is a NaN of another already (the narrow walk's `s2 ·` in
/// channel 4 behind `+ b`, its `+ a2` in channel 5 behind `s2 ·`; the last Conv's `· m` in channel 2
/// behind `+ a`, its `a2 +` in channel 3 behind `· m`), so those four channels of `y` are a NaN
/// whose payload is the instruction's choice between its two operands; channels 0 and 1 stay
/// numbers.
///
/// Eight tails. Without them seven dispatches more: each tail is a chain, an Add or a HardSigmoid of
/// its own, but the six operations behind the narrow walk run on into the two sums as one chain,
/// which the tail (six operations at most) leaves the two sums: the first an Add of its own, the
/// second the sum of the last pointwise Conv's tail (a tensor of its result's dimensions).
pub(super) fn tail_graph() -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{
        float_attribute, floats, ints_attribute, model, node, value_info,
    };
    let values = |count: usize, salt: usize, scale: f32| -> Vec<f32> {
        (0..count)
            .map(|k| (((k * 13 + salt) % 29) as f32 / 14.0 - 1.0) * scale)
            .collect()
    };
    let hard = || {
        vec![
            float_attribute("alpha", 1.0 / 6.0),
            float_attribute("beta", 0.5),
        ]
    };
    // an operand of six channels, one of them a NaN of the payload given
    let with_nan = |salt: usize, channel: usize, payload: u32| -> Vec<f32> {
        let mut operand = values(6, salt, 1.0);
        operand[channel] = f32::from_bits(0x7fc0_0000 | payload);
        operand
    };
    let pool = vec![
        ints_attribute("kernel_shape", &[4, 4]),
        ints_attribute("strides", &[4, 4]),
    ];
    let nodes = vec![
        // xa: the wide walks
        node("Conv", &["xa", "w0"], &["c0"], &conv2d(3, 1, 2, 1)),
        node("Mul", &["c0", "s0"], &["c0m"], &[]),
        node("Add", &["c0m", "b0"], &["c0t"], &[]),
        node("Conv", &["c0t", "w1"], &["c1"], &conv2d(3, 1, 1, 1)),
        node("Add", &["c1", "b1"], &["c1a"], &[]),
        node("HardSigmoid", &["c1a"], &["c1h"], &hard()),
        node("Mul", &["c1h", "c1a"], &["c1t"], &[]),
        node("MaxPool", &["c1t"], &["a"], &pool),
        // xb: the narrow walks
        node("Conv", &["xb", "w3"], &["c3"], &conv2d(3, 1, 2, 1)),
        node("Add", &["b3", "c3"], &["c3a"], &[]),
        node("HardSigmoid", &["c3a"], &["c3t"], &hard()),
        node("Conv", &["c3t", "w4"], &["c4"], &conv2d(3, 1, 1, 1)),
        node("Add", &["c4", "b4"], &["c4a"], &[]),
        node("Mul", &["s4", "c4a"], &["c4b"], &[]),
        node("Add", &["c4b", "a4"], &["c4c"], &[]),
        node("HardSigmoid", &["c4c"], &["c4h"], &hard()),
        node("Mul", &["c4c", "c4h"], &["c4d"], &[]),
        node("Mul", &["s42", "c4d"], &["c4e"], &[]),
        node("Add", &["c4e", "a42"], &["b"], &[]),
        // xc: the wave and the depthwise programs
        node("Conv", &["xc", "wp"], &["p"], &conv2d(1, 0, 1, 1)),
        node("Mul", &["sp", "p"], &["pm"], &[]),
        node("Add", &["pm", "ap"], &["pt"], &[]),
        node("Conv", &["pt", "wd3", "bd3"], &["d3"], &conv2d(3, 1, 1, 11)),
        node("Add", &["d3", "b5"], &["d3a"], &[]),
        node("Relu", &["d3a"], &["d3t"], &[]),
        node("Conv", &["d3t", "wd5"], &["d5"], &conv2d(5, 2, 1, 11)),
        node("HardSigmoid", &["d5"], &["d5t"], &hard()),
        node("Conv", &["d5t", "wq", "bq"], &["q"], &conv2d(1, 0, 1, 1)),
        node("Relu", &["q"], &["qr"], &[]),
        node("Add", &["qr", "aq"], &["qa"], &[]),
        node("Mul", &["qa", "mq"], &["qm"], &[]),
        node("Add", &["aq2", "qm"], &["c"], &[]),
        node("Add", &["a", "b"], &["ab"], &[]),
        node("Add", &["ab", "c"], &["y"], &[]),
    ];
    let initializers = vec![
        floats("w0", &[6, 6, 3, 3], &values(324, 1, 1.0 / 64.0)),
        floats("s0", &[1], &[0.25]),
        floats("b0", &[1, 6, 1, 1], &values(6, 2, 1.0)),
        floats("w1", &[6, 6, 3, 3], &values(324, 3, 0.25)),
        floats("b1", &[1, 6, 1, 1], &values(6, 4, 1.0)),
        floats("w3", &[6, 6, 3, 3], &values(324, 5, 1.0 / 256.0)),
        floats("b3", &[1, 6, 1, 1], &values(6, 6, 1.0)),
        floats("w4", &[6, 6, 3, 3], &values(324, 7, 1.0)),
        floats("b4", &[1, 6, 1, 1], &with_nan(8, 4, 0x1111)),
        floats("s4", &[1], &[0.75]),
        floats("a4", &[1], &[-0.125]),
        floats("s42", &[1, 6, 1, 1], &{
            let mut operand = with_nan(17, 4, 0x2222);
            operand[5] = f32::from_bits(0x7fc0_3333);
            operand
        }),
        floats("a42", &[1, 6, 1, 1], &with_nan(18, 5, 0x4444)),
        floats("wp", &[11, 6, 1, 1], &values(66, 9, 1.0 / 64.0)),
        floats("sp", &[1, 11, 1, 1], &values(11, 10, 1.0)),
        floats("ap", &[1], &[0.5]),
        floats("wd3", &[11, 1, 3, 3], &values(99, 11, 0.5)),
        floats("bd3", &[11], &values(11, 12, 1.0)),
        floats("b5", &[1, 11, 1, 1], &values(11, 13, 1.0)),
        floats("wd5", &[11, 1, 5, 5], &values(275, 14, 0.5)),
        floats("wq", &[6, 11, 1, 1], &values(66, 15, 1.0)),
        floats("bq", &[6], &values(6, 16, 1.0)),
        floats("aq", &[1, 6, 1, 1], &with_nan(19, 2, 0x5555)),
        floats("mq", &[1, 6, 1, 1], &{
            let mut operand = with_nan(20, 2, 0x6666);
            operand[3] = f32::from_bits(0x7fc0_7777);
            operand
        }),
        floats("aq2", &[1, 6, 1, 1], &with_nan(21, 3, 0x8888)),
    ];
    model(
        &nodes,
        &initializers,
        &[
            value_info("xa", &[1, 6, 400, 400]),
            value_info("xb", &[1, 6, 100, 100]),
            value_info("xc", &[1, 6, 50, 50]),
        ],
        &value_info("y", &[1, 6, 50, 50]),
    )
}

/// **A written graph whose every Conv program runs a Sigmoid in its tail** (TF-P02-104, the gate of a
/// squeeze-and-excitation block), three branches summed into `y` `[1, 6, 50, 50]`:
/// - `xa` `[1, 6, 400, 400]`: a 3x3 Conv of stride two (the wide strided walk) then a Sigmoid alone; a 3x3
///   Conv (the wide walk) then `+ b` and a Sigmoid; a MaxPool down to `50²`;
/// - `xb` `[1, 6, 100, 100]`: a 3x3 Conv of stride two (the narrow strided walk) then `· s` and a Sigmoid,
///   `s` a value a channel that sends the stream past the sequence's clamp at 256 on either side, to an
///   infinity and to a NaN of its own payload; a 3x3 Conv (the narrow walk) then a Sigmoid and `s ·` behind it;
/// - `xc` `[1, 6, 50, 50]`: a pointwise Conv `6 → 11` (a ragged last tile of the wave) then a Sigmoid; a 3x3
///   depthwise Conv with a bias then a Sigmoid; a 5x5 depthwise Conv then `+ b` and a Sigmoid; a pointwise
///   Conv `11 → 6` with a bias and its Relu, then a Sigmoid.
///
/// Eight tails. Without them seven dispatches more: each tail is a chain or a Sigmoid of its own, but the narrow
/// walk's Sigmoid and `s ·` run on into the two sums as one chain. With them the first sum is an Add of its own
/// and the second the sum of the last pointwise Conv's tail.
pub(super) fn sigmoid_tail_graph() -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{floats, ints_attribute, model, node, value_info};
    let values = |count: usize, salt: usize, scale: f32| -> Vec<f32> {
        (0..count)
            .map(|k| (((k * 13 + salt) % 29) as f32 / 14.0 - 1.0) * scale)
            .collect()
    };
    let pool = vec![
        ints_attribute("kernel_shape", &[4, 4]),
        ints_attribute("strides", &[4, 4]),
    ];
    let nodes = vec![
        // xa: the wide walks
        node("Conv", &["xa", "w0"], &["c0"], &conv2d(3, 1, 2, 1)),
        node("Sigmoid", &["c0"], &["c0t"], &[]),
        node("Conv", &["c0t", "w1"], &["c1"], &conv2d(3, 1, 1, 1)),
        node("Add", &["c1", "b1"], &["c1a"], &[]),
        node("Sigmoid", &["c1a"], &["c1t"], &[]),
        node("MaxPool", &["c1t"], &["a"], &pool),
        // xb: the narrow walks
        node("Conv", &["xb", "w3"], &["c3"], &conv2d(3, 1, 2, 1)),
        node("Mul", &["c3", "s3"], &["c3m"], &[]),
        node("Sigmoid", &["c3m"], &["c3t"], &[]),
        node("Conv", &["c3t", "w4"], &["c4"], &conv2d(3, 1, 1, 1)),
        node("Sigmoid", &["c4"], &["c4s"], &[]),
        node("Mul", &["s4", "c4s"], &["b"], &[]),
        // xc: the wave and the depthwise programs
        node("Conv", &["xc", "wp"], &["p"], &conv2d(1, 0, 1, 1)),
        node("Sigmoid", &["p"], &["pt"], &[]),
        node("Conv", &["pt", "wd3", "bd3"], &["d3"], &conv2d(3, 1, 1, 11)),
        node("Sigmoid", &["d3"], &["d3t"], &[]),
        node("Conv", &["d3t", "wd5"], &["d5"], &conv2d(5, 2, 1, 11)),
        node("Add", &["d5", "b5"], &["d5a"], &[]),
        node("Sigmoid", &["d5a"], &["d5t"], &[]),
        node("Conv", &["d5t", "wq", "bq"], &["q"], &conv2d(1, 0, 1, 1)),
        node("Relu", &["q"], &["qr"], &[]),
        node("Sigmoid", &["qr"], &["c"], &[]),
        node("Add", &["a", "b"], &["ab"], &[]),
        node("Add", &["ab", "c"], &["y"], &[]),
    ];
    let initializers = vec![
        floats("w0", &[6, 6, 3, 3], &values(324, 1, 1.0 / 16.0)),
        floats("w1", &[6, 6, 3, 3], &values(324, 3, 4.0)),
        floats("b1", &[1, 6, 1, 1], &values(6, 4, 8.0)),
        floats("w3", &[6, 6, 3, 3], &values(324, 5, 1.0 / 16.0)),
        // past the clamp on both sides, a subnormal product, an infinity either way and a NaN
        floats(
            "s3",
            &[1, 6, 1, 1],
            &[
                4096.0,
                -4096.0,
                1.0e-38,
                f32::INFINITY,
                f32::from_bits(0x7fc0_1234),
                -1.0,
            ],
        ),
        floats("w4", &[6, 6, 3, 3], &values(324, 7, 64.0)),
        floats("s4", &[1, 6, 1, 1], &values(6, 8, 2.0)),
        floats("wp", &[11, 6, 1, 1], &values(66, 9, 4.0)),
        floats("wd3", &[11, 1, 3, 3], &values(99, 11, 16.0)),
        floats("bd3", &[11], &values(11, 12, 90.0)),
        floats("wd5", &[11, 1, 5, 5], &values(275, 14, 8.0)),
        floats("b5", &[1, 11, 1, 1], &values(11, 13, 100.0)),
        floats("wq", &[6, 11, 1, 1], &values(66, 15, 2.0)),
        floats("bq", &[6], &values(6, 16, 1.0)),
    ];
    model(
        &nodes,
        &initializers,
        &[
            value_info("xa", &[1, 6, 400, 400]),
            value_info("xb", &[1, 6, 100, 100]),
            value_info("xc", &[1, 6, 50, 50]),
        ],
        &value_info("y", &[1, 6, 50, 50]),
    )
}

/// **A written graph whose every Conv program reads a Pad before it** (TF-P02-104, the strided Convs of a
/// network exported with padding on one side), three branches summed into `y` `[1, 6, 25, 25]`. Each Pad is by
/// `+0.0` on the plane alone and its Conv has no padding of its own, but where said:
/// - `xa` `[1, 6, 200, 200]`: one on every side into a 3x3 Conv (the wide walk); one below and on the right
///   into a 3x3 Conv of stride two (the wide strided walk); a MaxPool down to `25²`;
/// - `xb` `[1, 6, 50, 50]`: one on every side into a 3x3 Conv (the narrow walk); two on every side into a 3x3
///   Conv of dilation two (54 patch rows: the direct program); one on every side **by 0.5** into a 3x3 Conv
///   (no Conv's padding: the Pad stays); one below and on the right into a 3x3 Conv of stride two (the narrow
///   strided walk), one of whose weights is an infinity, so a padding tap's product is a NaN;
/// - `xc` `[1, 6, 50, 50]`: a pointwise Conv `6 → 11`; one below and on the right into a 3x3 depthwise Conv of
///   stride two; two on every side into a 5x5 depthwise Conv; two on every side into a 3x3 Conv `11 → 6` of
///   dilation two (99 patch rows: the patch matrix and the product; an infinite weight); one above and one on
///   the right into a 3x3 depthwise Conv that pads one on the left and one below itself (an infinite weight
///   there too).
///
/// Ten Pads, nine of them a Conv's padding. The infinite weights reach three of `y`'s six channels.
pub(super) fn pad_graph() -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{
        floats, int_attribute, int64s, ints_attribute, model, node, value_info,
    };
    let values = |count: usize, salt: usize, scale: f32| -> Vec<f32> {
        (0..count)
            .map(|k| (((k * 13 + salt) % 29) as f32 / 14.0 - 1.0) * scale)
            .collect()
    };
    let with_infinity = |mut values: Vec<f32>, at: usize| {
        values[at] = f32::INFINITY;
        values
    };
    let conv = |kernel: i64, own: [i64; 4], stride: i64, dilation: i64, group: i64| {
        vec![
            ints_attribute("kernel_shape", &[kernel, kernel]),
            ints_attribute("pads", &own),
            ints_attribute("strides", &[stride, stride]),
            ints_attribute("dilations", &[dilation, dilation]),
            int_attribute("group", group),
        ]
    };
    let pool = vec![
        ints_attribute("kernel_shape", &[4, 4]),
        ints_attribute("strides", &[4, 4]),
    ];
    let nodes = vec![
        // xa: the wide walks
        node("Pad", &["xa", "every"], &["xap"], &[]),
        node("Conv", &["xap", "w0"], &["c0"], &conv(3, [0; 4], 1, 1, 1)),
        node("Pad", &["c0", "after"], &["c0p"], &[]),
        node(
            "Conv",
            &["c0p", "w1", "b1"],
            &["c1"],
            &conv(3, [0; 4], 2, 1, 1),
        ),
        node("MaxPool", &["c1"], &["a"], &pool),
        // xb: the narrow walks and the direct program
        node("Pad", &["xb", "every"], &["xbp"], &[]),
        node("Conv", &["xbp", "w2"], &["c2"], &conv(3, [0; 4], 1, 1, 1)),
        node("Pad", &["c2", "two"], &["c2p"], &[]),
        node("Conv", &["c2p", "w3"], &["c3"], &conv(3, [0; 4], 1, 2, 1)),
        node("Pad", &["c3", "every", "half"], &["c3p"], &[]),
        node("Conv", &["c3p", "w4"], &["c4"], &conv(3, [0; 4], 1, 1, 1)),
        node("Pad", &["c4", "after"], &["c4p"], &[]),
        node("Conv", &["c4p", "w5"], &["b"], &conv(3, [0; 4], 2, 1, 1)),
        // xc: the depthwise programs and the lowering
        node("Conv", &["xc", "wp"], &["p"], &conv(1, [0; 4], 1, 1, 1)),
        node("Pad", &["p", "after"], &["pp"], &[]),
        node(
            "Conv",
            &["pp", "wd3", "bd3"],
            &["d3"],
            &conv(3, [0; 4], 2, 1, 11),
        ),
        node("Pad", &["d3", "two"], &["d3p"], &[]),
        node("Conv", &["d3p", "wd5"], &["d5"], &conv(5, [0; 4], 1, 1, 11)),
        node("Pad", &["d5", "two"], &["d5p"], &[]),
        node(
            "Conv",
            &["d5p", "wq", "bq"],
            &["q"],
            &conv(3, [0; 4], 1, 2, 1),
        ),
        node("Pad", &["q", "corner"], &["qp"], &[]),
        node(
            "Conv",
            &["qp", "wd6"],
            &["c"],
            &conv(3, [0, 1, 1, 0], 1, 1, 6),
        ),
        node("Add", &["a", "b"], &["ab"], &[]),
        node("Add", &["ab", "c"], &["y"], &[]),
    ];
    let initializers = vec![
        // a Pad's amounts: the front of every axis, then its back
        int64s("every", &[8], &[0, 0, 1, 1, 0, 0, 1, 1]),
        int64s("after", &[8], &[0, 0, 0, 0, 0, 0, 1, 1]),
        int64s("two", &[8], &[0, 0, 2, 2, 0, 0, 2, 2]),
        int64s("corner", &[8], &[0, 0, 1, 0, 0, 0, 0, 1]),
        floats("half", &[], &[0.5]),
        floats("w0", &[6, 6, 3, 3], &values(324, 1, 1.0 / 16.0)),
        floats("w1", &[6, 6, 3, 3], &values(324, 3, 1.0 / 8.0)),
        floats("b1", &[6], &values(6, 4, 2.0)),
        floats("w2", &[6, 6, 3, 3], &values(324, 5, 1.0 / 16.0)),
        floats("w3", &[6, 6, 3, 3], &values(324, 6, 1.0 / 8.0)),
        floats("w4", &[6, 6, 3, 3], &values(324, 7, 1.0 / 8.0)),
        // output channel 5 reads an infinite weight at its first tap: `inf · +0.0` in the padding
        floats(
            "w5",
            &[6, 6, 3, 3],
            &with_infinity(values(324, 8, 1.0 / 8.0), 5 * 54 + 8),
        ),
        floats("wp", &[11, 6, 1, 1], &values(66, 9, 1.0 / 2.0)),
        floats("wd3", &[11, 1, 3, 3], &values(99, 11, 1.0 / 4.0)),
        floats("bd3", &[11], &values(11, 12, 3.0)),
        floats("wd5", &[11, 1, 5, 5], &values(275, 14, 1.0 / 8.0)),
        // output channel 0 of the lowered Conv and channel 1 of the last depthwise Conv, each at its
        // first tap, which lies in the padding along the top and the left
        floats(
            "wq",
            &[6, 11, 3, 3],
            &with_infinity(values(594, 15, 1.0 / 16.0), 0),
        ),
        floats(
            "wd6",
            &[6, 1, 3, 3],
            &with_infinity(values(54, 13, 1.0 / 4.0), 9),
        ),
        floats("bq", &[6], &values(6, 16, 1.0)),
    ];
    model(
        &nodes,
        &initializers,
        &[
            value_info("xa", &[1, 6, 200, 200]),
            value_info("xb", &[1, 6, 50, 50]),
            value_info("xc", &[1, 6, 50, 50]),
        ],
        &value_info("y", &[1, 6, 25, 25]),
    )
}

/// **A Pad before a Conv is the Conv's padding on AMD** (the ADR-0045 amendment of 2026-11-30, a Pad is its
/// Conv's padding): of [`pad_graph`]'s ten Pads nine go, on every Conv program, and the one by 0.5 stays; the
/// plan is no larger than the plan with every Pad a dispatch ([`graph::UnfoldedPads`]), and each Conv that
/// took one runs with the Pad's amounts added to its own.
///
/// **Mutations.** AMD takes a Pad only on the depthwise programs (the rule before this one): three go, not
/// nine. The folded Conv keeps its own padding (`folded.pads = fold.pads` left out): its output is not the
/// node's and this test fails.
#[test]
fn a_pad_before_a_conv_is_the_convs_padding() {
    let lock = crate::plugin::executor::plugin_lock();
    let (program, offsets) = onnx_program(&pad_graph(), &[]);
    let folded = graph::card_plan(&program, offsets.clone(), 1, true).expect("planned");
    let unfolded = {
        let _pads = graph::UnfoldedPads::for_a_test(&lock);
        graph::card_plan(&program, offsets, 1, true).expect("planned")
    };
    let pads = |plan: &graph::CardPlan| {
        plan.operations()
            .iter()
            .filter(|operation| **operation == "Pad")
            .count()
    };
    println!(
        "pad-graph folded={} {:?} unfolded={} arena {} {}",
        folded.dispatches(),
        histogram(&folded),
        unfolded.dispatches(),
        folded.arena(),
        unfolded.arena()
    );
    assert_eq!((pads(&unfolded), pads(&folded)), (10, 1));
    assert_eq!(unfolded.dispatches(), folded.dispatches() + 9);
    assert!(folded.arena() <= unfolded.arena());
    // every program reads a padding: the two depthwise programs, the four walks, the direct program
    // and the lowering's patch matrix
    for (kernel, count) in [
        (GraphKernel::ConvDepthwise3, 2),
        (GraphKernel::ConvDepthwise, 1),
        (GraphKernel::ConvDirectTile, 1),
        (GraphKernel::ConvDirectTileStrided, 1),
        (GraphKernel::ConvDirectTileNarrow, 2),
        (GraphKernel::ConvDirectTileStridedNarrow, 1),
        (GraphKernel::ConvDirect, 1),
        (GraphKernel::ConvPatches, 1),
    ] {
        assert_eq!(count_of(&folded, kernel), count, "{kernel:?}");
    }
}

/// **A written graph of the two Convs on the direct program that a tail is decided for**: `x`
/// `[1, 8, 24, 24]` into a 3x3 Conv `8 → 8` (72 patch rows: a walk, and with the walks held off the
/// lowering's) and into a 5x5 Conv `8 → 8` (200 patch rows, no walk: always lowered), each followed by
/// `+ b` (a value a channel); the two are summed into `y`.
pub(super) fn tail_lowering_graph() -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{floats, model, node, value_info};
    let values = |count: usize, salt: usize| -> Vec<f32> {
        (0..count)
            .map(|k| ((k * 11 + salt) % 31) as f32 / 15.0 - 1.0)
            .collect()
    };
    model(
        &[
            node("Conv", &["x", "w3"], &["c3"], &conv2d(3, 1, 1, 1)),
            node("Add", &["c3", "b3"], &["t3"], &[]),
            node("Conv", &["x", "w5"], &["c5"], &conv2d(5, 2, 1, 1)),
            node("Add", &["c5", "b5"], &["t5"], &[]),
            node("Add", &["t3", "t5"], &["y"], &[]),
        ],
        &[
            floats("w3", &[8, 8, 3, 3], &values(576, 1)),
            floats("b3", &[1, 8, 1, 1], &values(8, 2)),
            floats("w5", &[8, 8, 5, 5], &values(1600, 3)),
            floats("b5", &[1, 8, 1, 1], &values(8, 4)),
        ],
        &[value_info("x", &[1, 8, 24, 24])],
        &value_info("y", &[1, 8, 24, 24]),
    )
}

/// **A written graph of a Conv followed by an operand a seat computes**: `x` `[1, 8, 24, 24]` into
/// a 3x3 Conv `8 → 8` and into a GlobalAveragePool (`[1, 8, 1, 1]`, one value a channel, of the
/// seat's arena); `y` is the Conv's result plus the pool's.
pub(super) fn tail_computed_operand_graph() -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{floats, model, node, value_info};
    let weights: Vec<f32> = (0..576)
        .map(|k| ((k * 5) % 19) as f32 / 9.0 - 1.0)
        .collect();
    model(
        &[
            node("GlobalAveragePool", &["x"], &["g"], &[]),
            node("Conv", &["x", "w"], &["c"], &conv2d(3, 1, 1, 1)),
            node("Add", &["c", "g"], &["y"], &[]),
        ],
        &[floats("w", &[8, 8, 3, 3], &weights)],
        &[value_info("x", &[1, 8, 24, 24])],
        &value_info("y", &[1, 8, 24, 24]),
    )
}

/// **A written graph of residual sums behind pointwise Convs** (TF-P02-104): `x` `[2, 11, 13, 13]`, two
/// images of a plane of 169 pixels (odd: its last lane holds one pixel) and tiles of eleven channels
/// (a ragged second tile). Every Conv is pointwise `11 → 11` and reads `x`, so a NaN stays in its
/// channel through the sums.
///
/// - `r`: a Conv of `x`, a tensor the seat computes;
/// - a Conv of `x`, **plus `r`** (the stream first): `s1`;
/// - a Conv of `x` (two of whose weights are the two infinities, so a channel's stream holds NaNs
///   and infinities), plus a bias a channel, **`s1` plus it** (the stream second), a Relu: `t3`;
/// - a Conv of `x`, **`x` plus it** (an input, the stream second): `s3`;
/// - a Conv of `x`, **plus `s3`**, then plus `t3`: a tail sums one tensor, so the second sum is an
///   Add of its own, which writes the output.
///
/// A weight of each Conv that meets a sum's other side as a NaN is a NaN of its own payload (channel
/// 9 of the first three, channels 1 and 6 of the fourth, as its first and as its last input
/// channel's weight, so the channel is that NaN wherever the planted NaN of `x` is not): the two
/// sides of a sum are NaNs of two payloads there, and the order of the sum's operands is in the
/// bytes.
///
/// Four tails, four sums among them, and the one Add left. Without them five dispatches more: every
/// sum and the Relu a dispatch, but two of the last three sums one chain.
pub(super) fn tail_sum_graph() -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{floats, model, node, value_info};
    let values = |salt: usize| -> Vec<f32> {
        (0..121)
            .map(|k| ((k * 7 + salt * 11) % 23) as f32 / 11.0 - 1.0)
            .collect()
    };
    // a Conv's weights with a NaN of the payload given at an output channel's input channel
    let with_nans = |salt: usize, nans: &[(usize, usize, u32)]| -> Vec<f32> {
        let mut weights = values(salt);
        for (output, input, payload) in nans {
            weights[11 * output + input] = f32::from_bits(0x7fc0_0000 | payload);
        }
        weights
    };
    let mut w2 = with_nans(3, &[(9, 0, 0x3303)]);
    w2[11 * 4 + 2] = f32::INFINITY;
    w2[11 * 4 + 7] = f32::NEG_INFINITY;
    let bias: Vec<f32> = (0..11).map(|k| (k as f32 - 5.0) / 4.0).collect();
    let pointwise = || conv2d(1, 0, 1, 1);
    model(
        &[
            node("Conv", &["x", "wr"], &["r"], &pointwise()),
            node("Conv", &["x", "w1"], &["c1"], &pointwise()),
            node("Add", &["c1", "r"], &["s1"], &[]),
            node("Conv", &["x", "w2"], &["c2"], &pointwise()),
            node("Add", &["c2", "b2"], &["t1"], &[]),
            node("Add", &["s1", "t1"], &["t2"], &[]),
            node("Relu", &["t2"], &["t3"], &[]),
            node("Conv", &["x", "w3"], &["c3"], &pointwise()),
            node("Add", &["x", "c3"], &["s3"], &[]),
            node("Conv", &["x", "w4"], &["c4"], &pointwise()),
            node("Add", &["c4", "s3"], &["u"], &[]),
            node("Add", &["u", "t3"], &["y"], &[]),
        ],
        &[
            floats("wr", &[11, 11, 1, 1], &with_nans(1, &[(9, 0, 0x1101)])),
            floats("w1", &[11, 11, 1, 1], &with_nans(2, &[(9, 0, 0x2202)])),
            floats("w2", &[11, 11, 1, 1], &w2),
            floats("b2", &[1, 11, 1, 1], &bias),
            floats(
                "w3",
                &[11, 11, 1, 1],
                &with_nans(5, &[(1, 0, 0x4404), (6, 10, 0x5505)]),
            ),
            floats("w4", &[11, 11, 1, 1], &values(6)),
        ],
        &[value_info("x", &[2, 11, 13, 13])],
        &value_info("y", &[2, 11, 13, 13]),
    )
}

/// **A Conv's own outputs choose its wave** (TF-P02-104): a pointwise Conv that answers fewer than
/// [`graph::POINTWISE_WAVE_WIDE_OUTPUTS`] elements an image runs the narrow wave of four output channels,
/// one that answers as many or more the wide wave of eight. The count is the Conv's own (`M · Ho · Wo`):
/// the first Conv here answers 203,200 elements an image and twice that for the batch of two, and is
/// narrow. A wave's tile is its program's channels, so the narrow wave runs twice the workgroups; it
/// admits what the wide wave admits and takes the tail's sum as it does.
///
/// **Mutations.** The outputs compared with `<=`; the batch counted among them; the narrow wave's tile
/// counted in the wide wave's eight channels; the switch of the A/B controls not read.
#[test]
fn a_convs_own_outputs_choose_its_wave() {
    use super::graph_card_tests::onnx_writer::{floats, model, node, value_info};
    use crate::emitter::graph_program::{ChainKind, ConvArguments, GraphConvShape};
    let lock = crate::plugin::executor::plugin_lock();
    let values = |count: usize| -> Vec<f32> { (0..count).map(|k| (k % 17) as f32 / 8.0).collect() };
    let pointwise = || conv2d(1, 0, 1, 1);
    let bytes = model(
        &[
            node("Conv", &["x", "wa"], &["a"], &pointwise()),
            node("Conv", &["a", "wb"], &["y"], &pointwise()),
        ],
        &[
            floats("wa", &[127, 8, 1, 1], &values(127 * 8)),
            floats("wb", &[128, 127, 1, 1], &values(128 * 127)),
        ],
        &[value_info("x", &[2, 8, 40, 40])],
        &value_info("y", &[2, 128, 40, 40]),
    );
    let (program, offsets) = onnx_program(&bytes, &[]);
    let plan = graph::card_plan(&program, offsets.clone(), 1, true).expect("planned");
    assert_eq!(
        plan.kernels(),
        [GraphKernel::ConvPointwiseNarrow, GraphKernel::ConvPointwise]
    );
    let wide = {
        let _switch = graph::WideWaves::for_a_test(&lock);
        graph::card_plan(&program, offsets, 1, true).expect("planned")
    };
    assert_eq!(
        wide.kernels(),
        [GraphKernel::ConvPointwise, GraphKernel::ConvPointwise]
    );
    assert_eq!(graph::POINTWISE_WAVE_WIDE_OUTPUTS, 204_800);
    assert_eq!(
        graph::wave_product_of(204_799),
        GraphKernel::ConvPointwiseNarrow
    );
    assert_eq!(graph::wave_product_of(204_800), GraphKernel::ConvPointwise);
    assert_eq!(graph::wave_product_of(0), GraphKernel::ConvPointwiseNarrow);
    assert_eq!(graph::wave_product_of(u64::MAX), GraphKernel::ConvPointwise);
    // the blocks: a tile is the program's channels, a block 64 pixels
    let shape = GraphConvShape {
        group: 1,
        kernel: [1, 1],
        pads: [0; 4],
        strides: [1, 1],
        dilations: [1, 1],
    };
    let block = |program: GraphKernel| {
        ConvArguments::new(
            program,
            0,
            0,
            0,
            None,
            false,
            &[2, 8, 40, 40],
            &[127, 8, 1, 1],
            shape,
        )
        .expect("a pointwise Conv's block")
    };
    assert_eq!(block(GraphKernel::ConvPointwise).workgroups(), 2 * 16 * 25);
    assert_eq!(
        block(GraphKernel::ConvPointwiseNarrow).workgroups(),
        2 * 32 * 25
    );
    assert_eq!(
        block(GraphKernel::ConvPointwiseNarrow).out_dims(),
        [2, 127, 40, 40]
    );
    assert_eq!(GraphKernel::ConvPointwiseNarrow.pointwise_wave(), Some(4));
    assert_eq!(GraphKernel::ConvPointwise.pointwise_wave(), Some(8));
    assert_eq!(GraphKernel::ConvDirect.pointwise_wave(), None);
    assert!(GraphKernel::ConvPointwiseNarrow.runs_a_tail());
    let three = GraphConvShape {
        kernel: [3, 3],
        ..shape
    };
    assert!(!three.admits(
        GraphKernel::ConvPointwiseNarrow,
        &[1, 8, 9, 9],
        &[4, 8, 3, 3]
    ));
    assert!(crate::emitter::graph_program::conv_tail_sums_a_tensor(
        GraphKernel::ConvPointwiseNarrow,
        ChainKind::Add,
        &[2, 127, 40, 40],
        &[2, 127, 40, 40]
    ));
}

/// **A pointwise Conv takes the residual sum behind it as its tail** (TF-P02-104): an Add whose
/// operand is a tensor of the Conv's own result's dimensions, a value the seat computes or an
/// input, is the tail's sum, the tensor's address in the Conv's block ([`tail_sum_graph`]: four
/// tails, five dispatches fewer than with the tails held off). A tail sums one tensor; the block
/// refuses a second, a product with a tensor, a tensor of other dimensions and a sum on any other
/// program, and the tensor is no entry of the tail's list of addresses.
#[test]
fn a_pointwise_conv_takes_the_residual_sum_as_its_tail() {
    use crate::emitter::graph_program::{
        ChainKind, ConvArguments, GRAPH_CONV_TAIL_A_CHANNEL, GRAPH_CONV_TAIL_ADD,
        GRAPH_CONV_TAIL_AT, GRAPH_CONV_TAIL_FIELD_BITS, GRAPH_CONV_TAIL_OPERANDS_AT,
        GRAPH_CONV_TAIL_RELU, GRAPH_CONV_TAIL_SUM, GRAPH_CONV_TAIL_SUM_RIGHT,
        GRAPH_CONV_TAIL_TENSOR_AT, GraphConvShape,
    };
    let lock = crate::plugin::executor::plugin_lock();
    let (program, offsets) = onnx_program(&tail_sum_graph(), &[]);
    let plan = graph::card_plan(&program, offsets.clone(), 1, true).expect("planned");
    let chained = {
        let _switch = graph::ChainedTails::for_a_test(&lock);
        graph::card_plan(&program, offsets, 1, true).expect("planned")
    };
    println!(
        "tail sum plan kernels={:?} operations={:?}\nchained kernels={:?}",
        plan.kernels(),
        plan.operations(),
        chained.kernels()
    );
    // the five Convs and the second sum behind the last
    assert_eq!(count_of(&plan, GraphKernel::ConvPointwiseNarrow), 5);
    assert_eq!(count_of(&plan, GraphKernel::Add), 1);
    assert_eq!(count_of(&plan, GraphKernel::Chain), 0);
    assert_eq!(plan.dispatches(), 6);
    assert_eq!(count_of(&chained, GraphKernel::ConvPointwiseNarrow), 5);
    assert_eq!(count_of(&chained, GraphKernel::Add), 4);
    assert_eq!(count_of(&chained, GraphKernel::Chain), 1);
    assert_eq!(count_of(&chained, GraphKernel::Unary), 1);
    assert_eq!(chained.dispatches(), 11);
    assert_eq!(plan.unordered_hazards(&program), Vec::new());
    assert_eq!(chained.unordered_hazards(&program), Vec::new());

    let shape = GraphConvShape {
        group: 1,
        kernel: [1, 1],
        pads: [0; 4],
        strides: [1, 1],
        dilations: [1, 1],
    };
    let conv = |kernel: GraphKernel| {
        ConvArguments::new(
            kernel,
            0,
            0,
            0,
            None,
            false,
            &[2, 6, 13, 13],
            &[11, 6, 1, 1],
            shape,
        )
        .expect("a pointwise Conv")
    };
    let tensor: &[u64] = &[2, 11, 13, 13];
    let a_channel: &[u64] = &[1, 11, 1, 1];
    let (add, add_right) = ((ChainKind::Add, false), (ChainKind::Add, true));
    let relu = ChainKind::Unary(crate::emitter::graph_program::UnaryOperation::Relu);
    // a bias a channel, the tensor plus the stream, a Relu: the tensor's address in the block, the
    // bias's in the list
    let block = conv(GraphKernel::ConvPointwise)
        .with_tail(
            GraphKernel::ConvPointwise,
            4096,
            &[add, add_right, (relu, false)],
            &[Some((1000, a_channel)), Some((2000, tensor)), None],
        )
        .expect("a tail with a sum");
    let bytes = block.kernarg();
    let word = |at: u32| {
        let at = at as usize;
        u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
    };
    let address = |at: u32| {
        let at = at as usize;
        u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"))
    };
    assert_eq!(
        word(GRAPH_CONV_TAIL_AT),
        (GRAPH_CONV_TAIL_ADD | GRAPH_CONV_TAIL_A_CHANNEL)
            | GRAPH_CONV_TAIL_SUM_RIGHT << GRAPH_CONV_TAIL_FIELD_BITS
            | GRAPH_CONV_TAIL_RELU << (2 * GRAPH_CONV_TAIL_FIELD_BITS)
    );
    assert_eq!(address(GRAPH_CONV_TAIL_OPERANDS_AT), 4096);
    assert_eq!(address(GRAPH_CONV_TAIL_TENSOR_AT), 2000);
    assert_eq!(block.tail_list(), 1000_u64.to_le_bytes());
    // the stream first: its own code; no list
    let block = conv(GraphKernel::ConvPointwise)
        .with_tail(
            GraphKernel::ConvPointwise,
            4096,
            &[add],
            &[Some((3000, tensor))],
        )
        .expect("a sum alone");
    let bytes = block.kernarg();
    assert_eq!(
        u32::from_le_bytes(
            bytes[GRAPH_CONV_TAIL_AT as usize..GRAPH_CONV_TAIL_AT as usize + 4]
                .try_into()
                .expect("four bytes")
        ),
        GRAPH_CONV_TAIL_SUM
    );
    assert_eq!(
        u64::from_le_bytes(
            bytes[GRAPH_CONV_TAIL_TENSOR_AT as usize..GRAPH_CONV_TAIL_TENSOR_AT as usize + 8]
                .try_into()
                .expect("eight bytes")
        ),
        3000
    );
    assert!(block.tail_list().is_empty());
    // a block with no sum names no tensor
    let block = conv(GraphKernel::ConvPointwise)
        .with_tail(
            GraphKernel::ConvPointwise,
            4096,
            &[add],
            &[Some((1000, a_channel))],
        )
        .expect("a bias");
    let bytes = block.kernarg();
    assert_eq!(
        bytes[GRAPH_CONV_TAIL_TENSOR_AT as usize..GRAPH_CONV_TAIL_TENSOR_AT as usize + 8],
        [0; 8]
    );
    // refused: a second tensor, a product with a tensor, a tensor of other dimensions (one image
    // of the two, another plane), and a sum on any program but the wave
    for (ops, operands) in [
        (
            vec![add, add_right],
            vec![Some((0_u64, tensor)), Some((0, tensor))],
        ),
        (vec![(ChainKind::Mul, false)], vec![Some((0, tensor))]),
        (vec![add], vec![Some((0, &[1_u64, 11, 13, 13][..]))]),
        (vec![add], vec![Some((0, &[2_u64, 11, 13, 1][..]))]),
        (vec![add], vec![Some((0, &[2_u64, 11, 169][..]))]),
    ] {
        assert!(
            conv(GraphKernel::ConvPointwise)
                .with_tail(GraphKernel::ConvPointwise, 0, &ops, &operands)
                .is_err(),
            "{ops:?} {operands:?}"
        );
    }
    // the block's tail is the same words on every program that runs one: each takes the bias and
    // refuses the tensor
    for kernel in [
        GraphKernel::ConvDirect,
        GraphKernel::ConvDirectTile,
        GraphKernel::ConvDirectTileNarrow,
        GraphKernel::ConvDirectTileStrided,
        GraphKernel::ConvDepthwise,
        GraphKernel::ConvDepthwise3,
    ] {
        assert!(
            conv(GraphKernel::ConvPointwise)
                .with_tail(kernel, 0, &[add], &[Some((0, a_channel))])
                .is_ok(),
            "{kernel:?}"
        );
        assert!(
            conv(GraphKernel::ConvPointwise)
                .with_tail(kernel, 0, &[add], &[Some((0, tensor))])
                .is_err(),
            "{kernel:?}"
        );
    }
    assert!(
        conv(GraphKernel::ConvPointwise)
            .with_tail(
                GraphKernel::ConvPointwiseTile,
                0,
                &[add],
                &[Some((0, tensor))]
            )
            .is_err()
    );
}

/// **A Conv takes the Sigmoid behind it as its tail** (TF-P02-104): the eight Convs of [`sigmoid_tail_graph`] run
/// their programs (the four walks, the wave twice, both depthwise programs) with a Sigmoid in each tail, alone,
/// behind an Add, a Mul or the Relu, and before a Mul; no Sigmoid is left a dispatch of its own. With the tails
/// held off (`graph::ChainedTails`) the plan has seven dispatches more. The block takes the Sigmoid on the stream
/// alone, never with an operand.
#[test]
fn convs_take_a_sigmoid_as_their_tail() {
    use crate::emitter::graph_program::{ChainKind, ConvArguments, GraphConvShape};
    use crate::emitter::graph_program::{GRAPH_CONV_TAIL_FIELD_BITS, GRAPH_CONV_TAIL_SIGMOID};
    let lock = crate::plugin::executor::plugin_lock();
    let (program, offsets) = onnx_program(&sigmoid_tail_graph(), &[]);
    let plan = graph::card_plan(&program, offsets.clone(), 1, true).expect("planned");
    let chained = {
        let _switch = graph::ChainedTails::for_a_test(&lock);
        graph::card_plan(&program, offsets, 1, true).expect("planned")
    };
    println!(
        "sigmoid tail plan kernels={:?} operations={:?}\nchained kernels={:?}",
        plan.kernels(),
        plan.operations(),
        chained.kernels()
    );
    for (kernel, count) in [
        (GraphKernel::ConvDirectTileStrided, 1),
        (GraphKernel::ConvDirectTile, 1),
        (GraphKernel::ConvDirectTileStridedNarrow, 1),
        (GraphKernel::ConvDirectTileNarrow, 1),
        (GraphKernel::ConvPointwiseNarrow, 2),
        (GraphKernel::ConvDepthwise3, 1),
        (GraphKernel::ConvDepthwise, 1),
        (GraphKernel::Chain, 0),
        (GraphKernel::Add, 1),
        (GraphKernel::Unary, 0),
    ] {
        assert_eq!(count_of(&plan, kernel), count, "{kernel:?}");
        if !matches!(
            kernel,
            GraphKernel::Chain | GraphKernel::Add | GraphKernel::Unary
        ) {
            assert_eq!(count_of(&chained, kernel), count, "chained {kernel:?}");
        }
    }
    // the eight Convs, the MaxPool and the first of the two sums (the second is the last Conv's)
    assert_eq!(plan.dispatches(), 10);
    assert_eq!(chained.dispatches(), 17);
    assert_eq!(plan.unordered_hazards(&program), Vec::new());
    assert_eq!(chained.unordered_hazards(&program), Vec::new());
    // the block: a Sigmoid is an operation on the stream alone, its code in its field
    let shape = GraphConvShape {
        group: 1,
        kernel: [1, 1],
        pads: [0; 4],
        strides: [1, 1],
        dilations: [1, 1],
    };
    let sigmoid = ChainKind::Unary(crate::emitter::graph_program::UnaryOperation::Sigmoid);
    let args = || {
        ConvArguments::new(
            GraphKernel::ConvPointwise,
            0,
            0,
            0,
            None,
            false,
            &[1, 6, 4, 4],
            &[6, 6, 1, 1],
            shape,
        )
        .expect("a pointwise Conv")
    };
    let relu = ChainKind::Unary(crate::emitter::graph_program::UnaryOperation::Relu);
    let tail = args()
        .with_tail(
            GraphKernel::ConvPointwise,
            0,
            &[(relu, false), (sigmoid, false)],
            &[None, None],
        )
        .expect("a Relu and a Sigmoid");
    let block = tail.kernarg();
    let at = crate::emitter::graph_program::GRAPH_CONV_TAIL_AT as usize;
    let word = u32::from_le_bytes([block[at], block[at + 1], block[at + 2], block[at + 3]]);
    assert_eq!(
        word,
        crate::emitter::graph_program::GRAPH_CONV_TAIL_RELU
            | GRAPH_CONV_TAIL_SIGMOID << GRAPH_CONV_TAIL_FIELD_BITS
    );
    assert!(
        args()
            .with_tail(
                GraphKernel::ConvPointwise,
                0,
                &[(sigmoid, false)],
                &[Some((0, &[1, 6, 1, 1]))],
            )
            .is_err(),
        "a Sigmoid has no operand"
    );
    assert!(
        args()
            .with_tail(GraphKernel::ConvPointwise, 0, &[(sigmoid, true)], &[None])
            .is_err(),
        "a Sigmoid reads the stream alone"
    );
}

/// **A Conv takes the chain behind it as its tail**: the eight Convs of [`tail_graph`] run their
/// programs (the four walks, the wave twice, both depthwise programs) and of the two sums the first
/// is left an Add, the second being the last pointwise Conv's own (its tail's sum with a tensor of
/// its result's dimensions); with the tails held off (`graph::ChainedTails`) the plan has seven
/// dispatches more. On
/// the direct program a tail is taken only by a Conv a walk runs ([`tail_lowering_graph`]): a Conv
/// that is lowered to its patch matrix keeps its chain, and with the walks held off a Conv that took
/// a tail stays the direct program's, never lowered (the lowered Conv's product carries no tail). An
/// operand a seat computes ([`tail_computed_operand_graph`]) is no tail's, only a weight is: the
/// operands' addresses lie in the geometry buffer every seat reads. A tail's operand that is neither
/// one value a channel nor one for all is refused by the block (but the tensor a pointwise Conv
/// sums: [`a_pointwise_conv_takes_the_residual_sum_as_its_tail`]), and so are a seventh operation and
/// a kind the tail has not.
#[test]
fn convs_take_their_tails() {
    use crate::emitter::graph_program::{
        ChainKind, ConvArguments, GraphConvShape, conv_tail_operand_bytes,
    };
    let lock = crate::plugin::executor::plugin_lock();
    let (program, offsets) = onnx_program(&tail_graph(), &[]);
    let plan = graph::card_plan(&program, offsets.clone(), 1, true).expect("planned");
    let chained = {
        let _switch = graph::ChainedTails::for_a_test(&lock);
        graph::card_plan(&program, offsets, 1, true).expect("planned")
    };
    println!(
        "tail plan kernels={:?} operations={:?}\nchained kernels={:?}",
        plan.kernels(),
        plan.operations(),
        chained.kernels()
    );
    for (kernel, count) in [
        (GraphKernel::ConvDirectTileStrided, 1),
        (GraphKernel::ConvDirectTile, 1),
        (GraphKernel::ConvDirectTileStridedNarrow, 1),
        (GraphKernel::ConvDirectTileNarrow, 1),
        (GraphKernel::ConvPointwiseNarrow, 2),
        (GraphKernel::ConvDepthwise3, 1),
        (GraphKernel::ConvDepthwise, 1),
        (GraphKernel::Chain, 0),
        (GraphKernel::Add, 1),
        (GraphKernel::Unary, 0),
    ] {
        assert_eq!(count_of(&plan, kernel), count, "{kernel:?}");
        if !matches!(
            kernel,
            GraphKernel::Chain | GraphKernel::Add | GraphKernel::Unary
        ) {
            assert_eq!(count_of(&chained, kernel), count, "chained {kernel:?}");
        }
    }
    // the eight Convs, the MaxPool and the first of the two sums (the second is the last Conv's)
    assert_eq!(plan.dispatches(), 10);
    assert_eq!(count_of(&chained, GraphKernel::Chain), 7);
    assert_eq!(count_of(&chained, GraphKernel::Unary), 1);
    assert_eq!(chained.dispatches(), 17);
    assert_eq!(plan.unordered_hazards(&program), Vec::new());
    assert_eq!(chained.unordered_hazards(&program), Vec::new());

    let (program, offsets) = onnx_program(&tail_lowering_graph(), &[]);
    let plan = graph::card_plan(&program, offsets.clone(), 1, true).expect("planned");
    let direct = {
        let _switch = graph::DirectWalks::for_a_test(&lock);
        graph::card_plan(&program, offsets, 1, true).expect("planned")
    };
    println!(
        "tail lowering kernels={:?} direct={:?}",
        plan.kernels(),
        direct.kernels()
    );
    // the walk with its tail; the 5x5 Conv's patch matrix, its product and the chain of the two sums
    assert_eq!(count_of(&plan, GraphKernel::ConvDirectTileNarrow), 1);
    assert_eq!(count_of(&plan, GraphKernel::ConvPatches), 1);
    assert_eq!(count_of(&plan, GraphKernel::Chain), 1);
    assert_eq!(plan.dispatches(), 4);
    // the walks held off: the Conv that took the tail is the direct program's, the other is lowered
    assert_eq!(count_of(&direct, GraphKernel::ConvDirect), 1);
    assert_eq!(count_of(&direct, GraphKernel::ConvPatches), 1);
    assert_eq!(direct.dispatches(), 4);

    // an operand of the tail's shape that a seat computes is no tail's: the operands' addresses
    // lie in the geometry buffer every seat reads
    let (program, offsets) = onnx_program(&tail_computed_operand_graph(), &[]);
    let plan = graph::card_plan(&program, offsets, 1, true).expect("planned");
    println!("tail computed operand kernels={:?}", plan.kernels());
    assert_eq!(count_of(&plan, GraphKernel::ConvDirectTileNarrow), 1);
    assert_eq!(plan.dispatches(), 3);

    assert_eq!(conv_tail_operand_bytes(&[1, 6, 1, 1], 6), Some(4));
    assert_eq!(conv_tail_operand_bytes(&[6, 1, 1], 6), Some(4));
    assert_eq!(conv_tail_operand_bytes(&[1], 6), Some(0));
    assert_eq!(conv_tail_operand_bytes(&[], 6), Some(0));
    assert_eq!(conv_tail_operand_bytes(&[1, 1, 1, 1], 6), Some(0));
    assert_eq!(conv_tail_operand_bytes(&[6], 6), None);
    assert_eq!(conv_tail_operand_bytes(&[1, 6, 1, 50], 6), None);
    assert_eq!(conv_tail_operand_bytes(&[2, 6, 1, 1], 6), None);
    assert_eq!(conv_tail_operand_bytes(&[1, 3, 1, 1], 6), None);
    let conv = || {
        ConvArguments::new(
            GraphKernel::ConvPointwise,
            0,
            0,
            0,
            None,
            false,
            &[1, 6, 8, 8],
            &[6, 6, 1, 1],
            GraphConvShape {
                group: 1,
                kernel: [1, 1],
                pads: [0; 4],
                strides: [1, 1],
                dilations: [1, 1],
            },
        )
        .expect("a pointwise Conv")
    };
    let a_channel: &[u64] = &[1, 6, 1, 1];
    let add = (ChainKind::Add, false);
    assert!(
        conv()
            .with_tail(
                GraphKernel::ConvPointwise,
                0,
                &[add],
                &[Some((0, a_channel))]
            )
            .is_ok()
    );
    assert!(
        conv()
            .with_tail(
                GraphKernel::ConvPointwise,
                0,
                &[add; 6],
                &[Some((0, a_channel)); 6]
            )
            .is_ok()
    );
    assert!(
        conv()
            .with_tail(
                GraphKernel::ConvPointwise,
                0,
                &[add; 7],
                &[Some((0, a_channel)); 7]
            )
            .is_err()
    );
    assert!(
        conv()
            .with_tail(GraphKernel::ConvPointwise, 0, &[], &[])
            .is_err()
    );
    assert!(
        conv()
            .with_tail(
                GraphKernel::ConvPointwise,
                0,
                &[(ChainKind::Mul, false)],
                &[Some((0, &[1, 6, 8, 8]))]
            )
            .is_err()
    );
    assert!(
        conv()
            .with_tail(GraphKernel::ConvPointwise, 0, &[add], &[None])
            .is_err()
    );
    assert!(
        conv()
            .with_tail(
                GraphKernel::ConvPointwise,
                0,
                &[(ChainKind::Sub, false)],
                &[Some((0, a_channel))]
            )
            .is_err()
    );
    assert!(
        conv()
            .with_tail(
                GraphKernel::ConvPointwiseTile,
                0,
                &[add],
                &[Some((0, a_channel))]
            )
            .is_err()
    );
    assert!(
        conv()
            .with_silu(GraphKernel::ConvPointwise, false)
            .expect("a SiLU")
            .with_tail(
                GraphKernel::ConvPointwise,
                0,
                &[add],
                &[Some((0, a_channel))]
            )
            .is_err()
    );
}

// ---- the SiLU epilogue (TF-P02-080, YOLOX) ------------------------------------------------------

/// **A written graph of every Conv program followed by its SiLU** (`Sigmoid`, then `Mul` of the Conv's
/// result with it), in both Mul orders, each a branch reading an input port (so no SiLU's result can
/// take the bytes of the value its Conv reads): a lane pointwise Conv (`x8`, a bias, `x · σ`), a 5x5 Conv
/// of 200 patch rows (lowered, `σ · x`), a tiled pointwise Conv (`x64`, a bias), a 3x3 depthwise
/// (`σ · x`), a 5x5 depthwise with a bias, a grouped 3x3 (the direct program), and a last lane Conv whose
/// SiLU runs on into an Add of the Conv's result (a chain of three, which no epilogue takes); the seven
/// branches are summed. The weights are `weight(k)`; inputs `x8` `[1, 8, 16, 16]` and `x64`
/// `[1, 64, 16, 16]`, output `[1, 8, 16, 16]`.
pub(super) fn silu_graph(weight: impl Fn(usize) -> f32) -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{floats, model, node, value_info};
    let values = |count: usize, salt: usize| -> Vec<f32> {
        (0..count).map(|k| weight(k * 7 + salt)).collect()
    };
    let silu = |x: &str, sigmoid: &str, y: &str, sigmoid_first: bool| -> [Vec<u8>; 2] {
        let operands = if sigmoid_first {
            [sigmoid, x]
        } else {
            [x, sigmoid]
        };
        [
            node("Sigmoid", &[x], &[sigmoid], &[]),
            node("Mul", &operands, &[y], &[]),
        ]
    };
    let mut nodes = vec![node(
        "Conv",
        &["x8", "w1", "b1"],
        &["a"],
        &conv2d(1, 0, 1, 1),
    )];
    nodes.extend(silu("a", "sa", "a2", false));
    nodes.push(node("Conv", &["x8", "w2"], &["b"], &conv2d(5, 2, 1, 1)));
    nodes.extend(silu("b", "sb", "b2", true));
    nodes.push(node(
        "Conv",
        &["x64", "w3", "b3"],
        &["c"],
        &conv2d(1, 0, 1, 1),
    ));
    nodes.extend(silu("c", "sc", "c2", false));
    nodes.push(node("Conv", &["x8", "w4"], &["d"], &conv2d(3, 1, 1, 8)));
    nodes.extend(silu("d", "sd", "d2", true));
    nodes.push(node(
        "Conv",
        &["x8", "w5", "b5"],
        &["e"],
        &conv2d(5, 2, 1, 8),
    ));
    nodes.extend(silu("e", "se", "e2", false));
    nodes.push(node("Conv", &["x8", "w6"], &["f"], &conv2d(3, 1, 1, 2)));
    nodes.extend(silu("f", "sf", "f2", false));
    nodes.push(node("Conv", &["x8", "w7"], &["g"], &conv2d(1, 0, 1, 1)));
    nodes.extend(silu("g", "sg", "h", false));
    nodes.push(node("Add", &["h", "g"], &["k"], &[]));
    nodes.push(node("Add", &["a2", "b2"], &["s1"], &[]));
    nodes.push(node("Add", &["s1", "c2"], &["s2"], &[]));
    nodes.push(node("Add", &["s2", "d2"], &["s3"], &[]));
    nodes.push(node("Add", &["s3", "e2"], &["s4"], &[]));
    nodes.push(node("Add", &["s4", "f2"], &["s5"], &[]));
    nodes.push(node("Add", &["s5", "k"], &["y"], &[]));
    model(
        &nodes,
        &[
            floats("w1", &[8, 8, 1, 1], &values(64, 1)),
            floats("b1", &[8], &values(8, 2)),
            floats("w2", &[8, 8, 5, 5], &values(8 * 200, 3)),
            floats("w3", &[8, 64, 1, 1], &values(8 * 64, 4)),
            floats("b3", &[8], &values(8, 5)),
            floats("w4", &[8, 1, 3, 3], &values(8 * 9, 6)),
            floats("w5", &[8, 1, 5, 5], &values(8 * 25, 7)),
            floats("b5", &[8], &values(8, 8)),
            floats("w6", &[8, 4, 3, 3], &values(8 * 4 * 9, 9)),
            floats("w7", &[8, 8, 1, 1], &values(64, 10)),
        ],
        &[
            value_info("x8", &[1, 8, 16, 16]),
            value_info("x64", &[1, 64, 16, 16]),
        ],
        &value_info("y", &[1, 8, 16, 16]),
    )
}

/// **A Conv's SiLU runs as its epilogue**: in [`silu_graph`], each of the six Convs' `Sigmoid` and `Mul`
/// chain is gone into the Conv's dispatch (every program that has the epilogue: the pointwise
/// program, the product over a patch matrix, both depthwise programs and the direct one; and, with the
/// wave product held off, the tiled product and the direct program in its place), and the last SiLU, whose
/// chain runs on into an Add of the Conv's result, keeps its chain; the branches' sum is one chain. Each
/// fused Conv carries the barrier its chain carried; the staging stays the host's figure.
///
/// **Mutation.** Fuse a SiLU whose Conv result has another reader, drop the fused Conv's barrier, or let
/// the lowered Conv's product keep its chain: a figure below changes.
#[test]
fn a_convs_silu_runs_as_its_epilogue() {
    let _lock = crate::plugin::executor::plugin_lock();
    let bytes = silu_graph(|k| 0.01 * (k % 13) as f32 - 0.05);
    let (program, offsets) = onnx_program(&bytes, &[]);
    let plan = graph::card_plan(&program, offsets.clone(), 1, true).expect("planned");
    let kernels = plan.kernels();
    println!(
        "silu-epilogue plan kernels={kernels:?} barriers={:?}",
        plan.barriers()
    );
    assert_eq!(
        kernels[..9],
        [
            GraphKernel::ConvPointwiseNarrow,
            GraphKernel::ConvPatches,
            GraphKernel::ConvPointwiseNarrow,
            GraphKernel::ConvPointwiseNarrow,
            GraphKernel::ConvDepthwise3,
            GraphKernel::ConvDepthwise,
            GraphKernel::ConvDirect,
            GraphKernel::ConvPointwiseNarrow,
            GraphKernel::Chain,
        ]
    );
    assert_eq!(count_of(&plan, GraphKernel::Chain), 2);
    // the sum of the branches: one chain of Adds
    assert_eq!(kernels[9..], [GraphKernel::Chain]);
    let barriers = plan.barriers();
    assert!((0..9).all(|index| barriers.contains(&index)));
    assert_eq!(
        Some(plan.staging_bytes()),
        program_host_staging_bytes(&program, 1, true)
    );
    // the chained plan: one chain a SiLU, the Convs as before; the first branch's chain runs on into
    // the Adds of the sum (members need not be neighbours), so one chain fewer than SiLUs and sums
    let chained = {
        let _switch = graph::ChainedSilu::for_a_test(&_lock);
        graph::card_plan(&program, offsets.clone(), 1, true).expect("planned")
    };
    println!("silu-chained plan kernels={:?}", chained.kernels());
    assert_eq!(count_of(&chained, GraphKernel::Chain), 2 + 6 - 1);
    assert_eq!(chained.dispatches(), plan.dispatches() + 5);
    // the programs before the wave product (the other side of the card's A/B): the tiled product on the
    // 64-channel Conv and over the patch matrix, the direct program on the 8-channel pointwise Convs
    let tiled = {
        let _switch = graph::TiledProducts::for_a_test(&_lock);
        graph::card_plan(&program, offsets, 1, true).expect("planned")
    };
    assert_eq!(
        tiled.kernels()[..9],
        [
            GraphKernel::ConvDirect,
            GraphKernel::ConvPatches,
            GraphKernel::ConvPointwiseTile,
            GraphKernel::ConvPointwiseTile,
            GraphKernel::ConvDepthwise3,
            GraphKernel::ConvDepthwise,
            GraphKernel::ConvDirect,
            GraphKernel::ConvDirect,
            GraphKernel::Chain,
        ]
    );
    assert_eq!(tiled.barriers(), plan.barriers());
}

// ---- merged copies (TF-P02-080, YOLOX's Focus and head) ----------------------------------------

/// **A written graph of YOLOX's copies**: a Focus (`x` `[1, 3, 8, 8]` sliced by rows and columns of step
/// two, each a Slice of a Slice, the four quarters concatenated on the channels in YOLOX's order) into
/// `f` `[1, 12, 4, 4]`; then a head of two levels, each the Concat on the channels of a value and its
/// Sigmoid (`f`; a 2x2 MaxPool of `f`), reshaped to `[1, 24, h · w]` and concatenated on the last axis
/// into `[1, 24, 20]`, transposed to the output `[1, 20, 24]`.
pub(super) fn copies_graph() -> Vec<u8> {
    copies_graph_of(1)
}

/// [`copies_graph`] over a batch of `batch` images: `x` `[batch, 3, 8, 8]`, the output
/// `[batch, 20, 24]`.
pub(super) fn copies_graph_of(batch: u64) -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{int64s, ints_attribute, model, node, value_info};
    let n = i64::try_from(batch).expect("batch");
    let mut nodes = Vec::new();
    let mut constants = Vec::new();
    let mut slice = |input: &str, output: &str, axis: i64, start: i64| {
        let names = [
            format!("{output}_starts"),
            format!("{output}_ends"),
            format!("{output}_axes"),
            format!("{output}_steps"),
        ];
        for (name, value) in names.iter().zip([start, i64::MAX, axis, 2]) {
            constants.push(int64s(name, &[1], &[value]));
        }
        nodes.push(node(
            "Slice",
            &[input, &names[0], &names[1], &names[2], &names[3]],
            &[output],
            &[],
        ));
    };
    for (quarter, (row, column)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
        let rows = format!("rows{quarter}");
        slice("x", &rows, 2, row);
        slice(&rows, &format!("q{quarter}"), 3, column);
    }
    nodes.push(node(
        "Concat",
        &["q0", "q1", "q2", "q3"],
        &["f"],
        &[super::graph_card_tests::onnx_writer::int_attribute(
            "axis", 1,
        )],
    ));
    let concat = |axis: i64| {
        vec![super::graph_card_tests::onnx_writer::int_attribute(
            "axis", axis,
        )]
    };
    nodes.push(node("Sigmoid", &["f"], &["fs"], &[]));
    nodes.push(node("Concat", &["f", "fs"], &["level1"], &concat(1)));
    nodes.push(node("Reshape", &["level1", "shape1"], &["flat1"], &[]));
    nodes.push(node(
        "MaxPool",
        &["f"],
        &["g"],
        &[
            ints_attribute("kernel_shape", &[2, 2]),
            ints_attribute("strides", &[2, 2]),
        ],
    ));
    nodes.push(node("Sigmoid", &["g"], &["gs"], &[]));
    nodes.push(node("Concat", &["g", "gs"], &["level2"], &concat(1)));
    nodes.push(node("Reshape", &["level2", "shape2"], &["flat2"], &[]));
    nodes.push(node("Concat", &["flat1", "flat2"], &["levels"], &concat(2)));
    nodes.push(node(
        "Transpose",
        &["levels"],
        &["y"],
        &[ints_attribute("perm", &[0, 2, 1])],
    ));
    constants.push(int64s("shape1", &[3], &[n, 24, 16]));
    constants.push(int64s("shape2", &[3], &[n, 24, 4]));
    model(
        &nodes,
        &constants,
        &[value_info("x", &[batch, 3, 8, 8])],
        &value_info("y", &[batch, 20, 24]),
    )
}

/// **A split block as the YOLO detectors write it**, with what keeps a copy a copy: `y = Sigmoid(x)`
/// over `[1, 32, 8, 8]`, its two halves `a` and `b` (Slices on the channel axis), `c = Sigmoid(b)`,
/// `r = Concat(a, b, c)`; then `d = Mul(b, c)`, which reads both after they were joined, and
/// `s = Concat(x, d, c)`, whose first operand is the input port and whose last already lies in `r`; the
/// output is `Concat(MaxPool(r), MaxPool(s))`, `[1, 112, 4, 4]`.
pub(super) fn placed_graph() -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{
        int_attribute, int64s, ints_attribute, model, node, value_info,
    };
    let mut nodes = Vec::new();
    let mut constants = Vec::new();
    let mut slice = |nodes: &mut Vec<Vec<u8>>, output: &str, start: i64, end: i64| {
        let names = [
            format!("{output}_starts"),
            format!("{output}_ends"),
            format!("{output}_axes"),
            format!("{output}_steps"),
        ];
        for (name, value) in names.iter().zip([start, end, 1, 1]) {
            constants.push(int64s(name, &[1], &[value]));
        }
        nodes.push(node(
            "Slice",
            &["y", &names[0], &names[1], &names[2], &names[3]],
            &[output],
            &[],
        ));
    };
    nodes.push(node("Sigmoid", &["x"], &["y"], &[]));
    slice(&mut nodes, "a", 0, 16);
    slice(&mut nodes, "b", 16, 32);
    let axis = || vec![int_attribute("axis", 1)];
    let pool = || {
        vec![
            ints_attribute("kernel_shape", &[2, 2]),
            ints_attribute("strides", &[2, 2]),
        ]
    };
    nodes.push(node("Sigmoid", &["b"], &["c"], &[]));
    nodes.push(node("Concat", &["a", "b", "c"], &["r"], &axis()));
    nodes.push(node("Mul", &["b", "c"], &["d"], &[]));
    nodes.push(node("Concat", &["x", "d", "c"], &["s"], &axis()));
    nodes.push(node("MaxPool", &["r"], &["t"], &pool()));
    nodes.push(node("MaxPool", &["s"], &["u"], &pool()));
    nodes.push(node("Concat", &["t", "u"], &["out"], &axis()));
    model(
        &nodes,
        &constants,
        &[value_info("x", &[1, 32, 8, 8])],
        &value_info("out", &[1, 112, 4, 4]),
    )
}

/// **The copies that are one run of bytes go** in [`placed_graph`] (`place_steps` over the shared
/// `place_copies`): both Slices and the three parts of `r` (`y` is written where `r` lies and `c`
/// behind it), and `d`'s part of `s`; the input's part of `s` and `c`'s (it lies in `r`) stay copies,
/// as the output port's two parts do. The arena holds `r`, `s` and the two pooled values at most, where
/// the unplaced plan held `y`, `a`, `b` and `c` beside them.
///
/// **Mutation.** Place a part whose operand is the input port, or one whose owner lies in another
/// result already: a figure below changes (and the card control's bytes do).
#[test]
fn contiguous_copies_are_placed() {
    let lock = crate::plugin::executor::plugin_lock();
    let (program, offsets) = onnx_program(&placed_graph(), &[]);
    let plan = graph::card_plan(&program, offsets.clone(), 1, true).expect("planned");
    let unplaced = {
        let _switch = graph::UnplacedCopies::for_a_test(&lock);
        graph::card_plan(&program, offsets, 1, true).expect("planned")
    };
    println!(
        "placed-copies plan operations={:?} barriers={:?} unplaced={:?} arena={} unplaced_arena={}",
        plan.operations(),
        plan.barriers(),
        unplaced.operations(),
        plan.arena_bytes(),
        unplaced.arena_bytes()
    );
    let named = |list: &[String], name: &str| list.iter().filter(|op| *op == name).count();
    assert_eq!(named(&unplaced.operations(), "Slice"), 2);
    assert_eq!(named(&unplaced.operations(), "ConcatPart"), 8);
    assert_eq!(named(&plan.operations(), "Slice"), 0);
    assert_eq!(named(&plan.operations(), "ConcatPart"), 4);
    assert_eq!(plan.dispatches(), unplaced.dispatches() - 6);
    assert!(plan.arena_bytes() < unplaced.arena_bytes());
    // a list with no such copy keeps its plan: YuNet's arena is the figure of every earlier control
    let (head, yunet) = yunet_program();
    let plan = graph::card_plan(&yunet, weight_offsets(&head), 1, true).expect("planned");
    let unplaced = {
        let _switch = graph::UnplacedCopies::for_a_test(&lock);
        graph::card_plan(&yunet, weight_offsets(&head), 1, true).expect("planned")
    };
    assert_eq!(plan.operations(), unplaced.operations());
    assert_eq!(plan.barriers(), unplaced.barriers());
    assert_eq!(plan.arena_bytes(), unplaced.arena_bytes());
}

/// **YOLOX's copies merged** in [`copies_graph`]: the Focus's eight Slices and four Concat parts are
/// one strided view of `x` (the Concat axis split into the quarter's column and row: firsts `0, 8, 1,
/// 9`), and each head level's two Concat parts write straight into the `[1, 24, 20]` Concat, whose own
/// two parts go; the separate plan has every copy.
///
/// **Mutation.** Merge Slices whose result has another reader, swap the radices of the view, keep an
/// outer part a level now writes, or drop the barrier of the dispatch after the outer Concat: a figure
/// below changes (and the card control's bytes do).
#[test]
fn yoloxs_copies_merge() {
    let lock = crate::plugin::executor::plugin_lock();
    let (program, offsets) = onnx_program(&copies_graph(), &[]);
    let plan = graph::card_plan(&program, offsets.clone(), 1, true).expect("planned");
    // the separate plan with every copy a dispatch: `place_steps` takes eight of them otherwise (and
    // none of the merged plan's, whose copies are strided or scattered)
    let separate = {
        let _switch = graph::SeparateCopies::for_a_test(&lock);
        let _unplaced = graph::UnplacedCopies::for_a_test(&lock);
        graph::card_plan(&program, offsets, 1, true).expect("planned")
    };
    println!(
        "merged-copies plan operations={:?} barriers={:?} separate={:?}",
        plan.operations(),
        plan.barriers(),
        separate.operations()
    );
    let operations = plan.operations();
    let named = |list: &[String], name: &str| list.iter().filter(|op| *op == name).count();
    assert_eq!(named(&operations, "StridedView"), 1);
    assert_eq!(named(&operations, "Slice"), 0);
    assert_eq!(named(&operations, "ConcatInto"), 4);
    assert_eq!(named(&separate.operations(), "Slice"), 8);
    assert_eq!(named(&separate.operations(), "ConcatInto"), 0);
    assert_eq!(plan.dispatches(), separate.dispatches() - 11 - 2);
    assert_eq!(operations.first().map(String::as_str), Some("StridedView"));
    // the Transpose after the outer Concat waits for every earlier dispatch
    assert!(plan.barriers().contains(&(plan.dispatches() - 1)));
    assert_eq!(
        Some(plan.staging_bytes()),
        program_host_staging_bytes(&program, 1, true)
    );
}

// ---- the barriers of the rewritten list (the review of the SiLU epilogue and the copy merges) ----

/// **A graph whose fused SiLU Conv's input is overwritten right after it** (the review of
/// TF-P02-080's SiLU epilogue). `x` `[1, 32, 16, 16]` (a Conv of the input port) feeds two 1x1 Convs,
/// each followed by its SiLU: `a` (32 channels) and `b` (64 channels); `x` dies at the second. Then `m`
/// (a 1x1 Conv of `a`, 32 channels) and `y = m + Conv(GlobalAveragePool(b))`.
///
/// The arena plan (first fit, node order) puts `x` at offset 0; the second Conv's result and its
/// Sigmoid (64 channels each) do not fit the hole `x` leaves, so they and `b` lie past it, and `m`
/// takes `x`'s bytes. In the chained list `m`'s Conv is ordered against `b`'s chain alone, which reads
/// and writes none of those bytes: no barrier. Once the chain is the Conv's epilogue, that Conv reads
/// `x` and `m`'s Conv writes `x`'s bytes right after it.
pub(super) fn silu_overwrite_graph() -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{floats, model, node, value_info};
    let weights = |count: usize, salt: usize| -> Vec<f32> {
        (0..count)
            .map(|k| ((k * 7 + salt) % 17) as f32 / 16.0 - 0.5)
            .collect()
    };
    let nodes = vec![
        node("Conv", &["in", "w0"], &["x"], &conv2d(1, 0, 1, 1)),
        node("Conv", &["x", "wa", "ba"], &["ca"], &conv2d(1, 0, 1, 1)),
        node("Sigmoid", &["ca"], &["sa"], &[]),
        node("Mul", &["ca", "sa"], &["a"], &[]),
        node("Conv", &["x", "wb", "bb"], &["cb"], &conv2d(1, 0, 1, 1)),
        node("Sigmoid", &["cb"], &["sb"], &[]),
        node("Mul", &["cb", "sb"], &["b"], &[]),
        node("Conv", &["a", "wm"], &["m"], &conv2d(1, 0, 1, 1)),
        node("GlobalAveragePool", &["b"], &["g"], &[]),
        node("Conv", &["g", "wg"], &["h"], &conv2d(1, 0, 1, 1)),
        node("Add", &["m", "h"], &["y"], &[]),
    ];
    let dims = [1, 32, 16, 16];
    model(
        &nodes,
        &[
            floats("w0", &[32, 32, 1, 1], &weights(1024, 1)),
            floats("wa", &[32, 32, 1, 1], &weights(1024, 2)),
            floats("ba", &[32], &weights(32, 3)),
            floats("wb", &[64, 32, 1, 1], &weights(2048, 4)),
            floats("bb", &[64], &weights(64, 5)),
            floats("wm", &[32, 32, 1, 1], &weights(1024, 6)),
            floats("wg", &[32, 64, 1, 1], &weights(2048, 7)),
        ],
        &[value_info("in", &dims)],
        &value_info("y", &dims),
    )
}

/// **The barriers are ordered over the list that runs**: in [`silu_overwrite_graph`] both SiLUs are
/// their Convs' epilogues, a later dispatch writes bytes of the value a fused Conv reads (the hazard
/// the fold opens is there, so the control is not vacuous), and a barrier stands between them; no pair
/// of dispatches of this plan, of [`silu_graph`]'s, of [`copies_graph`]'s, or of the real detectors'
/// (where present) is left unordered ([`graph::CardPlan::unordered_hazards`], pairwise, apart from
/// the greedy walk that placed the barriers).
///
/// **Mutation.** Keep the barriers the rewrites carried without ordering the list again: the fused
/// Conv's overwrite is unordered and the first assertion fails.
#[test]
fn the_barriers_follow_the_rewritten_list() {
    let _lock = crate::plugin::executor::plugin_lock();
    {
        let (program, offsets) = onnx_program(&silu_overwrite_graph(), &[]);
        let plan = graph::card_plan(&program, offsets, 1, true).expect("planned");
        let overwritten = plan.silu_convs_overwritten(&program);
        println!(
            "silu-overwrite kernels={:?} operations={:?} barriers={:?} overwritten={overwritten:?}",
            plan.kernels(),
            plan.operations(),
            plan.barriers()
        );
        assert_eq!(plan.unordered_hazards(&program), Vec::new());
        assert!(!overwritten.is_empty(), "the overlap is planned");
        assert_eq!(count_of(&plan, GraphKernel::Chain), 0, "both SiLUs fused");
    }
    let written: [(&str, Vec<u8>); 2] = [
        ("silu", silu_graph(|k| 0.01 * (k % 13) as f32 - 0.05)),
        ("copies", copies_graph()),
    ];
    for (name, bytes) in written {
        let (program, offsets) = onnx_program(&bytes, &[]);
        let plan = graph::card_plan(&program, offsets, 1, true).expect("planned");
        assert_eq!(plan.unordered_hazards(&program), Vec::new(), "{name}");
    }
    for (path, bindings) in [
        (
            tenta_test_models::path("onnx/yolox-tiny/yolox_tiny.onnx"),
            &[][..],
        ),
        (
            tenta_test_models::path("onnx/ppocrv5/ppocrv5_det.onnx"),
            &[
                ("DynamicDimension.0", 1),
                ("DynamicDimension.1", 960),
                ("DynamicDimension.2", 960),
            ][..],
        ),
        (
            tenta_test_models::path("onnx/yunet/face_detection_yunet_2023mar.onnx"),
            &[][..],
        ),
    ] {
        let Ok(file) = std::fs::read(path) else {
            println!("{path} is not on this machine; skipped");
            continue;
        };
        let (program, offsets) = onnx_program(&file, bindings);
        let plan = graph::card_plan(&program, offsets, 1, true).expect("planned");
        println!(
            "ordered {path} dispatches={} barriers={}",
            plan.dispatches(),
            plan.barriers().len()
        );
        assert_eq!(plan.unordered_hazards(&program), Vec::new(), "{path}");
    }
}

/// **An outer Concat that names one inner Concat twice keeps its own parts** (the review of the
/// nested-Concat merge): the input ports `a`, `b` `[1, 1, 4]`, `inner = Concat(a, b, axis 1)` `[1, 2, 4]`, `outer =
/// Concat(inner, inner, axis 2)` `[1, 2, 8]`, the output `Relu(outer)`. The inner parts can be written at
/// one place only, so nothing is rewritten: no `ConcatInto`, and both outer parts stay.
///
/// **Mutation.** Drop the repeated-operand refusal: the inner parts are written at offset 0 alone, the
/// outer's second half is never written, and the counts below change.
pub(super) fn repeated_inner_concat_graph() -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{int_attribute, model, node, value_info};
    model(
        &[
            node(
                "Concat",
                &["a", "b"],
                &["inner"],
                &[int_attribute("axis", 1)],
            ),
            node(
                "Concat",
                &["inner", "inner"],
                &["outer"],
                &[int_attribute("axis", 2)],
            ),
            node("Relu", &["outer"], &["y"], &[]),
        ],
        &[],
        &[value_info("a", &[1, 1, 4]), value_info("b", &[1, 1, 4])],
        &value_info("y", &[1, 2, 8]),
    )
}

#[test]
fn an_inner_concat_named_twice_is_not_scattered() {
    let lock = crate::plugin::executor::plugin_lock();
    let (program, offsets) = onnx_program(&repeated_inner_concat_graph(), &[]);
    let plan = graph::card_plan(&program, offsets.clone(), 1, true).expect("planned");
    let separate = {
        let _switch = graph::SeparateCopies::for_a_test(&lock);
        graph::card_plan(&program, offsets, 1, true).expect("planned")
    };
    println!(
        "repeated-inner plan operations={:?} separate={:?}",
        plan.operations(),
        separate.operations()
    );
    let named = |list: &[String], name: &str| list.iter().filter(|op| *op == name).count();
    assert_eq!(named(&plan.operations(), "ConcatInto"), 0);
    assert_eq!(named(&plan.operations(), "ConcatPart"), 4);
    assert_eq!(plan.dispatches(), separate.dispatches());
    assert_eq!(plan.operations(), separate.operations());
    assert_eq!(plan.unordered_hazards(&program), Vec::new());
}

/// **A Conv whose result has a reader past its SiLU keeps its chain** (the review's low-severity
/// gap): `c = Conv(x)`, `s = Sigmoid(c)`, `y1 = Mul(c, s)`, and `y2 = MaxPool(c)`; `c` is read by the
/// MaxPool too, so the Conv cannot write `y1` in its place and the chain stays.
pub(super) fn silu_with_another_reader_graph() -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{floats, ints_attribute, model, node, value_info};
    model(
        &[
            node("Conv", &["x", "w"], &["c"], &conv2d(1, 0, 1, 1)),
            node("Sigmoid", &["c"], &["s"], &[]),
            node("Mul", &["c", "s"], &["y1"], &[]),
            node(
                "MaxPool",
                &["c"],
                &["p"],
                &[
                    ints_attribute("kernel_shape", &[1, 1]),
                    ints_attribute("strides", &[1, 1]),
                ],
            ),
            node("Add", &["y1", "p"], &["y"], &[]),
        ],
        &[floats(
            "w",
            &[8, 8, 1, 1],
            &(0..64)
                .map(|k| (k % 9) as f32 / 8.0 - 0.5)
                .collect::<Vec<_>>(),
        )],
        &[value_info("x", &[1, 8, 16, 16])],
        &value_info("y", &[1, 8, 16, 16]),
    )
}

#[test]
fn a_silu_whose_conv_result_has_another_reader_stays_chained() {
    let lock = crate::plugin::executor::plugin_lock();
    let (program, offsets) = onnx_program(&silu_with_another_reader_graph(), &[]);
    let plan = graph::card_plan(&program, offsets.clone(), 1, true).expect("planned");
    let chained = {
        let _switch = graph::ChainedSilu::for_a_test(&lock);
        graph::card_plan(&program, offsets, 1, true).expect("planned")
    };
    println!(
        "silu-reader plan kernels={:?} operations={:?}",
        plan.kernels(),
        plan.operations()
    );
    assert_eq!(plan.operations(), chained.operations());
    assert_eq!(plan.kernels(), chained.kernels());
    assert!(
        plan.operations()
            .iter()
            .zip(plan.kernels())
            .any(|(op, kernel)| op == "Chain" && kernel == GraphKernel::Chain)
    );
    assert_eq!(plan.unordered_hazards(&program), Vec::new());
}

/// **[`copies_graph`] over a batch of two merges as over one** (the review's low-severity gap): the
/// Focus is one strided view of `x` `[2, 3, 8, 8]` and both head levels write into the outer Concat,
/// the same 13 dispatches fewer than the separate plan; no pair is left unordered.
#[test]
fn yoloxs_copies_merge_over_a_batch_of_two() {
    let lock = crate::plugin::executor::plugin_lock();
    let (program, offsets) = onnx_program(&copies_graph_of(2), &[]);
    let plan = graph::card_plan(&program, offsets.clone(), 1, true).expect("planned");
    let separate = {
        let _switch = graph::SeparateCopies::for_a_test(&lock);
        graph::card_plan(&program, offsets, 1, true).expect("planned")
    };
    let operations = plan.operations();
    let named = |list: &[String], name: &str| list.iter().filter(|op| *op == name).count();
    assert_eq!(named(&operations, "StridedView"), 1);
    assert_eq!(named(&operations, "ConcatInto"), 4);
    assert_eq!(plan.dispatches(), separate.dispatches() - 13);
    assert_eq!(plan.unordered_hazards(&program), Vec::new());
}

// ---- an input port of bytes (the ADR-0045 amendment of 2026-11-30, the byte input) ---------------

/// A model fed an image: `[batch, 3, 40, 40]` through a 3x3 convolution, summed with a second, float port. With `bytes`
/// the image is a port of bytes behind which `Cast`, `Div`, `Sub` and `Div` stand; without, it is the float port `x`.
fn image_graph(batch: u64, bytes: bool) -> Vec<u8> {
    use super::graph_card_tests::onnx_writer::{
        floats, int_attribute, model, node, value_info, value_info_of,
    };
    let values =
        |count: usize| -> Vec<f32> { (0..count).map(|k| (k % 7) as f32 / 5.0 - 0.6).collect() };
    let mut nodes = Vec::new();
    let mut weights = vec![
        floats("w", &[4, 3, 3, 3], &values(108)),
        floats("b", &[4], &values(4)),
    ];
    let image = if bytes {
        nodes.extend([
            node("Cast", &["image"], &["values"], &[int_attribute("to", 1)]),
            node("Div", &["values", "divisor"], &["scaled"], &[]),
            node("Sub", &["scaled", "mean"], &["centred"], &[]),
            node("Div", &["centred", "std"], &["x"], &[]),
        ]);
        weights.extend([
            floats("divisor", &[1, 1, 1, 1], &[255.0]),
            floats("mean", &[1, 3, 1, 1], &[0.485, 0.456, 0.406]),
            floats("std", &[1, 3, 1, 1], &[0.229, 0.224, 0.225]),
        ]);
        value_info_of("image", &[batch, 3, 40, 40], 2)
    } else {
        value_info("x", &[batch, 3, 40, 40])
    };
    nodes.extend([
        node("Conv", &["x", "w", "b"], &["h"], &conv2d(3, 1, 1, 1)),
        node("Add", &["h", "shift"], &["y"], &[]),
    ]);
    model(
        &nodes,
        &weights,
        &[image, value_info("shift", &[1, 4, 1, 1])],
        &value_info("y", &[batch, 4, 40, 40]),
    )
}

/// An ONNX file's program as AMD's table admits it, and its weights' offsets.
fn amd_program(file: &[u8]) -> (GraphProgram, Vec<u64>) {
    use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};
    use tenta_schedule::graph::{AMD_QUEUE_BACKEND_ID, backend_realizations};
    let mut construction =
        prepare_onnx_graph(file, Vec::new(), &OnnxGraphAllowance::DEFAULT).expect("a graph");
    build_onnx_graph(&mut construction).expect("built");
    let artifact = construction.result().expect("an artifact");
    let profile = artifact.profile().clone();
    let (head, _) = decode_onnx_graph_head(artifact.head(), &profile, &OnnxGraphParseLimits::FIXED)
        .expect("a head");
    let table = backend_realizations(AMD_QUEUE_BACKEND_ID);
    let program = admit(profile.version, &head, &table, 1).expect("admitted");
    (program, weight_offsets(&head))
}

/// **A port of bytes plans as its table and a lookup a channel, inside what the host charged** (ADR-0045 amendment of
/// 2026-11-30, the byte input). The plan of the byte graph runs the float graph's dispatches and no other (the four nodes
/// behind the port are no dispatch); the request's staging is the admitted program's, a byte an element, the float port
/// behind the bytes; the pinned staging and the geometry are the host's figures of the admitted program; a seat's device
/// buffer is the float graph's and one page more, the table (256 `f32` a channel) and the lookups' argument blocks, which
/// lie past the copies' tails. A batch whose lookups pass the cap is refused, and the shared GPU table refuses the port.
///
/// **Mutation.** Plan the staging by the folded program, lay a request out by it, lay the table over the copies' tails,
/// count a lookup a port, take any batch, or plan a table as an output: an assertion fails.
#[test]
fn a_port_of_bytes_plans_its_table_and_lookups_inside_the_hosts_figures() {
    let (float_program, float_offsets) = amd_program(&image_graph(1, false));
    let float = graph::card_plan(&float_program, float_offsets, 2, true).expect("the float plan");
    let (admitted, offsets) = amd_program(&image_graph(1, true));
    assert_eq!(admitted.dtypes[0], 100, "the admitted port is a byte");
    let (folded, plan) =
        graph::card_plan_of(&admitted, offsets.clone(), 2, true).expect("the byte plan");
    assert_eq!(
        folded.dtypes[0], 66,
        "the folded port holds the table's values"
    );
    assert_eq!(folded.nodes.len(), admitted.nodes.len() - 4);
    assert_eq!(plan.kernels(), float.kernels());
    assert_eq!(plan.operations(), float.operations());
    assert_eq!(plan.arena(), float.arena());
    // the request: 4,800 bytes of image, then the float port on its own alignment
    let wire = StagingLayout::of(&admitted).expect("the wire layout");
    assert_eq!(plan.wire_inputs(), [(100, 0), (66, wire.inputs[1])]);
    assert!(wire.inputs[1] >= 4_800 && wire.inputs[1] < 4 * 4_800);
    assert_eq!(
        Some(plan.staging_bytes()),
        program_host_staging_bytes(&admitted, 2, true)
    );
    assert_eq!(
        Some(plan.geometry_bytes()),
        tenta_schedule::graph::program_geometry_bytes(&admitted, true)
    );
    // the card: the float graph's seat, and a page of the table and the three lookups' blocks
    let [(port, lookups, table_at, blocks_at)] = plan.byte_lookups()[..] else {
        panic!("one port of bytes");
    };
    assert_eq!((port, lookups), (0, 3));
    assert_eq!(blocks_at, table_at + 3 * 1_024);
    assert_eq!(table_at % 4_096, 0);
    assert_eq!(plan.seat_device_bytes(), float.seat_device_bytes() + 4_096);
    assert_eq!(table_at + 4_096, plan.seat_device_bytes());
    // a batch of six images is eighteen lookups: past the cap
    let (wide, wide_offsets) = amd_program(&image_graph(6, true));
    assert!(matches!(
        graph::card_plan_of(&wide, wide_offsets, 1, true),
        Err(CardGraphError::Unsupported(
            "a port of bytes past its lookups"
        ))
    ));
    let (five, five_offsets) = amd_program(&image_graph(5, true));
    let (_, five) = graph::card_plan_of(&five, five_offsets, 1, true).expect("fifteen lookups");
    assert_eq!(five.byte_lookups()[0].1, 15);
    // a table that is the model's answer has no place an output is read from
    let cast_alone = {
        use super::graph_card_tests::onnx_writer::{
            int_attribute, model, node, value_info, value_info_of,
        };
        model(
            &[node("Cast", &["image"], &["y"], &[int_attribute("to", 1)])],
            &[],
            &[value_info_of("image", &[1, 3, 40, 40], 2)],
            &value_info("y", &[1, 3, 40, 40]),
        )
    };
    let (alone, alone_offsets) = amd_program(&cast_alone);
    assert!(matches!(
        graph::card_plan_of(&alone, alone_offsets, 1, true),
        Err(CardGraphError::Unsupported(
            "an output port that is a port of bytes' table"
        ))
    ));
    // a float program is its own fold
    let (same, plain) = graph::card_plan_of(
        &float_program,
        amd_program(&image_graph(1, false)).1,
        2,
        true,
    )
    .expect("no port of bytes");
    assert_eq!(same, float_program);
    assert_eq!(plain.byte_lookups(), []);
    assert_eq!(plain.seat_device_bytes(), float.seat_device_bytes());
    // every other GPU backend's table refuses the port until its kernel lands
    let refused = {
        use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};
        let file = image_graph(1, true);
        let mut construction =
            prepare_onnx_graph(&file, Vec::new(), &OnnxGraphAllowance::DEFAULT).expect("a graph");
        build_onnx_graph(&mut construction).expect("built");
        let artifact = construction.result().expect("an artifact");
        let profile = artifact.profile().clone();
        let (head, _) =
            decode_onnx_graph_head(artifact.head(), &profile, &OnnxGraphParseLimits::FIXED)
                .expect("a head");
        admit(profile.version, &head, &GPU_F32_REALIZATIONS, 1)
    };
    assert_eq!(
        refused,
        Err(tenta_schedule::graph::GraphRefusal::PortDtype { port: 0 })
    );
}
