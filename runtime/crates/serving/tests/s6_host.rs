// =============================================================================
// File: s6_host.rs
// Description: The host half of TF-P02-080 S6 (slice S6-A), driven through GraphSession and the
//              CPU plugin in this process and in a worker process: the GPU realization ids refuse
//              a head naming an unregistered operation before any plugin call (C1), and a
//              two-tier graph account charges a load's arenas and span to its device limit and the
//              host-computed pinned staging to its host limit (packet §8, C9/C35 host half).
// Example: cargo test -p tenta-serving --features fixture --test s6_host
// =============================================================================

//! **Why the CPU plugin.** No GPU backend offers group 21 until its own slice flips the capability
//! (S6-AMD-2, S6-MTL-2), and the default gate opens no card. The host's two-tier rule is about the
//! account the host builds from a device's report, not about the plugin: a test that builds a
//! two-tier account and loads through the CPU plugin exercises the host path a GPU load takes,
//! byte for byte, in both hosting modes. What the backend allocates for the same figure is
//! S6-AMD-2's control C35.

use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::Arc;
use tenta_serving::graph::{GraphSession, GraphSessionRefusal, GraphStep};
use tenta_serving::graph_charges::{GraphAccountLimits, GraphCharges, GraphTier};

// The shared harness also serves the run and allocation controls of other suites; this one
// opens sessions and loads only.
#[allow(dead_code)]
#[path = "common/graph_host.rs"]
mod graph_host;
use graph_host::{Hosted, both_modes};

#[test]
#[ignore = "the typed worker half, launched by the graph controls"]
fn typed_worker_main() {
    graph_host::worker_main();
}

/// A host limit no test load reaches.
const AMPLE: u64 = 1 << 40;
/// YuNet's pinned staging at one seat (packet §8 table; `tenta-schedule`'s C35 host half).
const YUNET_PINNED: u64 = 5_472_256;
/// YuNet's geometry blocks, built on the host for the 14 gather dispatches before they reach the
/// device (S6-AMD-2 decision (4)): twelve port writes of 256 bytes, and the two F2 Adds with their
/// Resize maps, 256 + 320 and 256 + 640 bytes.
const YUNET_GEOMETRY: u64 = 12 * 256 + (256 + 320) + (256 + 640);
/// The output storage a YuNet load keeps a seat of for its next runs: 8,400 anchors of 16 binary32 values over twelve ports, and
/// each port's 8 bytes of alignment. Host memory on either account.
const YUNET_KEPT: u64 = 8_400 * 16 * 4 + 12 * 8;
/// What a two-tier YuNet load holds on the account's host side: the pinned staging, the
/// geometry blocks and the kept output storage.
const YUNET_HOST_PART: u64 = YUNET_STAGING + YUNET_KEPT;
/// The pinned staging and the geometry blocks alone: a load that keeps no output storage (no detection profile) holds these.
const YUNET_STAGING: u64 = YUNET_PINNED + YUNET_GEOMETRY;

fn read(path: PathBuf) -> Vec<u8> {
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn fixture(name: &str) -> Vec<u8> {
    read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../reference/tests/fixtures/s3-onnx")
            .join(name),
    )
}

fn yunet() -> Vec<u8> {
    let bytes = read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../model-runtime/tests/fixtures/models/face_detection_yunet_2023mar.onnx"),
    );
    let digest: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        digest,
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
    );
    bytes
}

fn open_session<'h>(
    hosted: &'h Hosted,
    backend: &str,
    charges: Arc<GraphCharges>,
) -> GraphSession<'h> {
    GraphSession::open(
        &hosted.execution,
        &hosted.port,
        &hosted.device,
        hosted.world.security,
        backend,
        charges,
    )
    .expect("a typed graph session")
}

fn device_free(hosted: &Hosted) -> u64 {
    hosted
        .execution
        .placement_capabilities(&hosted.device)
        .expect("a report")
        .device_free
}

/// **C1 on the host, for the GPU ids**: a head naming an operation outside the ten entries is
/// refused `NoRealization` under `amd-gfx1201` and `apple-gpu` before any plugin call, in both
/// hosting modes; the account is untouched.
#[test]
fn c1_the_gpu_ids_refuse_an_unregistered_operation_before_any_plugin_call() {
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let before = device_free(hosted);
        for backend in ["amd-gfx1201", "apple-gpu"] {
            let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
                host: AMPLE,
                device: Some(AMPLE),
            }));
            let mut session = open_session(hosted, backend, Arc::clone(&charges));
            let head = fixture("hostile/h01_unknown_operation.head");
            let refused = session
                .load_head(&source, &head, &[], 1, 1)
                .expect_err("refused");
            assert!(
                matches!(&refused.cause, GraphSessionRefusal::NoRealization { backend: b, .. } if b == backend),
                "{mode} {backend}: {:?}",
                refused.cause
            );
            assert!(refused.steps.is_empty(), "{mode} {backend}: no plugin call");
            drop(refused);
            drop(session);
            assert_eq!(
                (
                    charges.charged(),
                    charges.transient(),
                    charges.device_charged()
                ),
                (0, 0, 0),
                "{mode} {backend}"
            );
        }
        assert_eq!(device_free(hosted), before, "{mode}");
        assert!(loan.settle().is_ok(), "{mode}: the original loan settles");
    });
}

/// **A two-tier load, end to end on the host** (packet §8 rules 1–3): YuNet's arenas and span go
/// to the device limit, the pinned staging and geometry blocks the host computed (5,476,800 bytes
/// at one seat) and its kept output storage (537,696 bytes) to the host limit, as one held charge; nothing stays transient; the
/// release refunds both parts. On a one-tier account the same load holds its arenas, span and kept output storage in the one
/// room and no pinned staging.
///
/// **Mutation.** Charge the arenas to the host limit, drop the pinned reservation or count it
/// twice, or forget the device part at the release: a figure below changes.
#[test]
fn a_two_tier_load_charges_its_device_and_host_parts_and_releases_both() {
    let bytes = yunet();
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let two = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
            host: AMPLE,
            device: Some(AMPLE),
        }));
        let mut session = hosted.session(Arc::clone(&two));
        let graph = session
            .load_onnx(&source, &bytes, Vec::new(), 1, 1)
            .unwrap_or_else(|failure| panic!("{mode}: {:?}", failure.cause));
        assert_eq!(graph.charged(), YUNET_HOST_PART, "{mode}: the host part");
        assert!(
            graph.charged_device() >= 13_107_200 + 213_952,
            "{mode}: the arena and the span: {}",
            graph.charged_device()
        );
        assert_eq!(
            (two.charged(), two.transient(), two.device_charged()),
            (YUNET_HOST_PART, 0, graph.charged_device()),
            "{mode}"
        );
        let device_part = graph.charged_device();
        session
            .release(&source, graph)
            .unwrap_or_else(|(_, refusal)| panic!("{mode}: {refusal:?}"));
        assert_eq!(
            (two.charged(), two.transient(), two.device_charged()),
            (0, 0, 0)
        );
        assert!(two.fault().is_none());
        drop(session);
        // One tier: the same device part in the one room, and no pinned staging.
        let one = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&one));
        let graph = session
            .load_onnx(&source, &bytes, Vec::new(), 1, 1)
            .unwrap_or_else(|failure| panic!("{mode}: {:?}", failure.cause));
        assert_eq!(
            (
                graph.charged(),
                graph.charged_device(),
                one.device_charged()
            ),
            (device_part + YUNET_KEPT, 0, 0),
            "{mode}"
        );
        session
            .release(&source, graph)
            .unwrap_or_else(|(_, refusal)| panic!("{mode}: {refusal:?}"));
        assert_eq!(one.charged(), 0);
        drop(session);
        assert!(loan.settle().is_ok(), "{mode}: the original loan settles");
    });
}

/// **A device limit too small is refused by name, before or right after the begin** (packet §8
/// rule 1, control C24's host half): a limit below the span refuses at the host-tier step,
/// before `begin_graph_load`; a limit above the span but below the arenas refuses at the recheck
/// and the load is aborted. Either way the refusal names the device tier, nothing stays charged
/// or reserved, and the device's free figure is back.
#[test]
fn a_device_limit_too_small_is_refused_by_name_and_leaves_nothing_charged() {
    let bytes = yunet();
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let before = device_free(hosted);
        for (limit, at_begin) in [(4_096, true), (1 << 20, false)] {
            let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
                host: AMPLE,
                device: Some(limit),
            }));
            let mut session = hosted.session(Arc::clone(&charges));
            let refused = session
                .load_onnx(&source, &bytes, Vec::new(), 1, 1)
                .expect_err("the device limit refuses");
            let GraphSessionRefusal::HostTier(refusal) = &refused.cause else {
                panic!("{mode} {limit}: {:?}", refused.cause);
            };
            assert_eq!(refusal.tier, GraphTier::Device, "{mode} {limit}");
            assert_eq!(refusal.limit, limit, "{mode} {limit}");
            assert!(refusal.exceeds_room(), "{mode} {limit}: never a wait");
            assert_eq!(
                refused.steps.contains(&GraphStep::Begin),
                !at_begin,
                "{mode} {limit}: {:?}",
                refused.steps
            );
            assert!(
                refused.second.is_none(),
                "{mode} {limit}: the abort succeeded"
            );
            drop(refused);
            drop(session);
            assert_eq!(
                (
                    charges.charged(),
                    charges.transient(),
                    charges.device_charged()
                ),
                (0, 0, 0),
                "{mode} {limit}"
            );
            assert_eq!(device_free(hosted), before, "{mode} {limit}");
        }
        assert!(loan.settle().is_ok(), "{mode}: the original loan settles");
    });
}

/// **Integer values refuse on a two-tier load before the begin** (decision S6-5, C2's integer
/// half on the host): the shared admission against the GPU table names the node, and no
/// `begin_graph_load` is made.
#[test]
fn a_two_tier_load_of_an_integer_head_is_refused_before_the_begin() {
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
            host: AMPLE,
            device: Some(AMPLE),
        }));
        let mut session = hosted.session(Arc::clone(&charges));
        let head = fixture("cases/add06_int32_wraps.head");
        let refused = session
            .load_head(&source, &head, &[], 1, 1)
            .expect_err("refused");
        assert!(
            matches!(
                refused.cause,
                GraphSessionRefusal::Admission(
                    tenta_schedule::graph::GraphRefusal::DtypeNotRealized { node: 0 }
                )
            ),
            "{mode}: {:?}",
            refused.cause
        );
        assert!(!refused.steps.contains(&GraphStep::Begin), "{mode}");
        drop(refused);
        drop(session);
        assert_eq!(
            (
                charges.charged(),
                charges.transient(),
                charges.device_charged()
            ),
            (0, 0, 0)
        );
        assert!(loan.settle().is_ok(), "{mode}: the original loan settles");
    });
}

/// **A port of bytes the planner does not fold is refused on a two-tier load before the begin** (ADR-0045 amendment of
/// 2026-11-30, the byte input): AMD's table and the Apple GPU's take a port of bytes, and the host folds the admitted program
/// as the backend does, so a port two nodes read is refused by the port with no `begin_graph_load` (the shared GPU table's
/// refusal of any port of bytes is `tenta-schedule`'s `a_backend_takes_a_port_of_bytes_by_its_own_row`). A port that folds passes both and reaches the begin.
///
/// **Mutation.** Take the fold out of the host's admission: the head reaches the begin.
#[test]
fn a_two_tier_load_of_a_port_of_bytes_that_does_not_fold_is_refused_before_the_begin() {
    fn varint(mut value: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let byte = (value & 0x7f) as u8;
            value >>= 7;
            if value == 0 {
                out.push(byte);
                return out;
            }
            out.push(byte | 0x80);
        }
    }
    fn ld(number: u64, payload: &[u8]) -> Vec<u8> {
        [
            varint(number << 3 | 2),
            varint(payload.len() as u64),
            payload.to_vec(),
        ]
        .concat()
    }
    fn vi(number: u64, value: u64) -> Vec<u8> {
        [varint(number << 3), varint(value)].concat()
    }
    let value_info = |name: &str, element: u64| {
        let shape: Vec<u8> = [1_u64, 3, 4, 4]
            .iter()
            .flat_map(|d| ld(1, &vi(1, *d)))
            .collect();
        let tensor = [vi(1, element), ld(2, &shape)].concat();
        [ld(1, name.as_bytes()), ld(2, &ld(1, &tensor))].concat()
    };
    let node = |op: &str, inputs: &[&str], output: &str, to_float: bool| {
        let mut body: Vec<u8> = inputs
            .iter()
            .flat_map(|name| ld(1, name.as_bytes()))
            .collect();
        body.extend(ld(2, output.as_bytes()));
        body.extend(ld(3, output.as_bytes()));
        body.extend(ld(4, op.as_bytes()));
        if to_float {
            body.extend(ld(5, &[ld(1, b"to"), vi(3, 1), vi(20, 2)].concat()));
        }
        body
    };
    let model = |nodes: &[Vec<u8>]| {
        let mut graph: Vec<u8> = nodes.iter().flat_map(|n| ld(1, n)).collect();
        graph.extend(ld(2, b"g"));
        graph.extend(ld(11, &value_info("image", 2)));
        graph.extend(ld(12, &value_info("y", 1)));
        [
            vi(1, 8),
            ld(8, &[ld(1, b""), vi(2, 19)].concat()),
            ld(7, &graph),
        ]
        .concat()
    };
    // the port read by two casts: no table holds it
    let twice = model(&[
        node("Cast", &["image"], "a", true),
        node("Cast", &["image"], "b", true),
        node("Add", &["a", "b"], "y", false),
    ]);
    // the port read by one cast, whose result two nodes read: a table of the byte's value
    let once = model(&[
        node("Cast", &["image"], "a", true),
        node("Add", &["a", "a"], "y", false),
    ]);
    let port = tenta_schedule::graph::GraphRefusal::PortDtype { port: 0 };
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        for backend in ["amd-gfx1201", "apple-gpu"] {
            let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
                host: AMPLE,
                device: Some(AMPLE),
            }));
            let mut session = open_session(hosted, backend, Arc::clone(&charges));
            let refused = session
                .load_onnx(&source, &twice, Vec::new(), 1, 1)
                .expect_err("refused");
            assert!(
                matches!(&refused.cause, GraphSessionRefusal::Admission(refusal) if *refusal == port),
                "{mode} {backend}: {:?}",
                refused.cause
            );
            assert!(
                !refused.steps.contains(&GraphStep::Begin),
                "{mode} {backend}"
            );
            drop(refused);
            // the port that folds: a table with the byte row and the fold pass it to the begin
            match session.load_onnx(&source, &once, Vec::new(), 1, 1) {
                Ok(graph) => {
                    session
                        .release(&source, graph)
                        .map_err(|(_, refusal)| refusal)
                        .expect("released");
                }
                Err(refused) => {
                    assert!(
                        refused.steps.contains(&GraphStep::Begin),
                        "{mode} {backend}: {:?}",
                        refused.cause
                    );
                }
            }
            drop(session);
            assert_eq!(
                (
                    charges.charged(),
                    charges.transient(),
                    charges.device_charged()
                ),
                (0, 0, 0),
                "{mode} {backend}"
            );
        }
        assert!(loan.settle().is_ok(), "{mode}: the original loan settles");
    });
}

/// **The pinned reservation is refused by the host tier, before the begin** (packet §8 rule 3): a
/// two-tier account whose host limit is one byte below YuNet's host part refuses the reservation
/// by the host tier, naming the 5,476,800-byte demand (pinned staging and geometry; a head loaded without its file binds no
/// detection profile, so it keeps no output storage) and the
/// limit; no `begin_graph_load` is made, nothing stays charged or reserved, and the device's free figure is
/// unchanged. The head is loaded without its weights: the refusal comes before any write.
///
/// **Mutation.** Reserve the pinned staging against the device limit, or after the begin: the
/// tier or the step list changes.
#[test]
fn the_pinned_staging_reservation_is_refused_by_the_host_tier_before_the_begin() {
    let head = fixture("heads/yunet.bin");
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let before = device_free(hosted);
        let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
            host: YUNET_STAGING - 1,
            device: Some(AMPLE),
        }));
        let mut session = hosted.session(Arc::clone(&charges));
        let refused = session
            .load_head(&source, &head, &[], 1, 1)
            .expect_err("the host limit refuses");
        let GraphSessionRefusal::HostTier(refusal) = &refused.cause else {
            panic!("{mode}: {:?}", refused.cause);
        };
        assert_eq!(
            (refusal.tier, refusal.demand, refusal.limit),
            (GraphTier::Host, YUNET_STAGING, YUNET_STAGING - 1),
            "{mode}"
        );
        assert!(refusal.exceeds_room(), "{mode}: never a wait");
        assert!(
            refused.steps.contains(&GraphStep::Capability)
                && !refused.steps.contains(&GraphStep::HostTier)
                && !refused.steps.contains(&GraphStep::Begin),
            "{mode}: {:?}",
            refused.steps
        );
        assert!(!refused.holds_a_load(), "{mode}");
        drop(refused);
        drop(session);
        assert_eq!(
            (
                charges.charged(),
                charges.transient(),
                charges.device_charged()
            ),
            (0, 0, 0),
            "{mode}"
        );
        assert_eq!(device_free(hosted), before, "{mode}");
        assert!(loan.settle().is_ok(), "{mode}: the original loan settles");
    });
}

fn conv01(corrupt: bool) -> (Vec<u8>, Vec<Vec<u8>>) {
    let head = fixture("cases/conv01_dense_3x3_bias.head");
    let mut w = fixture("cases/conv01_dense_3x3_bias.w0");
    if corrupt {
        w[0] ^= 1;
    }
    (head, vec![w, fixture("cases/conv01_dense_3x3_bias.w1")])
}

/// **A failure after the conversion refunds both parts** (packet §8 rules 1–3): once the recheck
/// has turned the pinned reservation into the host part of the load's held charge and charged the
/// device part, a stop before the seal must give both back. A host-step panic right after the
/// recheck keeps the load with both parts held (12,288 host bytes for this head at one seat: one
/// input page, one output page and the kernarg page: a graph without a detection profile keeps no output storage and is charged
/// none; the device part its arena and span), and the
/// retried abort refunds both; a write the plugin refuses (a corrupted weight) aborts at once and
/// leaves the account empty. Both hosting modes; the device's free figure comes back.
///
/// **Mutation.** `refund` forgetting either part, or the abort skipping the refund: a figure below
/// stays non-zero.
#[test]
fn a_failure_after_the_conversion_refunds_the_host_and_device_parts() {
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let before = device_free(hosted);
        let limits = GraphAccountLimits {
            host: AMPLE,
            device: Some(AMPLE),
        };
        // A panic after the recheck: both parts held, then refunded by the retried abort.
        let (head, weights) = conv01(false);
        let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
        let charges = Arc::new(GraphCharges::of_limits(limits));
        let mut session = hosted.session(Arc::clone(&charges));
        session.panic_after(Some(GraphStep::Recheck));
        let mut failure = session
            .load_head(&source, &head, &refs, 1, 1)
            .expect_err("stopped");
        assert!(
            matches!(
                failure.cause,
                GraphSessionRefusal::Panicked {
                    after: Some(GraphStep::Recheck)
                }
            ),
            "{mode}: {:?}",
            failure.cause
        );
        assert!(failure.holds_a_load(), "{mode}: the handles are kept");
        assert_eq!(
            (charges.charged(), charges.transient()),
            (12_288, 0),
            "{mode}: the host part is the pinned staging, nothing transient"
        );
        assert!(charges.device_charged() > 0, "{mode}: the device part");
        session.panic_after(None);
        session
            .retry_abort(&source, &mut failure)
            .unwrap_or_else(|refusal| panic!("{mode}: {refusal:?}"));
        assert!(!failure.holds_a_load(), "{mode}");
        assert_eq!(
            (
                charges.charged(),
                charges.transient(),
                charges.device_charged()
            ),
            (0, 0, 0),
            "{mode}: both parts refunded"
        );
        drop(failure);
        drop(session);
        // A write the plugin refuses after the conversion: the abort refunds both parts.
        let (head, weights) = conv01(true);
        let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
        let charges = Arc::new(GraphCharges::of_limits(limits));
        let mut session = hosted.session(Arc::clone(&charges));
        let failure = session
            .load_head(&source, &head, &refs, 1, 1)
            .expect_err("the corrupted weight is refused");
        assert!(
            matches!(
                failure.cause,
                GraphSessionRefusal::Plugin {
                    step: GraphStep::Write,
                    ..
                }
            ),
            "{mode}: {:?}",
            failure.cause
        );
        assert!(
            failure.steps.contains(&GraphStep::Recheck),
            "{mode}: converted first"
        );
        assert!(failure.second.is_none(), "{mode}: the abort succeeded");
        assert!(!failure.holds_a_load(), "{mode}: nothing left to abort");
        drop(failure);
        drop(session);
        assert_eq!(
            (
                charges.charged(),
                charges.transient(),
                charges.device_charged()
            ),
            (0, 0, 0),
            "{mode}: both parts refunded"
        );
        assert_eq!(device_free(hosted), before, "{mode}");
        assert!(loan.settle().is_ok(), "{mode}: the original loan settles");
    });
}
