// =============================================================================
// File: s4_entry.rs
// Description: TF-P02-080 S4c2c part 2: C6 and C17 tensor-graph requests through ServingEntry
//              and the typed ServedGraph port in both hosting modes, frame-against-port refusals
//              with allocation counting, seat and accounting order, and BUSY-after-admission refund.
// Example: cargo test -p tenta-serving --features fixture --test s4_entry
// =============================================================================

//! S4d adds the run's funding: the account reserves a run's copies, output buffers and answer
//! before any of them is allocated, and the answer holds exactly its own bytes until it is dropped.
//!
//! The same CPU plugin, sessions, sources and goldens as `s3_graph.rs`, entered through the one
//! serving entry. The catalog's pins are derived independently from the completed B3 artifact
//! (`GraphPinnedVersions::from_artifact`); the graph port's are the load's own (D2). Equality is
//! checked by the entry, so every answered request here is also a cross-check of the two.

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use tenta_backend_cpu::graph::{SeatBytes, seat_bytes_of_head};
use tenta_backend_cpu::{CpuWorld, host};
use tenta_core_types::{ContentHash, TenantId};
use tenta_device::plugin::error::PluginRefusal;
use tenta_device::plugin::repr::SeatContextRepr;
use tenta_device::plugin::status::Status;
use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};
use tenta_request_runtime::StepCommitRefusal;
use tenta_request_runtime::step::FlowStep;
use tenta_security::RecordingAudit;
use tenta_serving::auth::{AuthenticationGate, PresentedCredential};
use tenta_serving::entry::{ServingEntry, ServingOutcome};
use tenta_serving::error::{ServingRefusal, ServingResult};
use tenta_serving::fixture::{
    AUTHORIZATION_HORIZON_SECONDS, FixtureEncoderModel, FixtureResultCache, FixtureRuntime,
    FixtureVerifier, SECRET, clock, configuration, digest as fixture_digest, tenant,
};
use tenta_serving::graph::{GraphSessionRefusal, GraphStep, HostTensor, LoadedGraph, ServedGraph};
use tenta_serving::graph_charges::GraphCharges;
use tenta_serving::ports::{
    GraphModel, GraphPinnedVersions, InstalledPorts, ModelCatalog, ModelVersions, ResolvedModel,
};
use tenta_serving::quota::{TenantGovernor, TenantQuota};
use tenta_serving::request::ServingRequest;
use tenta_serving::tensor_frame::{FrameTensor, TensorFrame};
use tenta_serving::transport::CollectingTransport;

#[path = "common/graph_host.rs"]
mod graph_host;
#[path = "common/onnx_writer.rs"]
mod onnx_writer;
use graph_host::{Hosted, RunHost, both_modes};

#[test]
#[ignore = "the typed worker half, launched by the graph controls"]
fn typed_worker_main() {
    graph_host::worker_main();
}

const AMPLE: u64 = 1 << 40;
const F32: u32 = 66;

// ---- fixtures, as s3_graph.rs reads them ------------------------------------------------------

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../reference/tests/fixtures/s3-onnx")
}

fn sources() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../model-runtime/tests/fixtures")
}

fn read(path: PathBuf) -> Vec<u8> {
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn goldens() -> String {
    String::from_utf8(read(fixtures().join("s3-goldens.txt"))).expect("utf8")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn fields(line: &str) -> BTreeMap<&str, &str> {
    line.split_whitespace()
        .filter_map(|word| word.split_once('='))
        .collect()
}

fn yunet() -> Vec<u8> {
    let bytes = read(sources().join("models/face_detection_yunet_2023mar.onnx"));
    assert_eq!(
        hex(&Sha256::digest(&bytes)),
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
    );
    bytes
}

fn splitmix(seed: u64, count: usize) -> Vec<u64> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        })
        .collect()
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn signed(seed: u64, count: usize) -> Vec<u8> {
    splitmix(seed, count)
        .into_iter()
        .map(|z| ((((z >> 40) as f64) - 8_388_608.0) / 65_536.0) as f32)
        .flat_map(f32::to_le_bytes)
        .collect()
}

#[allow(clippy::cast_precision_loss)]
fn pixels(seed: u64, count: usize) -> Vec<u8> {
    splitmix(seed, count)
        .into_iter()
        .map(|z| (z >> 56) as f32)
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// The oracle's output digest (s3_graph.rs): rank, dims, bytes with every f32 NaN canonical.
fn digest(outputs: &[HostTensor]) -> String {
    let mut hasher = Sha256::new();
    for tensor in outputs {
        hasher.update((tensor.dims.len() as u32).to_le_bytes());
        for d in &tensor.dims {
            hasher.update(d.to_le_bytes());
        }
        if tensor.dtype == F32 {
            for w in tensor.bytes.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(*w);
                hasher.update(if v.is_nan() {
                    [0x00, 0x00, 0xc0, 0x7f]
                } else {
                    v.to_le_bytes()
                });
            }
        } else {
            hasher.update(&tensor.bytes);
        }
    }
    hex(&hasher.finalize())
}

fn graph_lines(text: &str) -> BTreeMap<String, String> {
    text.lines()
        .filter(|l| l.starts_with("graph "))
        .map(|l| {
            (
                l.split_whitespace().nth(1).expect("label").to_owned(),
                l.to_owned(),
            )
        })
        .collect()
}

impl Hosted {
    /// Restarts the actual owner after each finite model-record batch, as s3_graph.rs does.
    fn reopen(&mut self) {
        let worker =
            self.execution.hosting() == tenta_device::plugin::hosting::HostingMode::WorkerProcess;
        self.close();
        *self = if worker {
            Self::worker()
        } else {
            Self::in_process()
        };
    }
}

// ---- the serving front ------------------------------------------------------------------------

fn processors() -> ContentHash {
    fixture_digest("declared-graph-processors", 3)
}

fn deployment() -> ContentHash {
    fixture_digest("deployment-configuration", 4)
}

/// The catalog's pins, from the completed B3 artifact alone: no session, no load.
fn catalog_pins(bytes: &[u8], bindings: Vec<(String, u64)>) -> GraphPinnedVersions {
    let mut construction = prepare_onnx_graph(bytes, bindings, &OnnxGraphAllowance::DEFAULT)
        .expect("the source admits");
    build_onnx_graph(&mut construction).expect("B3 builds");
    GraphPinnedVersions::from_artifact(
        construction.result().expect("the completed artifact"),
        processors(),
        deployment(),
    )
    .expect("the artifact's pins")
}

/// What the CPU backend answers as its seat workspace for an `.onnx` file (one request per call):
/// the shared plan's arena and the packed weights beside it.
fn cpu_seat(bytes: &[u8], bindings: Vec<(String, u64)>) -> SeatBytes {
    let mut construction = prepare_onnx_graph(bytes, bindings, &OnnxGraphAllowance::DEFAULT)
        .expect("the source admits");
    build_onnx_graph(&mut construction).expect("B3 builds");
    let artifact = construction.result().expect("the completed artifact");
    seat_bytes_of_head(artifact.head(), 1).expect("the CPU plans the head")
}

/// One served graph model in the catalog, owned by the fixture tenant.
struct GraphCatalog {
    name: String,
    owner: TenantId,
    pins: GraphPinnedVersions,
}

impl ModelCatalog for GraphCatalog {
    fn resolve(&self, name: &str) -> ServingResult<ResolvedModel> {
        if name != self.name {
            return Err(ServingRefusal::RequestFieldUnknownVariant {
                field: "model",
                named: name.to_owned(),
                known: vec![self.name.clone()],
            });
        }
        Ok(ResolvedModel {
            owner: self.owner,
            versions: ModelVersions::Graph(self.pins.clone()),
            adapters: Vec::new(),
            tools: Vec::new(),
        })
    }
}

/// The one entry with fixture authentication and a rate window wide enough for C6.
struct Front {
    entry: ServingEntry,
    verifier: FixtureVerifier,
    audit: RecordingAudit,
    runtime: FixtureRuntime,
    encoder: FixtureEncoderModel,
    results: FixtureResultCache,
}

impl Front {
    fn new() -> Self {
        let quota = TenantQuota::of(1_000_000, 60, 4, 4_096, AUTHORIZATION_HORIZON_SECONDS)
            .expect("a quota");
        Self {
            entry: ServingEntry::new(
                AuthenticationGate::new().expect("a gate"),
                configuration().expect("a configuration"),
                TenantGovernor::new().with(tenant(), quota),
            ),
            verifier: FixtureVerifier::new(),
            audit: RecordingAudit::new(),
            runtime: FixtureRuntime::new(),
            encoder: FixtureEncoderModel::new(),
            results: FixtureResultCache::new(),
        }
    }

    fn serve(
        &mut self,
        request: &ServingRequest,
        catalog: &dyn ModelCatalog,
        graph: Option<&mut dyn GraphModel>,
    ) -> ServingResult<ServingOutcome> {
        let ports = InstalledPorts {
            verifier: Some(&self.verifier),
            template: None,
            encoder: None,
            catalog: Some(catalog),
        };
        let mut transport = CollectingTransport::new();
        let answer = self.entry.serve(
            request,
            &ports,
            &mut self.runtime,
            &mut self.encoder,
            &mut self.results,
            graph,
            &clock(),
            &mut self.audit,
            &mut transport,
        );
        assert!(transport.text().is_empty(), "a graph emits no text");
        answer
    }

    /// (requests counted in the window, tokens counted, requests in flight).
    fn spent(&self) -> (u32, u64, u32) {
        let governor = self.entry.governor();
        (
            governor.requests_in_window(tenant()),
            governor.tokens_in_window(tenant()),
            governor.in_flight(tenant()),
        )
    }
}

fn credential() -> PresentedCredential {
    PresentedCredential::presented(SECRET)
}

/// One canonical frame body for `model`, written by the codec from the given tensors.
fn frame_body(model: &str, tensors: &[FrameTensor<'_>]) -> Vec<u8> {
    TensorFrame::from_parts(model, tensors)
        .expect("a canonical frame")
        .encode()
        .expect("encoded")
}

fn tensor<'a>(port: u32, dtype: u32, dims: &[u64], bytes: &'a [u8]) -> FrameTensor<'a> {
    let mut shape = [0; 8];
    shape[..dims.len()].copy_from_slice(dims);
    FrameTensor {
        port,
        dtype,
        rank: dims.len() as u32,
        shape,
        bytes,
    }
}

fn graph_answer(outcome: ServingOutcome) -> Box<tenta_serving::TensorGraphAnswer> {
    match outcome {
        ServingOutcome::Graph(answer) => answer,
        other => panic!("a graph request produced {other:?}"),
    }
}

fn yunet_seeds() -> Vec<(u64, String)> {
    goldens()
        .lines()
        .filter(|l| l.starts_with("yunet seed="))
        .map(|l| {
            let f = fields(l);
            (f["seed"].parse().expect("seed"), f["sha256"].to_owned())
        })
        .collect()
}

// ---- C17 through the entry --------------------------------------------------------------------

/// **C17's seeded YuNet requests through `ServingEntry`, in both hosting modes**, equal to the
/// unchanged oracle goldens; an 8-aligned frame body runs with zero input copies, and a deliberately
/// misaligned direct run copies its one input and answers the same bytes. Each answered request
/// spends one request and zero tokens, holds no concurrency or seat afterwards, and its trace has
/// no template or tokenizer step.
#[test]
fn c17_yunet_through_the_serving_entry_in_both_modes() {
    let seeds = yunet_seeds();
    assert_eq!(seeds.len(), 2);
    let bytes = yunet();
    let pins = catalog_pins(&bytes, Vec::new());
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let mut session = hosted.session(Arc::new(GraphCharges::new(AMPLE)));
        let graph = {
            let source = loan.current().expect("the original operation");
            let graph = session
                .load_onnx(&source, &bytes, Vec::new(), 2, 1)
                .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause));
            // D3: a misaligned input is copied once, and answers the same bytes.
            let (seed, expected) = &seeds[0];
            let data = pixels(*seed, 3 * 640 * 640);
            let mut shifted = vec![0_u8; data.len() + 8];
            let offset = 1 + shifted.as_ptr().align_offset(8);
            shifted[offset..offset + data.len()].copy_from_slice(&data);
            let misaligned = &shifted[offset..offset + data.len()];
            assert_ne!(misaligned.as_ptr().align_offset(8), 0);
            let direct = session
                .run(
                    &source,
                    &graph,
                    0,
                    &[tensor(0, F32, &[1, 3, 640, 640], misaligned)],
                )
                .expect("a misaligned run");
            assert_eq!(direct.alignment_copies, 1, "{mode}");
            assert_eq!(&digest(&direct.outputs), expected, "{mode} misaligned");
            // The S3 owned-input form of the same run, for the same bytes.
            let owned = session
                .run_host(
                    &source,
                    &graph,
                    1,
                    &[HostTensor {
                        dtype: F32,
                        dims: vec![1, 3, 640, 640],
                        bytes: data.clone(),
                    }],
                )
                .expect("an owned-input run");
            assert_eq!(
                owned, direct.outputs,
                "{mode}: borrowed and owned inputs agree"
            );
            graph
        };
        assert_eq!(
            graph.artifact(),
            pins.artifact(),
            "{mode}: the load's artifact"
        );
        assert_eq!(
            graph.snapshot(),
            pins.snapshot(),
            "{mode}: the load's snapshot"
        );
        let catalog = GraphCatalog {
            name: "yunet".to_owned(),
            owner: tenant(),
            pins: pins.clone(),
        };
        let mut served = ServedGraph::new(
            session,
            graph,
            &loan,
            "yunet",
            tenant(),
            processors(),
            deployment(),
        );
        let mut front = Front::new();
        for (index, (seed, expected)) in seeds.iter().enumerate() {
            let data = pixels(*seed, 3 * 640 * 640);
            let body = frame_body("yunet", &[tensor(0, F32, &[1, 3, 640, 640], &data)]);
            assert_eq!(
                body.as_ptr().align_offset(8),
                0,
                "the allocator's body is 8-aligned"
            );
            let request = ServingRequest::tensor_graph(credential(), body).expect("admitted");
            let answer = graph_answer(
                front
                    .serve(&request, &catalog, Some(&mut served))
                    .unwrap_or_else(|r| panic!("{mode} seed {seed}: {r:?}")),
            );
            assert_eq!(&digest(answer.outputs()), expected, "{mode} seed {seed}");
            assert_eq!(answer.alignment_copies(), 0, "{mode}: zero input copies");
            let trace = answer.trace();
            for step in [
                FlowStep::Accept,
                FlowStep::Validate,
                FlowStep::PinVersions,
                FlowStep::Reserve,
                FlowStep::Admit,
                FlowStep::ReleaseResources,
                FlowStep::Finalize,
            ] {
                assert!(trace.holds(step), "{mode}: {step:?}");
            }
            for step in [
                FlowStep::ApplyChatTemplate,
                FlowStep::Tokenize,
                FlowStep::CacheLookup,
                FlowStep::ChunkedPrefill,
            ] {
                assert!(!trace.holds(step), "{mode}: {step:?}");
            }
            assert_eq!(front.spent(), (index as u32 + 1, 0, 0), "{mode}");
            assert_eq!(served.seats().leased(), 0, "{mode}: the seat came back");
        }
        let (mut session, graph) = served.into_parts();
        let source = loan.current().expect("the original operation");
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

// ---- S4d: the run's funding -------------------------------------------------------------------

/// **S4-C44 on a real run, in both hosting modes** (ADR-0047 §4).
///
/// The run's reservation is read off its own refusal with one byte of room, then checked against
/// independent facts: it covers YuNet's twelve f32 outputs at their maxima twice (storage and
/// answer, 2 × 537,600 B, the packet's figure), and — in process, where the allocation probe sees
/// every allocation of the run, the plugin's included — the measured peak of a successful run.
///
/// - With one byte too little room the request is `GraphMemoryBusy` (429, Retry-After 1): only
///   contention blocks it, so waiting clears it. It spends nothing, returns its seat, reserves
///   nothing and allocates far less than one output buffer.
/// - With exactly the room, the same request answers its unchanged golden; the answer holds a
///   reservation of exactly its own bytes, given back when the answer is dropped.
///
/// **Mutations.** Reserve after the output buffers are allocated: the refused peak holds them.
/// Leave out the answer copies: the successful peak exceeds the reservation. Do not shrink to the
/// answer: `funded_bytes` is the whole demand. Settle `GraphMemoryBusy`: the refused request stays
/// counted.
#[test]
fn a_graph_run_is_funded_before_it_allocates_in_both_modes() {
    let (seed, expected) = yunet_seeds().remove(0);
    let bytes = yunet();
    let pins = catalog_pins(&bytes, Vec::new());
    both_modes(|hosted, mode| {
        let in_process =
            hosted.execution.hosting() == tenta_device::plugin::hosting::HostingMode::InProcess;
        let loan = hosted.source();
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&charges));
        let graph = {
            let source = loan.current().expect("the original operation");
            session
                .load_onnx(&source, &bytes, Vec::new(), 1, 1)
                .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause))
        };
        assert_eq!(
            charges.transient(),
            0,
            "{mode}: the load's transients came back"
        );
        let held = charges.charged();
        let outputs: u64 = graph
            .outputs()
            .iter()
            .map(|port| {
                assert_eq!(port.dtype, F32, "{mode}: YuNet's outputs are f32");
                port.max[..port.rank as usize].iter().product::<u64>() * 4
            })
            .sum();
        assert_eq!(outputs, 537_600, "{mode}: the packet's figure");
        let catalog = GraphCatalog {
            name: "yunet".to_owned(),
            owner: tenant(),
            pins: pins.clone(),
        };
        let mut served = ServedGraph::new(
            session,
            graph,
            &loan,
            "yunet",
            tenant(),
            processors(),
            deployment(),
        );
        let mut front = Front::new();
        let data = pixels(seed, 3 * 640 * 640);
        let request = ServingRequest::tensor_graph(
            credential(),
            frame_body("yunet", &[tensor(0, F32, &[1, 3, 640, 640], &data)]),
        )
        .expect("admitted");
        // One byte of room: the refusal names the run's reservation.
        let blocker = charges
            .reserve_transient(AMPLE - held - 1)
            .expect("the blocker");
        let demand = match front.serve(&request, &catalog, Some(&mut served)) {
            Err(ServingRefusal::GraphMemoryBusy(refusal)) => {
                assert!(!refusal.exceeds_room(), "{mode}: contention only");
                refusal.demand
            }
            other => panic!("{mode}: {other:?}"),
        };
        drop(blocker);
        assert!(
            demand >= 2 * outputs,
            "{mode}: storage and answer at the maxima"
        );
        if !in_process {
            // Through a worker the bridge's request frame carries the whole input, 1 × 3 × 640
            // × 640 f32 (S4d E2); in process nothing is staged, so the figure is the same as
            // the session's own.
            assert!(
                demand >= 2 * outputs + 4_915_200,
                "{mode}: the request frame is funded"
            );
        }
        // One byte too little room.
        let short = AMPLE - held - demand + 1;
        let blocker = charges.reserve_transient(short).expect("the blocker");
        let (refused, peak, _) =
            graph_host::allocation_peak(|| front.serve(&request, &catalog, Some(&mut served)));
        let refused = refused.expect_err("one byte short");
        assert!(
            matches!(&refused, ServingRefusal::GraphMemoryBusy(r) if r.demand == demand),
            "{mode}: {refused:?}"
        );
        assert_eq!(
            (refused.http_status(), refused.retry_after_seconds()),
            (429, Some(1)),
            "{mode}"
        );
        assert!(
            peak < 64 * 1024,
            "{mode}: the refused run allocated {peak} B, an output buffer is 537,600"
        );
        assert_eq!(front.spent(), (0, 0, 0), "{mode}: refunded");
        assert_eq!(served.seats().leased(), 0, "{mode}: the seat came back");
        assert_eq!(charges.transient(), short, "{mode}: nothing was reserved");
        drop(blocker);
        // Exactly the room.
        let blocker = charges
            .reserve_transient(AMPLE - held - demand)
            .expect("the blocker");
        let answer = graph_answer(
            front
                .serve(&request, &catalog, Some(&mut served))
                .unwrap_or_else(|r| panic!("{mode}: {r:?}")),
        );
        assert_eq!(digest(answer.outputs()), expected, "{mode}");
        let owned = answer.outputs().iter().fold(
            12 * std::mem::size_of::<HostTensor>() as u64,
            |total, tensor| total + tensor.bytes.len() as u64 + 8 * tensor.dims.len() as u64,
        );
        assert_eq!(
            answer.funded_bytes(),
            owned,
            "{mode}: the answer's own bytes"
        );
        assert_eq!(charges.transient(), blocker.bytes() + owned, "{mode}");
        drop(answer);
        assert_eq!(charges.transient(), blocker.bytes(), "{mode}: given back");
        drop(blocker);
        assert_eq!(charges.transient(), 0, "{mode}");
        assert_eq!(front.spent(), (1, 0, 0), "{mode}");
        // In process the probe sees the whole run, the plugin's allocations included; through a
        // worker it sees the host, the bridge's frames included. Either way the peak stays within
        // the reservation (S4d review finding 3, E2).
        {
            let frame = request.tensor_frame().expect("a frame");
            let seat = served.lease_seat().expect("a seat");
            let (run, peak, _) = graph_host::allocation_peak(|| served.run(&seat, &frame, None));
            let run = run.expect("a direct run");
            assert_eq!(&digest(&run.outputs), &expected, "{mode}");
            drop(run);
            drop(seat);
            assert!(
                peak as u64 <= demand,
                "{mode}: the run's peak {peak} B exceeds its reservation {demand} B"
            );
        }
        let (mut session, graph) = served.into_parts();
        let source = loan.current().expect("the original operation");
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        assert_eq!((charges.charged(), charges.transient()), (0, 0), "{mode}");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

/// **Two graph calls in flight answer what each request answers alone** (ABI 67, group 47), in both hosting modes:
/// YuNet loaded with four seats and calls of two keeps calls in flight in process, where the CPU declares the group, and
/// not through a worker, whose bridge declares it absent. In process two calls are put on their way on the seat sets
/// [0, 2) and [2, 4) and are both in flight, all four seats leased and a third call refused for its seats; collected in
/// the other order, every request answers its golden; the seats and every byte of funding come back. Through a worker the
/// same submits answer at once with the same goldens.
///
/// **Mutation.** Collect a ticket into the other call's storage, or run request `i` of a set on its first seat: a digest
/// differs. Return a set's seats at the submit: the third call is leased.
#[test]
fn two_graph_calls_in_flight_answer_their_goldens_in_both_modes() {
    // the two golden seeds, the second set in the other order: a call collected into the other's storage answers the
    // other's digests
    let golden = yunet_seeds();
    assert!(golden.len() >= 2, "two golden seeds");
    let seeds: Vec<(u64, String)> = [0, 1, 1, 0].iter().map(|i| golden[*i].clone()).collect();
    let bytes = yunet();
    both_modes(|hosted, mode| {
        let in_process =
            hosted.execution.hosting() == tenta_device::plugin::hosting::HostingMode::InProcess;
        let loan = hosted.source();
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&charges));
        assert_eq!(session.declares_calls_in_flight(), in_process, "{mode}");
        // the CPU runs a call at its enqueue: a load there takes no second set
        assert_eq!(session.seats_for_calls(1, 2), 1, "{mode}");
        let graph = {
            let source = loan.current().expect("the original operation");
            session
                .load_onnx(&source, &bytes, Vec::new(), 4, 2)
                .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause))
        };
        let mut served = ServedGraph::new(
            session,
            graph,
            &loan,
            "yunet",
            tenant(),
            processors(),
            deployment(),
        );
        assert_eq!(served.keeps_calls_in_flight(), in_process, "{mode}");
        let pixels: Vec<Vec<u8>> = seeds
            .iter()
            .map(|(seed, _)| pixels(*seed, 3 * 640 * 640))
            .collect();
        let bodies: Vec<Vec<u8>> = pixels
            .iter()
            .map(|data| frame_body("yunet", &[tensor(0, F32, &[1, 3, 640, 640], data)]))
            .collect();
        let frames: Vec<TensorFrame<'_>> = bodies
            .iter()
            .map(|body| TensorFrame::decode(body).expect("a canonical frame"))
            .collect();
        let held = charges.charged();
        let first = served.lease_call(2).expect("the first set");
        let first = served.submit_many(first, &frames[..2], &[None, None]);
        let second = served.lease_call(2).expect("the second set");
        let second = served.submit_many(second, &frames[2..], &[None, None]);
        assert_eq!(first.in_flight(), in_process, "{mode}");
        assert_eq!(second.in_flight(), in_process, "{mode}");
        if in_process {
            assert_eq!(served.seats().leased(), 4, "{mode}: both sets are held");
            assert!(
                matches!(
                    served.lease_call(2),
                    Err(ServingRefusal::GraphSeatsBusy { .. })
                ),
                "{mode}: a third call finds no set"
            );
        }
        let late = served
            .settle(second)
            .unwrap_or_else(|r| panic!("{mode}: {r:?}"));
        let early = served
            .settle(first)
            .unwrap_or_else(|r| panic!("{mode}: {r:?}"));
        assert_eq!(served.seats().leased(), 0, "{mode}: every seat came back");
        let answered: Vec<String> = early
            .iter()
            .chain(&late)
            .map(|run| digest(&run.outputs))
            .collect();
        let expected: Vec<String> = seeds.iter().map(|(_, digest)| digest.clone()).collect();
        assert_eq!(
            answered, expected,
            "{mode}: every request answers its golden"
        );
        drop((early, late));
        assert_eq!(charges.transient(), 0, "{mode}: every byte given back");
        assert_eq!(charges.charged(), held, "{mode}");
        let (mut session, graph) = served.into_parts();
        let source = loan.current().expect("the original operation");
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        assert_eq!((charges.charged(), charges.transient()), (0, 0), "{mode}");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

/// **A load's transients are reserved once, for the whole load** (S4-4 revision 4; S4d review
/// findings 1, 2 and 6; E2), in both hosting modes: the construction before B1–B3, the transport
/// staging (through a worker, the bridge's own figure for the load's larger frame; nothing in
/// process), and the held part with the graph's worst run after the answer. With the limit at
/// exactly `held + construction + staging` (plus a live pad up to the worst run, which is larger
/// than YuNet's field-funded construction) YuNet loads; one byte less is refused after the answer
/// and aborted, with nothing held or reserved; a live transient elsewhere takes its room; and once
/// loaded, its worst run stays free of every later held charge.
///
/// **Mutations.** Drop a load reservation at once: the one-byte-short load is admitted. Charge the
/// load without its worst run as headroom: the later charge that would starve it is admitted.
/// Reserve no worker staging, or the old flat two frames: the exact limit is off by the staging.
#[test]
fn a_load_reserves_its_transients_once_and_keeps_its_worst_run_free() {
    let bytes = yunet();
    let construction = tenta_serving::graph::construction_transient_bytes(&bytes);
    // The head and weights B1–B3 build, independently of the session: the bridge's frames.
    let (head, largest_chunk) = {
        let mut built = prepare_onnx_graph(&bytes, Vec::new(), &OnnxGraphAllowance::DEFAULT)
            .expect("the source admits");
        build_onnx_graph(&mut built).expect("B3 builds");
        let artifact = built.result().expect("the completed artifact");
        let largest = artifact
            .weights()
            .iter()
            .map(|weights| weights.len() as u64)
            .max()
            .unwrap_or(0);
        (artifact.head().len() as u64, largest)
    };
    both_modes(|hosted, mode| {
        let hosting = hosted.execution.hosting();
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let probe = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&probe));
        let graph = session
            .load_onnx(&source, &bytes, Vec::new(), 1, 1)
            .expect("loaded");
        let held = probe.charged();
        let raw = tenta_serving::graph::worst_run_transient_bytes(
            hosting,
            graph.inputs(),
            graph.outputs(),
        )
        .expect("a worst run");
        // Independent floor: one f32 input [1, 3, 640, 640] and the outputs, twice; through a
        // worker the request frame carries the input once more (S4d E2).
        let floor = if hosting == tenta_device::plugin::hosting::HostingMode::InProcess {
            4_915_200 + 2 * 537_600
        } else {
            2 * 4_915_200 + 2 * 537_600
        };
        assert!(raw >= floor, "{mode}: {raw}");
        // YuNet's file is bound to `yunet-v1` (S4d step 4): its load also keeps the worst
        // `/v1/vision/detect` request free — the form, the largest decode, both processor halves.
        let profile = graph.profile().expect("the YuNet file is profiled");
        let vision = tenta_serving::graph::vision_worst_bytes(profile).expect("a vision demand");
        assert!(
            vision > 3 * (1 << 24),
            "{mode}: at least the largest decoded image: {vision}"
        );
        // A receiving server's second large-body slot (S4d2, PM decision R2): one more of the
        // graph's largest route bodies is kept free — for YuNet the task form bound, which is
        // larger than its 4.9 MB frame.
        let second = tenta_serving::graph::largest_route_body(graph.inputs(), Some(profile))
            .expect("a route body");
        assert_eq!(second, tenta_serving::graph::VISION_BODY_BOUND, "{mode}");
        let worst = raw + vision + second;
        // The worker's load staging: the begin frame with the head and its 13 port rows, or the
        // largest weights write (S4d E2); nothing in process.
        let ports = (graph.inputs().len() + graph.outputs().len()) as u64;
        assert_eq!(ports, 13, "{mode}");
        let staging = tenta_device::plugin::graph::graph_load_host_staging(
            hosting,
            head,
            ports,
            largest_chunk,
        )
        .expect("a staging figure");
        if hosting == tenta_device::plugin::hosting::HostingMode::InProcess {
            assert_eq!(staging, 0, "{mode}");
        } else {
            assert!(staging > head + 13 * 192, "{mode}: {staging}");
        }
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        drop(session);
        // The construction is funded for YuNet's own fields (S4d construction review, round 2)
        // and is smaller than its worst run: a live pad of the difference makes the load's
        // transients, not the headroom, bind the exact limit.
        println!("YUNET {mode} construction={construction} staging={staging} worst={worst}");
        let pad = worst.saturating_sub(construction + staging);
        let exact = held + construction + staging + pad;
        // One byte short: refused after the answer, aborted, nothing left behind.
        let charges = Arc::new(GraphCharges::new(exact - 1));
        let padding = charges.reserve_transient(pad).expect("the pad");
        let mut session = hosted.session(Arc::clone(&charges));
        let refused = session
            .load_onnx(&source, &bytes, Vec::new(), 1, 1)
            .expect_err("one byte short");
        assert!(
            matches!(refused.cause, GraphSessionRefusal::HostTier(_)),
            "{:?}",
            refused.cause
        );
        assert!(refused.steps.contains(&GraphStep::Begin));
        assert!(refused.second.is_none(), "the abort succeeded");
        drop(refused);
        drop(padding);
        assert_eq!((charges.charged(), charges.transient()), (0, 0));
        drop(session);
        // Exactly the room: it loads, and only the held part stays.
        let charges = Arc::new(GraphCharges::new(exact));
        let padding = charges.reserve_transient(pad).expect("the pad");
        let mut session = hosted.session(Arc::clone(&charges));
        let graph = session
            .load_onnx(&source, &bytes, Vec::new(), 1, 1)
            .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause));
        drop(padding);
        assert_eq!((charges.charged(), charges.transient()), (held, 0));
        // Its worst run stays free of later held charges.
        let room = exact - held;
        assert!(
            charges.check_and_charge(room - worst + 1, 0).is_err(),
            "a charge that would starve the loaded graph's worst run is refused"
        );
        let other = charges
            .check_and_charge(room - worst, 0)
            .expect("one that leaves it free fits");
        charges.refund(other).expect("its own account");
        // A live transient elsewhere takes the room a second load would need.
        let blocker = charges
            .reserve_transient(pad + 1)
            .expect("the pad and one byte");
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        let refused = session
            .load_onnx(&source, &bytes, Vec::new(), 1, 1)
            .expect_err("the other transient holds one byte of the room");
        assert!(
            matches!(refused.cause, GraphSessionRefusal::HostTier(_)),
            "{:?}",
            refused.cause
        );
        drop(refused);
        drop(blocker);
        assert_eq!((charges.charged(), charges.transient()), (0, 0));
        drop(session);
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

// ---- C6 through the entry ---------------------------------------------------------------------

/// The request inputs of a C6 run: generator "signed", seed `base + port`, at the ports' max.
fn signed_inputs(graph: &LoadedGraph, base: u64) -> Vec<(u32, Vec<u64>, Vec<u8>)> {
    graph
        .inputs()
        .iter()
        .enumerate()
        .map(|(port, row)| {
            let dims: Vec<u64> = row.max[..row.rank as usize].to_vec();
            let count = dims.iter().product::<u64>() as usize;
            (row.dtype, dims, signed(base + port as u64, count))
        })
        .collect()
}

/// C6's 426 committed source graphs with their seeds, and their symbolic bindings by label.
#[allow(clippy::type_complexity)]
fn c6_sources(
    golden: &BTreeMap<String, String>,
    c21: &BTreeMap<String, String>,
) -> (
    BTreeMap<String, Vec<(String, u64)>>,
    Vec<(String, PathBuf, u64)>,
) {
    let mut specs: BTreeMap<String, Vec<(String, u64)>> = BTreeMap::new();
    for file in [
        "s2-onnx/corpus/specialisations.txt",
        "s2-onnx/c21/specialisations.txt",
    ] {
        for line in String::from_utf8(read(sources().join(file)))
            .expect("utf8")
            .lines()
        {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let mut words = line.split_whitespace();
            let name = words
                .next()
                .expect("name")
                .trim_end_matches(".onnx")
                .to_owned();
            let pairs = words
                .filter_map(|w| w.split_once('='))
                .map(|(s, v)| (s.to_owned(), v.parse().expect("value")))
                .collect();
            specs.insert(name, pairs);
        }
    }
    let mut sources_list: Vec<(String, PathBuf, u64)> = Vec::new();
    for label in golden.keys() {
        let dir = if label.starts_with('a') {
            "s2-onnx/corpus"
        } else {
            "s1-onnx"
        };
        sources_list.push((
            label.clone(),
            sources().join(dir).join(format!("{label}.onnx")),
            200,
        ));
    }
    for label in c21.keys() {
        sources_list.push((
            label.clone(),
            sources().join(format!("s2-onnx/c21/{label}.onnx")),
            300,
        ));
    }
    (specs, sources_list)
}

/// **C6's 426 committed source graphs through `ServingEntry`, in both hosting modes**: each is
/// loaded through B1–B3, served under its own catalog name with independently derived pins, and
/// answers its unchanged golden digest and arena.
#[test]
fn c6_the_source_graphs_through_the_serving_entry_in_both_modes() {
    let golden = graph_lines(&goldens());
    let c21 = graph_lines(
        &String::from_utf8(read(fixtures().join("graphs/c21-runs.txt"))).expect("utf8"),
    );
    let (specs, sources_list) = c6_sources(&golden, &c21);
    assert_eq!(sources_list.len(), 39 + 387);
    both_modes(|hosted, mode| {
        let mut front = Front::new();
        let mut answered = 0_u32;
        for batch in sources_list.chunks(32) {
            let loan = hosted.source();
            let mut session = hosted.session(Arc::new(GraphCharges::new(AMPLE)));
            for (label, path, seed) in batch {
                let bytes = read(path.clone());
                let bindings = specs.get(label).cloned().unwrap_or_default();
                let catalog = GraphCatalog {
                    name: label.clone(),
                    owner: tenant(),
                    pins: catalog_pins(&bytes, bindings.clone()),
                };
                let seat = cpu_seat(&bytes, bindings.clone());
                let graph = {
                    let source = loan.current().expect("the original operation");
                    session
                        .load_onnx(&source, &bytes, bindings, 1, 1)
                        .unwrap_or_else(|f| panic!("{mode} {label}: {:?}", f.cause))
                };
                let line = golden
                    .get(label)
                    .or_else(|| c21.get(label))
                    .expect("a golden line");
                // The shared plan's arena is the golden one; the CPU's seat adds its packed
                // weights and its staging scratch beside it (TF-P02-092 CG1).
                assert_eq!(
                    seat.plan_arena.to_string(),
                    fields(line)["arena"],
                    "{mode} {label}"
                );
                assert_eq!(
                    graph.arena_bytes_per_seat(),
                    seat.plan_arena + seat.scratch,
                    "{mode} {label}"
                );
                let inputs = signed_inputs(&graph, *seed);
                let views: Vec<FrameTensor<'_>> = inputs
                    .iter()
                    .enumerate()
                    .map(|(port, (dtype, dims, bytes))| tensor(port as u32, *dtype, dims, bytes))
                    .collect();
                let request = ServingRequest::tensor_graph(credential(), frame_body(label, &views))
                    .expect("admitted");
                let mut served = ServedGraph::new(
                    session,
                    graph,
                    &loan,
                    label,
                    tenant(),
                    processors(),
                    deployment(),
                );
                let answer = graph_answer(
                    front
                        .serve(&request, &catalog, Some(&mut served))
                        .unwrap_or_else(|r| panic!("{mode} {label}: {r:?}")),
                );
                assert_eq!(
                    digest(answer.outputs()),
                    fields(line)["sha256"],
                    "{mode} {label}"
                );
                answered += 1;
                assert_eq!(front.spent(), (answered, 0, 0), "{mode} {label}");
                let (back, graph) = served.into_parts();
                session = back;
                let source = loan.current().expect("the original operation");
                session
                    .release(&source, graph)
                    .map_err(|(_, r)| r)
                    .expect("released");
            }
            drop(session);
            assert!(loan.settle().is_ok(), "the original loan settles");
            hosted.reopen();
        }
        assert_eq!(answered, 426, "{mode}");
    });
}

// ---- refusals before admission ----------------------------------------------------------------

/// **Every refusal before admission spends nothing** (D1–D6), in both hosting modes, on one
/// loaded YuNet: frames that do not fit the loaded port (refused by `admit_inputs` with zero
/// allocations), a busy seat, an absent port, a port serving another model or owner, and pins of
/// another deployment. Each leaves the governor and the seats untouched, and a legal request then
/// answers its golden.
///
/// **Mutations.** Lease the seat after `governor.admit`: the busy-seat case counts a request.
/// Skip `admit_inputs` at the entry: the port-mismatch cases count a request and answer from the
/// run. Skip the owner or model comparison: those cases answer.
#[test]
fn refusals_before_admission_spend_nothing_in_both_modes() {
    let (seed, expected) = yunet_seeds().remove(0);
    let bytes = yunet();
    let pins = catalog_pins(&bytes, Vec::new());
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let mut session = hosted.session(Arc::new(GraphCharges::new(AMPLE)));
        let graph = {
            let source = loan.current().expect("the original operation");
            session
                .load_onnx(&source, &bytes, Vec::new(), 1, 1)
                .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause))
        };
        let catalog = GraphCatalog {
            name: "yunet".to_owned(),
            owner: tenant(),
            pins: pins.clone(),
        };
        let mut served = ServedGraph::new(
            session,
            graph,
            &loan,
            "yunet",
            tenant(),
            processors(),
            deployment(),
        );
        let mut front = Front::new();
        let data = pixels(seed, 3 * 640 * 640);
        let legal = || {
            ServingRequest::tensor_graph(
                credential(),
                frame_body("yunet", &[tensor(0, F32, &[1, 3, 640, 640], &data)]),
            )
            .expect("admitted")
        };
        // Frame-against-port: legal frames that do not fit the loaded port.
        let short = &data[..3 * 640 * 639 * 4];
        let hostile: [(Vec<FrameTensor<'_>>, &str); 5] = [
            (Vec::new(), "input count"),
            (
                vec![
                    tensor(0, F32, &[1, 3, 640, 640], &data),
                    tensor(1, F32, &[1], &data[..4]),
                ],
                "input count",
            ),
            (vec![tensor(0, 80, &[1, 3, 640, 640], &data)], "input port"),
            (vec![tensor(0, F32, &[3, 640, 640], &data)], "input port"),
            (
                vec![tensor(0, F32, &[1, 3, 640, 639], short)],
                "input extent",
            ),
        ];
        for (tensors, subject) in hostile {
            let body = frame_body("yunet", &tensors);
            let frame = TensorFrame::decode(&body).expect("a canonical frame");
            let (admitted, peak, allocations) =
                graph_host::allocation_peak(|| served.admit_inputs(&frame));
            assert_eq!(
                admitted,
                Err(ServingRefusal::GraphRequest { subject }),
                "{mode}"
            );
            assert_eq!(
                (peak, allocations),
                (0, 0),
                "{mode} {subject}: no allocation"
            );
            let request = ServingRequest::tensor_graph(credential(), body).expect("admitted");
            assert_eq!(
                front
                    .serve(&request, &catalog, Some(&mut served))
                    .expect_err("refused"),
                ServingRefusal::GraphRequest { subject },
                "{mode}"
            );
            assert_eq!(front.spent(), (0, 0, 0), "{mode} {subject}");
            assert_eq!(served.seats().leased(), 0, "{mode}");
        }
        // A busy seat: refused before admission, retryable, nothing spent.
        let held = served.seats().lease().expect("the one seat");
        let busy = front
            .serve(&legal(), &catalog, Some(&mut served))
            .expect_err("busy");
        assert_eq!(busy, ServingRefusal::GraphSeatsBusy { seats: 1 }, "{mode}");
        assert_eq!(busy.http_status(), 429);
        assert_eq!(busy.retry_after_seconds(), Some(1));
        assert_eq!(front.spent(), (0, 0, 0), "{mode}: busy seat");
        drop(held);
        // No graph port.
        assert_eq!(
            front.serve(&legal(), &catalog, None).expect_err("absent"),
            ServingRefusal::PortNotInstalled {
                port: "tensor graph"
            }
        );
        // The port serves another model name, or another owner.
        let renamed = GraphCatalog {
            name: "yunet-renamed".to_owned(),
            owner: tenant(),
            pins: pins.clone(),
        };
        let renamed_body = frame_body("yunet-renamed", &[tensor(0, F32, &[1, 3, 640, 640], &data)]);
        assert_eq!(
            front
                .serve(
                    &ServingRequest::tensor_graph(credential(), renamed_body).expect("admitted"),
                    &renamed,
                    Some(&mut served),
                )
                .expect_err("another model"),
            ServingRefusal::GraphModelMismatch { subject: "model" },
            "{mode}"
        );
        let (session, graph) = served.into_parts();
        let other_owner = TenantId::new(99).expect("a tenant");
        let mut foreign = ServedGraph::new(
            session,
            graph,
            &loan,
            "yunet",
            other_owner,
            processors(),
            deployment(),
        );
        assert_eq!(
            front
                .serve(&legal(), &catalog, Some(&mut foreign))
                .expect_err("another owner"),
            ServingRefusal::GraphModelMismatch { subject: "owner" },
            "{mode}"
        );
        // D2: the port's pins of another processor chain.
        let (session, graph) = foreign.into_parts();
        let mut repinned = ServedGraph::new(
            session,
            graph,
            &loan,
            "yunet",
            tenant(),
            fixture_digest("another-processor-chain", 9),
            deployment(),
        );
        assert_eq!(
            front
                .serve(&legal(), &catalog, Some(&mut repinned))
                .expect_err("another pin"),
            ServingRefusal::Flow(StepCommitRefusal::PinnedVersionChanged {
                subject: "processor"
            }),
            "{mode}"
        );
        assert_eq!(front.spent(), (0, 0, 0), "{mode}: nothing was spent");
        // The legal request after all of them.
        let (session, graph) = repinned.into_parts();
        let mut served = ServedGraph::new(
            session,
            graph,
            &loan,
            "yunet",
            tenant(),
            processors(),
            deployment(),
        );
        let answer = graph_answer(
            front
                .serve(&legal(), &catalog, Some(&mut served))
                .expect("the legal request"),
        );
        assert_eq!(digest(answer.outputs()), expected, "{mode}");
        assert_eq!(front.spent(), (1, 0, 0), "{mode}");
        // A seat of another graph reaching the port's run is a protocol fault (500), not the
        // client's frame (400).
        let foreign_seats = tenta_serving::ports::GraphSeats::new(1);
        let foreign_seat = foreign_seats.lease().expect("a foreign seat");
        let body = frame_body("yunet", &[tensor(0, F32, &[1, 3, 640, 640], &data)]);
        let frame = TensorFrame::decode(&body).expect("a canonical frame");
        let fault = served
            .run(&foreign_seat, &frame, None)
            .expect_err("a foreign seat");
        assert_eq!(
            fault,
            ServingRefusal::GraphRunFault {
                subject: "a seat of another graph"
            },
            "{mode}"
        );
        assert_eq!(fault.http_status(), 500);
        let (mut session, graph) = served.into_parts();
        let source = loan.current().expect("the original operation");
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

// ---- after admission --------------------------------------------------------------------------

/// **An ordinary plugin `BUSY` after admission refunds the request** (D6, ADR-0023), from the
/// real CPU plugin: the backend's own slot 0 is claimed as a concurrent `run_graph` claims it, so
/// the admitted run answers `PluginRefused { BUSY }` with the session not terminally fenced. The
/// request, its tokens, the concurrency slot and the seat all come back; the next request on the
/// released slot answers its golden and counts once. The CPU plugin has no injectable non-BUSY
/// run fault; the spent-request rule for terminal and systemic faults is the entry unit control
/// `graph_faults_after_admission_stay_spent_and_an_ordinary_busy_is_refunded`.
///
/// **Mutation.** Settle instead of refunding on `GraphBusy`: the window counts one request.
#[test]
fn an_ordinary_busy_after_admission_is_refunded() {
    let _lock = host::plugin_lock();
    let (seed, expected) = yunet_seeds().remove(0);
    let bytes = yunet();
    let pins = catalog_pins(&bytes, Vec::new());
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&charges));
        let graph = {
            let source = loan.current().expect("the original operation");
            session
                .load_onnx(&source, &bytes, Vec::new(), 1, 1)
                .expect("loaded")
        };
        let catalog = GraphCatalog {
            name: "yunet".to_owned(),
            owner: tenant(),
            pins,
        };
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: CpuWorld::fixed().security,
            device_incarnation: graph.model().retained_owner().device_incarnation(),
            model: graph.model().handle(),
            workspace: graph.workspace().handle(),
            slot: 0,
            reserved: 0,
        };
        let mut served = ServedGraph::new(
            session,
            graph,
            &loan,
            "yunet",
            tenant(),
            processors(),
            deployment(),
        );
        let mut front = Front::new();
        let data = pixels(seed, 3 * 640 * 640);
        let legal = || {
            ServingRequest::tensor_graph(
                credential(),
                frame_body("yunet", &[tensor(0, F32, &[1, 3, 640, 640], &data)]),
            )
            .expect("admitted")
        };
        let claimed =
            tenta_backend_cpu::graph::claim(&mut tenta_backend_cpu::executor::backend(), &seat)
                .expect("the backend slot is claimed");
        let busy = front
            .serve(&legal(), &catalog, Some(&mut served))
            .expect_err("busy");
        assert!(
            matches!(
                busy,
                ServingRefusal::GraphBusy(PluginRefusal::PluginRefused {
                    status: Status::BUSY,
                    ..
                })
            ),
            "{busy:?}"
        );
        assert_eq!(busy.http_status(), 429);
        assert_eq!(front.spent(), (0, 0, 0), "the BUSY request was refunded");
        assert_eq!(served.seats().leased(), 0);
        assert_eq!(
            charges.transient(),
            0,
            "the run's reservation came back after the plugin's BUSY (S4-C44)"
        );
        tenta_backend_cpu::graph::unclaim(&mut tenta_backend_cpu::executor::backend(), claimed);
        let answer = graph_answer(
            front
                .serve(&legal(), &catalog, Some(&mut served))
                .expect("the retried request"),
        );
        assert_eq!(digest(answer.outputs()), expected);
        assert_eq!(front.spent(), (1, 0, 0));
        let (mut session, graph) = served.into_parts();
        let source = loan.current().expect("the original operation");
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

/// **A load never allocates beyond its reservations** (S4d review finding 2): through a worker,
/// where the probe sees the host alone, the host allocation peak of `load_onnx` for every C6
/// source graph and YuNet stays within the construction envelope plus the worker's staging
/// reservation. The envelope is measured, not derived; this control is what holds it.
#[test]
fn a_load_never_allocates_beyond_its_reservations() {
    let golden = graph_lines(&goldens());
    let c21 = graph_lines(
        &String::from_utf8(read(fixtures().join("graphs/c21-runs.txt"))).expect("utf8"),
    );
    let (specs, mut sources_list) = c6_sources(&golden, &c21);
    sources_list.push((
        "yunet".to_owned(),
        sources().join("models/face_detection_yunet_2023mar.onnx"),
        0,
    ));
    let _lock = host::plugin_lock();
    let mut hosted = Hosted::worker();
    let mut worst = (0_u64, String::new());
    for batch in sources_list.chunks(32) {
        let loan = hosted.source();
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&charges));
        for (label, path, _) in batch {
            let bytes = read(path.clone());
            let bindings = specs.get(label).cloned().unwrap_or_default();
            let source = loan.current().expect("the original operation");
            let (loaded, peak, _) =
                graph_host::allocation_peak(|| session.load_onnx(&source, &bytes, bindings, 1, 1));
            let graph = loaded.unwrap_or_else(|f| panic!("{label}: {:?}", f.cause));
            // The bridge's staging for this load, from the head and weights B1–B3 build
            // independently of the session (S4d E2).
            let (head, largest_chunk) = {
                let mut construction = prepare_onnx_graph(
                    &bytes,
                    specs.get(label).cloned().unwrap_or_default(),
                    &OnnxGraphAllowance::DEFAULT,
                )
                .expect("the source admits");
                build_onnx_graph(&mut construction).expect("B3 builds");
                let artifact = construction.result().expect("the completed artifact");
                let largest = artifact
                    .weights()
                    .iter()
                    .map(|weights| (weights.len() as u64).min(16 << 20))
                    .max()
                    .unwrap_or(0);
                (artifact.head().len() as u64, largest)
            };
            let ports = (graph.inputs().len() + graph.outputs().len()) as u64;
            let staging = tenta_device::plugin::graph::graph_load_host_staging(
                tenta_device::plugin::hosting::HostingMode::WorkerProcess,
                head,
                ports,
                largest_chunk,
            )
            .expect("a staging figure");
            assert!(staging > head, "{label}: the begin frame carries the head");
            let reserved = tenta_serving::graph::construction_transient_bytes(&bytes) + staging;
            assert!(
                peak as u64 <= reserved,
                "{label}: the load's host peak {peak} B exceeds its reservations {reserved} B"
            );
            let margin = reserved - peak as u64;
            if worst.1.is_empty() || margin < worst.0 {
                worst = (margin, label.clone());
            }
            session
                .release(&source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
        }
        drop(session);
        assert!(loan.settle().is_ok(), "the original loan settles");
        hosted.reopen();
    }
    assert!(!worst.1.is_empty());
    hosted.close();
}

// ---- the construction's bound (S4d construction review) ---------------------------------------

/// The worker's load staging for `bytes`, from the head and weights B1–B3 build independently of
/// any session (S4d E2); `None` when B1–B3 do not build it.
fn worker_load_staging(bytes: &[u8], ports: u64) -> Option<u64> {
    let mut construction =
        prepare_onnx_graph(bytes, Vec::new(), &OnnxGraphAllowance::DEFAULT).ok()?;
    build_onnx_graph(&mut construction).ok()?;
    let artifact = construction.result()?;
    let largest = artifact
        .weights()
        .iter()
        .map(|weights| (weights.len() as u64).min(16 << 20))
        .max()
        .unwrap_or(0);
    tenta_device::plugin::graph::graph_load_host_staging(
        tenta_device::plugin::hosting::HostingMode::WorkerProcess,
        artifact.head().len() as u64,
        ports,
        largest,
    )
}

/// **A multi-megabyte graph loads within its reservation and never copies its weights** (S4d
/// construction review, findings 1a and 1d), through a worker, where the probe sees the host
/// alone: `y = x + w` with a 4 MiB `raw_data` weight, and with a 1 MiB packed `float_data` weight
/// that B3 materializes once. The load's host peak is within `construction_transient_bytes` plus
/// the exact load staging, and within the staging (whose weights write carries the weights once)
/// plus the materialized bytes plus 1 MiB of structure: a second copy of the weights does not fit.
/// Each graph then runs and answers `x + w`.
///
/// **Mutation.** Copy the weights (or the head) in `load_onnx` again: the raw case's peak passes
/// the staging plus 1 MiB.
#[test]
fn a_multi_megabyte_graph_loads_within_its_reservation_without_a_weight_copy() {
    let _lock = host::plugin_lock();
    let mut hosted = Hosted::worker();
    for (label, n, typed, materialized) in [
        ("raw 4 MiB", 1_u64 << 20, false, 0_u64),
        ("typed 1 MiB", 1 << 18, true, 1 << 20),
    ] {
        let bytes = onnx_writer::add(n, typed);
        let staging = worker_load_staging(&bytes, 2).expect("B1–B3 build it");
        assert!(
            staging > 4 * n,
            "{label}: the weights write carries the weights once"
        );
        let reserved = tenta_serving::graph::construction_transient_bytes(&bytes) + staging;
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&charges));
        let (loaded, peak, _) =
            graph_host::allocation_peak(|| session.load_onnx(&source, &bytes, Vec::new(), 1, 1));
        let graph = loaded.unwrap_or_else(|f| panic!("{label}: {:?}", f.cause));
        let peak = peak as u64;
        println!(
            "SYNTHETIC {label} size={} peak={peak} staging={staging} reserved={reserved}",
            bytes.len()
        );
        assert!(
            peak <= reserved,
            "{label}: the load's host peak {peak} B exceeds its reservations {reserved} B"
        );
        assert!(
            peak <= staging + materialized + (1 << 20),
            "{label}: a peak of {peak} B holds more than one copy of the weights \
             (staging {staging} B, materialized {materialized} B)"
        );
        assert_eq!(charges.transient(), 0, "{label}");
        let x: Vec<u8> = (0..n)
            .flat_map(|i| (i as f32 * 0.5).to_le_bytes())
            .collect();
        let expected: Vec<u8> = (0..n)
            .flat_map(|i| (i as f32 * 0.5 + (i % 251) as f32).to_le_bytes())
            .collect();
        let outputs = session
            .run_host(
                &source,
                &graph,
                0,
                &[HostTensor {
                    dtype: F32,
                    dims: vec![1, n],
                    bytes: x,
                }],
            )
            .unwrap_or_else(|cause| panic!("{label}: {cause:?}"));
        assert_eq!(outputs.len(), 1, "{label}");
        assert!(outputs[0].bytes == expected, "{label}: y = x + w");
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        drop(session);
        assert!(loan.settle().is_ok(), "the original loan settles");
        hosted.reopen();
    }
    hosted.close();
}

/// **A document past the field cap is refused before anything is reserved or allocated** (S4d
/// construction review, rounds 1 and 2): a chain of 40,000 `Relu` nodes pre-scans to more than
/// the 128 Ki wire fields a construction may read, and is refused with the reader's own cause —
/// `Prepare`, no step, nothing kept, nothing ever reserved — at a host peak of the failure alone.
/// The same document reads past the field count under the reader's own limits, so the refusal is
/// the cap's.
///
/// **Mutation.** Drop the cap check: the load reserves for 200,000 fields and reads on.
#[test]
fn a_document_past_the_field_cap_is_refused_before_anything_is_reserved() {
    let bytes = onnx_writer::relu_chain(40_000);
    let fields = tenta_serving::graph::construction_scan(&bytes).fields;
    assert!(
        fields > tenta_serving::graph::CONSTRUCTION_FIELD_ALLOWANCE,
        "{fields}"
    );
    let unbounded = prepare_onnx_graph(&bytes, Vec::new(), &OnnxGraphAllowance::DEFAULT);
    assert!(
        !format!("{:?}", unbounded.as_ref().err()).contains("fields"),
        "the reader's own limits admit its fields"
    );
    drop(unbounded);
    let _lock = host::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the original operation");
    // A limit with room for nothing: the refusal reserves nothing.
    let charges = Arc::new(GraphCharges::new(0));
    let mut session = hosted.session(Arc::clone(&charges));
    let (refused, peak, _) = graph_host::allocation_peak(|| {
        session
            .load_onnx(&source, &bytes, Vec::new(), 1, 1)
            .map(|_| ())
            .expect_err("refused")
    });
    println!("FIELDS size={} fields={fields} peak={peak}", bytes.len());
    assert_eq!(
        format!("{:?}", refused.cause),
        "Prepare(Read(Wire(Limit(\"fields\"))))"
    );
    assert!(refused.steps.is_empty() && refused.construction.is_none());
    assert_eq!(
        refused.reserved_bytes(),
        0,
        "nothing kept, nothing reserved"
    );
    assert!(
        peak < 4096,
        "only the failure itself is allocated: {peak} B"
    );
    drop(refused);
    assert_eq!(
        (charges.charged(), charges.transient(), charges.retained()),
        (0, 0, 0)
    );
    drop(session);
    assert!(loan.settle().is_ok(), "the original loan settles");
}

/// One in-process load of `bytes` under an ample account: its refusal (or `None`), its host
/// allocation peak and its construction reservation.
fn load_in_process(bytes: &[u8]) -> (Option<String>, u64, u64) {
    let _lock = host::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the original operation");
    let charges = Arc::new(GraphCharges::new(AMPLE));
    let mut session = hosted.session(Arc::clone(&charges));
    let (loaded, peak, _) =
        graph_host::allocation_peak(|| session.load_onnx(&source, bytes, Vec::new(), 1, 1));
    let refusal = match loaded {
        Ok(graph) => {
            session
                .release(&source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
            None
        }
        Err(failure) => Some(format!(
            "{:?} {:?}",
            failure.cause,
            failure.construction.as_ref().map(|c| c.cause())
        )),
    };
    assert_eq!((charges.transient(), charges.retained()), (0, 0));
    drop(session);
    assert!(loan.settle().is_ok(), "the original loan settles");
    let reserved = tenta_serving::graph::construction_transient_bytes(bytes);
    (refusal, peak as u64, reserved)
}

/// **An `ints` attribute is funded before it is materialized** (S4d construction review, round 3,
/// finding F1). A 900 KB document whose `Transpose` carries a `perm` of 900,000 one-byte values
/// (the critic's experiment: 15.6 MB peak against a 2.0 MB reservation): the pre-scan counts them
/// and the reservation funds four eight-byte copies, so the load's host peak stays within it
/// while S1 refuses the list as no permutation. A `perm` that is a permutation of 300,000 axes
/// passes S1 and reaches B3, which holds its most copies before the rank rule refuses it: within
/// the reservation too. The 900,000 values on a `Relu`, which defines no attribute, are refused
/// by name before anything is materialized: its peak is a fraction of one copy.
///
/// **Mutation.** Materialize the list in `elements` (before the unknown-attribute check), or
/// leave the attribute values out of the materialization bound: the `Relu` peak passes one copy,
/// or the `Transpose` peak passes its reservation (and the allowance refuses it first).
#[test]
fn an_ints_attribute_is_funded_before_it_is_materialized() {
    let n = 900_000;
    let transpose = onnx_writer::with_ints("Transpose", "perm", n, 1);
    let (refusal, peak, reserved) = load_in_process(&transpose);
    println!(
        "INTS transpose size={} peak={peak} reserved={reserved} {refusal:?}",
        transpose.len()
    );
    let refusal = refusal.expect("S1 refuses a perm that is no permutation");
    assert!(refusal.contains("AttributeValue"), "{refusal}");
    assert!(
        peak <= reserved,
        "the load's host peak {peak} B exceeds its reservation {reserved} B"
    );
    let permutation = onnx_writer::transpose_permutation(300_000);
    let (refusal, peak, reserved) = load_in_process(&permutation);
    println!(
        "INTS permutation size={} peak={peak} reserved={reserved} {refusal:?}",
        permutation.len()
    );
    let refusal = refusal.expect("B3 refuses the perm against the rank");
    assert!(refusal.contains("AttributeShape"), "{refusal}");
    assert!(
        peak <= reserved,
        "the load's host peak {peak} B exceeds its reservation {reserved} B"
    );
    let bogus = onnx_writer::with_ints("Relu", "bogus", n, 1);
    let (refusal, peak, reserved) = load_in_process(&bogus);
    println!(
        "INTS relu size={} peak={peak} reserved={reserved} {refusal:?}",
        bogus.len()
    );
    let refusal = refusal.expect("an attribute Relu does not define");
    assert!(refusal.contains("UnknownAttribute"), "{refusal}");
    assert!(
        peak < (n as u64) * 8 / 4,
        "the list was materialized before its name was checked: {peak} B"
    );
}

/// **Folded typed shapes are funded by what is held, not by the document** (S4d construction
/// review, round 3, finding F5): 200 `Reshape` nodes each fold the same two-value `int64_data`
/// shape, 32 bytes a fold and 6,400 bytes in all, more than the document. Each fold's bytes are
/// given back once its node is inferred, so the graph loads within its reservation and answers
/// `y = x`. And a 64-value `int64_data` shape, one byte a value, is funded at its eight-byte
/// elements: the load reaches the rank rule that refuses it under the reader's own limits too.
///
/// **Mutation.** Keep a fold's bytes admitted past its node: the chain is refused
/// `MaterializedBytes`.
#[test]
fn folded_typed_shapes_are_funded_by_what_is_held() {
    let chain = onnx_writer::reshape_chain(200);
    assert!(chain.len() < 200 * 32, "{}", chain.len());
    let _lock = host::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the original operation");
    let charges = Arc::new(GraphCharges::new(AMPLE));
    let mut session = hosted.session(Arc::clone(&charges));
    let (loaded, peak, _) =
        graph_host::allocation_peak(|| session.load_onnx(&source, &chain, Vec::new(), 1, 1));
    let graph = loaded.unwrap_or_else(|f| panic!("the chain loads: {:?}", f.cause));
    let reserved = tenta_serving::graph::construction_transient_bytes(&chain);
    println!("FOLDS size={} peak={peak} reserved={reserved}", chain.len());
    let x: Vec<u8> = (0..256_u32)
        .flat_map(|i| (i as f32 * 0.25).to_le_bytes())
        .collect();
    let outputs = session
        .run_host(
            &source,
            &graph,
            0,
            &[HostTensor {
                dtype: F32,
                dims: vec![1, 256],
                bytes: x.clone(),
            }],
        )
        .expect("the chain runs");
    assert_eq!(outputs.len(), 1);
    assert!(outputs[0].bytes == x, "y = x");
    session
        .release(&source, graph)
        .map_err(|(_, r)| r)
        .expect("released");
    drop(session);
    assert!(loan.settle().is_ok(), "the original loan settles");
    drop(hosted);
    drop(_lock);

    let wide = onnx_writer::reshape_typed(64);
    let mut unbounded =
        prepare_onnx_graph(&wide, Vec::new(), &OnnxGraphAllowance::DEFAULT).expect("reads");
    build_onnx_graph(&mut unbounded).expect_err("a 64-axis reshape is refused");
    let expected = format!("{:?}", unbounded.cause());
    assert!(expected.contains("ResultRank"), "{expected}");
    drop(unbounded);
    let (refusal, peak, reserved) = load_in_process(&wide);
    let refusal = refusal.expect("refused");
    assert!(refusal.contains("ResultRank"), "{refusal}");
    assert!(peak <= reserved, "{peak} > {reserved}");
}

/// **A constant whose payload bytes parse as protobuf is one field** (S4d construction review,
/// round 3, finding F2): a 400 KB document holding an `int16` constant whose `raw_data` is
/// `08 00` repeated scans to its few real fields — where a scan of every value that parses
/// counted one field per two payload bytes, past the 128 Ki field cap — and its load is not
/// refused for fields.
///
/// **Mutation.** Recurse into `raw_data` in the scan: the document scans past the cap and is
/// refused `Limit("fields")`.
#[test]
fn a_constant_whose_payload_parses_is_one_field() {
    let bytes = onnx_writer::relu_with_int16_constant(200_000);
    let scan = tenta_serving::graph::construction_scan(&bytes);
    println!(
        "INT16 size={} fields={} raw={}",
        bytes.len(),
        scan.fields,
        scan.raw_bytes
    );
    assert!(scan.fields < 64, "{scan:?}");
    assert_eq!(scan.raw_bytes, 400_000);
    let (refusal, peak, reserved) = load_in_process(&bytes);
    assert!(
        !refusal.as_deref().unwrap_or("").contains("fields"),
        "{refusal:?}"
    );
    assert!(peak <= reserved, "{peak} > {reserved}");
}

/// **A kept load failure never starves a held graph's worst run** (S4d construction review,
/// finding 2). A held load (1,000 B, a worst run of 64 MiB) and a load of `b59` that B3 refuses:
/// with room for its construction beside the held load and its worst run, the failure keeps the
/// construction as retained custody, counted as held; one byte less, and the failure drops the
/// construction at once, gives its reservation back and says why. Either way the held graph's
/// worst run fits while the failure is kept, so its 429 always clears.
///
/// **Mutation.** Keep the failure's reservation transient (no `retain_custody`): the one-byte-short
/// case keeps the construction and the worst run cannot be reserved while it lives.
#[test]
fn a_kept_load_failure_never_starves_a_held_graphs_worst_run() {
    let bytes = read(sources().join("s2-onnx/corpus/b59_symbol_over_128_bytes.onnx"));
    let construction = tenta_serving::graph::construction_transient_bytes(&bytes);
    let (held, worst) = (1_000_u64, 64_u64 << 20);
    let _lock = host::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the original operation");
    for (limit, retained) in [
        (held + construction + worst, true),
        (held + construction + worst - 1, false),
    ] {
        let charges = Arc::new(GraphCharges::new(limit));
        let graph = charges
            .check_and_charge(held, worst)
            .expect("the held load");
        let mut session = hosted.session(Arc::clone(&charges));
        let refused = session
            .load_onnx(&source, &bytes, Vec::new(), 1, 1)
            .map(|_| ())
            .expect_err("B3 refuses b59");
        assert!(
            matches!(refused.cause, GraphSessionRefusal::Build(_)),
            "{:?}",
            refused.cause
        );
        if retained {
            assert!(refused.construction.is_some() && refused.released_for_room.is_none());
            assert_eq!(
                (
                    refused.reserved_bytes(),
                    charges.retained(),
                    charges.transient()
                ),
                (construction, construction, 0),
                "the construction is retained custody"
            );
        } else {
            assert!(refused.construction.is_none(), "dropped for room");
            let why = refused.released_for_room.expect("the account's refusal");
            assert_eq!((why.held, why.limit), (held, limit));
            assert_eq!(
                (
                    refused.reserved_bytes(),
                    charges.retained(),
                    charges.transient()
                ),
                (0, 0, 0),
                "its reservation was given back"
            );
        }
        // The held graph's worst run fits while the failure is kept.
        let run = charges
            .reserve_transient(worst)
            .expect("the held graph's worst run fits beside the kept failure");
        drop(run);
        drop(refused);
        assert_eq!((charges.retained(), charges.transient()), (0, 0));
        charges.refund(graph).expect("its own account");
        assert_eq!(charges.fault(), None);
        drop(session);
    }
    assert!(loan.settle().is_ok(), "the original loan settles");
}

/// **An export a profile cuts is loaded cut, on every backend, and the cut file is its profile's** (ADR-0045 amendment of
/// 2026-12-01, the graph cut; ignored: the exports are read in place under `<test models>/onnx`). MoveNet's export, the palm
/// detector's and the hand landmark model's are each their profile's by their class; `graph_file` writes the cut file for a
/// backend with no byte row, never cuts a cut file again, and both files name the profile. That each form is the one its profile
/// lists is `tenta-tensor-processors`' `every_form_the_host_makes_is_its_profiles`.
#[test]
#[ignore = "reads the real inventory models in place (<test models>/onnx)"]
fn the_cut_export_is_its_profiles() {
    use tenta_tensor_processors::cut_graph::with_cut;
    let exports = [
        (
            &tenta_tensor_processors::MOVENET,
            "movenet-lightning/model.onnx",
        ),
        (
            &tenta_tensor_processors::MEDIAPIPE_PALM,
            "mediapipe-palm/palm_detection_mediapipe_2023feb.onnx",
        ),
        (
            &tenta_tensor_processors::MEDIAPIPE_HAND,
            "mediapipe-hand/handpose_estimation_mediapipe_2023feb.onnx",
        ),
    ];
    for (profile, name) in exports {
        let path = PathBuf::from(tenta_test_models::path("onnx")).join(name);
        let export = std::fs::read(&path).expect("the export");
        let file = with_cut(&export, profile.cut.expect("the profile's cut")).expect("the cut");
        let account = Arc::new(GraphCharges::new(AMPLE));
        let loaded = tenta_serving::graph::graph_file(export.clone(), "cpu", &account)
            .expect("the export, cut");
        assert!(!loaded.picked);
        assert_eq!(
            loaded.bytes, file,
            "a backend with no byte row loads the cut file"
        );
        assert_eq!(loaded.profile, Some(profile.name));
        let again = tenta_serving::graph::graph_file(file.clone(), "cpu", &account)
            .expect("as it was read");
        assert_eq!(
            (again.bytes, again.profile),
            (file.clone(), Some(profile.name)),
            "a cut file is not cut again"
        );
    }
}

/// A protobuf length-delimited field `number` holding `payload`.
fn field(number: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 12);
    let mut varint = |mut value: u64| {
        loop {
            let byte = (value & 0x7f) as u8;
            value >>= 7;
            if value == 0 {
                out.push(byte);
                break;
            }
            out.push(byte | 0x80);
        }
    };
    varint(number << 3 | 2);
    varint(payload.len() as u64);
    out.extend_from_slice(payload);
    out
}

/// **A structure whose text would pass what its load is funded for is refused before it is held** (ADR-0070 extended to
/// `onnx-graph`; the review of the series' second commit): a 20,001-dimension float weight (one packed field, no values: a zero
/// dimension) read as each of 100,000 operands of one node is a document of a third of a megabyte whose canonical text would be
/// gigabytes. `graph_file` refuses it by name within its reservation; the load, which reads it within its construction's
/// reservation, finds no profile and leaves it to the construction, which refuses it, its host peak within that reservation.
///
/// **Mutation.** Charge an operand's text after it is made, or a line after it is formatted: the peak passes the reservation
/// (and the process holds gigabytes); map a read past its bound to a raw graph: the refusal is another.
#[test]
fn a_structure_past_its_funding_is_refused_before_it_is_held() {
    let mut dims = vec![1_u8; 20_000];
    dims.push(0);
    // TensorProto: dims (1, packed), data_type (2) = FLOAT, name (8) = "w"
    let mut tensor = field(1, &dims);
    tensor.extend_from_slice(&[0x10, 0x01]);
    tensor.extend(field(8, b"w"));
    let mut node = Vec::new();
    for _ in 0..100_000 {
        node.extend(field(1, b"w"));
    }
    node.extend(field(2, b"y"));
    node.extend(field(4, b"Sum"));
    let mut graph = field(1, &node);
    graph.extend(field(5, &tensor));
    graph.extend(field(12, &field(1, b"y")));
    let mut model = vec![0x08, 0x07];
    model.extend(field(7, &graph));
    // opset_import (8): version (2) 13
    model.extend(field(8, &[0x10, 0x0d]));
    let reserved = tenta_serving::graph::construction_transient_bytes(&model);
    let account = Arc::new(GraphCharges::new(AMPLE));
    let (read, peak, _) = graph_host::allocation_peak(|| {
        tenta_serving::graph::graph_file(model.clone(), "cpu", &account).map(|read| read.profile)
    });
    println!(
        "PAST size={} peak={peak} reserved={reserved} {read:?}",
        model.len()
    );
    assert_eq!(
        read,
        Err(ServingRefusal::Processor {
            rule: tenta_serving::graph::STRUCTURE_PAST_ITS_FUNDING
        })
    );
    assert!(
        peak as u64 <= reserved + model.len() as u64,
        "the read's host peak {peak} B passes its reservation {reserved} B beside the file's copy"
    );
    assert_eq!((account.transient(), account.charged()), (0, 0));
    let (refusal, peak, reserved) = load_in_process(&model);
    println!("PAST load peak={peak} reserved={reserved} {refusal:?}");
    assert!(refusal.is_some(), "the construction refuses it");
    assert!(
        peak <= reserved,
        "the load's host peak {peak} B passes its reservation {reserved} B"
    );
}

/// **A typed value field is counted before its values are read** (the fix check of the series' second commit): a Constant of
/// one float whose packed `float_data` holds a million is one wire field, so its funding is small; its values are refused by
/// their count before any of them is made into text, and `graph_file`'s host peak stays within its reservation beside the file.
///
/// **Mutation.** Check the count after the values are read (as the raw bytes' length is checked first): the peak is tens of
/// megabytes, past the reservation.
#[test]
fn a_typed_value_field_is_counted_before_it_is_read() {
    // TensorProto: dims (1) = [1], data_type (2) = FLOAT, float_data (4) packed, a million floats
    let mut tensor = field(1, &[1]);
    tensor.extend_from_slice(&[0x10, 0x01]);
    tensor.extend(field(4, &vec![0_u8; 4_000_000]));
    // AttributeProto: name (1) "value", t (5), type (20) = TENSOR
    let mut attribute = field(1, b"value");
    attribute.extend(field(5, &tensor));
    attribute.extend_from_slice(&[0xa0, 0x01, 0x04]);
    let mut constant = field(2, b"c");
    constant.extend(field(4, b"Constant"));
    constant.extend(field(5, &attribute));
    let mut sum = field(1, b"c");
    sum.extend(field(2, b"y"));
    sum.extend(field(4, b"Sum"));
    let mut graph = field(1, &constant);
    graph.extend(field(1, &sum));
    graph.extend(field(12, &field(1, b"y")));
    let mut model = vec![0x08, 0x07];
    model.extend(field(7, &graph));
    model.extend(field(8, &[0x10, 0x0d]));
    let reserved = tenta_serving::graph::construction_transient_bytes(&model);
    let account = Arc::new(GraphCharges::new(AMPLE));
    let (read, peak, _) = graph_host::allocation_peak(|| {
        tenta_serving::graph::graph_file(model.clone(), "cpu", &account).map(|read| read.profile)
    });
    println!(
        "TYPED size={} peak={peak} reserved={reserved} {read:?}",
        model.len()
    );
    assert!(
        peak as u64 <= reserved + 2 * model.len() as u64,
        "the read's host peak {peak} B passes its reservation {reserved} B beside the file and its copy"
    );
    assert_eq!((account.transient(), account.charged()), (0, 0));
}

/// **A pinned export is recognised as its profile within the reservation its load is funded with** (ADR-0070 extended to
/// `onnx-graph`; ignored: the exports are read in place under `<test models>/onnx`). `graph_file` reads a file's structure
/// inside a reservation as large as its construction's; for each export the host peak of `graph_file` is within that reservation
/// beside the file's own copy and its cut, and the read finds the export's profile (a read past its bound is refused).
#[test]
#[ignore = "reads the real inventory models in place (<test models>/onnx)"]
fn a_pinned_export_is_recognised_within_its_funding() {
    let mut read = 0;
    for (profile, name) in [
        ("yunet-v1", "yunet/face_detection_yunet_2023mar.onnx"),
        ("scrfd-v1", "buffalo_s/det_500m.onnx"),
        ("ppocr-det-v1", "ppocrv5/ppocrv5_det.onnx"),
        ("yolo-face-v1", "yolo11n-face/model.onnx"),
        ("yolo-pose-v1", "yolov8n-pose/model.onnx"),
        ("yolox-v1", "yolox-tiny/yolox_tiny.onnx"),
        ("hsemotion-v1", "hsemotion/enet_b0_8_best_afew.onnx"),
        ("movenet-v1", "movenet-lightning/model.onnx"),
        (
            "mediapipe-palm-v1",
            "mediapipe-palm/palm_detection_mediapipe_2023feb.onnx",
        ),
        (
            "mediapipe-hand-v1",
            "mediapipe-hand/handpose_estimation_mediapipe_2023feb.onnx",
        ),
    ] {
        let Ok(bytes) = std::fs::read(PathBuf::from(tenta_test_models::path("onnx")).join(name))
        else {
            println!("MISSING {name}");
            continue;
        };
        let account = Arc::new(GraphCharges::new(AMPLE));
        // the CPU's row edits no file but a cut export, whose cut is a new file of at most the export's bytes
        let (found, peak, _) = graph_host::allocation_peak(|| {
            tenta_serving::graph::graph_file(bytes.clone(), "cpu", &account)
                .map(|read| read.profile)
        });
        let reserved = tenta_serving::graph::construction_transient_bytes(&bytes);
        println!("RECOGNISED {name} peak={peak} reserved={reserved}");
        assert_eq!(found, Ok(Some(profile)), "{name}");
        assert!(
            peak as u64 <= reserved + 2 * bytes.len() as u64,
            "{name}: the read's host peak {peak} B passes the load's reservation {reserved} B beside the file and its cut"
        );
        read += 1;
    }
    assert!(read > 0, "no pinned export is under the test models");
}

/// **Real inventory models construct within their reservation** (S4d construction review,
/// finding 1a; ignored: the models are read in place under `TENTA_ONNX_MODELS`, default
/// `<test models>/onnx`, each at its SHA-256 in `tests/fixtures/real-onnx-models.txt`). Through a
/// worker, each load's host peak — B1–B3 and whatever host steps it reaches — is within its
/// construction reservation plus its load staging. Prints `size peak reserved outcome` per model.
#[test]
#[ignore = "reads the real inventory models in place (TENTA_ONNX_MODELS)"]
fn real_models_construct_within_their_reservation() {
    let root = PathBuf::from(
        std::env::var("TENTA_ONNX_MODELS")
            .unwrap_or_else(|_| tenta_test_models::path("onnx").to_owned()),
    );
    let list = String::from_utf8(read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/real-onnx-models.txt"),
    ))
    .expect("utf8");
    let _lock = host::plugin_lock();
    let mut hosted = Hosted::worker();
    let mut measured = 0;
    for line in list
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let mut words = line.split_whitespace();
        let (sha, size, path) = (
            words.next().expect("sha"),
            words.next().expect("size").parse::<u64>().expect("size"),
            words.next().expect("path"),
        );
        let Ok(bytes) = std::fs::read(root.join(path)) else {
            println!("MISSING {path}");
            continue;
        };
        assert_eq!(bytes.len() as u64, size, "{path}");
        assert_eq!(hex(&Sha256::digest(&bytes)), sha, "{path}");
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&charges));
        let (loaded, peak, _) =
            graph_host::allocation_peak(|| session.load_onnx(&source, &bytes, Vec::new(), 1, 1));
        let (outcome, staging) = match loaded {
            Ok(graph) => {
                let ports = (graph.inputs().len() + graph.outputs().len()) as u64;
                session
                    .release(&source, graph)
                    .map_err(|(_, r)| r)
                    .expect("released");
                (
                    "loaded".to_owned(),
                    worker_load_staging(&bytes, ports).expect("staging"),
                )
            }
            Err(failure) => (format!("{:?}", failure.cause), 0),
        };
        let reserved = tenta_serving::graph::construction_transient_bytes(&bytes) + staging;
        println!("REAL {path} size={size} peak={peak} reserved={reserved} outcome={outcome}");
        assert!(
            peak as u64 <= reserved,
            "{path}: the load's host peak {peak} B exceeds its reservations {reserved} B"
        );
        assert_eq!(
            (charges.transient(), charges.retained(), charges.charged()),
            (0, 0, 0),
            "{path}"
        );
        drop(session);
        assert!(loan.settle().is_ok(), "the original loan settles");
        hosted.reopen();
        measured += 1;
    }
    assert!(measured > 0, "no inventory model under {}", root.display());
    hosted.close();
}

// ---- the worker's bridge staging (S4d E2) -----------------------------------------------------

/// A run's input bytes in storage aligned to eight, as a canonical frame lends them.
fn aligned_words(bytes: &[u8]) -> Vec<u64> {
    let mut words = vec![0_u64; bytes.len().div_ceil(8)];
    for (word, chunk) in words.iter_mut().zip(bytes.chunks(8)) {
        let mut eight = [0_u8; 8];
        eight[..chunk.len()].copy_from_slice(chunk);
        *word = u64::from_le_bytes(eight);
    }
    words
}

fn word_bytes(words: &[u64], length: usize) -> &[u8] {
    // SAFETY: `u64` has no padding and every byte of it is initialized; the length is within the
    // words' bytes.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), length) }
}

fn word_bytes_mut(words: &mut [u64], length: usize) -> &mut [u8] {
    // SAFETY: as `word_bytes`, through the one exclusive borrow of `words`.
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), length) }
}

/// What one worker-mode run of `graph` measured: the bridge's own host peak against its staging,
/// and the whole run's host peak against its reservation.
struct StagingMargins {
    transport: (usize, u64),
    run: (usize, u64),
}

/// Runs `graph` twice through a worker under the allocation probe, with `inputs` at the ports'
/// maxima: once dispatched directly on the model port, outputs allocated before the probe starts,
/// so the probe sees only the call's host side; once through `GraphSession::run`. Both answer the
/// same bytes.
fn measure_worker_run(
    hosted: &Hosted,
    source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
    session: &mut tenta_serving::graph::GraphSession<'_>,
    graph: &LoadedGraph,
    inputs: &[(u32, Vec<u64>, Vec<u8>)],
    label: &str,
) -> StagingMargins {
    use tenta_device::plugin::graph::{
        GraphOutput, GraphRequest, GraphTensor, run_graph_host_bookkeeping, run_graph_host_staging,
    };
    use tenta_device::plugin::hosting::HostingMode;
    use tenta_device::plugin::session::{ModelCall, ModelOperation};
    let words: Vec<Vec<u64>> = inputs
        .iter()
        .map(|(_, _, bytes)| aligned_words(bytes))
        .collect();
    let views: Vec<FrameTensor<'_>> = inputs
        .iter()
        .zip(&words)
        .enumerate()
        .map(|(port, ((dtype, dims, bytes), words))| {
            tensor(port as u32, *dtype, dims, word_bytes(words, bytes.len()))
        })
        .collect();
    let sizes = tenta_serving::graph::GraphSession::admit_inputs(graph, &views)
        .unwrap_or_else(|r| panic!("{label}: {r:?}"));
    // The call is funded by `tenta-device`'s own exact figures alone (S4d E2 review): the
    // bridge's staging and the adapter's host bookkeeping, with no per-tensor allowance.
    let transport_funded =
        run_graph_host_staging(HostingMode::WorkerProcess, std::slice::from_ref(&sizes))
            .expect("a staging figure")
            + run_graph_host_bookkeeping(
                HostingMode::WorkerProcess,
                sizes.inputs.len(),
                sizes.capacities.len(),
                std::slice::from_ref(&sizes),
            )
            .expect("a bookkeeping figure");
    let run_funded =
        tenta_serving::graph::run_transient_bytes(HostingMode::WorkerProcess, &views, &sizes)
            .expect("a run demand");
    // The load kept this graph's worst run free of held bytes (S4d review finding 1): through a
    // worker it covers the bridge's staging too, so it covers this run's reservation.
    let worst = tenta_serving::graph::worst_run_transient_bytes(
        HostingMode::WorkerProcess,
        graph.inputs(),
        graph.outputs(),
    )
    .expect("a worst run");
    assert!(
        worst >= run_funded,
        "{label}: the worst run {worst} B is below a run's reservation {run_funded} B"
    );
    // Directly on the port: everything the caller owns exists before the probe starts.
    let tensors: Vec<GraphTensor<'_>> = views
        .iter()
        .map(|view| GraphTensor {
            port: view.port,
            dtype: view.dtype,
            rank: view.rank,
            shape: view.shape,
            bytes: view.bytes,
        })
        .collect();
    let mut storage: Vec<Vec<u64>> = sizes
        .capacities
        .iter()
        .map(|capacity| vec![0_u64; (*capacity as usize).div_ceil(8)])
        .collect();
    let mut outputs: Vec<GraphOutput<'_>> = graph
        .outputs()
        .iter()
        .zip(storage.iter_mut())
        .zip(&sizes.capacities)
        .enumerate()
        .map(|(port, ((row, words), capacity))| GraphOutput {
            port: port as u32,
            dtype: row.dtype,
            bytes: word_bytes_mut(words, *capacity as usize),
            rank: 0,
            shape: [0; 8],
            written: 0,
        })
        .collect();
    let mut requests = [GraphRequest {
        inputs: &tensors,
        outputs: &mut outputs,
    }];
    let (model, workspace) = graph.fronts();
    let (answered, transport_peak, _) = graph_host::allocation_peak(|| {
        let call = hosted
            .port
            .try_begin_call(ModelOperation::RunGraph)
            .expect("a run call");
        let ModelCall::RunGraph(call) = call else {
            panic!("{label}: the run operation");
        };
        let mut prepared = call
            .prepare(source, hosted.world.security, model, workspace, 0)
            .expect("prepared");
        prepared.check_authenticated_owner().expect("the owner");
        prepared
            .dispatch(&mut requests)
            .settle_with(|answer| answer)
    });
    assert_eq!(answered.unwrap_or_else(|r| panic!("{label}: {r:?}")), 1);
    let direct: Vec<Vec<u8>> = outputs
        .iter()
        .map(|output| output.bytes[..output.written as usize].to_vec())
        .collect();
    // Through the session, as the serving entry runs it.
    let (run, run_peak, _) = graph_host::allocation_peak(|| session.run(source, graph, 0, &views));
    let run = run.unwrap_or_else(|r| panic!("{label}: {r:?}"));
    let answered: Vec<&[u8]> = run.outputs.iter().map(|o| o.bytes.as_slice()).collect();
    let direct: Vec<&[u8]> = direct.iter().map(Vec::as_slice).collect();
    assert_eq!(
        answered, direct,
        "{label}: both dispatches answer the same bytes"
    );
    drop(run);
    assert!(
        transport_peak as u64 <= transport_funded,
        "{label}: the call's host peak {transport_peak} B exceeds the bridge's staging and the \
         per-tensor bookkeeping {transport_funded} B"
    );
    assert!(
        run_peak as u64 <= run_funded,
        "{label}: the run's host peak {run_peak} B exceeds its reservation {run_funded} B"
    );
    StagingMargins {
        transport: (transport_peak, transport_funded),
        run: (run_peak, run_funded),
    }
}

/// **Through a worker, a run's host peak stays within what the bridge reports it stages**
/// (S4d E2), for YuNet and every C6 source graph at its ports' maxima.
///
/// The probe sees only the host. Dispatched directly on the model port — the caller's inputs and
/// outputs allocated before the probe starts — a run's peak is the bridge client's own staging
/// (`tenta_device`'s `run_graph_host_staging`: the larger frame and the client's bookkeeping)
/// plus the host's per-tensor admission bookkeeping, and stays within their sum. Through
/// `GraphSession::run`, the whole run's peak stays within the reservation the session takes for it
/// (`run_transient_bytes`, the bridge's staging included). Both dispatches answer the same bytes,
/// and C6 checks those bytes against the in-process goldens.
///
/// **Mutations.** Restore the encoder's growth per append: the request frame is reallocated with
/// its predecessor alive, about twice YuNet's 4.9 MB input. Restore the input copies or the
/// decoded output copies: each adds a run's tensors again. Keep the request frame while the reply
/// is read: a reply-dominant graph holds both.
#[test]
fn a_worker_run_stays_within_the_staging_its_bridge_reports() {
    let golden = graph_lines(&goldens());
    let c21 = graph_lines(
        &String::from_utf8(read(fixtures().join("graphs/c21-runs.txt"))).expect("utf8"),
    );
    let (specs, mut sources_list) = c6_sources(&golden, &c21);
    sources_list.push((
        "yunet".to_owned(),
        sources().join("models/face_detection_yunet_2023mar.onnx"),
        0,
    ));
    let _lock = host::plugin_lock();
    let mut hosted = Hosted::worker();
    let mut tightest_transport = (u64::MAX, String::new());
    let mut tightest_run = (u64::MAX, String::new());
    let mut reply_dominant = 0_u32;
    for batch in sources_list.chunks(32) {
        let loan = hosted.source();
        let mut session = hosted.session(Arc::new(GraphCharges::new(AMPLE)));
        for (label, path, seed) in batch {
            let bytes = read(path.clone());
            let bindings = specs.get(label).cloned().unwrap_or_default();
            let graph = {
                let source = loan.current().expect("the original operation");
                session
                    .load_onnx(&source, &bytes, bindings, 1, 1)
                    .unwrap_or_else(|f| panic!("{label}: {:?}", f.cause))
            };
            let inputs = if label == "yunet" {
                vec![(F32, vec![1, 3, 640, 640], pixels(*seed, 3 * 640 * 640))]
            } else {
                signed_inputs(&graph, *seed)
            };
            let input_bytes: u64 = inputs.iter().map(|(_, _, b)| b.len() as u64).sum();
            let output_bytes: u64 = graph
                .outputs()
                .iter()
                .map(|port| {
                    port.max[..port.rank as usize]
                        .iter()
                        .product::<u64>()
                        .saturating_mul(
                            tenta_execution_artifact::onnx_graph_dtype_width(port.dtype)
                                .expect("a width"),
                        )
                })
                .sum();
            if output_bytes > input_bytes {
                reply_dominant += 1;
            }
            let source = loan.current().expect("the original operation");
            let margins =
                measure_worker_run(&hosted, &source, &mut session, &graph, &inputs, label);
            let transport = margins.transport.1 - margins.transport.0 as u64;
            let run = margins.run.1 - margins.run.0 as u64;
            if transport < tightest_transport.0 {
                tightest_transport = (transport, label.clone());
            }
            if run < tightest_run.0 {
                tightest_run = (run, label.clone());
            }
            if label == "yunet" {
                println!(
                    "yunet: transport peak {} B of {} B; run peak {} B of {} B",
                    margins.transport.0, margins.transport.1, margins.run.0, margins.run.1
                );
            }
            let source = loan.current().expect("the original operation");
            session
                .release(&source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
        }
        drop(session);
        assert!(loan.settle().is_ok(), "the original loan settles");
        hosted.reopen();
    }
    println!(
        "tightest transport margin {} B ({}); tightest run margin {} B ({}); {} reply-dominant",
        tightest_transport.0, tightest_transport.1, tightest_run.0, tightest_run.1, reply_dominant
    );
    assert!(
        reply_dominant > 0,
        "the corpus exercises reply-dominant runs"
    );
    hosted.close();
}
