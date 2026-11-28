// =============================================================================
// File: s4_http.rs
// Description: TF-P02-080 S4d part 2: `/v1/tensors` over a real socket — seeded YuNet against the
//              unchanged goldens in both hosting modes, the funded body as the run's base,
//              hostile heads and bodies with allocation counting, the interim whole-request
//              deadline, and contention 429s with their refunds.
// Example: cargo test -p tenta-serving --features fixture --test s4_http
// =============================================================================

// The deadline and socket-reset tests below are Unix-only, which leaves their helpers unused elsewhere.
#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

//! The server under test is the crate's own `HttpServer::accept_one` over the one `ServingEntry`
//! and the typed `ServedGraph` port — the composition the binary uses — driven by a client thread
//! that writes raw bytes to a `127.0.0.1:0` socket. The allocation probe is thread-local, so the
//! figures are the serving thread's (and, in process, the plugin's); the client's are not counted.

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tenta_core_types::ContentHash;
use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};
use tenta_security::RecordingAudit;
use tenta_serving::auth::AuthenticationGate;
use tenta_serving::entry::{ServingEntry, ServingOutcome};
use tenta_serving::error::{ServingRefusal, ServingResult};
use tenta_serving::fixture::{
    AUTHORIZATION_HORIZON_SECONDS, FixtureEncoderModel, FixtureResultCache, FixtureRuntime,
    FixtureVerifier, NOW_SECONDS, SECRET, clock, configuration, digest as fixture_digest, tenant,
};
use tenta_serving::graph::{GraphSession, HostTensor, ServedGraph, run_transient_bytes};
use tenta_serving::graph_charges::GraphCharges;
use tenta_serving::http::HttpLimits;
use tenta_serving::ports::{
    GraphModel, GraphPinnedVersions, InstalledPorts, ModelCatalog, ModelVersions, ResolvedModel,
};
use tenta_serving::quota::{TenantGovernor, TenantQuota};
use tenta_serving::server::{
    GraphRoutes, HttpServer, TENSOR_FRAME_MEDIA_TYPE, graph_answer_deadline,
    graph_request_deadline, task_request_deadline,
};
use tenta_serving::tensor_frame::{FrameTensor, TensorFrame};

// Only part of the shared helpers is used here.
#[allow(dead_code)]
#[path = "common/graph_host.rs"]
mod graph_host;
#[allow(dead_code)]
#[path = "common/onnx_writer.rs"]
mod onnx_writer;
use graph_host::{Hosted, both_modes};

#[test]
#[ignore = "the typed worker half, launched by the graph controls"]
fn typed_worker_main() {
    graph_host::worker_main();
}

const AMPLE: u64 = 1 << 40;
const F32: u32 = 66;
/// What the serving thread may allocate outside the graph account for one request: the reader's
/// 8 KiB buffer, the head's strings, the entry's trace and configuration snapshot, a refusal's
/// JSON. Every body, run and answer byte is inside the account.
const TRANSPORT: usize = 64 * 1024;

// ---- fixtures -----------------------------------------------------------------------------------

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../reference/tests/fixtures/s3-onnx")
}

fn sources() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../model-runtime/tests/fixtures")
}

fn read(path: PathBuf) -> Vec<u8> {
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn yunet() -> Vec<u8> {
    let bytes = read(sources().join("models/face_detection_yunet_2023mar.onnx"));
    assert_eq!(
        hex(&Sha256::digest(&bytes)),
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
    );
    bytes
}

/// The unchanged S3 oracle's seeded YuNet digests.
fn yunet_seeds() -> Vec<(u64, String)> {
    String::from_utf8(read(fixtures().join("s3-goldens.txt")))
        .expect("utf8")
        .lines()
        .filter(|l| l.starts_with("yunet seed="))
        .map(|l| {
            let f: BTreeMap<&str, &str> = l
                .split_whitespace()
                .filter_map(|word| word.split_once('='))
                .collect();
            (f["seed"].parse().expect("seed"), f["sha256"].to_owned())
        })
        .collect()
}

#[allow(clippy::cast_precision_loss)]
fn pixels(seed: u64, count: usize) -> Vec<u8> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 56) as f32
        })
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

fn frame_body(model: &str, tensors: &[FrameTensor<'_>]) -> Vec<u8> {
    TensorFrame::from_parts(model, tensors)
        .expect("a canonical frame")
        .encode()
        .expect("encoded")
}

fn yunet_body(seed: u64) -> Vec<u8> {
    let data = pixels(seed, 3 * 640 * 640);
    frame_body("yunet", &[tensor(0, F32, &[1, 3, 640, 640], &data)])
}

fn processors() -> ContentHash {
    fixture_digest("declared-graph-processors", 3)
}

fn deployment() -> ContentHash {
    fixture_digest("deployment-configuration", 4)
}

/// The catalog's pins, from the completed B3 artifact alone.
fn catalog_pins(bytes: &[u8]) -> GraphPinnedVersions {
    let mut construction = prepare_onnx_graph(bytes, Vec::new(), &OnnxGraphAllowance::DEFAULT)
        .expect("the source admits");
    build_onnx_graph(&mut construction).expect("B3 builds");
    GraphPinnedVersions::from_artifact(
        construction.result().expect("the completed artifact"),
        processors(),
        deployment(),
    )
    .expect("the artifact's pins")
}

/// The served graph models of one server, owned by the fixture tenant.
struct GraphCatalog(Vec<(String, GraphPinnedVersions)>);

impl ModelCatalog for GraphCatalog {
    fn resolve(&self, name: &str) -> ServingResult<ResolvedModel> {
        let (_, pins) = self
            .0
            .iter()
            .find(|(served, _)| served == name)
            .ok_or_else(|| ServingRefusal::RequestFieldUnknownVariant {
                field: "model",
                named: name.to_owned(),
                known: self.0.iter().map(|(name, _)| name.clone()).collect(),
            })?;
        Ok(ResolvedModel {
            owner: tenant(),
            versions: ModelVersions::Graph(pins.clone()),
            adapters: Vec::new(),
            tools: Vec::new(),
        })
    }
}

/// The one entry with fixture authentication, and the HTTP server in front of it.
struct Front {
    entry: ServingEntry,
    verifier: FixtureVerifier,
    audit: RecordingAudit,
    runtime: FixtureRuntime,
    encoder: FixtureEncoderModel,
    results: FixtureResultCache,
    server: HttpServer,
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
            server: HttpServer::bound("127.0.0.1:0", HttpLimits::strict()).expect("bound"),
        }
    }

    fn address(&self) -> SocketAddr {
        self.server.address().expect("an address")
    }

    /// Accepts and serves one connection, with this thread's allocations counted: (outcome,
    /// peak live bytes).
    fn accept(
        &mut self,
        catalog: &dyn ModelCatalog,
        routes: &mut GraphRoutes<'_>,
    ) -> (ServingResult<Option<ServingOutcome>>, usize) {
        let ports = InstalledPorts {
            verifier: Some(&self.verifier),
            template: None,
            encoder: None,
            catalog: Some(catalog),
        };
        let (outcome, peak, _) = graph_host::allocation_peak(|| {
            self.server.accept_one(
                &mut self.entry,
                &ports,
                &mut self.runtime,
                &mut self.encoder,
                &mut self.results,
                routes,
                &clock(),
                &mut self.audit,
            )
        });
        (outcome, peak)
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

// ---- the client ---------------------------------------------------------------------------------

/// One step of a client.
enum Step {
    Send(Vec<u8>),
    Sleep(Duration),
    /// Half-closes the connection: the server reads end of file.
    Close,
}

/// What came back, and how long after the client's last step it began to arrive.
struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    /// Whether every byte the client wrote was taken: a server that closes over unread bytes
    /// resets the connection, and the client's write fails.
    sent: bool,
}

impl Reply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

/// A client thread that performs `steps` and reads the whole answer. A write the server refuses
/// to read (it closed) is not a failure: the answer it wrote first is what is checked.
fn client(address: SocketAddr, steps: Vec<Step>) -> JoinHandle<(Reply, Duration)> {
    std::thread::spawn(move || {
        let mut stream = TcpStream::connect(address).expect("connected");
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .expect("a read timeout");
        let mut last = Instant::now();
        let mut sent = true;
        for step in steps {
            match step {
                Step::Send(bytes) => {
                    sent &= stream.write_all(&bytes).is_ok();
                }
                Step::Sleep(pause) => std::thread::sleep(pause),
                Step::Close => {
                    let _ = stream.shutdown(std::net::Shutdown::Write);
                }
            }
            last = Instant::now();
        }
        let mut raw = Vec::new();
        let _ = stream.read_to_end(&mut raw);
        let waited = last.elapsed();
        let mut reply = parse_reply(&raw);
        reply.sent = sent;
        (reply, waited)
    })
}

/// A client that sends its head with `Expect: 100-continue`, waits for the interim answer (at most
/// half a second, far below curl's one-second wait), sends the body, and reads the final answer.
/// Panics when the interim answer does not come: the server did not honour the expectation.
fn continuing_client(address: SocketAddr, body: Vec<u8>) -> JoinHandle<(Reply, Duration)> {
    std::thread::spawn(move || {
        let mut stream = TcpStream::connect(address).expect("connected");
        let mut sent = head(SECRET, TENSOR_FRAME_MEDIA_TYPE, Some(body.len()));
        sent.truncate(sent.len() - 2);
        sent.extend_from_slice(b"Expect: 100-continue\r\n\r\n");
        stream.write_all(&sent).expect("the head");
        stream
            .set_read_timeout(Some(Duration::from_millis(500)))
            .expect("a read timeout");
        let interim = b"HTTP/1.1 100 Continue\r\n\r\n";
        let mut got = vec![0_u8; interim.len()];
        stream
            .read_exact(&mut got)
            .expect("`100 Continue` within half a second");
        assert_eq!(&got, interim);
        stream.write_all(&body).expect("the body");
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .expect("a read timeout");
        let started = Instant::now();
        let mut raw = Vec::new();
        let _ = stream.read_to_end(&mut raw);
        (parse_reply(&raw), started.elapsed())
    })
}

/// A response as status, headers and body.
fn parse_reply(raw: &[u8]) -> Reply {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("a response head");
    let head = String::from_utf8(raw[..split].to_vec()).expect("an ASCII head");
    let mut lines = head.split("\r\n");
    let status = lines
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .and_then(|code| code.parse().ok())
        .expect("a status");
    let headers = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
        .collect();
    Reply {
        status,
        headers,
        body: raw[split + 4..].to_vec(),
        sent: true,
    }
}

fn head(credential: &str, media: &str, length: Option<usize>) -> Vec<u8> {
    let mut head = format!(
        "POST /v1/tensors HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer {credential}\r\n\
         Content-Type: {media}\r\n"
    );
    if let Some(length) = length {
        head.push_str(&format!("Content-Length: {length}\r\n"));
    }
    head.push_str("\r\n");
    head.into_bytes()
}

fn request(body: &[u8]) -> Vec<Step> {
    vec![
        Step::Send(head(SECRET, TENSOR_FRAME_MEDIA_TYPE, Some(body.len()))),
        Step::Send(body.to_vec()),
    ]
}

/// The answer frame as host tensors, in port order, named `model`.
fn answered(reply: &Reply, model: &str) -> Vec<HostTensor> {
    assert_eq!(
        reply.status,
        200,
        "{}",
        String::from_utf8_lossy(&reply.body)
    );
    assert_eq!(reply.header("content-type"), Some(TENSOR_FRAME_MEDIA_TYPE));
    assert_eq!(
        reply.header("content-length"),
        Some(reply.body.len().to_string().as_str())
    );
    let frame = TensorFrame::decode(&reply.body).expect("a canonical answer frame");
    assert_eq!(
        frame.model(),
        model,
        "the answer is named with the served model"
    );
    frame
        .tensors()
        .enumerate()
        .map(|(port, tensor)| {
            assert_eq!(tensor.port as usize, port, "outputs in port order");
            HostTensor {
                dtype: tensor.dtype,
                dims: tensor.shape[..tensor.rank as usize].to_vec(),
                bytes: tensor.bytes.to_vec(),
            }
        })
        .collect()
}

fn refusal_reply(reply: &Reply, status: u16) {
    assert_eq!(
        reply.status,
        status,
        "{}",
        String::from_utf8_lossy(&reply.body)
    );
    assert_eq!(reply.header("content-type"), Some("application/json"));
}

/// Loads `bytes` on `hosted` as one `ServedGraph` named `name`, drawing from `account`.
fn served<'t, 's>(
    hosted: &'t Hosted,
    loan: &'s tenta_device::plugin::SourceOperationLoan<()>,
    account: &Arc<GraphCharges>,
    bytes: &[u8],
    name: &str,
) -> ServedGraph<'t, 's, ()> {
    let mut session: GraphSession<'t> = hosted.session(Arc::clone(account));
    let graph = {
        let source = loan.current().expect("the original operation");
        session
            .load_onnx(&source, bytes, Vec::new(), 1, 1)
            .unwrap_or_else(|f| panic!("{name}: {:?}", f.cause))
    };
    ServedGraph::new(
        session,
        graph,
        loan,
        name,
        tenant(),
        processors(),
        deployment(),
    )
}

fn release(served: ServedGraph<'_, '_, ()>, loan: &tenta_device::plugin::SourceOperationLoan<()>) {
    let (mut session, graph) = served.into_parts();
    let source = loan.current().expect("the original operation");
    session
        .release(&source, graph)
        .map_err(|(_, r)| r)
        .expect("released");
}

// ---- C17 over a real socket ----------------------------------------------------------------------

/// **C17's seeded YuNet requests over `/v1/tensors`, in both hosting modes**, equal to the
/// unchanged oracle goldens (ADR-0047 §3, S4d E3/E4).
///
/// - The answer is `200`, `application/vnd.tentaforge.tensor-frame`, one canonical frame named
///   `yunet` with the twelve outputs in port order; its digest is the S3 golden.
/// - The received body runs with zero input copies; one request and zero tokens are spent.
/// - The serving thread's allocation peak stays within the graph's worst request (its largest
///   body and the run grown on it) plus the fixed transport allowance; the account is back to
///   the held load once the answer is dropped.
///
/// **Mutations.** Write outputs out of port order, or name the answer with the client's text: the
/// decode or name check fails. Leave the body unreserved and grow nothing: the account check after
/// the request still balances, but the contention control below fails.
#[test]
fn c17_yunet_over_a_real_socket_in_both_modes() {
    let seeds = yunet_seeds();
    assert_eq!(seeds.len(), 2);
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    both_modes(|hosted, mode| {
        let hosting = hosted.execution.hosting();
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(hosted, &loan, &account, &bytes, "yunet");
        let held = account.charged();
        let worst = tenta_serving::graph::worst_run_transient_bytes(
            hosting,
            yunet.graph().inputs(),
            yunet.graph().outputs(),
        )
        .expect("a worst request");
        let mut front = Front::new();
        for (index, (seed, expected)) in seeds.iter().enumerate() {
            let body = yunet_body(*seed);
            let talker = client(front.address(), request(&body));
            let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
            let (outcome, peak) = front.accept(&catalog, &mut routes);
            drop(routes);
            let outcome = outcome
                .unwrap_or_else(|r| panic!("{mode} seed {seed}: {r:?}"))
                .expect("an outcome");
            let (reply, _) = talker.join().expect("the client");
            let outputs = answered(&reply, "yunet");
            assert_eq!(outputs.len(), 12, "{mode}");
            assert_eq!(&digest(&outputs), expected, "{mode} seed {seed}");
            let ServingOutcome::Graph(answer) = &outcome else {
                panic!("{mode}: {outcome:?}");
            };
            assert_eq!(answer.alignment_copies(), 0, "{mode}: zero input copies");
            assert_eq!(
                answer.outputs(),
                outputs.as_slice(),
                "{mode}: the bytes written"
            );
            println!(
                "HTTP {mode} seed={seed} body={} peak={peak} worst={worst} answer={} reply={}",
                body.len(),
                answer.funded_bytes(),
                reply.body.len()
            );
            assert!(
                peak as u64 <= worst + TRANSPORT as u64,
                "{mode}: the serving thread peaked at {peak} B, the worst request is {worst} B"
            );
            assert_eq!(
                (account.charged(), account.transient()),
                (held, answer.funded_bytes()),
                "{mode}: only the answer's own bytes are reserved; the body went with its request"
            );
            drop(outcome);
            assert_eq!(account.transient(), 0, "{mode}");
            assert_eq!(front.spent(), (index as u32 + 1, 0, 0), "{mode}");
            assert_eq!(yunet.seats().leased(), 0, "{mode}: the seat came back");
        }
        release(yunet, &loan);
        assert_eq!((account.charged(), account.transient()), (0, 0), "{mode}");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

// ---- contention ----------------------------------------------------------------------------------

/// **The body is the run's base, counted once** (S4d E4/E9), through a real socket in process.
///
/// With the account's free room exactly `body + run demand`, the request answers: the body's
/// reservation and the run grown on it fit together, so neither was counted twice. One byte less
/// is a `429` with `Retry-After: 1` from the run's growth, refunded: nothing spent, the seat back,
/// only the blocker left. With less room than the body itself, the body's own reservation is the
/// `429`, before any body byte is read or allocated.
///
/// **Mutations.** Add the body's bytes to the run's demand (double count): the exact fit is
/// refused. Reserve the run beside the body instead of growing it, and settle `GraphMemoryBusy`:
/// the refused request stays counted. Allocate the body before reserving it: the peak of the
/// refused-body request holds the body.
#[test]
fn the_body_is_the_runs_base_and_contention_is_a_refunded_429() {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let (seed, expected) = yunet_seeds().remove(0);
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &bytes, "yunet");
        let held = account.charged();
        let body = yunet_body(seed);
        let length = body.len() as u64;
        let demand = {
            let frame = TensorFrame::decode(&body).expect("a frame");
            let inputs: Vec<FrameTensor<'_>> = frame.tensors().copied().collect();
            let sizes = GraphSession::admit_inputs(yunet.graph(), &inputs).expect("admitted");
            run_transient_bytes(hosted.execution.hosting(), &inputs, &sizes).expect("a demand")
        };
        println!("HTTP contention body={length} run={demand} held={held}");
        let mut front = Front::new();
        let serve_with_room =
            |front: &mut Front, yunet: &mut ServedGraph<'_, '_, ()>, room: u64| {
                let blocker = account
                    .reserve_transient(AMPLE - held - room)
                    .expect("the blocker");
                let talker = client(front.address(), request(&body));
                let mut routes = GraphRoutes::over(Arc::clone(&account), vec![yunet]);
                let (outcome, peak) = front.accept(&catalog, &mut routes);
                drop(routes);
                let (reply, _) = talker.join().expect("the client");
                (outcome, peak, reply, blocker)
            };
        // Less room than the body: refused at its reservation, before a body byte is allocated.
        let (outcome, peak, reply, blocker) = serve_with_room(&mut front, &mut yunet, length - 1);
        let refused = outcome.expect_err("no room for the body");
        assert!(
            matches!(&refused, ServingRefusal::GraphMemoryBusy(r) if r.demand == length && !r.exceeds_room()),
            "{refused:?}"
        );
        refusal_reply(&reply, 429);
        assert_eq!(reply.header("retry-after"), Some("1"));
        assert!(peak < TRANSPORT, "the refused body allocated {peak} B");
        assert_eq!(account.transient(), blocker.bytes());
        drop(blocker);
        assert_eq!(front.spent(), (0, 0, 0), "nothing spent before admission");
        // The body fits and the run does not, by one byte: the run's growth is the 429, refunded.
        let (outcome, _, reply, blocker) =
            serve_with_room(&mut front, &mut yunet, length + demand - 1);
        let refused = outcome.expect_err("one byte short of the run");
        assert!(
            matches!(&refused, ServingRefusal::GraphMemoryBusy(r) if r.demand == length + demand && !r.exceeds_room()),
            "the refusal names the whole request, body and run: {refused:?}"
        );
        refusal_reply(&reply, 429);
        assert_eq!(reply.header("retry-after"), Some("1"));
        assert_eq!(
            account.transient(),
            blocker.bytes(),
            "body and run given back"
        );
        assert_eq!(front.spent(), (0, 0, 0), "refunded after admission");
        assert_eq!(yunet.seats().leased(), 0, "the seat came back");
        drop(blocker);
        // Exactly the room for the body and the run grown on it: answered.
        let (outcome, _, reply, blocker) = serve_with_room(&mut front, &mut yunet, length + demand);
        let outcome = outcome
            .unwrap_or_else(|r| panic!("the exact fit: {r:?}"))
            .expect("an outcome");
        assert_eq!(&digest(&answered(&reply, "yunet")), &expected);
        drop(outcome);
        drop(blocker);
        assert_eq!((account.charged(), account.transient()), (held, 0));
        assert_eq!(front.spent(), (1, 0, 0));
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

// ---- hostile heads and bodies ---------------------------------------------------------------------

/// **Hostile inputs on `/v1/tensors`, in process** (ADR-0047 §2, S4d E4/E5), each answered with
/// its status and the JSON error body, the account balanced and nothing spent:
///
/// | Input | Status | When |
/// | --- | --- | --- |
/// | a bad credential with a declared 4.9 MB body, no body sent | 401 | before any body byte, within a second; the loop held under half a second (no full linger for a silent client) |
/// | no credential | 401 | before the body |
/// | a JSON media type | 415 | before the body |
/// | no `Content-Length` | 400 | before the body |
/// | `Content-Length` one byte past the route's bound | 413 | before the body |
/// | a frame naming the small graph, longer than its bound but within the route's | 413 | after the 288-byte prefix, its reservation given back |
/// | a frame naming no served model | 400 | after the prefix |
/// | a body shorter than declared, then end of file | 400 | at the end of file |
/// | a well-formed prefix with a corrupt descriptor | 400 (`TensorFrame`) | after the body |
/// | a head that takes longer than its second | 408 | when the head completes |
/// | a body trickled below the 50 MB/s floor | 408 | at the whole-request deadline |
///
/// Before the body, the serving thread allocates only the bounded transport allowance — never a
/// byte of the declared body. After the reservation, never more than the reserved body and the
/// allowance.
///
/// **Mutations.** Check the credential after reading the body: the 401 waits for a body that never
/// comes and its peak holds 4.9 MB. Check only the route's bound: the small graph's frame is read
/// whole and refused later as a port mismatch. Drop the deadline: the trickle is served or times
/// out on the client instead of a 408.
#[test]
#[cfg(unix)]
fn hostile_heads_and_bodies_are_refused_before_their_effects() {
    let bytes = yunet();
    let small = onnx_writer::add(4, false);
    let catalog = GraphCatalog(vec![
        ("yunet".to_owned(), catalog_pins(&bytes)),
        ("add".to_owned(), catalog_pins(&small)),
    ]);
    both_modes(|hosted, mode| {
        println!("hostile requests, {mode}");
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(hosted, &loan, &account, &bytes, "yunet");
        let mut add = served(hosted, &loan, &account, &small, "add");
        let held = account.charged();
        let route = yunet.frame_bound();
        assert_eq!(
            add.frame_bound(),
            32 + 88 + 16,
            "the small graph's own bound"
        );
        let body = yunet_body(1001);
        let length = body.len();
        assert!(length as u64 <= route);
        let mut front = Front::new();
        let mut serve = |front: &mut Front, steps: Vec<Step>| {
            let talker = client(front.address(), steps);
            let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet, &mut add]);
            let accepting = Instant::now();
            let (outcome, peak) = front.accept(&catalog, &mut routes);
            let served = accepting.elapsed();
            drop(routes);
            let (reply, waited) = talker.join().expect("the client");
            assert_eq!(account.transient(), 0, "the account is balanced");
            assert_eq!(account.charged(), held);
            (outcome.expect_err("refused"), peak, reply, (waited, served))
        };
        let before_body = |peak: usize, what: &str| {
            assert!(
                peak < TRANSPORT,
                "{what}: {peak} B allocated before the body"
            );
        };

        // A bad credential, a declared body never sent: refused at once, before the body, and the
        // loop is not held a whole linger for a client that sends nothing (critic review of
        // `a9a65652`, finding 4).
        let audited = front.audit.records().len();
        // The client then holds its connection open, silent, for a second and a half.
        let (refused, peak, reply, (waited, held_loop)) = serve(
            &mut front,
            vec![
                Step::Send(head("wrong", TENSOR_FRAME_MEDIA_TYPE, Some(length))),
                Step::Sleep(Duration::from_millis(1500)),
            ],
        );
        assert_eq!(refused, ServingRefusal::CredentialRefused);
        refusal_reply(&reply, 401);
        before_body(peak, "bad credential");
        assert!(waited < Duration::from_secs(1), "answered in {waited:?}");
        println!("refused head, no body sent: the loop was held {held_loop:?}");
        assert!(
            held_loop < Duration::from_millis(500),
            "a silent refused client held the loop for {held_loop:?}"
        );
        assert_eq!(
            front.audit.records().len(),
            audited + 1,
            "the denial is audited"
        );
        // No credential.
        let (refused, peak, reply, _) = serve(
            &mut front,
            vec![Step::Send(head("", TENSOR_FRAME_MEDIA_TYPE, Some(length)))],
        );
        assert_eq!(refused, ServingRefusal::NoCredentialPresented);
        refusal_reply(&reply, 401);
        before_body(peak, "no credential");
        // An expired credential that still verifies: the full authentication refuses it before
        // the prefix or a reservation, and the answer names no served model (critic finding 2).
        front.verifier = FixtureVerifier::new().expiring_at(NOW_SECONDS);
        let audited = front.audit.records().len();
        let (refused, peak, reply, (waited, _)) = serve(
            &mut front,
            vec![
                Step::Send(head(SECRET, TENSOR_FRAME_MEDIA_TYPE, Some(length))),
                Step::Send(body[..4096].to_vec()),
            ],
        );
        front.verifier = FixtureVerifier::new();
        assert_eq!(refused, ServingRefusal::CredentialExpired);
        refusal_reply(&reply, 401);
        before_body(peak, "expired credential");
        assert!(waited < Duration::from_secs(1), "answered in {waited:?}");
        assert_eq!(
            front.audit.records().len(),
            audited + 1,
            "the expiry is audited"
        );
        let text = String::from_utf8_lossy(&reply.body);
        assert!(
            !text.contains("yunet") && !text.contains("add"),
            "no model information before authentication: {text}"
        );
        // A refused head followed at once by its whole body: the refusal still reaches the
        // client — the server drains the unread body instead of resetting the connection.
        let (refused, peak, reply, _) = serve(
            &mut front,
            vec![
                Step::Send(head("wrong", TENSOR_FRAME_MEDIA_TYPE, Some(length))),
                Step::Send(body.clone()),
            ],
        );
        assert_eq!(refused, ServingRefusal::CredentialRefused);
        refusal_reply(&reply, 401);
        assert!(reply.sent, "the unread body was drained, not reset");
        before_body(peak, "bad credential with its body");
        // A head dripped a byte at a time inside the idle bound: cut at the head's second,
        // whatever the head's length (critic finding 1).
        let dripped = head(SECRET, TENSOR_FRAME_MEDIA_TYPE, Some(length));
        // Sixty bytes over 1.2 s, then the client half-closes: without the head's own deadline
        // the server would read on to the end of file and answer a transport failure instead.
        let mut drip: Vec<Step> = dripped[..60]
            .iter()
            .flat_map(|byte| {
                [
                    Step::Send(vec![*byte]),
                    Step::Sleep(Duration::from_millis(20)),
                ]
            })
            .collect();
        drip.push(Step::Close);
        let (refused, peak, reply, (_, took)) = serve(&mut front, drip);
        assert!(
            matches!(
                refused,
                ServingRefusal::RequestDeadlineExceeded { at: "head", .. }
            ),
            "{refused:?}"
        );
        refusal_reply(&reply, 408);
        before_body(peak, "dripped head");
        assert!(
            took < Duration::from_millis(2000),
            "a dripped head held the loop for {took:?}"
        );
        // A JSON media type.
        let (refused, peak, reply, _) = serve(
            &mut front,
            vec![Step::Send(head(SECRET, "application/json", Some(length)))],
        );
        assert!(matches!(
            refused,
            ServingRefusal::UnsupportedMediaType { .. }
        ));
        refusal_reply(&reply, 415);
        before_body(peak, "media type");
        // No length.
        let (refused, peak, reply, _) = serve(
            &mut front,
            vec![Step::Send(head(SECRET, TENSOR_FRAME_MEDIA_TYPE, None))],
        );
        assert_eq!(refused, ServingRefusal::BodyLengthNotDeclared);
        refusal_reply(&reply, 400);
        before_body(peak, "no length");
        // One byte past the route's bound.
        let past = usize::try_from(route).expect("a usize") + 1;
        let (refused, peak, reply, _) = serve(
            &mut front,
            vec![Step::Send(head(
                SECRET,
                TENSOR_FRAME_MEDIA_TYPE,
                Some(past),
            ))],
        );
        assert_eq!(
            refused,
            ServingRefusal::BodyTooLarge {
                bytes: route + 1,
                limit: route
            }
        );
        refusal_reply(&reply, 413);
        before_body(peak, "past the route");
        // The small graph's name with a body past its own bound: refused after the prefix.
        let mut long = frame_body("add", &[tensor(0, F32, &[1, 4], &[0; 16])]);
        long.resize(200, 0);
        let (refused, peak, reply, _) = serve(&mut front, request(&long));
        assert_eq!(
            refused,
            ServingRefusal::BodyTooLarge {
                bytes: 200,
                limit: 136
            }
        );
        refusal_reply(&reply, 413);
        before_body(peak, "past the model");
        // A name no graph serves.
        let unknown = frame_body("nobody", &[]);
        let (refused, _, reply, _) = serve(&mut front, request(&unknown));
        assert!(
            matches!(&refused, ServingRefusal::RequestFieldUnknownVariant { named, known, .. }
                if named == "nobody" && known.is_empty()),
            "{refused:?}"
        );
        refusal_reply(&reply, 400);
        let text = String::from_utf8_lossy(&reply.body);
        assert!(
            !text.contains("yunet") && !text.contains("\"add"),
            "an unknown name does not list the served ones: {text}"
        );
        // A body shorter than declared.
        let (refused, peak, reply, _) = serve(
            &mut front,
            vec![
                Step::Send(head(SECRET, TENSOR_FRAME_MEDIA_TYPE, Some(length))),
                Step::Send(body[..4096].to_vec()),
                Step::Close,
            ],
        );
        assert_eq!(
            refused,
            ServingRefusal::BodyTruncated {
                expected: length as u64,
                received: 4096
            }
        );
        refusal_reply(&reply, 400);
        assert!(peak < length + TRANSPORT, "{peak} B for a {length} B body");
        // A well-formed prefix and a corrupt descriptor (the dtype of port 0).
        let mut corrupt = body.clone();
        corrupt[40 + 4] = 0xff;
        let (refused, peak, reply, _) = serve(&mut front, request(&corrupt));
        assert_eq!(refused, ServingRefusal::TensorFrame);
        refusal_reply(&reply, 400);
        assert!(peak < length + TRANSPORT, "{peak} B for a {length} B body");
        // A head slower than its second.
        let full = head(SECRET, TENSOR_FRAME_MEDIA_TYPE, Some(length));
        let (refused, peak, reply, _) = serve(
            &mut front,
            vec![
                Step::Send(full[..20].to_vec()),
                Step::Sleep(Duration::from_millis(1200)),
                Step::Send(full[20..].to_vec()),
            ],
        );
        assert!(
            matches!(
                refused,
                ServingRefusal::RequestDeadlineExceeded { at: "head", .. }
            ),
            "{refused:?}"
        );
        refusal_reply(&reply, 408);
        before_body(peak, "late head");
        // A body trickled below the floor: refused at the whole-request deadline.
        let mut trickle = vec![
            Step::Send(head(SECRET, TENSOR_FRAME_MEDIA_TYPE, Some(length))),
            Step::Send(body[..65_536].to_vec()),
        ];
        for chunk in body[65_536..].chunks(4096).take(40) {
            trickle.push(Step::Sleep(Duration::from_millis(100)));
            trickle.push(Step::Send(chunk.to_vec()));
        }
        let (refused, peak, reply, (_, took)) = serve(&mut front, trickle);
        println!("HTTP trickle refused after {took:?} with peak={peak}");
        assert!(
            matches!(
                refused,
                ServingRefusal::RequestDeadlineExceeded { at: "body", expected, .. }
                    if expected == length as u64
            ),
            "{refused:?}"
        );
        refusal_reply(&reply, 408);
        assert!(peak < length + TRANSPORT, "{peak} B for a {length} B body");
        let now = Instant::now();
        let allowed = graph_request_deadline(now, length as u64) - now;
        // The refusal is written at the deadline; the server then lingers at most a second over
        // the client's still-arriving bytes before it closes (critic finding 3).
        assert!(
            took >= allowed && took < allowed + Duration::from_millis(1500),
            "refused after {took:?}, the deadline is {allowed:?}"
        );

        // Nothing above was admitted; a legal request still answers, sent by a client that waits
        // for `100 Continue` before its body.
        assert_eq!(front.spent(), (0, 0, 0));
        let talker = continuing_client(front.address(), body.clone());
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet, &mut add]);
        let (outcome, _) = front.accept(&catalog, &mut routes);
        drop(routes);
        let (reply, _) = talker.join().expect("the client");
        drop(outcome.expect("a legal request").expect("an outcome"));
        assert_eq!(answered(&reply, "yunet").len(), 12);
        // The small graph answers `x + w` under its own name.
        let x: Vec<u8> = [1.5_f32, -2.0, 0.25, 8.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let talker = client(
            front.address(),
            request(&frame_body("add", &[tensor(0, F32, &[1, 4], &x)])),
        );
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet, &mut add]);
        let (outcome, _) = front.accept(&catalog, &mut routes);
        drop(routes);
        let (reply, _) = talker.join().expect("the client");
        drop(outcome.expect("the small graph").expect("an outcome"));
        let sum = answered(&reply, "add");
        let expected: Vec<u8> = [1.5_f32, -1.0, 2.25, 11.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(sum[0].bytes, expected, "x + w with w = [0, 1, 2, 3]");
        assert_eq!(front.spent(), (2, 0, 0));
        release(add, &loan);
        release(yunet, &loan);
        assert_eq!((account.charged(), account.transient()), (0, 0));
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

/// **A client that stops reading its answer is cut at the answer's own deadline** (critic review
/// of `d4a44280`, finding 1), in process: a graph whose answer is 16 MiB, far past what the two
/// socket buffers hold, and a client that sends its request and then reads nothing. The write
/// fails at `graph_answer_deadline` — one second and 50 MB/s over the answer — not after an idle
/// bound per write; the answer's funding goes with it, the request stays spent (it ran), the seat
/// comes back and a legal request still answers.
///
/// **Mutation.** Write the answer without its deadline: the write waits out the ten-second idle
/// bound and fails as an idle transport error.
#[test]
#[cfg(unix)]
fn a_stalled_reader_is_cut_at_the_answers_deadline() {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    const N: u64 = 1 << 22;
    let big = onnx_writer::add(N, false);
    let catalog = GraphCatalog(vec![("big".to_owned(), catalog_pins(&big))]);
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut graph = served(&hosted, &loan, &account, &big, "big");
        let held = account.charged();
        let x = vec![0_u8; (N * 4) as usize];
        let body = frame_body("big", &[tensor(0, F32, &[1, N], &x)]);
        let mut front = Front::new();
        let address = front.address();
        let length = body.len();
        let stalled = std::thread::spawn(move || {
            let mut stream = TcpStream::connect(address).expect("connected");
            stream
                .write_all(&head(SECRET, TENSOR_FRAME_MEDIA_TYPE, Some(length)))
                .expect("the head");
            stream.write_all(&body).expect("the body");
            // Reads nothing for longer than the answer's deadline, then goes away.
            std::thread::sleep(Duration::from_secs(5));
        });
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut graph]);
        let accepting = Instant::now();
        let (outcome, _) = front.accept(&catalog, &mut routes);
        let took = accepting.elapsed();
        drop(routes);
        let refused = outcome.expect_err("the stalled reader is cut");
        assert!(
            matches!(
                refused,
                ServingRefusal::Transport {
                    at: "graph answer deadline",
                    ..
                }
            ),
            "{refused:?}"
        );
        let now = Instant::now();
        let answer_deadline = graph_answer_deadline(now, length as u64) - now;
        println!("HTTP stalled reader cut after {took:?} (answer deadline {answer_deadline:?})");
        assert!(
            took < answer_deadline + Duration::from_secs(2),
            "the stalled reader held the loop for {took:?}"
        );
        assert_eq!(
            (account.charged(), account.transient()),
            (held, 0),
            "the answer's funding went with the connection"
        );
        assert_eq!(front.spent(), (1, 0, 0), "the request ran and stays spent");
        assert_eq!(graph.seats().leased(), 0, "the seat came back");
        stalled.join().expect("the stalled client");
        // A legal request still answers.
        let x: Vec<u8> = (0..N).flat_map(|_| 1.0_f32.to_le_bytes()).collect();
        let talker = client(
            front.address(),
            request(&frame_body("big", &[tensor(0, F32, &[1, N], &x)])),
        );
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut graph]);
        let (outcome, _) = front.accept(&catalog, &mut routes);
        drop(routes);
        let (reply, _) = talker.join().expect("the client");
        drop(outcome.expect("a legal request").expect("an outcome"));
        let sum = answered(&reply, "big");
        assert_eq!(sum[0].bytes.len(), (N * 4) as usize);
        assert_eq!(
            &sum[0].bytes[..8],
            [1.0_f32, 2.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
                .as_slice()
        );
        release(graph, &loan);
        assert_eq!((account.charged(), account.transient()), (0, 0));
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

/// **The interim deadline, literally** (S4d E5): one second for the head and one of grace, then
/// 50 MB/s — 2 s for an empty body, 3 s for 50 MB, and about 3.007 s for a 48 MiB frame. The task
/// routes (PM decision 2026-10-09, critic finding 3 of `a9a65652`): one second for the head and
/// five of grace, then 512 KiB/s — 6 s for an empty body, 8 s for 1 MiB, about 70.1 s for the
/// 32 MiB + 64 KiB form bound.
#[test]
fn the_interim_deadline_is_two_seconds_and_fifty_megabytes_a_second() {
    let now = Instant::now();
    assert_eq!(task_request_deadline(now, 0) - now, Duration::from_secs(6));
    assert_eq!(
        task_request_deadline(now, 1 << 20) - now,
        Duration::from_secs(8)
    );
    assert_eq!(
        task_request_deadline(now, (32 << 20) + (64 << 10)) - now,
        Duration::from_millis(6000 + 64_125)
    );
    assert_eq!(graph_request_deadline(now, 0) - now, Duration::from_secs(2));
    assert_eq!(
        graph_request_deadline(now, 50_000_000) - now,
        Duration::from_secs(3)
    );
    assert_eq!(
        graph_request_deadline(now, 48 << 20) - now,
        Duration::from_nanos(2_000_000_000 + (48 << 20) * 20)
    );
}
