// =============================================================================
// File: s4_receive.rs
// Description: TF-P02-080 S4d2: the receiving server — bodies received, images decoded and answers written on bounded reader threads while the one loop keeps every entry and plugin call; S4-C42 as a gate control in both hosting modes, capacity and per-tenant refusals, a reader panic between the phases, the drain, allocation counting, and byte-identical answers.
// Example: cargo test -p tenta-serving --features fixture --test s4_receive
// =============================================================================

//! The server under test is `HttpServer::serve_receiving` over the one `ServingEntry` and the
//! typed `ServedGraph` port. The test thread is the serving loop; clients are threads writing raw
//! bytes to a `127.0.0.1:0` socket, sequenced by a coordinator thread so their order is known.

use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tenta_core_types::{ContentHash, TenantId};
use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};
use tenta_security::RecordingAudit;
use tenta_serving::auth::AuthenticationGate;
use tenta_serving::entry::{ServingEntry, ServingOutcome};
use tenta_serving::error::{ServingRefusal, ServingResult};
use tenta_serving::fixture::{
    AUTHORIZATION_HORIZON_SECONDS, FixtureEncoderModel, FixtureResultCache, FixtureRuntime,
    FixtureVerifier, SECRET, clock, configuration, digest as fixture_digest, tenant,
};
use tenta_serving::graph::{GraphSession, ServedGraph};
use tenta_serving::graph_charges::GraphCharges;
use tenta_serving::http::HttpLimits;
use tenta_serving::ports::{
    GraphModel, GraphPinnedVersions, InstalledPorts, ModelCatalog, ModelVersions, ResolvedModel,
};
use tenta_serving::quota::{TenantGovernor, TenantQuota};
use tenta_serving::receive::ReceiveLimits;
use tenta_serving::server::{GraphRoutes, HttpServer, TENSOR_FRAME_MEDIA_TYPE};
use tenta_serving::tensor_frame::{FrameTensor, TensorFrame};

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
/// What the process may allocate outside the graph account per thread at work: a reader's 8 KiB
/// buffer, the head's strings, the entry's trace, a refusal's JSON, a client's reply buffer.
const TRANSPORT: usize = 64 * 1024;

// ---- fixtures -----------------------------------------------------------------------------------

fn images() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tensor-processors/tests/fixtures/images")
}

fn image(name: &str) -> Vec<u8> {
    std::fs::read(images().join(name)).expect("a fixture image")
}

fn yunet() -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../model-runtime/tests/fixtures/models/face_detection_yunet_2023mar.onnx");
    let bytes = std::fs::read(&path).expect("the YuNet file");
    let hex: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        hex,
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
    );
    bytes
}

fn processors() -> ContentHash {
    fixture_digest("declared-graph-processors", 3)
}

fn deployment() -> ContentHash {
    fixture_digest("deployment-configuration", 4)
}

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

struct GraphCatalog(Vec<(String, GraphPinnedVersions)>);

/// The served graph models of one server with their owners; a name that is not listed is no model.
struct OwnedGraphCatalog(Vec<(String, GraphPinnedVersions, TenantId)>);

impl ModelCatalog for OwnedGraphCatalog {
    fn resolve(&self, name: &str) -> ServingResult<ResolvedModel> {
        let (_, pins, owner) = self
            .0
            .iter()
            .find(|(served, ..)| served == name)
            .ok_or_else(|| ServingRefusal::RequestFieldUnknownVariant {
                field: "model",
                named: name.to_owned(),
                known: Vec::new(),
            })?;
        Ok(ResolvedModel {
            owner: *owner,
            versions: ModelVersions::Graph(pins.clone()),
            adapters: Vec::new(),
            tools: Vec::new(),
        })
    }
}

impl ModelCatalog for GraphCatalog {
    fn resolve(&self, name: &str) -> ServingResult<ResolvedModel> {
        let (_, pins) = self
            .0
            .iter()
            .find(|(served, _)| served == name)
            .ok_or_else(|| ServingRefusal::RequestFieldUnknownVariant {
                field: "model",
                named: name.to_owned(),
                known: Vec::new(),
            })?;
        Ok(ResolvedModel {
            owner: tenant(),
            versions: ModelVersions::Graph(pins.clone()),
            adapters: Vec::new(),
            tools: Vec::new(),
        })
    }
}

fn served<'t, 's>(
    hosted: &'t Hosted,
    loan: &'s tenta_device::plugin::SourceOperationLoan<()>,
    account: &Arc<GraphCharges>,
    bytes: &[u8],
    name: &str,
) -> ServedGraph<'t, 's, ()> {
    served_declaring(hosted, loan, account, bytes, name, processors())
}

/// [`served`], declaring the processor chain `processors`.
fn served_declaring<'t, 's>(
    hosted: &'t Hosted,
    loan: &'s tenta_device::plugin::SourceOperationLoan<()>,
    account: &Arc<GraphCharges>,
    bytes: &[u8],
    name: &str,
    processors: ContentHash,
) -> ServedGraph<'t, 's, ()> {
    served_owned(hosted, loan, account, bytes, name, processors, tenant())
}

/// [`served_declaring`], owned by `owner`.
fn served_owned<'t, 's>(
    hosted: &'t Hosted,
    loan: &'s tenta_device::plugin::SourceOperationLoan<()>,
    account: &Arc<GraphCharges>,
    bytes: &[u8],
    name: &str,
    processors: ContentHash,
    owner: TenantId,
) -> ServedGraph<'t, 's, ()> {
    served_wide(hosted, loan, account, bytes, name, processors, owner, 1)
}

/// [`served_owned`] loaded with `width` seats and requests to a call.
#[allow(clippy::too_many_arguments)]
fn served_wide<'t, 's>(
    hosted: &'t Hosted,
    loan: &'s tenta_device::plugin::SourceOperationLoan<()>,
    account: &Arc<GraphCharges>,
    bytes: &[u8],
    name: &str,
    processors: ContentHash,
    owner: TenantId,
    width: u32,
) -> ServedGraph<'t, 's, ()> {
    let mut session: GraphSession<'t> = hosted.session(Arc::clone(account));
    let graph = {
        let source = loan.current().expect("the original operation");
        session
            .load_onnx(&source, bytes, Vec::new(), width, width)
            .unwrap_or_else(|f| panic!("{name}: {:?}", f.cause))
    };
    ServedGraph::new(session, graph, loan, name, owner, processors, deployment())
}

fn release(served: ServedGraph<'_, '_, ()>, loan: &tenta_device::plugin::SourceOperationLoan<()>) {
    let (mut session, graph) = served.into_parts();
    let source = loan.current().expect("the original operation");
    session
        .release(&source, graph)
        .map_err(|(_, r)| r)
        .expect("released");
}

/// The one entry with fixture authentication, and the HTTP server in front of it. The quota
/// admits sixteen requests in flight, so the controls meet the receiving server's limits, not
/// the tenant's concurrency.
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
        let quota = TenantQuota::of(1_000_000, 60, 16, 4_096, AUTHORIZATION_HORIZON_SECONDS)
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

    /// Serves `requests` connections on the receiving server, this thread being the loop; every
    /// connection's result, in the order the loop saw it finish.
    fn receive(
        &mut self,
        catalog: &dyn ModelCatalog,
        routes: &mut GraphRoutes<'_>,
        limits: ReceiveLimits,
        requests: usize,
    ) -> Vec<ServingResult<ServingOutcome>> {
        let ports = InstalledPorts {
            verifier: Some(&self.verifier),
            template: None,
            encoder: None,
            catalog: Some(catalog),
        };
        let mut results = Vec::new();
        self.server
            .serve_receiving(
                &mut self.entry,
                &ports,
                routes,
                &clock(),
                &mut self.audit,
                limits,
                requests,
                &mut |result| results.push(result),
            )
            .expect("the receiving server");
        results
    }

    /// The one-loop server, for an answer to compare with.
    fn accept_one(
        &mut self,
        catalog: &dyn ModelCatalog,
        routes: &mut GraphRoutes<'_>,
    ) -> ServingResult<Option<ServingOutcome>> {
        let ports = InstalledPorts {
            verifier: Some(&self.verifier),
            template: None,
            encoder: None,
            catalog: Some(catalog),
        };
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

// ---- clients ------------------------------------------------------------------------------------

#[derive(Debug)]
struct Reply {
    status: u16,
    raw: Vec<u8>,
}

impl Reply {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.raw).into_owned()
    }

    fn retry_after(&self) -> bool {
        self.text().contains("Retry-After: 1\r\n")
    }
}

fn reply_of(raw: Vec<u8>) -> Reply {
    let status = std::str::from_utf8(raw.get(9..12).unwrap_or_default())
        .ok()
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    Reply { status, raw }
}

/// Sends `head`, then `body` in `pieces` spread evenly over `spread`, and reads the answer;
/// returns it with the time from the connect to the end of the answer.
fn upload(
    address: SocketAddr,
    head: Vec<u8>,
    body: Vec<u8>,
    pieces: usize,
    spread: Duration,
) -> JoinHandle<(Reply, Duration)> {
    std::thread::spawn(move || {
        let started = Instant::now();
        let mut stream = TcpStream::connect(address).expect("connected");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("a read timeout");
        let _ = stream.write_all(&head);
        let chunk = body.len().div_ceil(pieces.max(1));
        let pause = spread / u32::try_from(pieces.max(2) - 1).expect("pieces");
        for (at, piece) in body.chunks(chunk.max(1)).enumerate() {
            if at > 0 {
                std::thread::sleep(pause);
            }
            if stream.write_all(piece).is_err() {
                break;
            }
        }
        let mut raw = Vec::new();
        let _ = stream.read_to_end(&mut raw);
        (reply_of(raw), started.elapsed())
    })
}

/// A connection that sends nothing and reads what it is told.
fn silent(address: SocketAddr) -> JoinHandle<(Reply, Duration)> {
    upload(address, Vec::new(), Vec::new(), 1, Duration::ZERO)
}

const BOUNDARY: &str = "tentaforge-receive-boundary-41c8";

fn form(file: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
    body.extend_from_slice(b"Content-Disposition: form-data; name=\"model\"\r\n\r\nyunet\r\n");
    body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"upload\"\r\n\r\n",
    );
    body.extend_from_slice(file);
    body.extend_from_slice(format!("\r\n--{BOUNDARY}--\r\n").as_bytes());
    body
}

fn detect_head(length: usize) -> Vec<u8> {
    format!(
        "POST /v1/vision/detect HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer {SECRET}\r\n\
         Content-Type: multipart/form-data; boundary={BOUNDARY}\r\nContent-Length: {length}\r\n\r\n"
    )
    .into_bytes()
}

/// A detection upload of `file`, spread over `spread`.
fn detect(address: SocketAddr, file: &[u8], spread: Duration) -> JoinHandle<(Reply, Duration)> {
    let body = form(file);
    upload(address, detect_head(body.len()), body, 20, spread)
}

/// The longest a sender keeps its last byte: inside the server's deadline for such a body (5 s and its length at 512 KiB/s).
const HELD_BACK: Duration = Duration::from_millis(4_500);

/// A detection upload of `file` that keeps its last byte until `answered` is set, at most [`HELD_BACK`]. `sent` is told once
/// every byte before it is out. Its own answer, and whether `answered` was set when the last byte left.
fn detect_held_back(
    address: SocketAddr,
    file: &[u8],
    sent: Sender<()>,
    answered: Arc<(Mutex<bool>, Condvar)>,
) -> JoinHandle<(Reply, bool)> {
    let body = form(file);
    std::thread::spawn(move || {
        let mut stream = TcpStream::connect(address).expect("connected");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("a read timeout");
        let (last, before) = body.split_last().expect("a body");
        let _ = stream.write_all(&detect_head(body.len()));
        let _ = stream.write_all(before);
        let _ = sent.send(());
        let (set, changed) = &*answered;
        let set = set.lock().expect("the fast answer");
        let waited = changed.wait_timeout_while(set, HELD_BACK, |set| !*set);
        let in_time = *waited.expect("the fast answer").0;
        let _ = stream.write_all(&[*last]);
        let mut raw = Vec::new();
        let _ = stream.read_to_end(&mut raw);
        (reply_of(raw), in_time)
    })
}

/// The Tolstoy photograph padded with comment segments to at least `bytes`.
fn padded_photo(bytes: usize) -> Vec<u8> {
    let jpeg = image("tolstoy.jpg");
    let mut photo = jpeg[..2].to_vec();
    let mut i = 0_u8;
    while photo.len() + jpeg.len() < bytes {
        photo.extend_from_slice(&[0xFF, 0xFE, 0xFF, 0xFF]);
        photo.extend(std::iter::repeat_n(i, 65_533));
        i = i.wrapping_add(1);
    }
    photo.extend_from_slice(&jpeg[2..]);
    photo
}

fn yunet_frame() -> Vec<u8> {
    yunet_frame_of(251)
}

/// A YuNet input frame whose pixels cycle through `period` values: a different period is a different image.
fn yunet_frame_of(period: u32) -> Vec<u8> {
    let data: Vec<u8> = (0..3 * 640 * 640)
        .flat_map(|i: u32| ((i % period) as f32).to_le_bytes())
        .collect();
    let mut shape = [0; 8];
    shape[..4].copy_from_slice(&[1, 3, 640, 640]);
    TensorFrame::from_parts(
        "yunet",
        &[FrameTensor {
            port: 0,
            dtype: 66,
            rank: 4,
            shape,
            bytes: &data,
        }],
    )
    .expect("a frame")
    .encode()
    .expect("encoded")
}

fn tensors_head(length: usize) -> Vec<u8> {
    format!(
        "POST /v1/tensors HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer {SECRET}\r\n\
         Content-Type: {TENSOR_FRAME_MEDIA_TYPE}\r\nContent-Length: {length}\r\n\r\n"
    )
    .into_bytes()
}

/// An answer with the timing fields and the request number removed, for byte comparison.
fn without_timings(reply: &Reply) -> String {
    let text = reply.text();
    let body = text.split("\r\n\r\n").nth(1).unwrap_or_default().to_owned();
    let body = match body.find("\"timings\"") {
        Some(at) => body[..at].to_owned(),
        None => body,
    };
    match body.find("\"request\":") {
        Some(at) => {
            let end = body[at..].find(',').map_or(body.len(), |e| at + e);
            format!("{}{}", &body[..at], &body[end..])
        }
        None => body,
    }
}

// ---- S4-C42 ---------------------------------------------------------------------------------------

/// **S4-C42 (S4d2): a fast request is answered while slow uploads and silent connections are still in progress, in both
/// hosting modes** (PM decision B5).
///
/// One request alone first. Then three authenticated uploads of the Tolstoy form that send all of their bodies but the last
/// byte, and four silent connections, then one fast request. Asserted:
///
/// - **the order**: the fast request's answer is in before any of the three has sent its last byte. Each keeps it until
///   that answer is in and gives up only after seconds ([`HELD_BACK`]), so a busy machine delays the scene and changes
///   nothing of what it says (the bound of 50 ms over the lone request's time refused at a load of 30);
/// - every upload is answered `200`, every silent connection `408` at its head's two seconds;
/// - **the drain**: the call returns only once every connection is answered, every admitted
///   request is settled (five spent, none in flight), and the account is back to the held load.
///
/// **Mutation.** Receive the connections one after the other (the one-loop server's order; `scope.spawn` of
/// `Shared::connection` made a plain call): the fast request waits for the slow bodies, which wait for it, and all three
/// give up first.
#[test]
fn s4c42_a_fast_request_is_not_held_by_slow_senders_in_both_modes() {
    const SLOW: usize = 3;
    const SILENT: usize = 4;
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(hosted, &loan, &account, &bytes, "yunet");
        let held = account.charged();
        let mut front = Front::new();
        let address = front.address();
        let photo = image("tolstoy.jpg");
        let scene = std::thread::spawn(move || {
            let alone = detect(address, &photo, Duration::ZERO)
                .join()
                .expect("the lone request");
            let answered = Arc::new((Mutex::new(false), Condvar::new()));
            let (sent, held_back) = channel();
            let slow: Vec<_> = (0..SLOW)
                .map(|_| detect_held_back(address, &photo, sent.clone(), Arc::clone(&answered)))
                .collect();
            for _ in 0..SLOW {
                held_back.recv().expect("a slow upload under way");
            }
            let silent: Vec<_> = (0..SILENT).map(|_| silent(address)).collect();
            let fast = detect(address, &photo, Duration::ZERO)
                .join()
                .expect("the fast request");
            *answered.0.lock().expect("the fast answer") = true;
            answered.1.notify_all();
            let slow: Vec<_> = slow
                .into_iter()
                .map(|c| c.join().expect("a slow upload"))
                .collect();
            let silent: Vec<_> = silent
                .into_iter()
                .map(|c| c.join().expect("a silent connection"))
                .collect();
            (alone, fast, slow, silent)
        });
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let results = front.receive(
            &catalog,
            &mut routes,
            ReceiveLimits::production(),
            1 + SLOW + SILENT + 1,
        );
        drop(routes);
        let (alone, fast, slow, silent) = scene.join().expect("the scene");
        let run = results
            .iter()
            .find_map(|result| match result {
                Ok(ServingOutcome::Graph(answer)) => Some(answer.run_wall()),
                _ => None,
            })
            .expect("a run");
        println!(
            "S4-C42 {mode}: lone request {:?} (run {run:?}); fast request {} after {:?}; slow \
             uploads, each with whether the fast answer was in before its last byte {:?}; silent {:?}",
            alone.1,
            fast.0.status,
            fast.1,
            slow.iter()
                .map(|(r, in_time)| (r.status, *in_time))
                .collect::<Vec<_>>(),
            silent
                .iter()
                .map(|(r, t)| (r.status, *t))
                .collect::<Vec<_>>(),
        );
        assert_eq!(alone.0.status, 200, "{mode}: {}", alone.0.text());
        assert_eq!(fast.0.status, 200, "{mode}: {}", fast.0.text());
        assert!(
            slow.iter().all(|(_, in_time)| *in_time),
            "{mode}: the fast request was held by the slow uploads and took {:?}",
            fast.1
        );
        assert!(
            slow.iter().all(|(r, _)| r.status == 200),
            "{mode}: {slow:?}"
        );
        assert!(
            silent
                .iter()
                .all(|(r, t)| r.status == 408 && *t < Duration::from_secs(3)),
            "{mode}: {silent:?}"
        );
        assert_eq!(results.len(), 1 + SLOW + SILENT + 1, "{mode}");
        // The answers' own funding goes with them.
        drop(results);
        assert_eq!(
            front.spent(),
            (5, 0, 0),
            "{mode}: five spent, none in flight"
        );
        assert_eq!(
            (account.charged(), account.transient()),
            (held, 0),
            "{mode}"
        );
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "{mode}: the original loan settles");
    });
}

fn pick_varint(mut value: u64) -> Vec<u8> {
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

fn pick_ld(number: u64, payload: &[u8]) -> Vec<u8> {
    [
        pick_varint(number << 3 | 2),
        pick_varint(payload.len() as u64),
        payload.to_vec(),
    ]
    .concat()
}

fn pick_vi(number: u64, value: u64) -> Vec<u8> {
    [pick_varint(number << 3), pick_varint(value)].concat()
}

fn pick_value_info(name: &str, dtype: u64, dims: &[u64]) -> Vec<u8> {
    let shape: Vec<u8> = dims
        .iter()
        .flat_map(|d| pick_ld(1, &pick_vi(1, *d)))
        .collect();
    let tensor_type = [pick_vi(1, dtype), pick_ld(2, &shape)].concat();
    [
        pick_ld(1, name.as_bytes()),
        pick_ld(2, &pick_ld(1, &tensor_type)),
    ]
    .concat()
}

/// A recognition-shaped ONNX model (opset 11): a `Softmax` over the last axis of `x` (`1 x 4 x 8`) named `fetch_name_0`, with the device pick appended
/// as the recognizer's graph is (`with_device_pick`): `ctc_pick_ids` (`int64`) and `ctc_pick_values` (`f32`), `1 x 4 x 1`.
fn pick_recognizer_model() -> Vec<u8> {
    let node = [
        pick_ld(1, b"x"),
        pick_ld(2, b"fetch_name_0"),
        pick_ld(3, b"n0"),
        pick_ld(4, b"Softmax"),
        pick_ld(
            5,
            &[pick_ld(1, b"axis"), pick_vi(3, 2), pick_vi(20, 2)].concat(),
        ),
    ]
    .concat();
    let graph = [
        pick_ld(1, &node),
        pick_ld(2, b"g"),
        pick_ld(11, &pick_value_info("x", 1, &[1, 4, 8])),
        pick_ld(12, &pick_value_info("fetch_name_0", 1, &[1, 4, 8])),
    ]
    .concat();
    let model = [
        pick_vi(1, 6),
        pick_ld(8, &[pick_ld(1, b""), pick_vi(2, 11)].concat()),
        pick_ld(7, &graph),
    ]
    .concat();
    tenta_tensor_processors::pick_graph::with_device_pick(&model, "fetch_name_0")
        .expect("the pick is appended")
}

/// **A recognition model that is not the CTC pick recognizer is refused by name before the detector runs** (`/v1/vision/ocr` on the receiving server).
/// Four graphs are served beside the detector: `rec`, a different recognition export with the raw tensor deployment (what `graph_file` makes of any file
/// but the pinned recognizer: never the pick recognizer); `fake`, the same bytes declared with the pick recognizer's processor chain (the declaration alone
/// does not make a pick recognizer: its outputs must be the picks); and `rec-pick`, a recognition-shaped model ending in the device pick, declared with
/// `GraphDeclaration::pick_recognizer`. `check_recognizer` accepts only the last. An OCR form naming `nobody` is answered as an unknown model (`model`) and
/// one naming another tenant's pick recognizer (`theirs-pick`) the same, and one naming `rec` `400` on the field `recognition_model`, each with nothing admitted (the detector's request is not made) and the account as it was.
///
/// **Mutation.** Take the check out of `answer_ocr` (the form reaches the detector: the connection answers `500` and the test fails), let `check_recognizer`
/// accept every graph, read the declaration alone in `ctc_pick_recognizer` (`fake` is accepted): the direct assertions fail; drop the ownership check from
/// the recogniser (`theirs-pick` is answered on `recognition_model`, or reaches the detector): the HTTP assertion fails.
#[test]
fn a_recognition_model_that_is_not_the_pick_recognizer_is_refused_before_the_detector_runs() {
    use tenta_serving::GraphModel;
    use tenta_serving::graph::GraphDeclaration;
    use tenta_serving::ocr::check_recognizer;
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let detector = yunet();
    let export = onnx_writer::add(4, false);
    let picking_model = pick_recognizer_model();
    let other = TenantId::new(tenta_serving::fixture::TENANT + 1).expect("another tenant");
    let catalog = OwnedGraphCatalog(vec![
        ("yunet".to_owned(), catalog_pins(&detector), tenant()),
        ("rec".to_owned(), catalog_pins(&export), tenant()),
        ("fake".to_owned(), catalog_pins(&export), tenant()),
        (
            "rec-pick".to_owned(),
            catalog_pins(&picking_model),
            tenant(),
        ),
        (
            "theirs-pick".to_owned(),
            catalog_pins(&picking_model),
            other,
        ),
    ]);
    let pick = GraphDeclaration::pick_recognizer(1, 1).expect("the declaration");
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &detector, "yunet");
        let mut rec = served(&hosted, &loan, &account, &export, "rec");
        let mut fake = served_declaring(
            &hosted,
            &loan,
            &account,
            &export,
            "fake",
            pick.processors().clone(),
        );
        let mut picking = served_declaring(
            &hosted,
            &loan,
            &account,
            &picking_model,
            "rec-pick",
            pick.processors().clone(),
        );
        let mut theirs = served_owned(
            &hosted,
            &loan,
            &account,
            &picking_model,
            "theirs-pick",
            pick.processors().clone(),
            other,
        );
        assert!(!yunet.ctc_pick_recognizer() && !rec.ctc_pick_recognizer());
        assert!(!fake.ctc_pick_recognizer(), "the declaration alone");
        assert!(picking.ctc_pick_recognizer());
        {
            let all: [&dyn GraphModel; 5] = [&yunet, &rec, &fake, &picking, &theirs];
            assert!(check_recognizer("rec-pick", all).is_ok());
            for named in ["rec", "fake", "yunet", "nobody"] {
                let refused = check_recognizer(named, all).expect_err("refused");
                assert!(
                    matches!(&refused, ServingRefusal::RequestFieldUnknownVariant { field: "recognition_model", named: n, known }
                        if n == named && known.is_empty()),
                    "{named}: {refused:?}"
                );
            }
        }
        let held = account.charged();
        let mut front = Front::new();
        let photo = image("tolstoy.jpg");
        for (name, field) in [
            ("nobody", "model"),
            ("theirs-pick", "model"),
            ("rec", "recognition_model"),
        ] {
            let mut body = Vec::new();
            for (key, value) in [
                ("model", &b"yunet"[..]),
                ("recognition_model", name.as_bytes()),
            ] {
                body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
                body.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{key}\"\r\n\r\n").as_bytes(),
                );
                body.extend_from_slice(value);
                body.extend_from_slice(b"\r\n");
            }
            body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
            body.extend_from_slice(
                b"Content-Disposition: form-data; name=\"file\"; filename=\"upload\"\r\n\r\n",
            );
            body.extend_from_slice(&photo);
            body.extend_from_slice(format!("\r\n--{BOUNDARY}--\r\n").as_bytes());
            let head = format!(
                "POST /v1/vision/ocr HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer {SECRET}\r\n\
                 Content-Type: multipart/form-data; boundary={BOUNDARY}\r\nContent-Length: {}\r\n\r\n",
                body.len()
            )
            .into_bytes();
            let talker = upload(front.address(), head, body, 1, Duration::ZERO);
            let mut routes = GraphRoutes::over(
                Arc::clone(&account),
                vec![&mut yunet, &mut rec, &mut fake, &mut picking, &mut theirs],
            );
            let results = front.receive(&catalog, &mut routes, ReceiveLimits::production(), 1);
            drop(routes);
            let (reply, _) = talker.join().expect("the client");
            println!("ocr naming {name}: {} {results:?}", reply.status);
            assert_eq!(reply.status, 400, "{name}: {}", reply.text());
            assert!(
                matches!(results.as_slice(), [Err(ServingRefusal::RequestFieldUnknownVariant { field: f, named: n, .. })]
                    if *f == field && n == name),
                "{name}: {results:?}"
            );
            assert_eq!(
                front.spent(),
                (0, 0, 0),
                "{name}: the detector was not admitted"
            );
            assert_eq!((account.charged(), account.transient()), (held, 0));
        }
        release(theirs, &loan);
        release(picking, &loan);
        release(fake, &loan);
        release(rec, &loan);
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

/// **Sixteen silent connections fill eight head readers; new connections are answered `503`
/// at once, and the acceptor is never held** (PM decisions R5, B2, B3).
///
/// The first eight silent connections hold every head reader; the next eight, and then a real
/// request, are answered `503` with `Retry-After: 1` within 300 ms of their connect — one write
/// and a close, no linger. Once the first eight are refused `408` at their two seconds, a request
/// is served `200`. Nothing is spent by any refusal.
///
/// **Mutation.** Let the acceptor wait for a head reader instead of refusing: the 503s do not
/// come within 300 ms.
#[test]
#[cfg(unix)]
fn silent_connections_fill_the_head_readers_and_new_ones_get_503() {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &bytes, "yunet");
        let held = account.charged();
        let mut front = Front::new();
        let address = front.address();
        let photo = image("tolstoy.jpg");
        let scene = std::thread::spawn(move || {
            let holding: Vec<_> = (0..8).map(|_| silent(address)).collect();
            std::thread::sleep(Duration::from_millis(300));
            let refused: Vec<_> = (0..8).map(|_| silent(address)).collect();
            let refused: Vec<_> = refused
                .into_iter()
                .map(|c| c.join().expect("a refused connection"))
                .collect();
            let busy = detect(address, &photo, Duration::ZERO)
                .join()
                .expect("the busy request");
            let holding: Vec<_> = holding
                .into_iter()
                .map(|c| c.join().expect("a holding connection"))
                .collect();
            let served = detect(address, &photo, Duration::ZERO)
                .join()
                .expect("the served request");
            (holding, refused, busy, served)
        });
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let mut limits = ReceiveLimits::production();
        limits.head_readers = 8;
        let results = front.receive(&catalog, &mut routes, limits, 18);
        drop(routes);
        let (holding, refused, busy, served) = scene.join().expect("the scene");
        println!(
            "capacity: holding {:?}; refused {:?}; busy {} after {:?}; then {} after {:?}",
            holding
                .iter()
                .map(|(r, t)| (r.status, *t))
                .collect::<Vec<_>>(),
            refused
                .iter()
                .map(|(r, t)| (r.status, *t))
                .collect::<Vec<_>>(),
            busy.0.status,
            busy.1,
            served.0.status,
            served.1
        );
        assert!(holding.iter().all(|(r, _)| r.status == 408), "{holding:?}");
        for (reply, took) in refused.iter().chain(std::iter::once(&busy)) {
            assert_eq!(reply.status, 503, "{}", reply.text());
            assert!(reply.retry_after(), "{}", reply.text());
            assert!(*took < Duration::from_millis(300), "{took:?}");
        }
        assert_eq!(served.0.status, 200, "{}", served.0.text());
        assert_eq!(results.len(), 18);
        drop(results);
        assert_eq!(front.spent(), (1, 0, 0), "only the served request is spent");
        assert_eq!((account.charged(), account.transient()), (held, 0));
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

/// **One tenant holds at most one large-body slot and four readers, and what it asks beyond them
/// waits in the grant queue** (PM decisions R2, B3; TF-P02-104), in a deployment of more than one
/// tenant (`ReceiveLimits::for_tenants(2)`).
///
/// A 2 MiB upload spread over two seconds holds the tenant's large-body slot: a second large
/// upload waits (no `429`) and is answered `200` once the first has finished. Three small slow
/// uploads bring the tenant to four readers: a fifth request waits too and is answered `200`.
/// Nothing is refused, and all six are spent.
///
/// **Mutations.** Count large slots per server only, or drop the per-tenant reader cap: the
/// second large upload is not held back for the first (it finishes inside the first's second).
#[test]
fn one_tenant_holds_one_large_slot_and_four_readers() {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &bytes, "yunet");
        let held = account.charged();
        let mut front = Front::new();
        let address = front.address();
        let large = padded_photo(2 << 20);
        let photo = image("tolstoy.jpg");
        let scene = std::thread::spawn(move || {
            let first = detect(address, &large, Duration::from_secs(2));
            std::thread::sleep(Duration::from_millis(300));
            let second = detect(address, &large, Duration::ZERO);
            let small: Vec<_> = (0..3)
                .map(|_| detect(address, &photo, Duration::from_millis(1_500)))
                .collect();
            std::thread::sleep(Duration::from_millis(300));
            let fifth = detect(address, &photo, Duration::ZERO)
                .join()
                .expect("the fifth request");
            let first = first.join().expect("the first large upload");
            let second = second.join().expect("the second large upload");
            let small: Vec<_> = small
                .into_iter()
                .map(|c| c.join().expect("a small upload"))
                .collect();
            (first, second, small, fifth)
        });
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let limits = ReceiveLimits::for_tenants(2);
        assert_eq!(limits, ReceiveLimits::production(), "B3's caps");
        let results = front.receive(&catalog, &mut routes, limits, 6);
        drop(routes);
        let (first, second, small, fifth) = scene.join().expect("the scene");
        println!(
            "tenant: first {} {:?}; second {} {:?}; small {:?}; fifth {} {:?}",
            first.0.status,
            first.1,
            second.0.status,
            second.1,
            small
                .iter()
                .map(|(r, t)| (r.status, *t))
                .collect::<Vec<_>>(),
            fifth.0.status,
            fifth.1
        );
        assert_eq!(first.0.status, 200, "{}", first.0.text());
        for (reply, took) in [&second, &fifth] {
            assert_eq!(reply.status, 200, "{}", reply.text());
            assert!(*took > Duration::from_millis(500), "waited: {took:?}");
        }
        assert!(
            second.1 > Duration::from_millis(1_500),
            "the second large upload waited for the first's slot: {:?}",
            second.1
        );
        assert!(small.iter().all(|(r, _)| r.status == 200), "{small:?}");
        assert_eq!(results.len(), 6);
        drop(results);
        assert_eq!(front.spent(), (6, 0, 0), "every waiting request was served");
        assert_eq!((account.charged(), account.transient()), (held, 0));
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

/// **A reader that panics between phase 1 and the decode gives everything back** (PM decisions
/// B1, R10): the admission hold (the request stays counted, none in flight), the body reader (a
/// second request from the same tenant, capped at one reader, is not `429`), the large-body slot
/// and the body's reservation. Each is answered `500`; the server keeps serving.
///
/// **Mutation.** Leak the hold (`std::mem::forget` it in the token) or the body reader: one
/// request stays in flight, or the second request is `429`.
#[test]
fn a_reader_panic_between_phases_releases_its_hold_slot_and_funding() {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &bytes, "yunet");
        let held = account.charged();
        let mut front = Front::new();
        let address = front.address();
        let large = padded_photo(2 << 20);
        let scene = std::thread::spawn(move || {
            (0..2)
                .map(|_| {
                    detect(address, &large, Duration::ZERO)
                        .join()
                        .expect("a request")
                })
                .collect::<Vec<_>>()
        });
        let mut limits = ReceiveLimits::production().panicking_between_phases();
        limits.readers_per_tenant = 1;
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let results = front.receive(&catalog, &mut routes, limits, 2);
        drop(routes);
        let replies = scene.join().expect("the scene");
        for (reply, _) in &replies {
            assert_eq!(reply.status, 500, "{}", reply.text());
        }
        assert!(
            results.iter().all(|r| matches!(
                r,
                Err(ServingRefusal::Processor {
                    rule: "a receiving thread panicked"
                })
            )),
            "{results:?}"
        );
        assert_eq!(front.spent(), (2, 0, 0), "spent, settled, none in flight");
        assert_eq!((account.charged(), account.transient()), (held, 0));
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

/// **The receiving server answers the same bytes as the one-loop server** (PM decisions R7, R8):
/// a detection's JSON (timings and request number aside), a `/v1/tensors` frame, and a JSON
/// route's refusal on a graph server. And **every allocation of a detection, on every thread, is
/// within its funded demand** plus one transport allowance per thread at work (loop, acceptor,
/// reader, client).
///
/// **Mutation.** Write the receiving server's text answer in another dialect, or drop the
/// detection's thresholds: the bytes differ.
#[test]
fn the_receiving_server_answers_the_same_bytes_within_its_funding() {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &bytes, "yunet");
        let held = account.charged();
        let mut front = Front::new();
        let address = front.address();
        let photo = image("tolstoy.jpg");
        let frame = yunet_frame();
        let text =
            b"{\"model\":\"yunet\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}".to_vec();
        let text_head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer \
             {SECRET}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            text.len()
        )
        .into_bytes();
        let send_all = {
            let (photo, frame, text, text_head) = (
                photo.clone(),
                frame.clone(),
                text.clone(),
                text_head.clone(),
            );
            move || {
                let detection = detect(address, &photo, Duration::ZERO).join().expect("a");
                let tensors = upload(
                    address,
                    tensors_head(frame.len()),
                    frame.clone(),
                    1,
                    Duration::ZERO,
                )
                .join()
                .expect("b");
                let json = upload(address, text_head.clone(), text.clone(), 1, Duration::ZERO)
                    .join()
                    .expect("c");
                (detection.0, tensors.0, json.0)
            }
        };
        // The one-loop server, one connection at a time.
        let one_loop = std::thread::spawn(send_all.clone());
        for _ in 0..3 {
            let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
            let _answered = front.accept_one(&catalog, &mut routes);
        }
        let (one_detection, one_tensors, one_json) = one_loop.join().expect("one loop");
        // The receiving server.
        let receiving = std::thread::spawn(send_all);
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        drop(front.receive(&catalog, &mut routes, ReceiveLimits::production(), 3));
        drop(routes);
        let (detection, tensors, json) = receiving.join().expect("receiving");
        assert_eq!(detection.status, 200, "{}", detection.text());
        assert_eq!(without_timings(&detection), without_timings(&one_detection));
        assert_eq!(tensors.status, 200);
        assert_eq!(tensors.raw, one_tensors.raw, "the same answer frame");
        assert_ne!(json.status, 200);
        assert_eq!(json.raw, one_json.raw, "the same JSON refusal");
        // One detection, every thread's allocations counted.
        let body = form(&photo);
        let worst = tenta_serving::graph::worst_run_transient_bytes(
            tenta_device::plugin::hosting::HostingMode::InProcess,
            yunet.graph().inputs(),
            yunet.graph().outputs(),
        )
        .expect("a worst run");
        // This request's own funded demand, from its header: the body, the profile's decode and
        // input half (TF-P02-080 slice D), the run (its frame included) and the output half.
        let profile = yunet.profile().expect("the YuNet profile");
        let header = tenta_tensor_processors::ImageHeader::read(
            &photo,
            &tenta_tensor_processors::IMAGE_LIMITS,
        )
        .expect("a header");
        let demand = body.len() as u64
            + header.input_demand(profile)
            + header.input_prepare_demand(profile)
            + worst
            + profile.answer_demand();
        let client = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            upload(address, detect_head(body.len()), body, 1, Duration::ZERO)
                .join()
                .expect("d")
        });
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let (results, peak) = graph_host::global_allocation_peak(|| {
            front.receive(&catalog, &mut routes, ReceiveLimits::production(), 1)
        });
        drop(results);
        drop(routes);
        let (reply, _) = client.join().expect("the counted client");
        assert_eq!(reply.status, 200);
        let funded = usize::try_from(demand).expect("a size");
        println!("allocation: every thread's peak {peak} B; funded {funded} B + 4 x {TRANSPORT}");
        assert!(peak <= funded + 4 * TRANSPORT, "{peak} > {funded}");
        assert_eq!((account.charged(), account.transient()), (held, 0));
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

// ---- G2: requests of one graph in one plugin call ------------------------------------------------

/// **Requests the loop finds waiting together run as one plugin call, and every one answers what it answers alone, in both hosting modes** (G2).
///
/// A graph loaded with four seats and a call of four serves, once one at a time and once at once: six photographs of different sizes and
/// formats (a JPEG, a progressive JPEG, an EXIF-rotated JPEG, two PNGs and a three-face scene) to `/v1/vision/detect`, and four raw `/v1/tensors`
/// frames of different content. Every answer of the concurrent round equals the answer of the same upload alone, byte for byte but for the
/// timings and the request number; the answers are the same however the loop grouped them. Because gathering takes only what is waiting, how
/// many ride one call depends on the arrival, so the round is repeated six times, and the assertion that a call of at least two ran is the
/// proof the path was taken.
///
/// **Mutation.** Run the group's requests against the wrong frame (an answer swapped between two requests of a call), or keep one request's
/// outputs for the next: an answer differs from its solo one.
#[test]
fn requests_gathered_into_one_call_answer_what_they_answer_alone_in_both_modes() {
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    // Three contents among six uploads: a swap inside a call that carries two of them shows.
    let names = [
        "tolstoy.jpg",
        "antietam.jpg",
        "tolstoy-orientation6.jpg",
        "tolstoy-progressive.jpg",
        "antietam.jpg",
        "tolstoy.png",
    ];
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served_wide(
            hosted,
            &loan,
            &account,
            &bytes,
            "yunet",
            processors(),
            tenant(),
            4,
        );
        assert_eq!(yunet.run_width(), 4, "{mode}");
        let held = account.charged();
        let mut front = Front::new();
        let address = front.address();
        // Alone: one upload at a time.
        let mut alone = Vec::new();
        for name in names {
            let photo = image(name);
            let client = detect(address, &photo, Duration::ZERO);
            let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
            drop(front.receive(&catalog, &mut routes, ReceiveLimits::production(), 1));
            drop(routes);
            let reply = client.join().expect("a client").0;
            assert_eq!(reply.status, 200, "{mode} {name}: {}", reply.text());
            alone.push(without_timings(&reply));
        }
        let periods = [251_u32, 97, 199, 61];
        let mut tensors_alone = Vec::new();
        for period in periods {
            let frame = yunet_frame_of(period);
            let client = upload(address, tensors_head(frame.len()), frame, 1, Duration::ZERO);
            let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
            drop(front.receive(&catalog, &mut routes, ReceiveLimits::production(), 1));
            drop(routes);
            let reply = client.join().expect("a client").0;
            assert_eq!(reply.status, 200, "{mode} period {period}");
            tensors_alone.push(reply);
        }
        assert!(
            tensors_alone[0].raw != tensors_alone[1].raw,
            "different frames answer differently"
        );
        // Together: every upload at once.
        let mut widest = 0;
        for round in 0..6 {
            let photos: Vec<_> = names
                .iter()
                .map(|name| detect(address, &image(name), Duration::ZERO))
                .collect();
            let frames: Vec<_> = periods
                .iter()
                .map(|period| {
                    let frame = yunet_frame_of(*period);
                    upload(address, tensors_head(frame.len()), frame, 1, Duration::ZERO)
                })
                .collect();
            let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
            let results = front.receive(
                &catalog,
                &mut routes,
                ReceiveLimits::production(),
                names.len() + 4,
            );
            drop(routes);
            for result in results {
                if let Ok(ServingOutcome::Graph(answer)) = result {
                    widest = widest.max(answer.run_width());
                }
            }
            for (name, (client, want)) in names.iter().zip(photos.into_iter().zip(&alone)) {
                let reply = client.join().expect("a client").0;
                assert_eq!(reply.status, 200, "{mode} round {round} {name}");
                assert_eq!(
                    &without_timings(&reply),
                    want,
                    "{mode} round {round} {name}: the answer is the one it has alone"
                );
            }
            for (client, want) in frames.into_iter().zip(&tensors_alone) {
                let reply = client.join().expect("a client").0;
                assert_eq!(reply.status, 200, "{mode} round {round} tensors");
                assert_eq!(
                    reply.raw, want.raw,
                    "{mode} round {round}: the answer frame is the one it has alone"
                );
            }
            assert_eq!(account.transient(), 0, "{mode} round {round}");
        }
        assert!(
            widest >= 2,
            "{mode}: no call carried more than one request, the loop never gathered"
        );
        assert_eq!(account.charged(), held, "{mode}");
        assert_eq!(yunet.seats().leased(), 0, "{mode}");
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

/// **The loop keeps one detection call in flight while it puts the next on its way, and every answer is the one its
/// request has alone, in both hosting modes** (ABI 67, group 47). YuNet is loaded with two sets of a call of one (two
/// seats; a call shorter than its width answers a finished held call before it goes, and the CPU's calls finish at their
/// enqueue, so only full calls show the held road here): in process, where the CPU declares the group, the served graph
/// keeps calls in flight; through a worker it
/// does not and answers as before. Six photographs are served alone, then at once, six rounds; every answer equals its
/// solo one but for the timings and the request number. In process at least one round had two calls on the device at
/// once (`in_flight_peak`), which proves the held road ran; a lone upload is answered, not held, since nothing waits
/// behind it; the seats and every byte of funding come back.
///
/// **Mutation.** Settle the held call before a full call is put on its way: the peak stays one. Hold a call when nothing
/// waits: the lone upload's client waits for the next message and the round times out.
#[test]
fn the_loop_keeps_a_call_in_flight_and_answers_what_each_request_has_alone() {
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let names = [
        "tolstoy.jpg",
        "antietam.jpg",
        "tolstoy-orientation6.jpg",
        "tolstoy-progressive.jpg",
        "antietam.jpg",
        "tolstoy.png",
    ];
    both_modes(|hosted, mode| {
        let in_process =
            hosted.execution.hosting() == tenta_device::plugin::hosting::HostingMode::InProcess;
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = {
            let mut session: GraphSession<'_> = hosted.session(Arc::clone(&account));
            let graph = {
                let source = loan.current().expect("the original operation");
                session
                    .load_onnx(&source, &bytes, Vec::new(), 2, 1)
                    .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause))
            };
            ServedGraph::new(
                session,
                graph,
                &loan,
                "yunet",
                tenant(),
                processors(),
                deployment(),
            )
        };
        assert_eq!(yunet.keeps_calls_in_flight(), in_process, "{mode}");
        let held = account.charged();
        let mut front = Front::new();
        let address = front.address();
        let mut alone = Vec::new();
        for name in names {
            let photo = image(name);
            let client = detect(address, &photo, Duration::ZERO);
            let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
            drop(front.receive(&catalog, &mut routes, ReceiveLimits::production(), 1));
            drop(routes);
            let reply = client.join().expect("a client").0;
            assert_eq!(reply.status, 200, "{mode} {name}: {}", reply.text());
            alone.push(without_timings(&reply));
        }
        assert_eq!(
            yunet.in_flight_peak(),
            usize::from(in_process),
            "{mode}: a lone upload is one call at a time"
        );
        for round in 0..6 {
            let photos: Vec<_> = names
                .iter()
                .map(|name| detect(address, &image(name), Duration::ZERO))
                .collect();
            let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
            drop(front.receive(
                &catalog,
                &mut routes,
                ReceiveLimits::production(),
                names.len(),
            ));
            drop(routes);
            for (name, (client, want)) in names.iter().zip(photos.into_iter().zip(&alone)) {
                let reply = client.join().expect("a client").0;
                assert_eq!(reply.status, 200, "{mode} round {round} {name}");
                assert_eq!(
                    &without_timings(&reply),
                    want,
                    "{mode} round {round} {name}: the answer is the one it has alone"
                );
            }
            assert_eq!(account.transient(), 0, "{mode} round {round}");
            assert_eq!(yunet.seats().leased(), 0, "{mode} round {round}");
        }
        assert_eq!(
            yunet.in_flight_peak(),
            if in_process { 2 } else { 0 },
            "{mode}: two calls were on the device at once"
        );
        assert_eq!(account.charged(), held, "{mode}");
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

/// A detection request over the upload of `photo`, funded by `account`.
fn detection_of(
    account: &Arc<GraphCharges>,
    photo: &[u8],
) -> tenta_serving::request::ServingRequest {
    let body = form(photo);
    let start = body
        .windows(photo.len())
        .position(|window| window == photo)
        .expect("the file in the form");
    let funding = account
        .reserve_transient(body.capacity() as u64)
        .expect("the body's reservation");
    tenta_serving::request::ServingRequest::received_detection(
        tenta_serving::auth::PresentedCredential::presented(SECRET),
        "yunet",
        body,
        funding,
        tenta_serving::request::DetectionTask {
            start,
            end: start + photo.len(),
            score_threshold: None,
            iou_threshold: None,
        },
    )
    .expect("a detection request")
}

/// **A call of requests with different contents answers each request what it answers alone, in order** (G2, deterministic: the entry is
/// handed the group, nothing depends on arrival).
///
/// Four detections (three different photographs, one repeated) and four raw frames of different content run once each alone and then
/// as one group through `run_detections` and `serve_tensors`: every group answer equals its solo answer (the detections as the profile's
/// answer, the frames as their output bytes), the call carried all four (`run_width`), and the contents do differ from one another.
/// Two raw frames put on their way one after the other (`submit_tensor`, ABI 67) and finished in the other order (`finish_tensor`)
/// answer their solo bytes too, both calls holding their own seats in between where the graph keeps calls in flight.
///
/// **Mutations.** Hand the outcome of a request to another request of the group (reversed, rotated), or stop a request's outputs
/// reaching its own answer, or finish a held request into the other's call: an answer differs from its solo one.
#[test]
fn a_group_of_different_requests_answers_each_what_it_answers_alone() {
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let photos = [
        image("tolstoy.jpg"),
        image("antietam.jpg"),
        image("tolstoy-orientation6.jpg"),
        image("antietam.jpg"),
    ];
    let periods = [251_u32, 97, 199, 61];
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served_wide(
            hosted,
            &loan,
            &account,
            &bytes,
            "yunet",
            processors(),
            tenant(),
            4,
        );
        let held = account.charged();
        let mut front = Front::new();
        let admit = |front: &mut Front,
                     yunet: &ServedGraph<'_, '_, ()>,
                     request: tenta_serving::request::ServingRequest| {
            let ports = InstalledPorts {
                verifier: Some(&front.verifier),
                template: None,
                encoder: None,
                catalog: Some(&catalog),
            };
            front
                .entry
                .admit_detection(
                    request,
                    &ports,
                    Some(yunet as &dyn GraphModel),
                    &clock(),
                    &mut front.audit,
                    tenta_serving::request::ServingTrace::new(),
                )
                .expect("phase 1 admits")
                .prepare()
                .expect("decoded and framed")
        };
        let detected = |answer: &tenta_serving::entry::TensorGraphAnswer| {
            format!("{:?}", answer.detection().expect("a detection").answer())
        };
        let mut alone = Vec::new();
        for photo in &photos {
            let prepared = admit(&mut front, &yunet, detection_of(&account, photo));
            let answer = front
                .entry
                .run_detection(prepared, &mut yunet, &clock(), &mut front.audit)
                .expect("a solo run");
            assert_eq!(answer.run_width(), 1, "{mode}");
            alone.push(detected(&answer));
        }
        assert_ne!(
            alone[0], alone[1],
            "{mode}: different photographs, different faces"
        );
        let prepared: Vec<_> = photos
            .iter()
            .map(|photo| admit(&mut front, &yunet, detection_of(&account, photo)))
            .collect();
        let together = front
            .entry
            .run_detections(prepared, &mut yunet, &clock(), &mut front.audit);
        assert_eq!(together.len(), 4);
        for (at, (answer, want)) in together.into_iter().zip(&alone).enumerate() {
            let answer = answer.unwrap_or_else(|r| panic!("{mode} detection {at}: {r:?}"));
            assert!(
                answer.detection().is_none(),
                "{mode} detection {at}: the output half has not run on the loop"
            );
            let answer = answer
                .complete()
                .unwrap_or_else(|r| panic!("{mode} detection {at}: {r:?}"));
            assert_eq!(
                answer.run_width(),
                4,
                "{mode} detection {at}: one call of four"
            );
            assert_eq!(&detected(&answer), want, "{mode} detection {at}");
        }
        // Raw frames of different content.
        let raw = |period: u32| {
            let frame = yunet_frame_of(period);
            let funding = account
                .reserve_transient(frame.capacity() as u64)
                .expect("a reservation");
            tenta_serving::request::ServingRequest::received_tensor_graph(
                tenta_serving::auth::PresentedCredential::presented(SECRET),
                frame,
                funding,
            )
            .expect("a tensor request")
        };
        let bytes_of = |outcome: ServingOutcome| match outcome {
            ServingOutcome::Graph(answer) => (
                answer.run_width(),
                answer
                    .outputs()
                    .iter()
                    .map(|tensor| tensor.bytes.clone())
                    .collect::<Vec<_>>(),
            ),
            other => panic!("{other:?}"),
        };
        let ports = InstalledPorts {
            verifier: Some(&front.verifier),
            template: None,
            encoder: None,
            catalog: Some(&catalog),
        };
        let mut solo = Vec::new();
        for period in periods {
            let request = raw(period);
            let mut outcomes = front.entry.serve_tensors(
                &[&request],
                &ports,
                Some(&mut yunet as &mut dyn GraphModel),
                &clock(),
                &mut front.audit,
            );
            let (width, outputs) = bytes_of(outcomes.pop().expect("an outcome").expect("a run"));
            assert_eq!(width, 1, "{mode}");
            solo.push(outputs);
        }
        assert_ne!(
            solo[0], solo[1],
            "{mode}: different frames, different outputs"
        );
        let requests: Vec<_> = periods.iter().map(|period| raw(*period)).collect();
        let refs: Vec<&tenta_serving::request::ServingRequest> = requests.iter().collect();
        let together = front.entry.serve_tensors(
            &refs,
            &ports,
            Some(&mut yunet as &mut dyn GraphModel),
            &clock(),
            &mut front.audit,
        );
        for (at, (outcome, want)) in together.into_iter().zip(&solo).enumerate() {
            let (width, outputs) =
                bytes_of(outcome.unwrap_or_else(|r| panic!("{mode} frame {at}: {r:?}")));
            assert_eq!(width, 4, "{mode} frame {at}: one call of four");
            let equals: Vec<usize> = solo
                .iter()
                .enumerate()
                .filter(|(_, other)| **other == outputs)
                .map(|(j, _)| j)
                .collect();
            assert_eq!(
                &outputs, want,
                "{mode} frame {at}: equals the solo answers of {equals:?}"
            );
        }
        drop(requests);
        // two requests put on their way one after the other (ABI 67) and finished in the other order answer their solo bytes;
        // in process both calls are in flight on their own seats between the submits and the finishes
        let (early, late) = (raw(periods[0]), raw(periods[1]));
        let early_held =
            front
                .entry
                .submit_tensor(&early, &ports, &mut yunet, &clock(), &mut front.audit);
        let late_held =
            front
                .entry
                .submit_tensor(&late, &ports, &mut yunet, &clock(), &mut front.audit);
        if yunet.keeps_calls_in_flight() {
            assert_eq!(
                yunet.seats().leased(),
                2,
                "{mode}: both calls hold their seats"
            );
        }
        let late_answer = front
            .entry
            .finish_tensor(late_held, &mut yunet, &clock(), &mut front.audit)
            .unwrap_or_else(|r| panic!("{mode} the later call: {r:?}"));
        let early_answer = front
            .entry
            .finish_tensor(early_held, &mut yunet, &clock(), &mut front.audit)
            .unwrap_or_else(|r| panic!("{mode} the earlier call: {r:?}"));
        assert_eq!(
            bytes_of(early_answer),
            (1, solo[0].clone()),
            "{mode}: the earlier call"
        );
        assert_eq!(
            bytes_of(late_answer),
            (1, solo[1].clone()),
            "{mode}: the later call"
        );
        drop((early, late));
        assert_eq!(account.transient(), 0, "{mode}");
        assert_eq!(account.charged(), held, "{mode}");
        assert_eq!(yunet.seats().leased(), 0, "{mode}");
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

/// **A detection's output storage goes back to its graph and the next run answers in it** (the GB10's PP-OCR det collapse of
/// 2026-12-02): a run's twelve outputs are answered in the storage the previous detection's output half gave back, pointer for
/// pointer, and its detections are the ones fresh memory gives (a different photograph in between leaves no stale byte behind);
/// a raw `/v1/tensors` answer takes kept storage but never gives it back; the list holds no more than the load's seats of output
/// sets however many answers come back; the account holds the load's charge alone afterwards. Both hosting modes.
///
/// **Mutations.** Let the run ignore the list, give a raw answer back, drop the bound, or skip the give-back in the output half:
/// a pointer or a count below differs.
#[test]
fn a_detections_output_storage_is_the_next_runs() {
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let tolstoy = image("tolstoy.jpg");
    let antietam = image("antietam.jpg");
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        // two seats: the list keeps two sets of the twelve outputs at most
        let mut yunet = served_wide(
            hosted,
            &loan,
            &account,
            &bytes,
            "yunet",
            processors(),
            tenant(),
            2,
        );
        let held = account.charged();
        assert_eq!(
            yunet.graph().kept_outputs(),
            0,
            "{mode}: nothing before a run"
        );
        let mut front = Front::new();
        let prepare = |front: &mut Front, yunet: &ServedGraph<'_, '_, ()>, photo: &[u8]| {
            let ports = InstalledPorts {
                verifier: Some(&front.verifier),
                template: None,
                encoder: None,
                catalog: Some(&catalog),
            };
            front
                .entry
                .admit_detection(
                    detection_of(&account, photo),
                    &ports,
                    Some(yunet as &dyn GraphModel),
                    &clock(),
                    &mut front.audit,
                    tenta_serving::request::ServingTrace::new(),
                )
                .expect("phase 1 admits")
                .prepare()
                .expect("decoded and framed")
        };
        let pointers = |outputs: &[tenta_serving::graph::HostTensor]| {
            let mut pointers: Vec<usize> = outputs
                .iter()
                .map(|tensor| tensor.bytes.as_ptr() as usize)
                .collect();
            pointers.sort_unstable();
            pointers
        };
        // one detection, its output half run where the answer is written: the raw outputs go back to the list
        let detect = |front: &mut Front, yunet: &mut ServedGraph<'_, '_, ()>, photo: &[u8]| {
            let prepared = prepare(front, yunet, photo);
            let answer = front
                .entry
                .run_detections(vec![prepared], yunet, &clock(), &mut front.audit)
                .pop()
                .expect("an answer")
                .unwrap_or_else(|r| panic!("{mode}: {r:?}"));
            let ran_in = pointers(answer.outputs());
            let answer = answer
                .complete()
                .unwrap_or_else(|r| panic!("{mode}: {r:?}"));
            let detected = format!("{:?}", answer.detection().expect("a detection").answer());
            (ran_in, detected)
        };
        let (fresh, first) = detect(&mut front, &mut yunet, &tolstoy);
        assert_eq!(fresh.len(), 12, "{mode}");
        assert_eq!(
            yunet.graph().kept_outputs(),
            12,
            "{mode}: the outputs came back"
        );
        let (reused, other) = detect(&mut front, &mut yunet, &antietam);
        assert_eq!(
            reused, fresh,
            "{mode}: the second run answered in the first run's storage"
        );
        assert_ne!(other, first, "{mode}: another photograph, other faces");
        let (again, repeated) = detect(&mut front, &mut yunet, &tolstoy);
        assert_eq!(again, fresh, "{mode}");
        assert_eq!(
            repeated, first,
            "{mode}: the kept storage answers what fresh memory answered, nothing of the photograph between"
        );
        assert_eq!(yunet.graph().kept_outputs(), 12, "{mode}");

        // a raw answer takes the kept storage and leaves with its client: never given back
        let frame = yunet_frame_of(97);
        let funding = account
            .reserve_transient(frame.capacity() as u64)
            .expect("a reservation");
        let request = tenta_serving::request::ServingRequest::received_tensor_graph(
            tenta_serving::auth::PresentedCredential::presented(SECRET),
            frame,
            funding,
        )
        .expect("a tensor request");
        let ports = InstalledPorts {
            verifier: Some(&front.verifier),
            template: None,
            encoder: None,
            catalog: Some(&catalog),
        };
        let outcome = front
            .entry
            .serve_tensors(
                &[&request],
                &ports,
                Some(&mut yunet as &mut dyn GraphModel),
                &clock(),
                &mut front.audit,
            )
            .pop()
            .expect("an outcome")
            .unwrap_or_else(|r| panic!("{mode}: {r:?}"));
        let ServingOutcome::Graph(answer) = outcome else {
            panic!("{mode}: a graph answer");
        };
        assert_eq!(
            yunet.graph().kept_outputs(),
            0,
            "{mode}: the raw run took the kept storage"
        );
        drop(answer);
        drop(request);
        assert_eq!(
            yunet.graph().kept_outputs(),
            0,
            "{mode}: a raw answer is never given back"
        );

        // the bound: three answers held at once come back, the list keeps two sets of twelve
        let prepared: Vec<_> = [&tolstoy, &antietam, &tolstoy]
            .iter()
            .map(|photo| prepare(&mut front, &yunet, photo))
            .collect();
        let answers = front
            .entry
            .run_detections(prepared, &mut yunet, &clock(), &mut front.audit);
        assert_eq!(answers.len(), 3, "{mode}");
        for answer in answers {
            let answer = answer
                .unwrap_or_else(|r| panic!("{mode}: {r:?}"))
                .complete()
                .unwrap_or_else(|r| panic!("{mode}: {r:?}"));
            assert!(answer.detection().is_some(), "{mode}");
        }
        assert_eq!(
            yunet.graph().kept_outputs(),
            2 * 12,
            "{mode}: never past the load's seats of output sets"
        );
        assert_eq!(
            account.transient(),
            0,
            "{mode}: every answer gave its funding back"
        );
        assert_eq!(
            account.charged(),
            held,
            "{mode}: the kept storage is the load's charge, priced once"
        );
        release(yunet, &loan);
        assert_eq!(account.charged(), 0, "{mode}");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

// ---- independent review, round 2 ----------------------------------------------------------------

/// The process's thread count, from `/proc/self/status` (on macOS, from `ps -M`, which lists one
/// line a thread under a header).
#[cfg(target_os = "linux")]
fn threads() -> usize {
    std::fs::read_to_string("/proc/self/status")
        .expect("the process status")
        .lines()
        .find(|line| line.starts_with("Threads:"))
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|count| count.parse().ok())
        .expect("a thread count")
}

#[cfg(target_os = "macos")]
fn threads() -> usize {
    let output = std::process::Command::new("ps")
        .args(["-M", "-p", &std::process::id().to_string()])
        .output()
        .expect("ps runs");
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .count()
        .saturating_sub(1)
}

/// **A refused connection keeps its reader slot through its lingering close, so the reader
/// threads stay bounded** (independent review round 2, finding 1).
///
/// 300 connections each send a task-route head with a wrong media type and a declared body, then
/// one body byte every 50 ms, keeping a lingering close alive for its whole second. Each reader
/// refuses `415` before any authentication and lingers. The reader holds its head slot until it
/// has lingered, so at most the eight head readers live at once and every other connection is the
/// acceptor's `503`. Asserted: the process's thread peak stays within the readers' bound plus the
/// acceptor and the client; at least 300 − 16 connections are `503`.
///
/// **Mutation.** Release the head slot before the refusal is written and lingered (the code before
/// this round): one thread per connection (304 threads, no `503`).
#[test]
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn lingering_refusals_hold_their_slot_and_threads_stay_bounded() {
    const N: usize = 300;
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &bytes, "yunet");
        let held = account.charged();
        let mut front = Front::new();
        let address = front.address();
        let peak = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let sampler = {
            let (peak, stop) = (Arc::clone(&peak), Arc::clone(&stop));
            std::thread::spawn(move || {
                while !stop.load(std::sync::atomic::Ordering::SeqCst) {
                    peak.fetch_max(threads(), std::sync::atomic::Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(5));
                }
            })
        };
        std::thread::sleep(Duration::from_millis(20));
        let base = threads();
        let scene = std::thread::spawn(move || {
            let head = b"POST /v1/vision/detect HTTP/1.1\r\nHost: t\r\n\
                         Content-Type: text/plain\r\nContent-Length: 1000000\r\n\r\n";
            let mut sockets = Vec::new();
            for _ in 0..N {
                let mut socket = TcpStream::connect(address).expect("connected");
                let _ = socket.write_all(head);
                sockets.push(socket);
            }
            let started = Instant::now();
            while started.elapsed() < Duration::from_millis(1_500) {
                for socket in &mut sockets {
                    let _ = socket.write_all(b"x");
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            let mut statuses = Vec::new();
            for socket in &mut sockets {
                let mut raw = [0_u8; 12];
                let _ = socket.set_read_timeout(Some(Duration::from_millis(200)));
                let status = match socket.read_exact(&mut raw) {
                    Ok(()) => std::str::from_utf8(&raw[9..12])
                        .ok()
                        .and_then(|code| code.parse::<u16>().ok())
                        .unwrap_or(0),
                    Err(_) => 0,
                };
                statuses.push(status);
            }
            statuses
        });
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let results = front.receive(&catalog, &mut routes, ReceiveLimits::production(), N);
        drop(routes);
        let statuses = scene.join().expect("the scene");
        stop.store(true, std::sync::atomic::Ordering::SeqCst);
        sampler.join().expect("the sampler");
        let peak = peak.load(std::sync::atomic::Ordering::SeqCst);
        let busy = statuses.iter().filter(|status| **status == 503).count();
        let refused = statuses.iter().filter(|status| **status == 415).count();
        println!(
            "threads: base {base}, peak {peak} over {N} lingering refusals; 503 {busy}, 415 \
             {refused}, other {}",
            N - busy - refused
        );
        let limits = ReceiveLimits::production();
        // The readers' bound, the acceptor and the client thread.
        let bound = base + limits.head_readers + limits.body_readers + 2;
        assert!(peak <= bound, "thread peak {peak} beyond {bound}");
        assert!(
            busy >= N - 2 * limits.head_readers,
            "only {busy} of {N} answered 503: {statuses:?}"
        );
        assert_eq!(results.len(), N);
        drop(results);
        assert_eq!(front.spent(), (0, 0, 0), "no refusal spends");
        assert_eq!((account.charged(), account.transient()), (held, 0));
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

/// A catalog whose first resolve waits `delay` and then panics or answers.
struct SlowCatalog {
    inner: GraphCatalog,
    calls: std::sync::atomic::AtomicUsize,
    delay: Duration,
    panics: bool,
}

impl ModelCatalog for SlowCatalog {
    fn resolve(&self, name: &str) -> ServingResult<ResolvedModel> {
        if self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
            std::thread::sleep(self.delay);
            assert!(!self.panics, "an injected loop panic");
        }
        self.inner.resolve(name)
    }
}

/// **A loop panic ends `serve_receiving` at once, releasing every waiting reader** (R10;
/// independent review round 2, finding 2).
///
/// Request A's phase 1 reaches a catalog that waits 800 ms and panics on the loop; request B's
/// body finishes meanwhile, so its own phase-1 message is queued behind A. The loop owns its
/// receiver, so the unwind drops every queued message and its reply sender: B's reader stops
/// waiting at once, the loop's closing guard shuts every reader socket, the scoped threads finish
/// and the panic propagates out of `serve_receiving` (in `tenta serve`, out of `main`: the process
/// ends, as before S4d2). Asserted: the call panics within 2.5 s of the scene's start, and neither
/// client is served.
///
/// **Mutation.** Borrow the receiver from outside the scope (the code before this round): queued
/// messages outlive the unwind, B waits for its whole step bound (or for ever, before the bounds),
/// and the call does not return in time.
#[test]
fn a_loop_panic_answers_every_waiting_reader_and_propagates() {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let catalog = SlowCatalog {
        inner: GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]),
        calls: std::sync::atomic::AtomicUsize::new(0),
        delay: Duration::from_millis(800),
        panics: true,
    };
    let mut hosted = Hosted::in_process();
    let loan = hosted.source();
    let account = Arc::new(GraphCharges::new(AMPLE));
    let mut yunet = served(&hosted, &loan, &account, &bytes, "yunet");
    let mut front = Front::new();
    let address = front.address();
    let finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let watchdog = {
        let finished = Arc::clone(&finished);
        std::thread::spawn(move || {
            let started = Instant::now();
            while !finished.load(std::sync::atomic::Ordering::SeqCst) {
                if started.elapsed() > Duration::from_secs(60) {
                    eprintln!("serve_receiving has not returned 60 s after the loop panicked");
                    std::process::exit(3);
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        })
    };
    let photo = image("tolstoy.jpg");
    let started = Instant::now();
    let scene = std::thread::spawn(move || {
        let b = detect(address, &photo, Duration::from_millis(400));
        std::thread::sleep(Duration::from_millis(50));
        let a = detect(address, &photo, Duration::ZERO);
        (
            a.join().expect("request A").0,
            b.join().expect("request B").0,
        )
    });
    let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
    let returned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        front.receive(&catalog, &mut routes, ReceiveLimits::production(), 2)
    }));
    let took = started.elapsed();
    finished.store(true, std::sync::atomic::Ordering::SeqCst);
    watchdog.join().expect("the watchdog");
    drop(routes);
    let (a, b) = scene.join().expect("the scene");
    println!(
        "loop panic: returned after {took:?} (panicked: {}); A {}; B {}",
        returned.is_err(),
        a.status,
        b.status
    );
    assert!(returned.is_err(), "the loop's panic propagates");
    assert!(took < Duration::from_millis(2_500), "{took:?}");
    assert_ne!(a.status, 200);
    assert_ne!(b.status, 200);
    // The served graph is released as usual; the panicked entry is not reused.
    release(yunet, &loan);
    assert!(loan.settle().is_ok(), "the original loan settles");
    drop(front);
    hosted.close();
}

/// **A reader's wait for each later step is bounded: a loop turn that takes too long is a `503`**
/// (R3; independent review round 2, finding 3).
///
/// Request A's phase 1 reaches a catalog that takes 3.5 s once (a deliberately slow loop turn);
/// the step bound is 1.2 s, above one debug-build run. A is answered `503` with `Retry-After: 1` well before the turn ends.
/// The loop then finishes A's phase 1 and sends the admitted request to a reader that has gone:
/// it is dropped, settling zero tokens. Request C, sent after the turn, is served `200`. Two
/// spent (A was admitted, as for a client that leaves), none in flight, the account balanced.
///
/// **Mutation.** Wait for phase 1 without a bound (the code before this round): A waits the
/// whole 3.5 s turn.
#[test]
fn a_slow_loop_turn_is_a_503_after_the_step_bound() {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let catalog = SlowCatalog {
        inner: GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]),
        calls: std::sync::atomic::AtomicUsize::new(0),
        delay: Duration::from_millis(3_500),
        panics: false,
    };
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &bytes, "yunet");
        let held = account.charged();
        let mut front = Front::new();
        let address = front.address();
        let photo = image("tolstoy.jpg");
        let scene = std::thread::spawn(move || {
            let a = detect(address, &photo, Duration::ZERO);
            std::thread::sleep(Duration::from_millis(4_000));
            let c = detect(address, &photo, Duration::ZERO)
                .join()
                .expect("request C");
            (a.join().expect("request A"), c)
        });
        let mut limits = ReceiveLimits::production();
        limits.step_wait = Duration::from_millis(1_200);
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let results = front.receive(&catalog, &mut routes, limits, 2);
        drop(routes);
        let (a, c) = scene.join().expect("the scene");
        println!(
            "slow loop turn: A {} after {:?}; C {} after {:?}",
            a.0.status, a.1, c.0.status, c.1
        );
        assert_eq!(a.0.status, 503, "{}", a.0.text());
        assert!(a.0.retry_after(), "{}", a.0.text());
        assert!(a.1 < Duration::from_millis(2_500), "{:?}", a.1);
        assert_eq!(c.0.status, 200, "{}", c.0.text());
        assert_eq!(results.len(), 2);
        drop(results);
        assert_eq!(front.spent(), (2, 0, 0), "A admitted and settled; C served");
        assert_eq!((account.charged(), account.transient()), (held, 0));
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

/// **The loop skips a request whose reader has stopped waiting** (independent review round 2,
/// finding 6).
///
/// Request A's phase 1 holds the loop for 3.5 s (a slow catalog, once). Meanwhile B (a task
/// route) and D (a JSON route), both with a credential the verifier rejects, send their heads;
/// their readers wait for the loop's grant or text answer until their head deadline plus a
/// 100 ms loop wait, then answer `503`. When the loop reaches their messages, nobody waits for
/// them: it neither authenticates nor audits nor serves them. Asserted: A, B and D are `503`; the
/// audit holds no denial (a served B would audit one); the loop reports only the readers' three
/// results (a served D would be reported by the loop too).
///
/// **Mutation.** Serve every message whether or not its reader waits (the code before this
/// round): B's rejected credential is audited (one denial) and D is reported twice (four
/// results).
#[test]
fn a_request_whose_reader_stopped_waiting_is_not_served() {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let catalog = SlowCatalog {
        inner: GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]),
        calls: std::sync::atomic::AtomicUsize::new(0),
        delay: Duration::from_millis(3_500),
        panics: false,
    };
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &bytes, "yunet");
        let held = account.charged();
        let mut front = Front::new();
        let address = front.address();
        let photo = image("tolstoy.jpg");
        let scene = std::thread::spawn(move || {
            let a = detect(address, &photo, Duration::ZERO);
            std::thread::sleep(Duration::from_millis(300));
            let body = form(&photo);
            let head = String::from_utf8(detect_head(body.len()))
                .expect("a head")
                .replace(SECRET, "not-the-secret")
                .into_bytes();
            let b = upload(address, head, body, 1, Duration::ZERO);
            let text = b"{\"model\":\"yunet\",\"messages\":[]}".to_vec();
            let text_head = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer \
                 not-the-secret\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                text.len()
            )
            .into_bytes();
            let d = upload(address, text_head, text, 1, Duration::ZERO);
            (
                a.join().expect("request A"),
                b.join().expect("request B"),
                d.join().expect("request D"),
            )
        });
        let mut limits = ReceiveLimits::production();
        limits.step_wait = Duration::from_millis(1_200);
        limits.loop_wait = Duration::from_millis(100);
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let results = front.receive(&catalog, &mut routes, limits, 3);
        drop(routes);
        let (a, b, d) = scene.join().expect("the scene");
        let denials = front
            .audit
            .records()
            .iter()
            .filter(|record| !record.was_allowed())
            .count();
        println!(
            "unwaited: A {} after {:?}; B {} after {:?}; D {} after {:?}; denials {denials}; \
             reported {}",
            a.0.status,
            a.1,
            b.0.status,
            b.1,
            d.0.status,
            d.1,
            results.len()
        );
        for (reply, _) in [&a, &b, &d] {
            assert_eq!(reply.status, 503, "{}", reply.text());
        }
        assert_eq!(denials, 0, "an unwaited request was authenticated");
        assert_eq!(results.len(), 3, "{results:?}");
        drop(results);
        assert_eq!(front.spent(), (1, 0, 0), "only A was admitted, and settled");
        assert_eq!((account.charged(), account.transient()), (held, 0));
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

/// **Sixteen body readers, and a step's wait their turns** (2026-12-01,
/// `evidence/TF-P02-104/body-readers-20261201.md`): the readers are the requests a server has in
/// flight, measured on the R9700 at sixteen; a step waits one loop turn a reader and one more.
///
/// **Mutation.** Eight readers: this fails.
#[test]
fn production_holds_sixteen_requests_in_flight() {
    let production = ReceiveLimits::production();
    assert_eq!(production.body_readers, 16);
    assert_eq!(production.step_wait, production.loop_wait * 17);
    assert!(production.head_readers >= production.body_readers);
}

/// **A deployment of exactly one tenant uses the whole pools** (PM decision 2026-10-09,
/// independent review round 2, finding 4): its one tenant may hold every body reader and both
/// large-body slots, and the server's own caps are the only ones it meets.
///
/// Two 2 MiB uploads spread over two seconds hold both large-body slots: a third large upload
/// waits in the grant queue (TF-P02-104; it was the server's `503`) and is served once a slot
/// frees. Three small slow uploads bring the tenant to five readers, past B3's four, and are
/// served. Six spent, none in flight.
///
/// **Mutation.** Keep B3's caps for one tenant: the second large upload waits for the first and
/// finishes late.
#[test]
fn a_single_tenant_deployment_uses_the_whole_pools() {
    let limits = ReceiveLimits::for_tenants(1);
    let production = ReceiveLimits::production();
    assert_eq!(limits.readers_per_tenant, production.body_readers);
    assert_eq!(limits.large_slots_per_tenant, production.large_slots);
    assert_eq!(
        (limits.head_readers, limits.body_readers, limits.large_slots),
        (
            production.head_readers,
            production.body_readers,
            production.large_slots
        ),
        "the pools themselves are unchanged"
    );
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &bytes, "yunet");
        let held = account.charged();
        let mut front = Front::new();
        let address = front.address();
        let large = padded_photo(2 << 20);
        let photo = image("tolstoy.jpg");
        let scene = std::thread::spawn(move || {
            let first = detect(address, &large, Duration::from_secs(2));
            std::thread::sleep(Duration::from_millis(200));
            let second = detect(address, &large, Duration::from_secs(2));
            std::thread::sleep(Duration::from_millis(300));
            let third = detect(address, &large, Duration::ZERO)
                .join()
                .expect("the third large upload");
            let small: Vec<_> = (0..3)
                .map(|_| detect(address, &photo, Duration::from_millis(1_000)))
                .collect();
            let first = first.join().expect("the first large upload");
            let second = second.join().expect("the second large upload");
            let small: Vec<_> = small
                .into_iter()
                .map(|c| c.join().expect("a small upload"))
                .collect();
            (first, second, third, small)
        });
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let results = front.receive(&catalog, &mut routes, limits, 6);
        drop(routes);
        let (first, second, third, small) = scene.join().expect("the scene");
        println!(
            "one tenant: first {} {:?}; second {} {:?}; third {} {:?}; small {:?}",
            first.0.status,
            first.1,
            second.0.status,
            second.1,
            third.0.status,
            third.1,
            small
                .iter()
                .map(|(r, t)| (r.status, *t))
                .collect::<Vec<_>>()
        );
        assert_eq!(first.0.status, 200, "{}", first.0.text());
        assert_eq!(second.0.status, 200, "{}", second.0.text());
        assert_eq!(third.0.status, 200, "{}", third.0.text());
        assert!(
            third.1 > Duration::from_millis(500),
            "waited: {:?}",
            third.1
        );
        assert!(
            second.1 < Duration::from_millis(3_000),
            "the second large upload was not held back: {:?}",
            second.1
        );
        assert!(small.iter().all(|(r, _)| r.status == 200), "{small:?}");
        assert_eq!(results.len(), 6);
        drop(results);
        assert_eq!(front.spent(), (6, 0, 0), "every waiting request was served");
        assert_eq!((account.charged(), account.transient()), (held, 0));
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

/// **A revocation published between phase 1 and phase 2 refuses phase 2** (independent review
/// round 2; PM decision R6: phase 2 re-checks authorisation before the seat).
///
/// The request is admitted (phase 1) and its image decoded and framed (`prepare`, as a reader
/// does); then the context's revocation is published; phase 2's live re-check refuses with
/// `Revoked` before the seat or the run. The denial is audited as the step commit's (the re-check
/// before the seat), the request stays spent and settled (none in flight), and every reservation
/// is given back.
///
/// **Mutation.** Drop phase 2's `still_authorised` before the seat: the graph runs and only the
/// re-check after the run refuses, audited as the outbox dispatch's.
#[test]
fn a_revocation_between_the_phases_refuses_phase_two() {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &bytes, "yunet");
        let held = account.charged();
        let mut front = Front::new();
        let photo = image("tolstoy.jpg");
        let body = form(&photo).into_boxed_slice().into_vec();
        let start = body
            .windows(photo.len())
            .position(|window| window == photo.as_slice())
            .expect("the file in the form");
        let funding = account
            .reserve_transient(body.capacity() as u64)
            .expect("the body's reservation");
        let request = tenta_serving::request::ServingRequest::received_detection(
            tenta_serving::auth::PresentedCredential::presented(SECRET),
            "yunet",
            body,
            funding,
            tenta_serving::request::DetectionTask {
                start,
                end: start + photo.len(),
                score_threshold: None,
                iou_threshold: None,
            },
        )
        .expect("a detection request");
        let ports = InstalledPorts {
            verifier: Some(&front.verifier),
            template: None,
            encoder: None,
            catalog: Some(&catalog),
        };
        let admitted = front
            .entry
            .admit_detection(
                request,
                &ports,
                Some(&yunet as &dyn GraphModel),
                &clock(),
                &mut front.audit,
                tenta_serving::request::ServingTrace::new(),
            )
            .expect("phase 1 admits");
        assert_eq!(front.spent(), (1, 0, 1), "admitted, in flight");
        let prepared = admitted.prepare().expect("decoded and framed");
        front
            .entry
            .gate()
            .authority_for(tenta_serving::fixture::context_id())
            .expect("the context's authority")
            .revoke(tenta_serving::fixture::context_id())
            .expect("a published revocation");
        let denials_before = front
            .audit
            .records()
            .iter()
            .filter(|record| !record.was_allowed())
            .count();
        let refusal = front
            .entry
            .run_detection(prepared, &mut yunet, &clock(), &mut front.audit)
            .expect_err("phase 2 refuses a revoked context");
        let denials = front
            .audit
            .records()
            .iter()
            .filter(|record| !record.was_allowed())
            .count();
        println!("revoked between the phases: {refusal}; denials {denials_before} -> {denials}");
        assert!(
            matches!(
                refusal,
                ServingRefusal::Authorization(tenta_security::SecurityRefusal::Revoked { .. })
            ),
            "{refusal:?}"
        );
        assert_eq!(denials, denials_before + 1, "the denial is audited");
        // Refused by the re-check before the seat (a step commit), not by the one after the run
        // (an outbox dispatch).
        let denial = front
            .audit
            .records()
            .iter()
            .rfind(|record| !record.was_allowed())
            .expect("the denial")
            .text();
        println!("the denial: {denial}");
        assert!(
            denial.starts_with(&tenta_security::AuthorizedOperationKind::StepCommit.to_string()),
            "{denial}"
        );
        assert_eq!(
            front.spent(),
            (1, 0, 0),
            "spent and settled, none in flight"
        );
        assert_eq!((account.charged(), account.transient()), (held, 0));
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

/// **After `prepare`, the request holds exactly its body and its input tensor** (TF-P02-080 CPU
/// image path, slice A, critic finding 2): the input half's reservation is shrunk to the tensor it
/// still funds, `12 · 640²` bytes of binary32 NCHW for YuNet, beside the body's own reservation;
/// the decode's and the stage scratch's growths are given back. Dropping the prepared request
/// gives everything back.
///
/// **Mutations.** `shrink_to(0)` (the tensor unfunded) or no shrink at all (the whole
/// `prepare_demand` kept through phase 2): the transient figure differs.
#[test]
fn prepare_keeps_exactly_the_body_and_the_tensor_reserved() {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let yunet = served(&hosted, &loan, &account, &bytes, "yunet");
        let held = account.charged();
        let mut front = Front::new();
        let photo = image("tolstoy.jpg");
        let body = form(&photo).into_boxed_slice().into_vec();
        let start = body
            .windows(photo.len())
            .position(|window| window == photo.as_slice())
            .expect("the file in the form");
        let body_bytes = body.capacity() as u64;
        let funding = account
            .reserve_transient(body.capacity() as u64)
            .expect("the body's reservation");
        let request = tenta_serving::request::ServingRequest::received_detection(
            tenta_serving::auth::PresentedCredential::presented(SECRET),
            "yunet",
            body,
            funding,
            tenta_serving::request::DetectionTask {
                start,
                end: start + photo.len(),
                score_threshold: None,
                iou_threshold: None,
            },
        )
        .expect("a detection request");
        let ports = InstalledPorts {
            verifier: Some(&front.verifier),
            template: None,
            encoder: None,
            catalog: Some(&catalog),
        };
        let admitted = front
            .entry
            .admit_detection(
                request,
                &ports,
                Some(&yunet as &dyn GraphModel),
                &clock(),
                &mut front.audit,
                tenta_serving::request::ServingTrace::new(),
            )
            .expect("phase 1 admits");
        assert_eq!(front.spent(), (1, 0, 1), "admitted, in flight");
        let prepared = admitted.prepare().expect("decoded and framed");
        let tensor = 12 * 640 * 640;
        println!(
            "after prepare: transient {} = body {body_bytes} + tensor {tensor}?",
            account.transient()
        );
        assert_eq!(account.transient(), body_bytes + tensor);
        assert_eq!(account.charged(), held);
        drop(prepared);
        assert_eq!(front.spent(), (1, 0, 0), "dropped: spent and settled");
        assert_eq!((account.charged(), account.transient()), (held, 0));
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

/// **A JSON request whose legal body ends after the head deadline plus the loop wait still
/// reaches the loop** (independent review round 2, finding 5).
///
/// A JSON head is sent at once (head deadline 2 s); its small body at 3 s, inside its body
/// deadline (head deadline + 2 s). With a 100 ms loop wait the reader's wait for the loop is
/// counted from the body's end, so the loop answers it: the graph server's refusal of a text
/// route, not `503`.
///
/// **Mutation.** Count the wait from the head deadline (the code before this round): the wait
/// has already passed when the body ends, and the request is `503` without the loop.
#[test]
fn a_late_legal_text_body_is_answered_by_the_loop() {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &bytes, "yunet");
        let mut front = Front::new();
        let address = front.address();
        let text =
            b"{\"model\":\"yunet\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}".to_vec();
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer \
             {SECRET}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            text.len()
        )
        .into_bytes();
        let scene = std::thread::spawn(move || {
            let mut stream = TcpStream::connect(address).expect("connected");
            stream
                .set_read_timeout(Some(Duration::from_secs(20)))
                .expect("a read timeout");
            stream.write_all(&head).expect("the head");
            std::thread::sleep(Duration::from_millis(3_000));
            stream.write_all(&text).expect("the body");
            let mut raw = Vec::new();
            let _ = stream.read_to_end(&mut raw);
            reply_of(raw)
        });
        let mut limits = ReceiveLimits::production();
        limits.loop_wait = Duration::from_millis(100);
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let results = front.receive(&catalog, &mut routes, limits, 1);
        drop(routes);
        let reply = scene.join().expect("the scene");
        println!(
            "late text body: {} ({:?})",
            reply.status,
            results.first().map(|r| r.as_ref().err())
        );
        assert_ne!(reply.status, 503, "{}", reply.text());
        assert_ne!(reply.status, 0, "an answer");
        assert!(
            !matches!(
                results.first(),
                Some(Err(ServingRefusal::ReceiveCapacity { .. }))
            ),
            "{results:?}"
        );
        drop(results);
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

// ---- the grant queue (TF-P02-104) ---------------------------------------------------------------

/// The loop's reported results with their answers dropped.
type Reported = Vec<Result<(), ServingRefusal>>;

/// Serves `requests` connections with `limits` over real YuNet, the scene being the clients; the
/// scene's result, the loop's reported results and (requests, tokens, in flight) spent. Asserts
/// the account is back to the held load and nothing is in flight at the end.
fn queue_scene<R: Send + 'static>(
    limits: ReceiveLimits,
    requests: usize,
    scene: impl FnOnce(SocketAddr) -> R + Send + 'static,
) -> (R, Reported, (u32, u64, u32)) {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let mut hosted = Hosted::in_process();
    let outcome = {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &bytes, "yunet");
        let held = account.charged();
        let mut front = Front::new();
        let address = front.address();
        let scene = std::thread::spawn(move || scene(address));
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let results: Vec<_> = front
            .receive(&catalog, &mut routes, limits, requests)
            .into_iter()
            .map(|result| result.map(drop))
            .collect();
        drop(routes);
        let answered = scene.join().expect("the scene");
        let spent = front.spent();
        assert_eq!(spent.2, 0, "nothing in flight");
        assert_eq!((account.charged(), account.transient()), (held, 0));
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
        (answered, results, spent)
    };
    hosted.close();
    outcome
}

/// One body reader.
fn one_reader() -> ReceiveLimits {
    let mut limits = ReceiveLimits::for_tenants(1);
    limits.body_readers = 1;
    limits.readers_per_tenant = 1;
    limits
}

/// **Requests beyond the body readers wait in arrival order and are all served** (TF-P02-104).
///
/// One body reader. A slow upload holds it for 1.2 s; five requests arrive 100 ms apart behind
/// it. Asserted: none is refused, all six are `200`, and the five finish in the order they
/// arrived (strict FIFO), each one after the slow upload.
///
/// **Mutation.** Refuse at capacity as before (`503`): the five are not `200`. Grant out of order
/// (a stack, or the last first): the finishing order is not the arrival order.
#[test]
fn queued_requests_are_served_in_arrival_order() {
    let (answers, results, spent) = queue_scene(one_reader(), 6, |address| {
        let photo = image("tolstoy.jpg");
        let slow = detect(address, &photo, Duration::from_millis(1_200));
        std::thread::sleep(Duration::from_millis(200));
        let mut waiting = Vec::new();
        for _ in 0..5 {
            let started = Instant::now();
            waiting.push((started, detect(address, &photo, Duration::ZERO)));
            std::thread::sleep(Duration::from_millis(100));
        }
        let slow = slow.join().expect("the slow upload");
        let waiting: Vec<_> = waiting
            .into_iter()
            .map(|(started, client)| {
                let (reply, took) = client.join().expect("a waiting request");
                (reply, started + took)
            })
            .collect();
        (slow, waiting)
    });
    let (slow, waiting) = answers;
    assert_eq!(slow.0.status, 200, "{}", slow.0.text());
    for (reply, _) in &waiting {
        assert_eq!(reply.status, 200, "{}", reply.text());
    }
    let finished: Vec<Instant> = waiting.iter().map(|(_, at)| *at).collect();
    assert!(
        finished.windows(2).all(|pair| pair[0] <= pair[1]),
        "served out of arrival order"
    );
    assert!(slow.1 >= Duration::from_millis(1_200));
    assert_eq!(results.len(), 6);
    assert_eq!(spent, (6, 0, 0));
}

/// **A hostile load meets every bound and every correct refusal** (TF-P02-104).
///
/// Two body readers and a queue of six. Two slow uploads hold the readers; six requests fill the
/// queue; then, while it is full: four more requests (`503` with `Retry-After`, at once, nothing
/// spent), a request with a wrong credential (refused `401` or `403` at once, never queued) and
/// six silent connections (`408` at their head deadline, holding only head readers). Asserted:
/// the process's thread peak stays within the readers' and queue's bounds plus the clients; the
/// eight real requests are all `200` and spent; nothing else is spent; the account balances.
///
/// **Mutations.** An unbounded queue: the four extra requests are not `503`. Queue before
/// authenticating: the wrong credential waits instead of being refused at once.
#[test]
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn a_hostile_load_meets_every_bound() {
    let mut limits = one_reader();
    limits.body_readers = 2;
    limits.readers_per_tenant = 2;
    limits.queue_max = 6;
    limits.queue_per_tenant = 6;
    let base = threads();
    let (answers, results, spent) = queue_scene(limits, 19, move |address| {
        let photo = image("tolstoy.jpg");
        let slow: Vec<_> = (0..2)
            .map(|_| detect(address, &photo, Duration::from_millis(1_500)))
            .collect();
        std::thread::sleep(Duration::from_millis(300));
        let queued: Vec<_> = (0..6)
            .map(|_| {
                let client = detect(address, &photo, Duration::ZERO);
                std::thread::sleep(Duration::from_millis(30));
                client
            })
            .collect();
        std::thread::sleep(Duration::from_millis(200));
        let silent: Vec<_> = (0..6).map(|_| silent(address)).collect();
        let overflow: Vec<_> = (0..4)
            .map(|_| {
                detect(address, &photo, Duration::ZERO)
                    .join()
                    .expect("overflow")
            })
            .collect();
        let body = form(&photo);
        let head = String::from_utf8(detect_head(body.len()))
            .expect("a head")
            .replace(SECRET, "not-the-secret")
            .into_bytes();
        let forged = upload(address, head, body, 1, Duration::ZERO)
            .join()
            .expect("the forged credential");
        let peak = threads();
        let slow: Vec<_> = slow.into_iter().map(|c| c.join().expect("slow")).collect();
        let queued: Vec<_> = queued
            .into_iter()
            .map(|c| c.join().expect("queued"))
            .collect();
        let silent: Vec<_> = silent
            .into_iter()
            .map(|c| c.join().expect("silent"))
            .collect();
        (slow, queued, silent, overflow, forged, peak)
    });
    let (slow, queued, silent, overflow, forged, peak) = answers;
    println!(
        "hostile: threads {base} -> {peak}; overflow {:?}; forged {} after {:?}",
        overflow
            .iter()
            .map(|(r, t)| (r.status, *t))
            .collect::<Vec<_>>(),
        forged.0.status,
        forged.1
    );
    for (reply, _) in slow.iter().chain(queued.iter()) {
        assert_eq!(reply.status, 200, "{}", reply.text());
    }
    for (reply, took) in &overflow {
        assert_eq!(reply.status, 503, "{}", reply.text());
        assert!(reply.retry_after(), "{}", reply.text());
        assert!(*took < Duration::from_millis(500), "{took:?}");
    }
    assert!(matches!(forged.0.status, 401 | 403), "{}", forged.0.text());
    assert!(forged.1 < Duration::from_millis(500), "{:?}", forged.1);
    assert!(silent.iter().all(|(r, _)| r.status == 408), "{silent:?}");
    // 2 body readers + 6 waiting + the clients' own threads and the head readers of the silent
    // ones; far under the number of connections a hostile client could open.
    assert!(peak < base + 2 + 6 + 6 + 6 + 4 + 8 + 40, "{base} -> {peak}");
    assert_eq!(results.len(), 19);
    assert_eq!(spent, (8, 0, 0), "only the eight real requests are spent");
}

/// **A client that leaves while queued is not served and gives its place back** (TF-P02-104).
///
/// One body reader and a queue of one. A slow upload (3 s) holds the reader. A second client sends
/// its head and nothing else, takes the one queue place, and closes after 300 ms. The queued
/// reader notices at its next once-a-second probe and the loop removes it. A third request sent at
/// 2 s then takes the freed place (it would be `503` had the place stayed taken) and is served
/// after the slow upload. Asserted: the leaver's result is its own departure; two requests
/// are spent (the leaver was never admitted); the third is `200`.
///
/// **Mutation.** Never probe the peer, or keep the place of a gone waiter: the third request is
/// `503`, or the leaver is granted and admitted (three spent).
#[test]
fn a_client_that_leaves_the_queue_is_not_served_and_frees_its_place() {
    let mut limits = one_reader();
    limits.queue_max = 1;
    limits.queue_per_tenant = 1;
    let (answers, results, spent) = queue_scene(limits, 3, |address| {
        let photo = image("tolstoy.jpg");
        let slow = detect(address, &photo, Duration::from_millis(3_000));
        std::thread::sleep(Duration::from_millis(200));
        let body = form(&photo);
        {
            let mut leaver = TcpStream::connect(address).expect("connected");
            leaver.write_all(&detect_head(body.len())).expect("a head");
            std::thread::sleep(Duration::from_millis(300));
        }
        std::thread::sleep(Duration::from_millis(1_500));
        let third = detect(address, &photo, Duration::ZERO)
            .join()
            .expect("the third request");
        (slow.join().expect("the slow upload"), third)
    });
    let (slow, third) = answers;
    println!(
        "leaver: slow {}; third {} after {:?}",
        slow.0.status, third.0.status, third.1
    );
    assert_eq!(slow.0.status, 200, "{}", slow.0.text());
    assert_eq!(third.0.status, 200, "{}", third.0.text());
    assert!(
        third.1 > Duration::from_millis(500),
        "it waited: {:?}",
        third.1
    );
    let departed = results
        .iter()
        .filter(|result| {
            matches!(
                result,
                Err(ServingRefusal::ClientDeparted {
                    during: "while its request waited for a reader"
                })
            )
        })
        .count();
    assert_eq!(departed, 1, "{results:?}");
    assert_eq!(spent, (2, 0, 0), "the leaver was never admitted");
}

/// **The wait follows the text server's rule: refused at the stall limit where nothing is
/// released, kept past it while the readers drain** (TF-P02-104).
///
/// The limits are milliseconds (stall 400 ms, hard 6 s). One body reader.
///
/// First server: a slow upload (2 s) holds the reader and no release has been seen, so a request
/// queued behind it is refused `429` with `Retry-After` at about the stall limit, spending
/// nothing; the slow upload is `200`.
/// Second server: three quick requests first release the reader three times, then the same slow
/// upload holds it and a queued request is kept past the stall limit and served `200` when the
/// reader frees.
///
/// **Mutations.** No deadline: the first request waits 2 s and is `200`. A deadline that ignores
/// the drain: the second request is refused at the stall limit too.
#[test]
fn the_wait_ends_at_the_stall_limit_unless_the_readers_drain() {
    let mut limits = one_reader();
    limits.queue_stall = Duration::from_millis(400);
    limits.queue_hard = Duration::from_secs(6);
    let (answers, results, spent) = queue_scene(limits, 2, |address| {
        let photo = image("tolstoy.jpg");
        let slow = detect(address, &photo, Duration::from_millis(2_000));
        std::thread::sleep(Duration::from_millis(200));
        let refused = detect(address, &photo, Duration::ZERO)
            .join()
            .expect("the refused request");
        (slow.join().expect("the slow upload"), refused)
    });
    let (slow, refused) = answers;
    println!(
        "stalled: slow {}; refused {} after {:?}",
        slow.0.status, refused.0.status, refused.1
    );
    assert_eq!(slow.0.status, 200, "{}", slow.0.text());
    assert_eq!(refused.0.status, 429, "{}", refused.0.text());
    assert!(refused.0.retry_after(), "{}", refused.0.text());
    assert!(
        refused.1 >= Duration::from_millis(400) && refused.1 < Duration::from_millis(1_200),
        "{:?}",
        refused.1
    );
    assert!(
        results.iter().any(|result| matches!(
            result,
            Err(ServingRefusal::GraphQueueDrainBound {
                expected_secs: None,
                ..
            })
        )),
        "{results:?}"
    );
    assert_eq!(spent, (1, 0, 0), "the refusal spent nothing");

    let (answers, _results, spent) = queue_scene(limits, 5, |address| {
        let photo = image("tolstoy.jpg");
        for _ in 0..3 {
            let (reply, _) = detect(address, &photo, Duration::ZERO)
                .join()
                .expect("a quick request");
            assert_eq!(reply.status, 200, "{}", reply.text());
        }
        let slow = detect(address, &photo, Duration::from_millis(2_000));
        std::thread::sleep(Duration::from_millis(200));
        let kept = detect(address, &photo, Duration::ZERO)
            .join()
            .expect("the kept request");
        (slow.join().expect("the slow upload"), kept)
    });
    let (slow, kept) = answers;
    println!(
        "draining: slow {}; kept {} after {:?}",
        slow.0.status, kept.0.status, kept.1
    );
    assert_eq!(slow.0.status, 200, "{}", slow.0.text());
    assert_eq!(kept.0.status, 200, "{}", kept.0.text());
    assert!(kept.1 > Duration::from_millis(1_000), "{:?}", kept.1);
    assert_eq!(spent, (5, 0, 0));
}
