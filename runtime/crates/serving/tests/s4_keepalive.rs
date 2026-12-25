// =============================================================================
// File: s4_keepalive.rs
// Description: Keep-alive on the receiving graph server (TF-P02-080, owner decision 2026-10-13):
//              several requests on one connection, the idle timeout, the idle caps and eviction,
//              the per-request authentication, Connection: close, a malformed second request, the
//              request bound, shutdown with idle connections, an idle flood beside a fresh client,
//              pipelining, the head deadline from the idle wake, and the head pool on a wake.
// Example: cargo test -p tenta-serving --features fixture --test s4_keepalive
// =============================================================================

//! The server under test is `HttpServer::serve_receiving` with `ReceiveLimits::keep_alive` set,
//! over the one `ServingEntry` and the typed YuNet `ServedGraph` (design K1-K11,
//! `evidence/TF-P02-080/keepalive-20261013/README.md`). The test thread is the serving loop;
//! clients are threads speaking raw HTTP/1.1 over `127.0.0.1` and reading each answer by its
//! `Content-Length`, so a kept connection is observable.

use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tenta_core_types::{ContentHash, SecureTimestamp, SecurityContextId, TenantId};
use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};
use tenta_security::{RecordingAudit, Scope, ScopeSet, SubjectId};
use tenta_serving::auth::{
    AuthenticationGate, CredentialVerifier, PresentedCredential, VerifiedIdentity,
};
use tenta_serving::entry::{ServingEntry, ServingOutcome};
use tenta_serving::error::{ServingRefusal, ServingResult};
use tenta_serving::fixture::{
    AUTHORIZATION_HORIZON_SECONDS, CREDENTIAL_EXPIRY_SECONDS, SECRET, clock, configuration,
    digest as fixture_digest, tenant,
};
use tenta_serving::graph::{GraphSession, ServedGraph};
use tenta_serving::graph_charges::GraphCharges;
use tenta_serving::http::HttpLimits;
use tenta_serving::keepalive::KeepAliveLimits;
use tenta_serving::ports::{
    GraphPinnedVersions, InstalledPorts, ModelCatalog, ModelVersions, ResolvedModel,
};
use tenta_serving::quota::{TenantGovernor, TenantQuota};
use tenta_serving::receive::ReceiveLimits;
use tenta_serving::server::{GraphRoutes, HttpServer};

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
/// A second tenant's credential (tenant 8), which owns no model on this server.
const OTHER: &str = "another-tenants-bearer-material";
const OTHER_TENANT: u64 = 8;

// ---- fixtures -----------------------------------------------------------------------------------

fn image(name: &str) -> Vec<u8> {
    std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../tensor-processors/tests/fixtures/images")
            .join(name),
    )
    .expect("a fixture image")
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

/// The fixture tenant's credential ([`SECRET`], tenant 7) and a second tenant's ([`OTHER`]).
#[derive(Debug)]
struct TwoTenants;

impl CredentialVerifier for TwoTenants {
    fn verify(&self, presented: &PresentedCredential) -> Option<VerifiedIdentity> {
        let (context, tenant) = match presented.material() {
            m if m == SECRET => (
                tenta_serving::fixture::CONTEXT,
                tenta_serving::fixture::TENANT,
            ),
            m if m == OTHER => (12, OTHER_TENANT),
            _ => return None,
        };
        Some(VerifiedIdentity {
            context: SecurityContextId::new(context).ok()?,
            tenant: TenantId::new(tenant).ok()?,
            subject: SubjectId::new("keepalive-subject").ok()?,
            scopes: ScopeSet::of(&[
                Scope::Inference,
                Scope::ModelRead,
                Scope::CacheRead,
                Scope::CacheWrite,
                Scope::AdapterRead,
            ]),
            expires_at: SecureTimestamp::from_seconds(CREDENTIAL_EXPIRY_SECONDS),
        })
    }
}

fn served<'t, 's>(
    hosted: &'t Hosted,
    loan: &'s tenta_device::plugin::SourceOperationLoan<()>,
    account: &Arc<GraphCharges>,
    bytes: &[u8],
) -> ServedGraph<'t, 's, ()> {
    let mut session: GraphSession<'t> = hosted.session(Arc::clone(account));
    let graph = {
        let source = loan.current().expect("the original operation");
        session
            .load_onnx(&source, bytes, Vec::new(), 1, 1)
            .unwrap_or_else(|f| panic!("yunet: {:?}", f.cause))
    };
    ServedGraph::new(
        session,
        graph,
        loan,
        "yunet",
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

/// The one entry and the HTTP server in front of it; the quota admits sixteen in flight.
struct Front {
    entry: ServingEntry,
    audit: RecordingAudit,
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
            audit: RecordingAudit::new(),
            server: HttpServer::bound("127.0.0.1:0", HttpLimits::strict()).expect("bound"),
        }
    }

    fn address(&self) -> SocketAddr {
        self.server.address().expect("an address")
    }

    /// Serves `requests` requests, this thread being the loop; every result in order.
    fn receive(
        &mut self,
        catalog: &dyn ModelCatalog,
        routes: &mut GraphRoutes<'_>,
        limits: ReceiveLimits,
        requests: usize,
    ) -> Vec<ServingResult<ServingOutcome>> {
        let verifier = TwoTenants;
        let ports = InstalledPorts {
            verifier: Some(&verifier),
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

    /// (requests counted in the window, tokens counted, requests in flight) of the fixture tenant.
    fn spent(&self) -> (u32, u64, u32) {
        let governor = self.entry.governor();
        (
            governor.requests_in_window(tenant()),
            governor.tokens_in_window(tenant()),
            governor.in_flight(tenant()),
        )
    }
}

/// Keep-alive with `idle` and the given caps; one request bound per connection of `per_connection`.
fn keeping(
    idle: Duration,
    global: usize,
    per_tenant: usize,
    per_connection: usize,
) -> ReceiveLimits {
    ReceiveLimits::for_tenants(2).keeping_alive(KeepAliveLimits {
        idle,
        idle_connections: global,
        idle_per_tenant: per_tenant,
        requests_per_connection: per_connection,
    })
}

/// The design's figures (K3, K4, K6) with a deployment of two tenants.
fn production() -> ReceiveLimits {
    ReceiveLimits::for_tenants(2).keeping_alive(KeepAliveLimits::for_tenants(2))
}

// ---- the client ---------------------------------------------------------------------------------

const BOUNDARY: &str = "tentaforge-keepalive-boundary-5d1e";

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

/// One detection request presenting `bearer`; `close` adds `Connection: close`.
fn detect(bearer: &str, file: &[u8], close: bool) -> Vec<u8> {
    let body = form(file);
    let mut bytes = format!(
        "POST /v1/vision/detect HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer {bearer}\r\n\
         Content-Type: multipart/form-data; boundary={BOUNDARY}\r\nContent-Length: {}\r\n{}\r\n",
        body.len(),
        if close { "Connection: close\r\n" } else { "" }
    )
    .into_bytes();
    bytes.extend_from_slice(&body);
    bytes
}

#[derive(Debug)]
struct Answer {
    status: u16,
    head: String,
    body: Vec<u8>,
}

impl Answer {
    fn keeps(&self) -> bool {
        self.head.contains("\r\nConnection: keep-alive\r\n")
    }

    fn closes(&self) -> bool {
        self.head.contains("\r\nConnection: close\r\n")
    }

    /// The server's request number in a detection answer.
    fn request(&self) -> Option<u64> {
        let text = String::from_utf8_lossy(&self.body);
        let at = text.find("\"request\":")? + 10;
        text.get(at..)?
            .split(|c: char| !c.is_ascii_digit())
            .next()?
            .parse()
            .ok()
    }
}

/// One client connection, reading each answer by its `Content-Length`.
struct Conn {
    stream: TcpStream,
    pending: Vec<u8>,
}

impl Conn {
    fn open(address: SocketAddr) -> Self {
        let stream = TcpStream::connect(address).expect("connected");
        stream.set_nodelay(true).expect("no delay");
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .expect("a read timeout");
        Self {
            stream,
            pending: Vec::new(),
        }
    }

    fn send(&mut self, bytes: &[u8]) {
        let _sent = self.stream.write_all(bytes);
    }

    /// The next whole answer; `None` at end of stream or a reset before one.
    fn answer(&mut self) -> Option<Answer> {
        let mut chunk = [0_u8; 16 * 1024];
        let head_end = loop {
            if let Some(end) = self.pending.windows(4).position(|w| w == b"\r\n\r\n") {
                break end + 4;
            }
            match self.stream.read(&mut chunk) {
                Ok(0) | Err(_) => return None,
                Ok(n) => self.pending.extend_from_slice(&chunk[..n]),
            }
        };
        let head = String::from_utf8_lossy(&self.pending[..head_end]).into_owned();
        let status = head.get(9..12).and_then(|s| s.parse().ok()).unwrap_or(0);
        let length: usize = head
            .split("\r\n")
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse().ok())?
            })
            .unwrap_or(0);
        while self.pending.len() < head_end + length {
            match self.stream.read(&mut chunk) {
                Ok(0) | Err(_) => return None,
                Ok(n) => self.pending.extend_from_slice(&chunk[..n]),
            }
        }
        let body = self.pending[head_end..head_end + length].to_vec();
        self.pending.drain(..head_end + length);
        Some(Answer { status, head, body })
    }

    /// Whether an answer byte is waiting.
    fn readable(&mut self) -> bool {
        let _short = self.stream.set_read_timeout(Some(Duration::from_millis(1)));
        let mut byte = [0_u8; 1];
        let readable =
            !self.pending.is_empty() || matches!(self.stream.peek(&mut byte), Ok(n) if n > 0);
        let _restored = self.stream.set_read_timeout(Some(Duration::from_secs(60)));
        readable
    }

    /// Whether the connection is open and the server has sent nothing on it.
    fn silent(&mut self) -> bool {
        !self.readable() && self.ended_within(Duration::from_millis(1)).is_none()
    }

    /// One request, its answer.
    fn ask(&mut self, bytes: &[u8]) -> Option<Answer> {
        self.send(bytes);
        self.answer()
    }

    /// Waits up to `within` for the server to end the connection; the time it took.
    fn ended_within(&mut self, within: Duration) -> Option<Duration> {
        let started = Instant::now();
        self.stream
            .set_read_timeout(Some(within))
            .expect("a read timeout");
        let mut byte = [0_u8; 1];
        let ended = match self.stream.read(&mut byte) {
            Ok(0) => true,
            Ok(_) => false,
            Err(error) => !matches!(
                error.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
            ),
        };
        let _restored = self.stream.set_read_timeout(Some(Duration::from_secs(60)));
        ended.then(|| started.elapsed())
    }
}

/// Runs `scene` on a client thread against a server serving `requests` requests under `limits`;
/// (the scene's result, how many results the server reported, how long it ran, what the fixture
/// tenant spent). Checks that the graph account is back to the held load: nothing of a request
/// outlives it, and an idle connection holds no charge.
fn scene<T: Send + 'static>(
    limits: ReceiveLimits,
    requests: usize,
    scene: impl FnOnce(SocketAddr) -> T + Send + 'static,
) -> (T, usize, Duration, (u32, u64, u32)) {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let mut hosted = Hosted::in_process();
    let outcome = {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &bytes);
        let held = account.charged();
        let mut front = Front::new();
        let address = front.address();
        // A client that panics would leave the server waiting for its budget: the panic is
        // caught, the budget filled with refused connections, and the panic resumed below.
        let client = std::thread::spawn(move || {
            let seen = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| scene(address)));
            if seen.is_err() {
                for _ in 0..requests {
                    if let Ok(mut filler) = TcpStream::connect(address) {
                        let _ = filler.write_all(b"BAD\r\n\r\n");
                    }
                }
            }
            seen
        });
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let started = Instant::now();
        let results = front.receive(&catalog, &mut routes, limits, requests);
        let ran = started.elapsed();
        drop(routes);
        let seen = match client.join().expect("the client thread") {
            Ok(seen) => seen,
            Err(panic) => std::panic::resume_unwind(panic),
        };
        let count = results.len();
        println!(
            "server: {count} results in {ran:?}: {:?}",
            results
                .iter()
                .map(|r| r.as_ref().map(|_| ()).map_err(ToString::to_string))
                .collect::<Vec<_>>()
        );
        // The answers' own funding goes with them.
        drop(results);
        let spent = front.spent();
        assert_eq!(
            (account.charged(), account.transient()),
            (held, 0),
            "nothing of a request outlives it; an idle connection holds no charge"
        );
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
        (seen, count, ran, spent)
    };
    hosted.close();
    outcome
}

// ---- controls -----------------------------------------------------------------------------------

/// **Three requests on one connection, in both hosting modes** (K1, K5, K8): each is answered
/// `200` with its own request number, the first two `Connection: keep-alive`, the third — the
/// server's last — `Connection: close`, after which the connection ends; three are spent and none
/// stays in flight. A fresh connection and its reader thread serve all three.
///
/// **Mutation.** Answer every request `Connection: close` (no keep-alive): the second request
/// finds the connection closed.
#[test]
fn three_requests_are_served_on_one_connection_in_both_modes() {
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(hosted, &loan, &account, &bytes);
        let held = account.charged();
        let mut front = Front::new();
        let address = front.address();
        let client = std::thread::spawn(move || {
            let photo = image("tolstoy.jpg");
            let mut conn = Conn::open(address);
            let answers: Vec<_> = (0..3)
                .map(|_| conn.ask(&detect(SECRET, &photo, false)))
                .collect();
            let ended = conn.ended_within(Duration::from_secs(2));
            (answers, ended)
        });
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let results = front.receive(&catalog, &mut routes, production(), 3);
        drop(routes);
        let (answers, ended) = client.join().expect("the client");
        let answers: Vec<Answer> = answers.into_iter().map(|a| a.expect("an answer")).collect();
        println!(
            "{mode}: {:?}",
            answers
                .iter()
                .map(|a| (a.status, a.keeps(), a.request()))
                .collect::<Vec<_>>()
        );
        assert!(
            answers.iter().all(|a| a.status == 200),
            "{mode}: {answers:?}"
        );
        assert!(answers[0].keeps() && answers[1].keeps(), "{mode}");
        assert!(
            answers[2].closes(),
            "{mode}: the server's last request closes"
        );
        let numbers: Vec<_> = answers.iter().map(Answer::request).collect();
        assert!(
            numbers[0] < numbers[1] && numbers[1] < numbers[2],
            "{mode}: {numbers:?}"
        );
        assert!(
            ended.is_some(),
            "{mode}: the connection ends after the last"
        );
        assert_eq!(results.len(), 3, "{mode}");
        assert!(results.iter().all(Result::is_ok), "{mode}");
        drop(results);
        assert_eq!(
            front.spent(),
            (3, 0, 0),
            "{mode}: three spent, none in flight"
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

/// **An idle connection is closed at its idle timeout** (K3), with no answer; the next request on
/// a new connection is served. The time is taken from before the request, so a busy machine only adds to it.
///
/// **Mutation.** No idle timeout (a wait without bound): the connection does not end.
#[test]
fn an_idle_connection_is_closed_at_its_timeout() {
    let ((first, ended, second), results, _, spent) = scene(
        keeping(Duration::from_millis(400), 32, 8, 1_000),
        2,
        |address| {
            let photo = image("tolstoy.jpg");
            let mut conn = Conn::open(address);
            let asked = Instant::now();
            let first = conn.ask(&detect(SECRET, &photo, false));
            let ended = { conn.ended_within(Duration::from_secs(20)) }.map(|_| asked.elapsed());
            let second = Conn::open(address).ask(&detect(SECRET, &photo, true));
            (first, ended, second)
        },
    );
    let first = first.expect("the first answer");
    println!("idle timeout: closed after {ended:?}");
    assert!(first.status == 200 && first.keeps(), "{first:?}");
    let ended = ended.expect("closed by the idle timeout");
    assert!(ended >= Duration::from_millis(400), "{ended:?}");
    assert_eq!(second.expect("the second").status, 200);
    assert_eq!(results, 2);
    assert_eq!(spent, (2, 0, 0));
}

/// **At the idle cap the oldest idle connection is evicted** (K4): three connections each served
/// once under a cap of two; the first is closed when the third parks, and the other two each
/// serve a second request on their kept connection.
///
/// **Mutation.** Evict the newest instead: the third connection is closed and its second request
/// fails.
#[test]
fn the_idle_cap_evicts_the_oldest_idle_connection() {
    let ((evicted, second, third), results, _, spent) = scene(
        keeping(Duration::from_secs(10), 2, 2, 1_000),
        5,
        |address| {
            let photo = image("tolstoy.jpg");
            let mut conns: Vec<Conn> = (0..3).map(|_| Conn::open(address)).collect();
            for conn in &mut conns {
                let answer = conn.ask(&detect(SECRET, &photo, false)).expect("an answer");
                assert!(answer.keeps(), "{answer:?}");
            }
            let evicted = conns[0].ended_within(Duration::from_secs(2));
            let second = conns[1].ask(&detect(SECRET, &photo, false));
            let third = conns[2].ask(&detect(SECRET, &photo, false));
            (evicted, second, third)
        },
    );
    println!("idle cap: first evicted after {evicted:?}");
    assert!(evicted.is_some(), "the oldest idle connection is evicted");
    assert_eq!(second.expect("the second connection's next").status, 200);
    let third = third.expect("the third connection's next");
    assert_eq!(third.status, 200);
    assert!(third.closes(), "the server's last request");
    assert_eq!(results, 5);
    assert_eq!(spent, (5, 0, 0));
}

/// **The per-tenant idle cap evicts that tenant's oldest only** (K4): a cap of one per tenant and
/// four in all. Tenant 7's first connection idles, tenant 8's idles (its request is the
/// undisclosing `400` after the whole body — a clean refusal keeps the connection), then tenant
/// 7's second: tenant 7's first is evicted, tenant 8's is not and serves another request.
///
/// **Mutation.** Count the tenant cap over every tenant: tenant 8's connection is evicted.
#[test]
fn the_per_tenant_idle_cap_evicts_only_that_tenants_oldest() {
    let ((a1_evicted, b1_next, a2_next), results, _, spent) = scene(
        keeping(Duration::from_secs(10), 4, 1, 1_000),
        5,
        |address| {
            let photo = image("tolstoy.jpg");
            let mut a1 = Conn::open(address);
            let first = a1.ask(&detect(SECRET, &photo, false)).expect("a1");
            assert!(first.status == 200 && first.keeps(), "{first:?}");
            let mut b1 = Conn::open(address);
            let other = b1.ask(&detect(OTHER, &photo, false)).expect("b1");
            assert!(other.status == 400 && other.keeps(), "{other:?}");
            let mut a2 = Conn::open(address);
            let second = a2.ask(&detect(SECRET, &photo, false)).expect("a2");
            assert!(second.keeps(), "{second:?}");
            let a1_evicted = a1.ended_within(Duration::from_secs(2));
            let b1_next = b1.ask(&detect(OTHER, &photo, false));
            let a2_next = a2.ask(&detect(SECRET, &photo, false));
            (a1_evicted, b1_next, a2_next)
        },
    );
    assert!(
        a1_evicted.is_some(),
        "tenant 7's oldest idle connection is evicted"
    );
    let b1_next = b1_next.expect("tenant 8's connection is still open");
    assert_eq!(b1_next.status, 400, "{b1_next:?}");
    assert_eq!(a2_next.expect("tenant 7's newer connection").status, 200);
    assert_eq!(results, 5);
    assert_eq!(spent, (3, 0, 0), "tenant 7's three");
}

/// **Every request is authenticated on its own** (K5): on one connection a request with an
/// unknown credential after a served one is refused `401` before its body and the connection
/// closes; on another, a second tenant's credential after the first tenant's is that tenant's
/// request — refused as the model is not its own — and the connection stays.
///
/// **Mutation.** Carry the first request's turn (its tenant, its completed body) into the next:
/// the `401` keeps the connection and the server reads the refused body as a request.
#[test]
fn every_request_on_a_kept_connection_is_authenticated_on_its_own() {
    let ((revoked, revoked_end, other), results, _, spent) = scene(production(), 4, |address| {
        let photo = image("tolstoy.jpg");
        let mut one = Conn::open(address);
        assert_eq!(
            one.ask(&detect(SECRET, &photo, false))
                .expect("served")
                .status,
            200
        );
        let revoked = one.ask(&detect("no-such-bearer", &photo, false));
        let revoked_end = one.ended_within(Duration::from_secs(3));
        let mut two = Conn::open(address);
        assert_eq!(
            two.ask(&detect(SECRET, &photo, false))
                .expect("served")
                .status,
            200
        );
        let other = two.ask(&detect(OTHER, &photo, false));
        (revoked, revoked_end, other)
    });
    let revoked = revoked.expect("the refusal");
    println!(
        "unknown credential on a kept connection: {}",
        revoked.status
    );
    assert_eq!(revoked.status, 401, "{revoked:?}");
    assert!(revoked.closes(), "a refusal before the body closes");
    assert!(revoked_end.is_some(), "and the connection ends");
    let other = other.expect("the other tenant's answer");
    assert_eq!(
        other.status, 400,
        "another tenant's request, refused as such"
    );
    assert!(other.closes(), "the server's last request closes");
    assert_eq!(results, 4);
    assert_eq!(spent, (2, 0, 0), "tenant 7's two");
}

/// **`Connection: close` is honoured** (K1): the answer says close and the connection ends at
/// once, although the server would serve more.
///
/// **Mutation.** Ignore the client's `close`: the answer says keep-alive.
#[test]
fn connection_close_is_honoured() {
    let ((answer, ended, after), results, _, _) = scene(production(), 2, |address| {
        let photo = image("tolstoy.jpg");
        let mut conn = Conn::open(address);
        let answer = conn.ask(&detect(SECRET, &photo, true));
        let ended = conn.ended_within(Duration::from_secs(2));
        let after = Conn::open(address).ask(&detect(SECRET, &photo, true));
        (answer, ended, after)
    });
    let answer = answer.expect("an answer");
    assert_eq!(answer.status, 200);
    assert!(answer.closes(), "{answer:?}");
    assert!(ended.is_some(), "closed before the idle timeout");
    assert_eq!(after.expect("the next connection").status, 200);
    assert_eq!(results, 2);
}

/// **A malformed second request is refused and closes** (K1): `400` and the end of the stream.
#[test]
fn a_malformed_second_request_closes_the_connection() {
    let ((malformed, ended), results, _, _) = scene(production(), 2, |address| {
        let photo = image("tolstoy.jpg");
        let mut conn = Conn::open(address);
        assert!(
            conn.ask(&detect(SECRET, &photo, false))
                .expect("served")
                .keeps()
        );
        let malformed = conn.ask(b"NONSENSE\r\n\r\n");
        (malformed, conn.ended_within(Duration::from_secs(2)))
    });
    let malformed = malformed.expect("a refusal");
    assert_eq!(malformed.status, 400, "{malformed:?}");
    assert!(malformed.closes());
    assert!(ended.is_some());
    assert_eq!(results, 2);
}

/// **A connection carries at most `requests_per_connection` requests** (K6): with a bound of
/// two the second answer says close and the connection ends, though the server serves more.
///
/// **Mutation.** An off-by-one bound (`served < bound`): the second answer keeps the connection.
#[test]
fn the_request_bound_closes_a_connection() {
    let ((answers, ended), results, _, _) =
        scene(keeping(Duration::from_secs(5), 32, 8, 2), 3, |address| {
            let photo = image("tolstoy.jpg");
            let mut conn = Conn::open(address);
            let answers: Vec<_> = (0..2)
                .map(|_| conn.ask(&detect(SECRET, &photo, false)).expect("an answer"))
                .collect();
            let ended = conn.ended_within(Duration::from_secs(2));
            assert_eq!(
                Conn::open(address)
                    .ask(&detect(SECRET, &photo, true))
                    .expect("the last")
                    .status,
                200
            );
            (answers, ended)
        });
    assert!(answers[0].keeps(), "{:?}", answers[0]);
    assert!(answers[1].closes(), "the bound closes: {:?}", answers[1]);
    assert!(ended.is_some());
    assert_eq!(results, 3);
}

/// **When the server stops, its idle connections close at once** (K8): a connection idles under
/// a minute's timeout; the server's last request, on another connection, spends the budget,
/// the idle connection ends long before its own timeout and `serve_receiving` returns.
///
/// **Mutation.** Leave idle connections to their timeout when the budget is spent: the idle
/// connection ends only after a minute, and so does the server.
#[test]
fn a_stopping_server_closes_its_idle_connections() {
    let ((idle_end, last), results, ran, _) = scene(
        keeping(Duration::from_secs(60), 32, 8, 1_000),
        2,
        |address| {
            let photo = image("tolstoy.jpg");
            let mut idle = Conn::open(address);
            assert!(
                idle.ask(&detect(SECRET, &photo, false))
                    .expect("served")
                    .keeps()
            );
            let last = Conn::open(address).ask(&detect(SECRET, &photo, false));
            (idle.ended_within(Duration::from_secs(15)), last)
        },
    );
    let last = last.expect("the last answer");
    assert!(last.closes(), "the budget's last request closes");
    let idle_end = idle_end.expect("the idle connection ends");
    println!(
        "shutdown: idle connection ended {idle_end:?} after the last answer; server ran {ran:?}"
    );
    assert!(ran < Duration::from_secs(60), "{ran:?}");
    assert_eq!(results, 2);
}

/// **A flood of idle connections cannot block a fresh client** (K2, K4): forty connections of the
/// second tenant each make a request (refused `400` after the whole body, so kept) and idle, with
/// every cap at 32. The eight oldest are evicted; the thirty-two left idle hold no head or body
/// reader (eight of each exist), so a fresh request is answered while every one of them is still
/// open, and the newest of them is served again behind it. The order says it, not a clock: a
/// request that waited for an idle connection is answered only once that one has ended.
///
/// **Mutation.** Keep the reader while idle: the ninth idle connection exhausts the body readers
/// and the fresh request is `503`.
#[test]
fn an_idle_flood_does_not_block_a_fresh_client() {
    const FLOOD: usize = 40;
    const KEPT: usize = 32;
    let ((fresh, evicted, open, again), results, _, _) = scene(
        keeping(Duration::from_secs(60), KEPT, KEPT, 1_000),
        2 + FLOOD,
        |address| {
            let photo = image("tolstoy.jpg");
            // Each connection opens, is answered and idles before the next opens: an open,
            // silent connection would hold a head reader, which is the S4d2 control, not this one.
            let mut flood: Vec<Conn> = Vec::with_capacity(FLOOD);
            for _ in 0..FLOOD {
                let mut conn = Conn::open(address);
                let answer = conn.ask(&detect(OTHER, &photo, false)).expect("an answer");
                assert!(answer.status == 400 && answer.keeps(), "{answer:?}");
                flood.push(conn);
            }
            let mut kept = flood.split_off(FLOOD - KEPT);
            let evicted = { flood.iter_mut() }
                .filter_map(|conn| conn.ended_within(Duration::from_secs(20)))
                .count();
            let fresh = Conn::open(address)
                .ask(&detect(SECRET, &photo, true))
                .expect("the fresh request");
            let open = kept
                .iter_mut()
                .map(Conn::silent)
                .filter(|silent| *silent)
                .count();
            let newest = kept.last_mut().expect("an idle connection");
            let again = newest.ask(&detect(OTHER, &photo, false));
            (fresh, evicted, open, again.expect("a second answer"))
        },
    );
    println!("idle flood: {evicted} evicted, {open} idle at the fresh answer");
    assert_eq!(evicted, FLOOD - KEPT, "the global cap evicts the oldest");
    assert_eq!(
        fresh.status, 200,
        "a fresh client is served beside {KEPT} idle connections"
    );
    assert_eq!(open, KEPT, "the fresh answer waited for no idle connection");
    assert_eq!(again.status, 400, "and an idle one is served behind it");
    assert_eq!(results, 2 + FLOOD);
}

/// **Pipelined requests are served in order** (K7): three requests written at once, the second
/// with `Connection: close`. The first two are answered in order, the second says close and the
/// connection ends; the third is not served. A later connection is.
///
/// **Mutation.** Drop the bytes a request's reader read past its end: the second request is lost
/// and its answer never comes.
#[test]
fn pipelined_requests_are_served_in_order_until_a_close() {
    let ((first, second, ended, later), results, _, spent) = scene(production(), 3, |address| {
        let photo = image("tolstoy.jpg");
        let mut conn = Conn::open(address);
        let mut burst = detect(SECRET, &photo, false);
        burst.extend_from_slice(&detect(SECRET, &photo, true));
        burst.extend_from_slice(&detect(SECRET, &photo, false));
        conn.send(&burst);
        let first = conn.answer();
        let second = conn.answer();
        let ended = conn.ended_within(Duration::from_secs(3));
        let later = Conn::open(address).ask(&detect(SECRET, &photo, true));
        (first, second, ended, later)
    });
    let (first, second) = (first.expect("first"), second.expect("second"));
    assert_eq!((first.status, second.status), (200, 200));
    assert!(first.keeps() && second.closes());
    assert!(first.request() < second.request(), "in order");
    assert!(ended.is_some(), "the third is not served");
    assert_eq!(later.expect("a later connection").status, 200);
    assert_eq!(results, 3);
    assert_eq!(spent, (3, 0, 0));
}

/// **A kept connection's head deadline counts from its wake** (K5): a request sent 2.5 s after
/// the previous answer — past two seconds from that connection's accept — is served, and a head
/// trickled for three seconds after a wake is refused `408` while it still trickles.
///
/// **Mutation.** Count the head deadline from the accept: the late request is `408`.
#[test]
fn a_kept_connections_head_deadline_counts_from_its_wake() {
    const TRICKLED: usize = 30;
    let ((late, trickled, sent), results, _, _) = scene(production(), 3, |address| {
        let photo = image("tolstoy.jpg");
        let mut conn = Conn::open(address);
        assert!(
            conn.ask(&detect(SECRET, &photo, false))
                .expect("served")
                .keeps()
        );
        std::thread::sleep(Duration::from_millis(2_500));
        let late = conn.ask(&detect(SECRET, &photo, false));
        let request = detect(SECRET, &photo, false);
        let mut sent = 0;
        for byte in request.iter().take(TRICKLED) {
            if conn.readable() {
                break;
            }
            conn.send(std::slice::from_ref(byte));
            sent += 1;
            std::thread::sleep(Duration::from_millis(100));
        }
        let trickled = conn.answer();
        (late, trickled, sent)
    });
    assert_eq!(late.expect("the late request").status, 200);
    let trickled = trickled.expect("the trickled head's refusal");
    println!("trickled head: {} after {sent} bytes", trickled.status);
    assert_eq!(trickled.status, 408, "{trickled:?}");
    assert!(trickled.closes());
    assert!(sent < TRICKLED, "refused only once the head had stopped");
    assert_eq!(results, 3);
}

/// **A woken connection takes a head reader like a fresh one** (K2, B2): with all eight head
/// readers held by silent connections, a kept connection's next request is `503` with
/// `Retry-After: 1` while every one of them is still silent, and the connection ends.
///
/// **Mutation.** Let a woken connection read without a head reader: its request is served.
#[test]
fn a_woken_connection_meets_the_head_pool() {
    let mut limits = production();
    limits.head_readers = 8;
    let ((busy, held), results, _, _) = scene(limits, 10, |address| {
        let photo = image("tolstoy.jpg");
        let mut kept = Conn::open(address);
        assert!(
            kept.ask(&detect(SECRET, &photo, false))
                .expect("served")
                .keeps()
        );
        let mut silent: Vec<Conn> = (0..8).map(|_| Conn::open(address)).collect();
        std::thread::sleep(Duration::from_millis(300));
        let busy = kept.ask(&detect(SECRET, &photo, false));
        let held = silent
            .iter_mut()
            .map(Conn::silent)
            .filter(|silent| *silent)
            .count();
        drop(silent);
        (busy, held)
    });
    let busy = busy.expect("the 503");
    println!(
        "woken without a head reader: {} beside {held} silent",
        busy.status
    );
    assert_eq!(busy.status, 503, "{busy:?}");
    assert!(busy.head.contains("Retry-After: 1\r\n"));
    assert_eq!(held, 8, "answered before a head reader came free");
    assert_eq!(results, 10);
}

/// **A second request framed two ways is refused and closes** (critic review of `e0f2a4de`, M1):
/// after a served request, a head with `Content-Length: 0` and `Content-Length: <n>` — which a
/// front reading the last length would frame differently — is `400`, and the connection ends
/// without its bytes being read as a further request.
///
/// **Mutation.** Take the first `Content-Length`: the head is read with an empty body and the
/// connection is kept.
#[test]
fn a_second_request_framed_two_ways_is_refused_and_closes() {
    let ((smuggled, ended), results, _, spent) = scene(production(), 2, |address| {
        let photo = image("tolstoy.jpg");
        let mut conn = Conn::open(address);
        assert!(
            conn.ask(&detect(SECRET, &photo, false))
                .expect("served")
                .keeps()
        );
        let inner = detect(SECRET, &photo, false);
        let mut twice = format!(
            "POST /v1/vision/detect HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer {SECRET}\r\n\
             Content-Type: multipart/form-data; boundary={BOUNDARY}\r\nContent-Length: 0\r\n\
             Content-Length: {}\r\n\r\n",
            inner.len()
        )
        .into_bytes();
        twice.extend_from_slice(&inner);
        let smuggled = conn.ask(&twice);
        (smuggled, conn.ended_within(Duration::from_secs(3)))
    });
    let smuggled = smuggled.expect("a refusal");
    assert_eq!(smuggled.status, 400, "{smuggled:?}");
    assert!(smuggled.closes());
    assert!(ended.is_some());
    assert_eq!(results, 2);
    assert_eq!(spent, (1, 0, 0), "only the first request is spent");
}

// ---- security review of `896cdcc0` ---------------------------------------------------------------

/// The control bytes a kept connection's head must not carry (RFC 9112 §2.2, §5.5; security
/// review M1), each as (name, a second request carrying it).
fn controlled_heads() -> Vec<(&'static str, Vec<u8>)> {
    let head = |line: &str| {
        format!(
            "POST /v1/vision/detect HTTP/1.1\r\nHost: t\r\nAuthorization: Bearer {SECRET}\r\n\
             {line}\r\nContent-Length: 0\r\n\r\n"
        )
        .into_bytes()
    };
    vec![
        (
            "bare CR before Content-Length",
            head("X-A: a\rContent-Length: 40"),
        ),
        (
            "bare CR before Transfer-Encoding",
            head("X-A: a\rTransfer-Encoding: chunked"),
        ),
        ("NUL", head("X-A: a\0b")),
        ("VT after a length", head("X-B: 5\u{0b}")),
        ("FF", head("X-A: a\u{0c}")),
        ("DEL", head("X-A: a\u{7f}")),
        (
            "NUL in the request line",
            b"POST /v1/vision/detect\0 HTTP/1.1\r\nHost: t\r\n\r\n".to_vec(),
        ),
    ]
}

/// **A head carrying a control byte is refused `400` and closes, on a kept connection of the
/// graph server** (security review M1): bare CR (before a `Content-Length` and before a
/// `Transfer-Encoding`), NUL, VT, FF, DEL in a header line and NUL in the request line, each the
/// second request of a kept connection. Nothing of them is spent.
///
/// **Mutation.** Accept control bytes inside a line: the head is read and the connection kept.
#[test]
fn control_bytes_in_a_kept_connections_head_are_refused_and_close() {
    let classes = controlled_heads().len();
    let (outcomes, results, _, spent) = scene(production(), 2 * classes, |address| {
        let photo = image("tolstoy.jpg");
        controlled_heads()
            .into_iter()
            .map(|(name, head)| {
                let mut conn = Conn::open(address);
                let first = conn.ask(&detect(SECRET, &photo, false)).expect("served");
                assert!(first.keeps(), "{name}: {first:?}");
                let refused = conn.ask(&head);
                (name, refused, conn.ended_within(Duration::from_secs(3)))
            })
            .collect::<Vec<_>>()
    });
    for (name, refused, ended) in outcomes {
        let refused = refused.unwrap_or_else(|| panic!("{name}: no answer"));
        assert_eq!(refused.status, 400, "{name}: {refused:?}");
        assert!(refused.closes(), "{name}");
        assert!(ended.is_some(), "{name}: the connection ends");
    }
    assert_eq!(results, 2 * classes);
    assert_eq!(spent, (classes as u32, 0, 0), "only the first requests ran");
}

/// **One empty line before a kept connection's next request is ignored** (RFC 9112 §2.2, review
/// L-c): `CR LF` then the request is served `200` on the same connection.
///
/// **Mutation.** Refuse the leading empty line: the second request is `400`.
#[test]
fn an_empty_line_before_the_next_request_is_ignored() {
    let ((second, third), results, _, _) = scene(production(), 2, |address| {
        let photo = image("tolstoy.jpg");
        let mut conn = Conn::open(address);
        assert!(
            conn.ask(&detect(SECRET, &photo, false))
                .expect("served")
                .keeps()
        );
        let mut late = b"\r\n".to_vec();
        late.extend_from_slice(&detect(SECRET, &photo, false));
        let second = conn.ask(&late);
        (second, conn.ended_within(Duration::from_secs(3)))
    });
    let second = second.expect("the second answer");
    assert_eq!(second.status, 200, "{second:?}");
    assert!(third.is_some(), "the budget's last request closes");
    assert_eq!(results, 2);
}

/// **A `401` after the body closes the connection** (review L-a): an unknown credential with a
/// body declared and a body sent — the refusal comes before the body, and a request smuggled in
/// that body is never served.
#[test]
fn an_unauthenticated_second_request_body_is_not_served() {
    let ((refused, smuggled), results, _, spent) = scene(production(), 3, |address| {
        let photo = image("tolstoy.jpg");
        let mut conn = Conn::open(address);
        assert!(
            conn.ask(&detect(SECRET, &photo, false))
                .expect("served")
                .keeps()
        );
        let inner = detect(SECRET, &photo, false);
        let body = form(&inner);
        let mut outer = format!(
            "POST /v1/vision/detect HTTP/1.1\r\nHost: t\r\nAuthorization: Bearer nobody\r\n\
             Content-Type: multipart/form-data; boundary={BOUNDARY}\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        outer.extend_from_slice(&body);
        let refused = conn.ask(&outer);
        let smuggled = conn.answer();
        let _fill = Conn::open(address).ask(&detect(SECRET, &photo, true));
        (refused, smuggled)
    });
    let refused = refused.expect("refusal");
    assert_eq!(refused.status, 401);
    assert!(refused.closes());
    assert!(smuggled.is_none(), "nothing smuggled is answered");
    assert_eq!(results, 3);
    assert_eq!(spent.0, 2, "only the two genuine requests ran");
}

/// **A refusal before the body on a kept connection closes it**: a request carried in the refused
/// body (`415`, the media type, with `Expect: 100-continue`) is never served.
#[test]
fn an_early_refusals_body_is_not_served_as_a_request() {
    let ((first, refused, smuggled, fresh), results, _, spent) =
        scene(production(), 3, |address| {
            let photo = image("tolstoy.jpg");
            let mut conn = Conn::open(address);
            let first = conn.ask(&detect(SECRET, &photo, false));
            let inner = detect(SECRET, &photo, false);
            let mut outer = format!(
                "POST /v1/vision/detect HTTP/1.1\r\nHost: t\r\nAuthorization: Bearer {SECRET}\r\n\
                 Content-Type: text/plain\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
                inner.len()
            )
            .into_bytes();
            outer.extend_from_slice(&inner);
            let refused = conn.ask(&outer);
            let smuggled = conn.answer();
            let fresh = Conn::open(address).ask(&detect(SECRET, &photo, true));
            (first, refused, smuggled, fresh)
        });
    let first = first.expect("first");
    assert!(first.status == 200 && first.keeps(), "{first:?}");
    let refused = refused.expect("refusal");
    assert_eq!(refused.status, 415);
    assert!(refused.closes());
    assert!(
        smuggled.is_none(),
        "smuggled request answered: {smuggled:?}"
    );
    assert_eq!(fresh.expect("fresh").status, 200);
    assert_eq!(results, 3);
    assert_eq!(spent.0, 2, "only the two genuine requests ran");
}

/// **Control bytes are refused when the head is read** (review M1; the critic's probe as an
/// assertion): a bare CR hiding a `Content-Length` or a `Transfer-Encoding`, NUL, and a VT after a
/// length.
#[test]
fn bare_cr_and_nul_in_header_values_are_refused() {
    use std::io::BufReader;
    use tenta_serving::http::HttpHead;
    for text in [
        "POST / HTTP/1.1\r\nX-A: a\rContent-Length: 40\r\n\r\n",
        "POST / HTTP/1.1\r\nX-A: a\rTransfer-Encoding: chunked\r\n\r\n",
        "POST / HTTP/1.1\r\nX-A: a\0b\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length: 5\u{0b}\r\n\r\n",
    ] {
        let read = HttpHead::read_from(&mut BufReader::new(text.as_bytes()), &HttpLimits::strict());
        assert!(
            matches!(
                read,
                Err(ServingRefusal::MalformedHeader { .. } | ServingRefusal::MalformedRequestLine)
            ),
            "{text:?}: {read:?}"
        );
    }
}

/// **The graph server stops without the connection that wakes its acceptor** (review L-b): a kept
/// request spends the budget while the acceptor waits in `accept`, and the wake is switched off;
/// the server still returns within a second of the last answer.
///
/// **Mutation.** No accept bound: the acceptor waits until a connection arrives and the server
/// does not return (the mutant run's time limit kills it).
// Linux only: the stop without a wake is the listener's `SO_RCVTIMEO` accept bound, which macOS's
// `accept` ignores (there the stop relies on the wake alone).
#[cfg(target_os = "linux")]
#[test]
fn the_graph_server_stops_without_its_wake() {
    let ((answers, last_at), _, ran, _) = scene(production().without_wake(), 2, |address| {
        let photo = image("tolstoy.jpg");
        let started = Instant::now();
        let mut conn = Conn::open(address);
        let answers: Vec<_> = (0..2)
            .map(|_| conn.ask(&detect(SECRET, &photo, false)).expect("an answer"))
            .collect();
        (answers, started.elapsed())
    });
    assert!(answers.iter().all(|a| a.status == 200));
    println!("stopped without a wake: last answer at {last_at:?}, server ran {ran:?}");
    assert!(
        ran < last_at + Duration::from_secs(1),
        "{ran:?} against {last_at:?}"
    );
}
