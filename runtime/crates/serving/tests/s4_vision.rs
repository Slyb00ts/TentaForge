// =============================================================================
// File: s4_vision.rs
// Description: TF-P02-080 S4d step 4: `/v1/vision/detect` over a real socket — real JPEG and PNG photographs uploaded as multipart forms, answered with JSON detections equal to the same pixels through `/v1/tensors` and the S4a processors, in both hosting modes; hostile uploads refused by rule before their pixels; contention refunded.
// Example: cargo test -p tenta-serving --features fixture --test s4_vision
// =============================================================================

// The deadline and socket-reset tests below are Unix-only, which leaves their helpers unused elsewhere.
#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

//! The server is the crate's own `HttpServer::accept_one` over the one `ServingEntry` and the
//! typed `ServedGraph` port, the composition the binary uses. The photographs are the committed
//! `image-decode` v1 fixtures (`tensor-processors/tests/fixtures/images`, public domain, see their
//! `MANIFEST.txt`).
//!
//! **The reference** for every detection answer is the same served graph through the raw route:
//! the file decoded by `image-decode` v1, prepared by `yunet-v1`, sent as a tensor frame to
//! `/v1/tensors`, and the twelve outputs answered by `yunet-v1`'s output half — the S4a/S4b
//! golden-verified processors on the same decoded pixels (S4-C26: the task route and the raw
//! route plus the host processor give the same answer). The JSON answer is compared with that
//! reference byte for byte, timings excluded, and every number in it is read back as the binary32
//! the reference holds.

use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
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
use tenta_serving::graph::{GraphSession, ServedGraph, VISION_BODY_BOUND};
use tenta_serving::graph_charges::GraphCharges;
use tenta_serving::http::HttpLimits;
use tenta_serving::ports::{
    GraphModel, GraphPinnedVersions, InstalledPorts, ModelCatalog, ModelVersions, ResolvedModel,
};
use tenta_serving::quota::{TenantGovernor, TenantQuota};
use tenta_serving::server::{
    GraphRoutes, HttpServer, TENSOR_FRAME_MEDIA_TYPE, task_request_deadline,
};
use tenta_serving::tensor_frame::{FrameTensor, TensorFrame};
use tenta_tensor_processors::{
    Detection, DetectionPayload, Frame, FrameFormat, IMAGE_LIMITS, ImageHeader, YUNET, decode_rgb,
};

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
/// buffer, the head's strings, the entry's trace, a refusal's JSON, the model name's copies.
const TRANSPORT: usize = 64 * 1024;

fn images() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tensor-processors/tests/fixtures/images")
}

fn image(name: &str) -> Vec<u8> {
    std::fs::read(images().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn yunet() -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../model-runtime/tests/fixtures/models/face_detection_yunet_2023mar.onnx");
    let bytes = std::fs::read(&path).expect("the YuNet file");
    assert_eq!(
        hex(&Sha256::digest(&bytes)),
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

    fn spent(&self) -> (u32, u64, u32) {
        let governor = self.entry.governor();
        (
            governor.requests_in_window(tenant()),
            governor.tokens_in_window(tenant()),
            governor.in_flight(tenant()),
        )
    }
}

struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Reply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    fn text(&self) -> &str {
        std::str::from_utf8(&self.body).expect("a UTF-8 answer")
    }
}

/// Sends `head` then `body` (ignoring a write the server refused to read) and reads the answer.
fn client(address: SocketAddr, head: Vec<u8>, body: Vec<u8>) -> JoinHandle<Reply> {
    std::thread::spawn(move || {
        let mut stream = TcpStream::connect(address).expect("connected");
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .expect("a read timeout");
        let _ = stream.write_all(&head);
        let _ = stream.write_all(&body);
        let mut raw = Vec::new();
        let _ = stream.read_to_end(&mut raw);
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("a response head");
        let text = String::from_utf8(raw[..split].to_vec()).expect("an ASCII head");
        let mut lines = text.split("\r\n");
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
        }
    })
}

const BOUNDARY: &str = "tentaforge-test-boundary-7d2c";

/// One `multipart/form-data` body, as curl and the OpenAI clients write it.
fn form(fields: &[(&str, Option<&str>, &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, content_type, content) in fields {
        body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
        if *name == "file" {
            body.extend_from_slice(
                b"Content-Disposition: form-data; name=\"file\"; filename=\"upload\"\r\n",
            );
        } else {
            body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"\r\n").as_bytes(),
            );
        }
        if let Some(content_type) = content_type {
            body.extend_from_slice(format!("Content-Type: {content_type}\r\n").as_bytes());
        }
        body.extend_from_slice(b"\r\n");
        body.extend_from_slice(content);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    body
}

fn detect_head(credential: &str, media: &str, length: usize) -> Vec<u8> {
    format!(
        "POST /v1/vision/detect HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer {credential}\r\n\
         Content-Type: {media}\r\nContent-Length: {length}\r\n\r\n"
    )
    .into_bytes()
}

fn form_media() -> String {
    format!("multipart/form-data; boundary={BOUNDARY}")
}

fn served<'t, 's>(
    hosted: &'t Hosted,
    loan: &'s tenta_device::plugin::SourceOperationLoan<()>,
    account: &Arc<GraphCharges>,
    bytes: &[u8],
    name: &str,
) -> ServedGraph<'t, 's, ()> {
    served_for(hosted, loan, account, bytes, name, tenant())
}

/// [`served`], owned by `owner`.
fn served_for<'t, 's>(
    hosted: &'t Hosted,
    loan: &'s tenta_device::plugin::SourceOperationLoan<()>,
    account: &Arc<GraphCharges>,
    bytes: &[u8],
    name: &str,
    owner: TenantId,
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
        owner,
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

/// The expected answer of `file` through the raw route: decoded, prepared, framed, sent to
/// `/v1/tensors` on the same server, and answered by `yunet-v1`'s output half.
fn reference(
    front: &mut Front,
    catalog: &dyn ModelCatalog,
    account: &Arc<GraphCharges>,
    graph: &mut ServedGraph<'_, '_, ()>,
    file: &[u8],
) -> (Vec<Detection>, usize, (u32, u32)) {
    let header = ImageHeader::read(file, &IMAGE_LIMITS).expect("a header");
    let decoded = decode_rgb(file, &header).expect("decoded");
    let frame = Frame::new(
        FrameFormat::Rgb8,
        decoded.width,
        decoded.height,
        &decoded.rgb,
    )
    .expect("a frame");
    let prepared = YUNET.prepare(&frame).expect("prepared");
    let mut shape = [0_u64; 8];
    shape[..4].copy_from_slice(&prepared.dims);
    let body = TensorFrame::from_parts(
        "yunet",
        &[FrameTensor {
            port: 0,
            dtype: F32,
            rank: 4,
            shape,
            bytes: &prepared.tensor,
        }],
    )
    .expect("a frame")
    .encode()
    .expect("encoded");
    let head = format!(
        "POST /v1/tensors HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer {SECRET}\r\n\
         Content-Type: {TENSOR_FRAME_MEDIA_TYPE}\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    let talker = client(front.address(), head.into_bytes(), body);
    let mut routes = GraphRoutes::over(Arc::clone(account), vec![graph]);
    let (outcome, _) = front.accept(catalog, &mut routes);
    drop(routes);
    drop(outcome.expect("the raw route").expect("an outcome"));
    let reply = talker.join().expect("the client");
    assert_eq!(reply.status, 200);
    let answer = TensorFrame::decode(&reply.body).expect("an answer frame");
    let outputs: Vec<&[u8]> = answer.tensors().map(|t| t.bytes).collect();
    let thresholds = YUNET.thresholds(None, None).expect("thresholds");
    let answered = YUNET
        .answer(&outputs, &prepared.geometry, thresholds)
        .expect("the reference answer");
    (
        answered.detections,
        answered.candidates,
        (decoded.width, decoded.height),
    )
}

/// The detection answer's bytes without its timings object, which is the only part that differs
/// between two runs.
fn without_timings(text: &str) -> &str {
    let at = text.find(",\"timings\":").expect("timings");
    &text[..at]
}

/// The expected JSON prefix, written here independently of the server's writer.
fn expected_json(
    model: &str,
    request: u64,
    format: &str,
    size: (u32, u32),
    orientation: u8,
    detections: &[Detection],
    candidates: usize,
) -> String {
    let mut out = format!(
        "{{\"object\":\"vision.detection\",\"model\":\"{model}\",\"request\":{request},\
         \"profile\":\"yunet-v1\",\"image\":{{\"format\":\"{format}\",\"width\":{},\"height\":{},\
         \"orientation\":{orientation}}},\"detections\":[",
        size.0, size.1
    );
    let parts: Vec<String> = detections
        .iter()
        .map(|d| {
            let DetectionPayload::Keypoints(points) = &d.payload else {
                panic!("YuNet answers landmarks");
            };
            let landmarks: Vec<String> = points
                .iter()
                .map(|p| p.map_or("null".to_owned(), |p| format!("[{},{}]", p.x, p.y)))
                .collect();
            format!(
                "{{\"score\":{},\"box\":[{},{},{},{}],\"landmarks\":[{}]}}",
                d.score,
                d.bbox[0],
                d.bbox[1],
                d.bbox[2],
                d.bbox[3],
                landmarks.join(",")
            )
        })
        .collect();
    out.push_str(&parts.join(","));
    out.push_str(&format!(
        "],\"candidates_before_nms\":{candidates},\"truncated\":false,\
         \"thresholds\":{{\"score\":0.5,\"iou\":0.3}}"
    ));
    out
}

/// Every number of the `detections` array, read back as binary32 directly from its decimal.
fn detection_numbers(text: &str) -> Vec<f32> {
    let start = text.find("\"detections\":[").expect("detections") + 14;
    let end = text.find("],\"candidates_before_nms\"").expect("the end");
    text[start..end]
        .split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e'))
        .filter(|token| !token.is_empty() && token.chars().any(|c| c.is_ascii_digit()))
        .map(|token| token.parse::<f32>().expect("a binary32 decimal"))
        .collect()
}

fn reference_numbers(detections: &[Detection]) -> Vec<f32> {
    detections
        .iter()
        .flat_map(|d| {
            let mut numbers = vec![d.score];
            numbers.extend(d.bbox);
            if let DetectionPayload::Keypoints(points) = &d.payload {
                for p in points.iter().flatten() {
                    numbers.push(p.x);
                    numbers.push(p.y);
                }
            }
            numbers
        })
        .collect()
}

// ---- real photographs over a real socket ----------------------------------------------------------

/// **Real photographs uploaded to `/v1/vision/detect`, in both hosting modes** (the owner's
/// task-level decision; S4-C26): each file is one multipart form `model` + `file`; the answer is
/// `200`, `application/json`, and equals the raw route plus the processors on the same pixels,
/// byte for byte without its timings, every number reading back as the reference's binary32.
///
/// | File | Faces | What it covers |
/// | --- | ---: | --- |
/// | `tolstoy.jpg` | 1 | colour baseline JPEG, 4:2:0 |
/// | `tolstoy-progressive.jpg` | 1 | progressive JPEG |
/// | `tolstoy-orientation6.jpg` | 1 | stored 443 × 320 with EXIF orientation 6: answered upright, 320 × 443 |
/// | `tolstoy.png` | 1 | 8-bit RGB PNG |
/// | `tolstoy-palette.png` | 1 | palette PNG with a transparent entry |
/// | `antietam.jpg` | 3 | three people, monochrome |
///
/// One request and zero tokens are spent per answer; the account is back to the held load once
/// the answer is dropped; the serving thread's peak stays within the request's funded stages and
/// the transport allowance.
///
/// **Mutations.** Skip the EXIF orientation, write the boxes in network-input pixels, drop the
/// landmarks or reorder the keys: the byte comparison fails.
#[test]
fn real_photographs_are_detected_through_the_one_entry_in_both_modes() {
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(hosted, &loan, &account, &bytes, "yunet");
        assert_eq!(
            yunet.profile().map(|p| p.name),
            Some("yunet-v1"),
            "{mode}: the profile is bound by the file's SHA-256"
        );
        let held = account.charged();
        let mut front = Front::new();
        let mut spent = 0;
        for (name, format, faces) in [
            ("tolstoy.jpg", "jpeg", 1),
            ("tolstoy-progressive.jpg", "jpeg", 1),
            ("tolstoy-orientation6.jpg", "jpeg", 1),
            ("tolstoy.png", "png", 1),
            ("tolstoy-palette.png", "png", 1),
            ("antietam.jpg", "jpeg", 3),
        ] {
            let file = image(name);
            let (expected, candidates, size) =
                reference(&mut front, &catalog, &account, &mut yunet, &file);
            spent += 1;
            let body = form(&[("model", None, b"yunet"), ("file", None, &file)]);
            let talker = client(
                front.address(),
                detect_head(SECRET, &form_media(), body.len()),
                body.clone(),
            );
            let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
            let (outcome, peak) = front.accept(&catalog, &mut routes);
            drop(routes);
            let outcome = outcome
                .unwrap_or_else(|r| panic!("{mode} {name}: {r:?}"))
                .expect("an outcome");
            spent += 1;
            let reply = talker.join().expect("the client");
            assert_eq!(reply.status, 200, "{mode} {name}: {}", reply.text());
            assert_eq!(reply.header("content-type"), Some("application/json"));
            let ServingOutcome::Graph(answer) = &outcome else {
                panic!("{mode}: {outcome:?}");
            };
            let detected = answer.detection().expect("a detection answer");
            assert!(answer.outputs().is_empty(), "the raw outputs were dropped");
            let orientation = detected.orientation();
            assert_eq!(
                without_timings(reply.text()),
                expected_json(
                    "yunet",
                    answer.request().get(),
                    format,
                    size,
                    orientation,
                    &expected,
                    candidates
                ),
                "{mode} {name}"
            );
            assert_eq!(expected.len(), faces, "{mode} {name}: faces");
            let numbers = detection_numbers(reply.text());
            let reference: Vec<u32> = reference_numbers(&expected)
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                numbers.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                reference,
                "{mode} {name}: every number reads back as its binary32"
            );
            let header = ImageHeader::read(&file, &IMAGE_LIMITS).expect("a header");
            let stages = body.len() as u64
                + header.input_demand(&YUNET)
                + header.input_prepare_demand(&YUNET)
                + YUNET.answer_demand()
                + tenta_serving::graph::worst_run_transient_bytes(
                    hosted.execution.hosting(),
                    yunet.graph().inputs(),
                    yunet.graph().outputs(),
                )
                .expect("a worst run");
            println!(
                "VISION {mode} {name}: faces={} peak={peak} stages={stages} json={} decode_us={} \
                 preprocess_us={} run_us={} postprocess_us={}",
                expected.len(),
                reply.body.len(),
                detected.decode_wall().as_micros(),
                detected.preprocess_wall().as_micros(),
                answer.run_wall().as_micros(),
                detected.postprocess_wall().as_micros()
            );
            assert!(
                (peak as u64) <= stages + TRANSPORT as u64,
                "{mode} {name}: the serving thread peaked at {peak} B"
            );
            assert_eq!(account.charged(), held, "{mode}");
            drop(outcome);
            assert_eq!(
                account.transient(),
                0,
                "{mode} {name}: everything given back"
            );
            assert_eq!(front.spent(), (spent, 0, 0), "{mode} {name}");
            assert_eq!(yunet.seats().leased(), 0);
        }
        release(yunet, &loan);
        assert_eq!((account.charged(), account.transient()), (0, 0), "{mode}");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

/// **A detector loaded with a byte input answers the float detector's detections through the one entry** (ADR-0045
/// amendment of 2026-11-30, the byte input), in both hosting modes: YuNet as its file is, and YuNet with its input handed
/// as bytes (`with_byte_input` with the profile's normalisation, the file a backend's serving row loads). The edited file
/// is bound to the same profile by its pinned digest; the served graph says its input stage writes bytes; the entry
/// prepares the canvas's bytes, frames them as a port of bytes and runs them; every number of every answer is the float
/// graph's to the bit, for a JPEG, a rotated JPEG and a PNG.
///
/// **Mutation.** Prepare the normalised tensor whatever the graph says, or frame the bytes as `f32`: the byte graph's
/// request is refused at its ports. Take the edited digest out of the profile: the byte graph has no profile.
#[test]
fn a_detector_with_a_byte_input_answers_the_float_detectors_numbers() {
    use tenta_tensor_processors::InputElement;
    let float = yunet();
    let bytes = tenta_tensor_processors::byte_graph::with_byte_input(&float, &YUNET.normalise)
        .expect("the byte input");
    let catalog = GraphCatalog(vec![
        ("yunet".to_owned(), catalog_pins(&float)),
        ("yunet-bytes".to_owned(), catalog_pins(&bytes)),
    ]);
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut plain = served(hosted, &loan, &account, &float, "yunet");
        let mut edited = served(hosted, &loan, &account, &bytes, "yunet-bytes");
        assert_eq!(
            edited.profile().map(|p| p.name),
            Some("yunet-v1"),
            "{mode}: the edited file is the profile's"
        );
        assert_eq!(
            (plain.input_element(), edited.input_element()),
            (InputElement::F32, InputElement::Byte),
            "{mode}"
        );
        assert_eq!(edited.graph().inputs()[0].dtype, 100, "{mode}");
        assert_eq!(
            edited.graph().inputs()[0].max,
            plain.graph().inputs()[0].max,
            "{mode}: the port keeps its shape"
        );
        let mut front = Front::new();
        for (name, faces) in [
            ("tolstoy.jpg", 1),
            ("tolstoy-orientation6.jpg", 1),
            ("tolstoy.png", 1),
            ("antietam.jpg", 3),
        ] {
            let file = image(name);
            let mut numbers = Vec::new();
            for model in ["yunet", "yunet-bytes"] {
                let body = form(&[("model", None, model.as_bytes()), ("file", None, &file)]);
                let talker = client(
                    front.address(),
                    detect_head(SECRET, &form_media(), body.len()),
                    body,
                );
                let mut routes =
                    GraphRoutes::over(Arc::clone(&account), vec![&mut plain, &mut edited]);
                let (outcome, _) = front.accept(&catalog, &mut routes);
                drop(routes);
                let outcome = outcome
                    .unwrap_or_else(|r| panic!("{mode} {name} {model}: {r:?}"))
                    .expect("an outcome");
                let reply = talker.join().expect("the client");
                assert_eq!(reply.status, 200, "{mode} {name} {model}: {}", reply.text());
                drop(outcome);
                numbers.push(
                    detection_numbers(reply.text())
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                );
            }
            assert!(!numbers[0].is_empty(), "{mode} {name}: {faces} faces");
            assert_eq!(
                numbers[0], numbers[1],
                "{mode} {name}: the byte graph's numbers are the float graph's"
            );
            assert_eq!(account.transient(), 0, "{mode} {name}");
        }
        release(edited, &loan);
        release(plain, &loan);
        assert_eq!((account.charged(), account.transient()), (0, 0), "{mode}");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

// ---- hostile uploads -----------------------------------------------------------------------------

/// The JPEG fixture with its frame header's width and height replaced.
fn jpeg_with_size(bytes: &[u8], width: u16, height: u16) -> Vec<u8> {
    let mut out = bytes.to_vec();
    let at = out
        .windows(2)
        .position(|w| w == [0xFF, 0xC0])
        .expect("a baseline frame header");
    out[at + 5..at + 7].copy_from_slice(&height.to_be_bytes());
    out[at + 7..at + 9].copy_from_slice(&width.to_be_bytes());
    out
}

/// **Hostile uploads to `/v1/vision/detect`**, in both hosting modes, each answered with its
/// status and the JSON error body, the account balanced and nothing spent unless the request was
/// admitted:
///
/// | Upload | Status | When |
/// | --- | --- | --- |
/// | an absent credential, a declared 300 kB body | 401 | before the body |
/// | `application/json` | 415 | before the body |
/// | `multipart/form-data` without a boundary | 415 | before the body |
/// | `Content-Length` one byte past the route's form bound | 413 | before the body |
/// | a form without a `file` part | 400 | after the body |
/// | a form naming no served model | 400 | after the body |
/// | a form naming the raw `add` graph (no profile) | 400 | at the entry, before admission |
/// | a GIF-like file | 415 | at the entry, before admission |
/// | a JPEG declared as `image/png` | 415 | after the body |
/// | a CMYK JPEG | 415 | at the entry, before admission |
/// | a 65,535 × 65,535 JPEG frame header (a bomb in 42 kB) | 413 | at the entry, before admission, no pixel allocated |
/// | a JPEG cut in its scan | 400 | at the entry, before admission |
/// | a `score_threshold` of 1.5 | 400 | at the entry, before admission |
///
/// Then a legal upload answers. **Mutations.** Decode before the header's limits, or admit before
/// reading the header: the bomb's peak holds gigabytes or the request is spent.
#[test]
fn hostile_uploads_are_refused_by_rule_before_their_pixels() {
    let bytes = yunet();
    let small = onnx_writer::add(4, false);
    let catalog = GraphCatalog(vec![
        ("yunet".to_owned(), catalog_pins(&bytes)),
        ("add".to_owned(), catalog_pins(&small)),
    ]);
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(hosted, &loan, &account, &bytes, "yunet");
        let mut add = served(hosted, &loan, &account, &small, "add");
        assert!(add.profile().is_none(), "a file no profile lists runs raw");
        let held = account.charged();
        let mut front = Front::new();
        let jpeg = image("tolstoy.jpg");
        let mut serve = |front: &mut Front, head: Vec<u8>, body: Vec<u8>| {
            let length = body.len();
            let talker = client(front.address(), head, body);
            let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet, &mut add]);
            let (outcome, peak) = front.accept(&catalog, &mut routes);
            drop(routes);
            let reply = talker.join().expect("the client");
            assert_eq!(account.transient(), 0, "{mode}: the account is balanced");
            assert_eq!(account.charged(), held);
            assert_eq!(reply.header("content-type"), Some("application/json"));
            let refused = outcome.expect_err("refused");
            println!("{mode}: {} {refused}", reply.status);
            assert!(
                peak <= length + TRANSPORT,
                "{mode}: {refused:?} peaked at {peak} B for a {length} B body"
            );
            (refused, reply.status, peak)
        };
        let legal = form(&[("model", None, b"yunet"), ("file", None, &jpeg)]);
        let (refused, status, peak) = serve(
            &mut front,
            detect_head("", &form_media(), 300_000),
            Vec::new(),
        );
        assert_eq!(
            (refused, status),
            (ServingRefusal::NoCredentialPresented, 401)
        );
        assert!(peak < TRANSPORT, "{mode}: before the body");
        let (refused, status, _) = serve(
            &mut front,
            detect_head(SECRET, "application/json", legal.len()),
            Vec::new(),
        );
        assert!(matches!(
            refused,
            ServingRefusal::UnsupportedMediaType { .. }
        ));
        assert_eq!(status, 415);
        let (_, status, _) = serve(
            &mut front,
            detect_head(SECRET, "multipart/form-data", legal.len()),
            Vec::new(),
        );
        assert_eq!(status, 415);
        let past = usize::try_from(VISION_BODY_BOUND).unwrap() + 1;
        let (refused, status, peak) = serve(
            &mut front,
            detect_head(SECRET, &form_media(), past),
            Vec::new(),
        );
        assert_eq!(
            (refused, status),
            (
                ServingRefusal::BodyTooLarge {
                    bytes: past as u64,
                    limit: VISION_BODY_BOUND
                },
                413
            )
        );
        assert!(
            peak < TRANSPORT,
            "{mode}: the oversized body was never allocated"
        );
        let cases: Vec<(&str, Vec<u8>, u16)> = vec![
            ("no file part", form(&[("model", None, b"yunet")]), 400),
            (
                "an unserved model",
                form(&[("model", None, b"nobody"), ("file", None, &jpeg)]),
                400,
            ),
            (
                "a raw graph",
                form(&[("model", None, b"add"), ("file", None, &jpeg)]),
                400,
            ),
            (
                "not an image",
                form(&[("model", None, b"yunet"), ("file", None, b"GIF89a....")]),
                415,
            ),
            (
                "a JPEG declared as PNG",
                form(&[
                    ("model", None, b"yunet"),
                    ("file", Some("image/png"), &jpeg),
                ]),
                415,
            ),
            (
                "CMYK",
                form(&[
                    ("model", None, b"yunet"),
                    ("file", None, &image("crop-cmyk.jpg")),
                ]),
                415,
            ),
            (
                "a 65535 x 65535 bomb",
                form(&[
                    ("model", None, b"yunet"),
                    ("file", None, &jpeg_with_size(&jpeg, 65_535, 65_535)),
                ]),
                413,
            ),
            (
                "a JPEG cut in its scan",
                form(&[
                    ("model", None, b"yunet"),
                    ("file", None, &jpeg[..jpeg.len() / 2]),
                ]),
                400,
            ),
            (
                "a score threshold of 1.5",
                form(&[
                    ("model", None, b"yunet"),
                    ("file", None, &jpeg),
                    ("score_threshold", None, b"1.5"),
                ]),
                400,
            ),
        ];
        for (what, body, expected) in cases {
            let (refused, status, _) = serve(
                &mut front,
                detect_head(SECRET, &form_media(), body.len()),
                body,
            );
            assert_eq!(status, expected, "{mode} {what}: {refused:?}");
            if what == "a 65535 x 65535 bomb" {
                assert_eq!(
                    refused,
                    ServingRefusal::Image(tenta_tensor_processors::ImageRefusal::Extent {
                        width: 65_535,
                        height: 65_535
                    })
                );
            }
        }
        assert_eq!(
            front.spent(),
            (0, 0, 0),
            "{mode}: nothing above was admitted"
        );
        // A legal upload still answers.
        let talker = client(
            front.address(),
            detect_head(SECRET, &form_media(), legal.len()),
            legal.clone(),
        );
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet, &mut add]);
        let (outcome, _) = front.accept(&catalog, &mut routes);
        drop(routes);
        let reply = talker.join().expect("the client");
        assert_eq!(reply.status, 200, "{mode}: {}", reply.text());
        drop(outcome.expect("legal").expect("an outcome"));
        assert_eq!(front.spent(), (1, 0, 0));
        release(add, &loan);
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

/// **Contention on a detection is a refunded 429** (S4d E4/E9 for the task route), in process:
/// with the account's free room one byte short of the body and the decode's demand, the request
/// is admitted, refused at the decode's growth with `429` and `Retry-After: 1`, refunded (nothing
/// spent), its seat back and nothing left reserved but the blocker; with room for the whole
/// request it answers.
#[test]
fn contention_on_a_detection_is_a_refunded_429() {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let catalog = GraphCatalog(vec![("yunet".to_owned(), catalog_pins(&bytes))]);
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &bytes, "yunet");
        let held = account.charged();
        let jpeg = image("tolstoy.jpg");
        let body = form(&[("model", None, b"yunet"), ("file", None, &jpeg)]);
        let demand = ImageHeader::read(&jpeg, &IMAGE_LIMITS)
            .expect("a header")
            .input_demand(&YUNET);
        let mut front = Front::new();
        let room = body.len() as u64 + demand - 1;
        let blocker = account
            .reserve_transient(AMPLE - held - room)
            .expect("the blocker");
        let talker = client(
            front.address(),
            detect_head(SECRET, &form_media(), body.len()),
            body.clone(),
        );
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let (outcome, _) = front.accept(&catalog, &mut routes);
        drop(routes);
        let reply = talker.join().expect("the client");
        let refused = outcome.expect_err("one byte short of the decode");
        assert!(
            matches!(&refused, ServingRefusal::GraphMemoryBusy(r)
                if !r.exceeds_room() && r.demand == body.len() as u64 + demand),
            "the refusal names the body and the decode's growth together: {refused:?}"
        );
        assert_eq!(reply.status, 429);
        assert_eq!(reply.header("retry-after"), Some("1"));
        assert_eq!(front.spent(), (0, 0, 0), "refunded after admission");
        assert_eq!(yunet.seats().leased(), 0);
        assert_eq!(account.transient(), blocker.bytes());
        drop(blocker);
        let talker = client(
            front.address(),
            detect_head(SECRET, &form_media(), body.len()),
            body,
        );
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let (outcome, _) = front.accept(&catalog, &mut routes);
        drop(routes);
        let reply = talker.join().expect("the client");
        assert_eq!(reply.status, 200);
        drop(outcome.expect("answered").expect("an outcome"));
        assert_eq!((account.charged(), account.transient()), (held, 0));
        assert_eq!(front.spent(), (1, 0, 0));
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

// ---- review round 2 (critic review of a9a65652) ---------------------------------------------------

/// The served graph models of one server, each with its owner.
struct OwnedCatalog(Vec<(String, GraphPinnedVersions, TenantId)>);

impl ModelCatalog for OwnedCatalog {
    fn resolve(&self, name: &str) -> ServingResult<ResolvedModel> {
        let (_, pins, owner) = self
            .0
            .iter()
            .find(|(served, _, _)| served == name)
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

/// **Another tenant's model is refused exactly as no model is**, on both graph routes (critic
/// review of `a9a65652`, finding 5). The caller is the fixture tenant; `theirs` is a graph served
/// on the same server but owned by another tenant; `nobody` is served by no one. For each request
/// shape the two names get the same status, `Content-Type` and body, and nothing is spent:
///
/// | Request | Both answered |
/// | --- | --- |
/// | a detection form with a JPEG | 400 |
/// | a detection form with a JPEG declared `image/png` | 415 (the declared type, which does not depend on the name, is checked first) |
/// | a tensor frame within `theirs`'s 136-byte bound | 400 |
/// | a 200-byte tensor frame, past `theirs`'s bound | 400 (before the fix `theirs` answered 413: an existence oracle) |
///
/// The owned `yunet` still answers `200`.
///
/// **Mutations.** Drop the transport's ownership check on `/v1/tensors`: `theirs` past its bound
/// answers 413. Check the declared file type after the model name: `nobody` answers 400 where
/// `theirs` answers 415.
#[test]
fn another_tenants_model_is_refused_as_no_model_is() {
    let _lock = tenta_backend_cpu::host::plugin_lock();
    let bytes = yunet();
    let small = onnx_writer::add(4, false);
    let other = TenantId::new(tenta_serving::fixture::TENANT + 1).expect("another tenant");
    let catalog = OwnedCatalog(vec![
        ("yunet".to_owned(), catalog_pins(&bytes), tenant()),
        ("theirs".to_owned(), catalog_pins(&small), other),
    ]);
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let account = Arc::new(GraphCharges::new(AMPLE));
        let mut yunet = served(&hosted, &loan, &account, &bytes, "yunet");
        let mut theirs = served_for(&hosted, &loan, &account, &small, "theirs", other);
        let held = account.charged();
        let mut front = Front::new();
        let jpeg = image("tolstoy.jpg");
        let mut ask = |front: &mut Front, head: Vec<u8>, body: Vec<u8>| {
            let talker = client(front.address(), head, body);
            let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet, &mut theirs]);
            let (outcome, _) = front.accept(&catalog, &mut routes);
            drop(routes);
            let reply = talker.join().expect("the client");
            (outcome, reply)
        };
        let tensors_head = |length: usize| {
            format!(
                "POST /v1/tensors HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer {SECRET}\r\n\
                 Content-Type: {TENSOR_FRAME_MEDIA_TYPE}\r\nContent-Length: {length}\r\n\r\n"
            )
            .into_bytes()
        };
        let x = [0_u8; 16];
        let frame = |model: &str, length: usize| {
            let mut shape = [0_u64; 8];
            shape[..2].copy_from_slice(&[1, 4]);
            let mut body = TensorFrame::from_parts(
                model,
                &[FrameTensor {
                    port: 0,
                    dtype: F32,
                    rank: 2,
                    shape,
                    bytes: &x,
                }],
            )
            .expect("a frame")
            .encode()
            .expect("encoded");
            body.resize(length.max(body.len()), 0);
            body
        };
        type Shape<'a> = (&'a str, u16, Box<dyn Fn(&str) -> (Vec<u8>, Vec<u8>) + 'a>);
        let shapes: Vec<Shape<'_>> = vec![
            (
                "a detection form",
                400,
                Box::new(|name: &str| {
                    let body = form(&[("model", None, name.as_bytes()), ("file", None, &jpeg)]);
                    (detect_head(SECRET, &form_media(), body.len()), body)
                }),
            ),
            (
                "a JPEG declared as PNG",
                415,
                Box::new(|name: &str| {
                    let body = form(&[
                        ("model", None, name.as_bytes()),
                        ("file", Some("image/png"), &jpeg),
                    ]);
                    (detect_head(SECRET, &form_media(), body.len()), body)
                }),
            ),
            (
                "a frame within the bound",
                400,
                Box::new(|name: &str| {
                    let body = frame(name, 0);
                    (tensors_head(body.len()), body)
                }),
            ),
            (
                "a frame past the bound",
                400,
                Box::new(|name: &str| {
                    let body = frame(name, 200);
                    (tensors_head(body.len()), body)
                }),
            ),
        ];
        for (what, expected, make) in &shapes {
            let mut answers = Vec::new();
            for name in ["nobody", "theirs"] {
                let (head, body) = make(name);
                let (outcome, reply) = ask(&mut front, head, body);
                let refused = outcome.expect_err("refused");
                println!("{what}, {name}: {} {refused:?}", reply.status);
                assert_eq!((account.charged(), account.transient()), (held, 0));
                answers.push((
                    reply.status,
                    reply.header("content-type").map(str::to_owned),
                    reply.body.clone(),
                ));
            }
            assert_eq!(answers[0].0, *expected, "{what}");
            assert_eq!(
                answers[0], answers[1],
                "{what}: the two names are told apart"
            );
        }
        assert_eq!(front.spent(), (0, 0, 0), "nothing above was admitted");
        let body = form(&[("model", None, b"yunet"), ("file", None, &jpeg)]);
        let (outcome, reply) = ask(
            &mut front,
            detect_head(SECRET, &form_media(), body.len()),
            body,
        );
        assert_eq!(reply.status, 200, "{}", reply.text());
        drop(outcome.expect("answered").expect("an outcome"));
        assert_eq!((account.charged(), account.transient()), (held, 0));
        release(theirs, &loan);
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

/// Sends `head`, then `body` in `chunk`-byte pieces with `pause` between them, and reads the
/// answer; returns it with the time from the first body byte to the end of the answer.
fn paced_client(
    address: SocketAddr,
    head: Vec<u8>,
    body: Vec<u8>,
    chunk: usize,
    pause: Duration,
) -> JoinHandle<(Reply, Duration)> {
    std::thread::spawn(move || {
        let mut stream = TcpStream::connect(address).expect("connected");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("a read timeout");
        let _ = stream.write_all(&head);
        let started = Instant::now();
        for (at, piece) in body.chunks(chunk).enumerate() {
            if at > 0 {
                std::thread::sleep(pause);
            }
            if stream.write_all(piece).is_err() {
                break;
            }
        }
        let mut raw = Vec::new();
        let _ = stream.read_to_end(&mut raw);
        let took = started.elapsed();
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("a response head");
        let text = String::from_utf8(raw[..split].to_vec()).expect("an ASCII head");
        let status = text
            .split("\r\n")
            .next()
            .and_then(|line| line.split(' ').nth(1))
            .and_then(|code| code.parse().ok())
            .expect("a status");
        (
            Reply {
                status,
                headers: Vec::new(),
                body: raw[split + 4..].to_vec(),
            },
            took,
        )
    })
}

/// **A phone photograph uploaded at mobile speed is answered; a trickle below the task floor is
/// `408`** (PM decision 2026-10-09 on the critic review of `a9a65652`, finding 3). The task
/// route's deadline is `accept + 1 s + 5 s + length / 512 KiB/s`:
///
/// - a 4 MB JPEG (the Tolstoy photograph padded with 64 comment segments) sent at about 1 MB/s,
///   about four seconds, is answered `200` with its face; under the `/v1/tensors` floor (2 s +
///   length / 50 MB/s, about 2.1 s) it was `408`;
/// - the 42 kB photograph trickled at about 5 kB/s is refused `408` at its deadline (about 6.1 s),
///   not served and not timed out on the client.
///
/// **Mutation.** Give the task route `/v1/tensors`'s deadline: the 4 MB upload is `408`.
#[test]
#[cfg(unix)]
fn a_phone_upload_meets_the_task_floor_and_a_trickle_does_not() {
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
        let jpeg = image("tolstoy.jpg");
        let mut photo = jpeg[..2].to_vec();
        for i in 0..64_u8 {
            photo.extend_from_slice(&[0xFF, 0xFE, 0xFF, 0xFF]);
            photo.extend(std::iter::repeat_n(i, 65_533));
        }
        photo.extend_from_slice(&jpeg[2..]);
        assert!(photo.len() > 4_000_000);
        let body = form(&[("model", None, b"yunet"), ("file", None, &photo)]);
        // 64 KiB every 62 ms: about 1 MB/s.
        let talker = paced_client(
            front.address(),
            detect_head(SECRET, &form_media(), body.len()),
            body.clone(),
            64 << 10,
            Duration::from_millis(62),
        );
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let (outcome, _) = front.accept(&catalog, &mut routes);
        drop(routes);
        let (reply, took) = talker.join().expect("the client");
        println!(
            "{} B at about 1 MB/s: {} after {took:?}",
            body.len(),
            reply.status
        );
        assert_eq!(
            reply.status,
            200,
            "{}",
            String::from_utf8_lossy(&reply.body)
        );
        assert!(took > Duration::from_secs(3), "paced: {took:?}");
        assert!(String::from_utf8_lossy(&reply.body).contains("\"detections\":[{"));
        drop(outcome.expect("answered").expect("an outcome"));
        assert_eq!((account.charged(), account.transient()), (held, 0));
        // 1 KiB every 200 ms: about 5 kB/s, far below 512 KiB/s.
        let body = form(&[("model", None, b"yunet"), ("file", None, &jpeg)]);
        let talker = paced_client(
            front.address(),
            detect_head(SECRET, &form_media(), body.len()),
            body.clone(),
            1024,
            Duration::from_millis(200),
        );
        let accepting = Instant::now();
        let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
        let (outcome, _) = front.accept(&catalog, &mut routes);
        drop(routes);
        let (reply, took) = talker.join().expect("the client");
        let refused = outcome.expect_err("below the floor");
        let allowed = task_request_deadline(accepting, body.len() as u64) - accepting;
        println!(
            "{} B at about 5 kB/s: {} {refused:?} after {took:?} (deadline {allowed:?})",
            body.len(),
            reply.status
        );
        assert!(
            matches!(
                refused,
                ServingRefusal::RequestDeadlineExceeded { at: "body", .. }
            ),
            "{refused:?}"
        );
        assert_eq!(reply.status, 408);
        assert!(
            took + Duration::from_millis(100) >= allowed && took < allowed + Duration::from_secs(2),
            "refused after {took:?}, the deadline is {allowed:?}"
        );
        assert_eq!((account.charged(), account.transient()), (held, 0));
        assert_eq!(front.spent(), (1, 0, 0));
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}

/// **S4-C42 baseline: on the single serving loop, a fast request waits for every slow sender
/// ahead of it** (S4d2 design note, `evidence/TF-P02-080/s4d2-design-20261009/README.md`). A
/// diagnostic measurement of today's loop, not a gate: it records the stall that S4d2 removes.
///
/// One silent connection (refused `408` at the head's second), then three uploads of the 42 kB
/// Tolstoy form whose bodies finish 2, 4 and 6 s after their connect — each inside its own task
/// deadline counted from its accept (`accept + 6 s + length / 512 KiB/s`) — then one fast
/// request sent whole at once. The loop accepts in backlog order, so the fast request is answered
/// only after the silent second, the last slow body and four runs. Asserted: every upload is
/// answered `200`, the silent one `408`, and the fast request's latency from its head is at
/// least the six seconds its slow predecessors took; the figures are printed. With the task
/// form bound (32 MiB + 64 KiB) one authenticated uploader holds the loop for the printed
/// deadline.
#[test]
#[ignore = "S4-C42 baseline diagnostic: measures the single loop's stall; run explicitly"]
fn s4c42_baseline_a_fast_request_waits_for_every_slow_sender() {
    const SLOW: u32 = 3;
    const STEP: Duration = Duration::from_secs(2);
    const PIECES: usize = 20;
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
        let body = form(&[
            ("model", None, b"yunet"),
            ("file", None, &image("tolstoy.jpg")),
        ]);
        let started = Instant::now();
        let silent = std::thread::spawn(move || {
            let mut stream = TcpStream::connect(address).expect("connected");
            let mut raw = Vec::new();
            let _ = stream.read_to_end(&mut raw);
            (
                String::from_utf8_lossy(&raw).into_owned(),
                started.elapsed(),
            )
        });
        std::thread::sleep(Duration::from_millis(50));
        let mut slow = Vec::new();
        for k in 1..=SLOW {
            let chunk = body.len().div_ceil(PIECES);
            let pause = (STEP * k) / u32::try_from(PIECES - 1).expect("pieces");
            slow.push(paced_client(
                address,
                detect_head(SECRET, &form_media(), body.len()),
                body.clone(),
                chunk,
                pause,
            ));
            std::thread::sleep(Duration::from_millis(50));
        }
        // Sent whole in one write; the client times its own answer from its head.
        let fast = paced_client(
            address,
            detect_head(SECRET, &form_media(), body.len()),
            body.clone(),
            body.len(),
            Duration::ZERO,
        );
        let mut held_for = Vec::new();
        for _ in 0..(SLOW + 2) {
            let accepting = Instant::now();
            let mut routes = GraphRoutes::over(Arc::clone(&account), vec![&mut yunet]);
            let (outcome, _) = front.accept(&catalog, &mut routes);
            drop(routes);
            held_for.push((
                accepting.elapsed(),
                outcome
                    .as_ref()
                    .map_or_else(|refusal| refusal.http_status(), |_| 200),
            ));
            drop(outcome);
        }
        let (fast, fast_latency) = fast.join().expect("the fast client");
        let (silent_reply, silent_after) = silent.join().expect("the silent client");
        let slow: Vec<(u16, Duration)> = slow
            .into_iter()
            .map(|talker| {
                let (reply, took) = talker.join().expect("a slow client");
                (reply.status, took)
            })
            .collect();
        let bound = task_request_deadline(started, VISION_BODY_BOUND) - started;
        println!(
            "S4-C42 baseline (single loop, in process, this build): silent connection {} after \
             {silent_after:?}; slow uploads (status, body time) {slow:?}; loop held per accept \
             (time, status) {held_for:?}; fast request {} after {fast_latency:?}; one uploader \
             at the {VISION_BODY_BOUND}-byte form bound may hold the loop {bound:?}",
            silent_reply.split(' ').nth(1).unwrap_or("-"),
            fast.status,
        );
        assert!(silent_reply.starts_with("HTTP/1.1 408"), "{silent_reply}");
        assert!(slow.iter().all(|(status, _)| *status == 200), "{slow:?}");
        assert_eq!(fast.status, 200, "{}", fast.text());
        assert!(
            fast_latency >= STEP * SLOW,
            "the fast request waited {fast_latency:?}, not the slow senders' {:?}",
            STEP * SLOW
        );
        assert_eq!((account.charged(), account.transient()), (held, 0));
        release(yunet, &loan);
        assert!(loan.settle().is_ok(), "the original loan settles");
    }
    hosted.close();
}
