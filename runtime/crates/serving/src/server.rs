// =============================================================================
// File: server.rs
// Description: The HTTP transport: a TcpListener that turns bytes into the one request type and
//              hands them to the one entry.
// Example: let server = HttpServer::bound("127.0.0.1:0", HttpLimits::strict())?;
// =============================================================================

//! This module is a transport and nothing else. It reads bytes, builds a
//! [`crate::request::ServingRequest`], calls [`crate::entry::ServingEntry::serve`], and writes what
//! came back. There is no branch in it that a request could take instead of the entry, no
//! benchmark mode, and no route that skips a step — which is what `ARCH-BENCHMARKING`'s "no
//! privileged benchmark mode, no entry point bypassing admission, tokenization, the scheduler,
//! sampling and detokenization" means when it is a property of the code rather than a promise.
//!
//! **One request per connection, unless keep-alive is switched on** (owner decision 2026-10-13,
//! `crate::keepalive`, design K1-K11 in `evidence/TF-P02-080/keepalive-20261013/README.md`). The
//! production servers — [`HttpServer::serve_receiving`] and a text server reading through a
//! [`crate::keepalive::Doorway`] — keep an HTTP/1.1 connection for its next request after a whole
//! answer and answer `Connection: keep-alive`; every other answer, and every answer of a server
//! without keep-alive (the one-loop [`HttpServer::accept_one`] among them), says `Connection:
//! close`, byte for byte as before. An idle connection waits in a bounded idle set, never in a
//! reader; every request on it is read, authenticated and admitted as a first one.
//!
//! **Two answer shapes, one path, and the client picks with a header.** A request whose `Accept`
//! names `text/event-stream` is answered as it is produced: each committed fragment goes down the
//! socket at the instant the core hands it over, through
//! [`crate::stream::EventStreamTransport`]. Every other client — including the `Accept: */*` every
//! `curl` sends by default — gets exactly the single JSON body this server has always written,
//! byte for byte, from the same [`Self::write_answer`]. The choice is a property of the connection
//! and is made in one place, [`Self::serve_stream`]; it selects an `OutputTransport` and changes
//! nothing else. There is no second call to the entry and no second composition, because the
//! difference between the two shapes is **where a released fragment is put**, not what produced it.
//!
//! The accept loop is single-threaded on purpose. Concurrency on the serving path is
//! `TF-P02-020`'s scheduler and the batch it builds, not a thread per socket, and a thread pool
//! here would be a second concurrency policy sitting above the one that owns the decision.
//!
//! **Which makes the idle bound of `HttpLimits` load-bearing here and nowhere else, and it was
//! missing until 2026-08-26.** A single-threaded accept loop answers connections one at a time, so
//! a connection that never finishes its request is not one slow client — it is the server. One
//! socket that opened and said nothing held `HttpRequest::read_from` blocked in `read` for as long
//! as it liked, and every other client waited behind it in the listener's backlog. Every bound this
//! module had was a bound on size, and a client that sends no bytes crosses none of them.
//! [`HttpServer::bound_in_time`] applies `HttpLimits::max_idle_millis` to the connection before a
//! byte is read, so the reader's own `Transport` refusal is what a stalled connection produces.
//!
//! **A graph server receives off the loop** (TF-P02-080 S4d2): `tenta serve` over graph models
//! runs [`HttpServer::serve_receiving`] (`crate::receive`), whose bounded reader threads read
//! heads and bodies, decode images and write answers while this thread — the one loop — keeps
//! every entry and plugin call. [`HttpServer::accept_one`] remains the one-loop server the
//! controls compare it with, and the text servers' road.

use crate::PresentedCredential;
use crate::entry::{ServingEntry, ServingOutcome};
use crate::error::{ServingRefusal, ServingResult};
use crate::graph_charges::{GraphCharges, HostTierRefusal};
use crate::http::{
    BoundedWrite, DeadlineReader, DeadlineWriter, HttpHead, HttpLimits, HttpRequest, HttpResponse,
    connection_token, leftover, linger, read_body_before,
};
use crate::keepalive::{Arrival, KeptConnection};
use crate::models_route::{MODELS_ROUTE, ModelsAsk, model_id_of};
use crate::ports::{
    EmbeddingResultCache, EncoderModel, FlowRuntime, GraphModel, GraphOnly, InstalledPorts,
};
use crate::request::ServingRequest;
use crate::speech_route::SpeechAsk;
use crate::stats::{StatsAsk, StatsReport};
use crate::stream::{EventStreamTransport, asks_for_event_stream, write_error_event};
use crate::tensor_frame::{MAX_FRAME_PREFIX_BYTES, TensorFrame};
use crate::transport::CollectingTransport;
use crate::wire::{
    ChatCompletion, EmbeddingEncoding, WireDialect, read_chat_completions, read_embeddings,
    read_request, read_rerank, write_chat_completion, write_chat_refusal, write_embeddings,
    write_encoder, write_generation, write_refusal, write_rerank,
};
use std::io::BufReader;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;
use tenta_core_types::SecureClock;
use tenta_request_runtime::dispatch::OutputTransport;
use tenta_security::AuditSink;
use tenta_structured_output::limits::GrammarLimits;

/// **One refusal, as an answer** — the status, the class the client is told, the body its dialect
/// takes, and the `Retry-After` the refusal names when waiting is what clears it.
///
/// One function because there were three copies of it and the header had to be on all of them: a
/// `429` that tells a client to come back and does not say when is a `429` a client has to guess
/// at. See [`ServingRefusal::retry_after_seconds`] (ADR-0034 Stage 3 disposition, Q8).
pub(crate) fn refusal_response(refusal: &ServingRefusal, dialect: WireDialect) -> HttpResponse {
    let response = HttpResponse::json(
        refusal.http_status(),
        refusal.public_reason(),
        match dialect {
            WireDialect::Native => write_refusal(refusal),
            // The two encoder shapes take the OpenAI error object, which is what their clients
            // already read.
            WireDialect::ChatCompletions
            | WireDialect::Embeddings { .. }
            | WireDialect::Rerank { .. } => write_chat_refusal(refusal),
        },
    );
    match refusal.retry_after_seconds() {
        Some(seconds) => response.retrying_after(seconds),
        None => response,
    }
}

/// This server's own route, in its own shape.
pub const SERVE_ROUTE: (&str, &str) = ("POST", "/v1/serve");

/// The route every client library already posts to.
///
/// **A second route, and it is not a second way in.** The comment that stood here said "a constant
/// rather than a table, because there is one. A second route would be a second way in, and
/// `ADR-0004` point 1 permits one." The second sentence read the decision wrong, and the reading
/// cost this engine every client in the world. What `ADR-0004` point 1 says is: *one public entry
/// of `tenta-serving` realising `ARCH-REQUEST-FLOW`, called by the same code whether the request
/// arrived over HTTP or through `runtime/tools/tenta`*. That is a rule about the **entry**, and it
/// is a rule about it precisely because the entry is where admission, tokenization, the scheduler,
/// sampling and detokenization are. It says nothing about how many byte shapes the transport in
/// front of it may parse, and it cannot: the CLI is already a second shape, and the ADR names the
/// CLI in the same sentence as the thing that must *not* be a second path.
///
/// So the test is not "how many routes" but "how many compositions", and there is one.
/// [`HttpServer::serve_stream`] resolves a route into a [`WireDialect`], the dialect selects a
/// reader and a writer, and every request from either route reaches the same
/// `ServingEntry::serve` with the same [`crate::request::ServingRequest`] type over the same
/// resident composition. `the_two_dialects_are_one_composition` asserts it on one entry: the same
/// conversation through both routes answers the same text with the same twenty-six-step trace and
/// consecutive request identifiers, which is a thing two compositions could not do.
///
/// The requirement, stated rather than assumed, because `CLAUDE.md` forbids a compatibility layer
/// without one: **an inference engine no client can call is not usable, and `ARCH-BENCHMARKING`
/// makes every benchmark travel the production path — so the production path has to be one a real
/// client can drive.** Before this route the engine was reachable from its own CLI and from
/// hand-written `curl` and from nothing else; `evidence/TF-P02-024/a-client-can-call-it.md` is the
/// transcript of a stock `openai` client failing `404` against it.
pub const CHAT_COMPLETIONS_ROUTE: (&str, &str) = ("POST", "/v1/chat/completions");

/// The OpenAI embeddings route (TF-P02-079). Another reader in front of the same entry: it builds
/// an encoder request and nothing else.
pub const EMBEDDINGS_ROUTE: (&str, &str) = ("POST", "/v1/embeddings");

/// The Jina/Cohere rerank route (TF-P02-079), likewise.
pub const RERANK_ROUTE: (&str, &str) = ("POST", "/v1/rerank");

/// **The live statistics route**: a read-only `GET` without a body, answered by a text server's
/// loop between two turns from what the loop already holds ([`crate::stats`]). It is in
/// [`ROUTES`] so the table stays the one place a target exists and the startup line lists it; it
/// takes no media type, and a server that cannot report (the one-request [`HttpServer::accept_one`]
/// and a receiving graph server) answers it `404` like any target it does not serve.
pub const STATS_ROUTE: (&str, &str) = ("GET", "/v1/stats");

/// Every route this server answers, with the dialect each one is spoken in.
///
/// A table now, because there are two. It is the **only** place a target is matched, so a route
/// that is not in it does not exist and a route in it cannot skip the entry: what the table maps to
/// is a dialect, not a handler.
const ROUTES: &[(&str, &str, WireDialect)] = &[
    (SERVE_ROUTE.0, SERVE_ROUTE.1, WireDialect::Native),
    (
        CHAT_COMPLETIONS_ROUTE.0,
        CHAT_COMPLETIONS_ROUTE.1,
        WireDialect::ChatCompletions,
    ),
    (
        EMBEDDINGS_ROUTE.0,
        EMBEDDINGS_ROUTE.1,
        WireDialect::Embeddings {
            encoding: EmbeddingEncoding::Float,
        },
    ),
    (
        RERANK_ROUTE.0,
        RERANK_ROUTE.1,
        WireDialect::Rerank { top_n: None },
    ),
    // Errors on the statistics route are the native error object.
    (STATS_ROUTE.0, STATS_ROUTE.1, WireDialect::Native),
    // The listing is an OpenAI route, so its errors are the OpenAI error object. `GET
    // /v1/models/{id}` is this target with one path segment more (`parse_read`).
    (MODELS_ROUTE.0, MODELS_ROUTE.1, WireDialect::ChatCompletions),
];

/// **The measured tensor route** (ADR-0047 §3): one canonical tensor frame in, one out.
pub const TENSORS_ROUTE: (&str, &str) = ("POST", "/v1/tensors");

/// The media type of a tensor frame, request and answer (ADR-0047 §1). Errors on the binary
/// routes are the JSON error body with `application/json`, as on every other route.
pub const TENSOR_FRAME_MEDIA_TYPE: &str = "application/vnd.tentaforge.tensor-frame";

/// **The task route of image detection** (S4d step 4, the owner's task-level vision decision of
/// 2026-10-09): a `multipart/form-data` upload of one JPEG or PNG file and the model's name in, one
/// JSON detection answer out. Answered by a server that holds a graph with a detector profile.
pub const VISION_DETECT_ROUTE: (&str, &str) = ("POST", "/v1/vision/detect");

/// **The task route of text recognition** (TF-P02-080 S8, owner decision of 2026-11-01): the detection route's form beside a
/// `recognition_model` field, one JSON answer with the text of every detected line. Answered by a server that holds a graph with
/// a detector profile and the recognition graph it names.
pub const VISION_OCR_ROUTE: (&str, &str) = ("POST", "/v1/vision/ocr");

/// A graph route: its body is received into a funded buffer (S4d E4) — a tensor frame, or a task
/// route's form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GraphRoute {
    Tensors,
    Detect,
    Ocr,
}

impl GraphRoute {
    /// Whether the body is an image form (`/v1/vision/detect`, `/v1/vision/ocr`).
    pub(crate) const fn is_task(self) -> bool {
        matches!(self, Self::Detect | Self::Ocr)
    }
}

/// **The graph routes, matched from the request line before any body byte is read** (S4-19's
/// size half). Answered only by a server that holds graph ports ([`GraphRoutes`]); without them
/// they do not exist (404), as before S4d.
pub(crate) const GRAPH_ROUTES: &[(&str, &str, GraphRoute)] = &[
    (TENSORS_ROUTE.0, TENSORS_ROUTE.1, GraphRoute::Tensors),
    (
        VISION_DETECT_ROUTE.0,
        VISION_DETECT_ROUTE.1,
        GraphRoute::Detect,
    ),
    (VISION_OCR_ROUTE.0, VISION_OCR_ROUTE.1, GraphRoute::Ocr),
];

/// **How long a graph request's head may take, from accept** (S4d E5, interim, option (b) of
/// S4-19): one second. Checked when the head is complete, before the credential or the body.
pub const GRAPH_HEAD_SECONDS: u64 = 1;

/// **The body's rate floor** (S4d E5, interim): 50 MB/s after one second of grace, so the
/// whole-request deadline is `accept + 1 s (head) + 1 s + Content-Length / 50 MB/s` — a 48 MiB
/// frame in about 3 s. A diagnostic figure until the S4d2 receive prototype (S4-C42) measures
/// the loop's delay and S4-19's time half is decided.
pub const GRAPH_BODY_FLOOR_BYTES_PER_SECOND: u64 = 50_000_000;

/// **The task routes' body floor** (PM decision 2026-10-09 on the critic review of `a9a65652`,
/// finding 3): 512 KiB/s after five seconds of grace, so `/v1/vision/detect` (and every later
/// task route) has `accept + 1 s (head) + 5 s + Content-Length / 512 KiB/s` — a 4 MB phone photo
/// about 13.6 s, the 32 MiB + 64 KiB form bound about 70 s. A photograph uploaded from a phone
/// over a mobile or WAN link arrives at a few Mbit/s; 50 MB/s answered it `408`. `/v1/tensors`
/// keeps its 50 MB/s floor on this one-loop server. On this server the body is received on the
/// one serving loop, so an authenticated slow uploader holds the loop for as long as its funded
/// deadline (about 70 s at the bound). **Production serves graph routes through
/// [`HttpServer::serve_receiving`]** (S4d2, `crate::receive`), where the same floor bounds a
/// reader thread instead, counted from the loop's grant.
pub const TASK_BODY_FLOOR_BYTES_PER_SECOND: u64 = 512 << 10;

/// The task routes' grace before their body floor applies, after the head's second.
pub const TASK_BODY_GRACE_SECONDS: u64 = 5;

/// `accepted + head + grace + length / floor`. Fail-closed: a deadline that cannot be represented
/// as an `Instant` is `accepted` itself, so such a request has already expired; the route bound
/// has limited `length` long before that.
fn body_deadline(accepted: Instant, length: u64, grace_seconds: u64, floor: u64) -> Instant {
    let body_nanos = u128::from(length) * 1_000_000_000 / u128::from(floor);
    let budget = std::time::Duration::from_secs(GRAPH_HEAD_SECONDS + grace_seconds).saturating_add(
        std::time::Duration::from_nanos(u64::try_from(body_nanos).unwrap_or(u64::MAX)),
    );
    accepted.checked_add(budget).unwrap_or(accepted)
}

/// The whole-request deadline of a `/v1/tensors` request of `length` body bytes accepted at
/// `accepted`: one second of grace after the head's, then [`GRAPH_BODY_FLOOR_BYTES_PER_SECOND`].
#[must_use]
pub fn graph_request_deadline(accepted: Instant, length: u64) -> Instant {
    body_deadline(accepted, length, 1, GRAPH_BODY_FLOOR_BYTES_PER_SECOND)
}

/// The whole-request deadline of a task-route request (`/v1/vision/detect`) of `length` body
/// bytes accepted at `accepted`: [`TASK_BODY_GRACE_SECONDS`] after the head's second, then
/// [`TASK_BODY_FLOOR_BYTES_PER_SECOND`].
#[must_use]
pub fn task_request_deadline(accepted: Instant, length: u64) -> Instant {
    body_deadline(
        accepted,
        length,
        TASK_BODY_GRACE_SECONDS,
        TASK_BODY_FLOOR_BYTES_PER_SECOND,
    )
}

/// The whole deadline of writing a graph answer of `length` bytes that starts at `started`: one
/// second and the body floor over its length (critic review of `d4a44280`, finding 1).
/// Fail-closed like [`graph_request_deadline`].
#[must_use]
pub fn graph_answer_deadline(started: Instant, length: u64) -> Instant {
    let nanos = u128::from(length) * 1_000_000_000 / u128::from(GRAPH_BODY_FLOOR_BYTES_PER_SECOND);
    let budget = std::time::Duration::from_secs(1).saturating_add(std::time::Duration::from_nanos(
        u64::try_from(nanos).unwrap_or(u64::MAX),
    ));
    started.checked_add(budget).unwrap_or(started)
}

/// **`Expect: 100-continue`, answered once everything that refuses before the body has passed**
/// (critic review of `d4a44280`, finding 3). A client that waits for it would otherwise spend its
/// own wait (curl: one second) of the whole-request deadline before sending a byte. Any other
/// expectation is ignored, as RFC 9110 §10.1.1 allows a server that does not know it.
pub(crate) fn continue_if_expected(head: &HttpHead, stream: &mut TcpStream) -> ServingResult<()> {
    if !head
        .header("expect")
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("100-continue"))
    {
        return Ok(());
    }
    use std::io::Write as _;
    stream
        .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
        .map_err(|error| ServingRefusal::Transport {
            at: "100 Continue",
            kind: error.kind(),
        })
}

/// **The graph ports a server answers the binary routes with, and the one account they share**
/// (S4d E4): every graph of one CPU server runs on one device and draws from one
/// [`GraphCharges`] (S4-C32). The frame's own model name selects the graph, and with it the body
/// bound; the body is reserved from `account` before it is read and is the base the run grows.
pub struct GraphRoutes<'g> {
    pub(crate) account: Option<Arc<GraphCharges>>,
    pub(crate) graphs: Vec<&'g mut (dyn GraphModel + 'g)>,
}

impl<'g> GraphRoutes<'g> {
    /// No graph: the binary routes do not exist on this server.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            account: None,
            graphs: Vec::new(),
        }
    }

    /// The graphs this server answers, all funded from `account`.
    #[must_use]
    pub fn over(account: Arc<GraphCharges>, graphs: Vec<&'g mut (dyn GraphModel + 'g)>) -> Self {
        Self {
            account: Some(account),
            graphs,
        }
    }

    /// The route's body bound: for `/v1/tensors` the largest frame any served graph admits
    /// (ADR-0047 §2, checked against `Content-Length` before the name is read); for a task route
    /// the largest form, when a served graph holds a profile, and zero otherwise.
    pub(crate) fn route_bound(&self, route: GraphRoute) -> u64 {
        match route {
            GraphRoute::Tensors => self
                .graphs
                .iter()
                .map(|graph| graph.frame_bound())
                .max()
                .unwrap_or(0),
            GraphRoute::Detect | GraphRoute::Ocr => {
                if self.graphs.iter().any(|graph| graph.profile().is_some()) {
                    crate::graph::VISION_BODY_BOUND
                } else {
                    0
                }
            }
        }
    }
}

/// Every route this server answers, method and target, in the order [`ROUTES`] holds them.
///
/// Read off the table rather than written again, so an operator's startup line cannot fall behind
/// the one place that decides which targets exist. A server that announced one of its two routes
/// told an operator that the other was not there.
#[must_use]
pub fn answered_routes() -> Vec<(&'static str, &'static str)> {
    ROUTES
        .iter()
        .map(|(method, target, _)| (*method, *target))
        .collect()
}

/// The binary graph routes, method and target; answered by a server that holds graph ports.
#[must_use]
pub fn answered_graph_routes() -> Vec<(&'static str, &'static str)> {
    GRAPH_ROUTES
        .iter()
        .map(|(method, target, _)| (*method, *target))
        .collect()
}

/// One accepted connection, read and not yet served.
///
/// The transport is the seat's; the stream is the caller's. Both refer to the same socket — the
/// transport holds a handle cloned with `try_clone` — so a streamed answer and the refusal that may
/// follow it are written to one client, and `started` is what says which of the two is still
/// possible.
pub struct Accepted {
    pub request: ServingRequest,
    pub transport: Box<dyn OutputTransport>,
    pub stream: TcpStream,
    pub dialect: WireDialect,
    pub model: String,
    pub created: u64,
    pub started: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub streaming: bool,
    /// Whether the stream ends with a frame carrying the usage (`stream_options`).
    pub include_usage: bool,
    /// **The connection between its requests** (keep-alive): requests served before this one,
    /// whether this request lets it stay open, and bytes of the next request already read.
    /// [`KeptConnection::closing`] on a server without keep-alive.
    pub connection: KeptConnection,
}

/// **What a seated loop reads off one connection**: a request to seat, or a statistics ask to
/// answer on the spot.
pub enum Arrived {
    Request(Box<Accepted>),
    Stats(StatsAsk),
    /// `GET /v1/models` or `GET /v1/models/{id}`, answered like a statistics ask.
    Models(ModelsAsk),
    /// A transcription form, read whole under the speech bound.
    Speech(SpeechAsk),
}

/// What [`HttpServer::parse_read`] read: a text request, or the statistics route's credential.
enum Read {
    Text(Box<Parsed>),
    Stats(PresentedCredential),
    Models(PresentedCredential, Option<String>),
    Speech(SpeechAsk0),
}

/// A transcription form read off a connection, before the stream joins it.
struct SpeechAsk0 {
    credential: PresentedCredential,
    body: Vec<u8>,
    boundary: String,
    translate: bool,
    /// The body is a `/v1/audio/speech` JSON request.
    voice: bool,
}

/// Whether `head` is a speech upload's on a server whose speech routes exist (`speech_bound > 0`): read whole under
/// the speech bound by the loop ([`HttpServer::read_speech`]), never by a gatherer.
fn speech_head(head: &HttpHead, speech_bound: u64) -> bool {
    speech_bound > 0
        && [
            crate::speech_route::TRANSCRIPTIONS_ROUTE,
            crate::speech_route::TRANSLATIONS_ROUTE,
            crate::speech_route::SPEECH_ROUTE,
        ]
        .contains(&(head.method(), head.target()))
}

/// **A text request its gatherer read off the bytes it received** (ADR-0034 amendment of 2026-12-05): what the
/// loop's reader reads from the same carried bytes — the head, the route, the media type and the JSON, a refusal
/// among them — and, for a generation request, its prompt made ahead ([`crate::gathered_prompt::make_ahead`]).
/// The loop takes it in place of reading once its own checks of the connection passed
/// ([`HttpServer::read_arrival`]) and answers it exactly as it answers what it reads itself.
pub(crate) struct CarriedRead {
    /// Whether the request lets its connection carry another; `None` where its head did not parse.
    persistent: Option<bool>,
    /// The shape a refusal of it is written in.
    dialect: WireDialect,
    read: ServingResult<Read>,
    /// The bytes past the request (the beginning of a pipelining client's next one), as the loop's reader keeps
    /// them.
    leftover: Vec<u8>,
    /// The gathered-bytes budget's hold on a made prompt's tokens, given back when the loop takes the request.
    prompt_hold: Option<crate::gather::ByteHold>,
}

impl std::fmt::Debug for CarriedRead {
    // The request itself is left out: it holds the credential it presented.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CarriedRead")
            .field("persistent", &self.persistent)
            .field("dialect", &self.dialect)
            .field("read", &self.read.as_ref().map(|_| "read"))
            .field("leftover", &self.leftover.len())
            .field("prompt_hold", &self.prompt_hold)
            .finish()
    }
}

impl CarriedRead {
    /// The text request read, if one was.
    pub(crate) fn request(&self) -> Option<&ServingRequest> {
        match &self.read {
            Ok(Read::Text(parsed)) => Some(&parsed.request),
            _ => None,
        }
    }
}

#[cfg(test)]
impl CarriedRead {
    /// The text request read, or the refusal the loop writes for it.
    pub(crate) fn into_request(self) -> ServingResult<ServingRequest> {
        match self.read? {
            Read::Text(parsed) => Ok(parsed.request),
            Read::Stats(_) | Read::Models(..) | Read::Speech(_) => {
                panic!("a text request was carried")
            }
        }
    }
}

/// The bytes a gatherer received, served as the loop's reader serves a connection's carried bytes; `short` once a
/// read asks past them, where the loop's reader would have gone to the socket.
struct CarriedBytes<'b> {
    bytes: &'b [u8],
    served: usize,
    short: bool,
}

impl std::io::Read for CarriedBytes<'_> {
    fn read(&mut self, into: &mut [u8]) -> std::io::Result<usize> {
        let left = self.bytes.get(self.served..).unwrap_or_default();
        if left.is_empty() && !into.is_empty() {
            self.short = true;
        }
        let n = left.len().min(into.len());
        if let (Some(to), Some(from)) = (into.get_mut(..n), left.get(..n)) {
            to.copy_from_slice(from);
        }
        self.served += n;
        Ok(n)
    }
}

/// **Reads a text request off the bytes its gatherer received** (`bytes`: the request first, as the loop is handed
/// them), under the server's bounds `limits`, and makes a generation request's prompt with `makers`, its tokens
/// charged to `budget`. `None` where the loop reads it itself, as before: a speech upload, or a request whose reading
/// would ask the socket for more.
pub(crate) fn read_carried(
    bytes: &[u8],
    limits: &crate::gather::GatherLimits,
    makers: &crate::gathered_prompt::PromptMakers,
    budget: &crate::gather::GatheredBytes,
) -> Option<CarriedRead> {
    let mut reader = BufReader::new(CarriedBytes {
        bytes,
        served: 0,
        short: false,
    });
    let mut dialect = WireDialect::Native;
    let (persistent, read) = match HttpHead::read_from(&mut reader, &limits.http) {
        Err(refusal) => (None, Err(refusal)),
        Ok(head) if speech_head(&head, limits.speech_bound) => return None,
        Ok(head) => (
            Some(head.persistent()),
            HttpServer::parse_read(
                head,
                &mut reader,
                &mut dialect,
                &limits.http,
                &limits.body_limits,
            ),
        ),
    };
    if reader.get_ref().short {
        return None;
    }
    let mut leftover = reader.buffer().to_vec();
    leftover.extend_from_slice(
        reader
            .get_ref()
            .bytes
            .get(reader.get_ref().served..)
            .unwrap_or_default(),
    );
    let mut prompt_hold = None;
    let read = read.map(|read| match read {
        Read::Text(parsed) => {
            let mut parsed = *parsed;
            let (request, hold) =
                crate::gathered_prompt::make_ahead(parsed.request, makers, budget);
            parsed.request = request;
            prompt_hold = hold;
            Read::Text(Box::new(parsed))
        }
        other => other,
    });
    Some(CarriedRead {
        persistent,
        dialect,
        read,
        leftover,
        prompt_hold,
    })
}

/// What [`HttpServer::parse`] read off one connection, before the entry has seen any of it.
pub(crate) struct Parsed {
    request: ServingRequest,
    /// Whether this client asked for the answer as it is produced. Where that is decided differs by
    /// dialect and the reasoning is at the call site.
    streaming: bool,
    /// Whether the chat-completions stream ends with a frame carrying the usage.
    include_usage: bool,
    /// The model name the chat-completions shape echoes on every frame.
    model: String,
}

/// **The second an answer is created at**, read once from the clock the entry is authorised against and carried to
/// every frame of the answer. The entry refuses a request outright when secure time cannot be read, so a `0` here is a
/// value no answer is written with.
fn created_at(clock: &dyn SecureClock) -> u64 {
    clock.now().map_or(0, |now| now.seconds())
}

/// One served answer, and what it has to be written as.
///
/// The dialect and the two values the chat-completions shape repeats — the model name it echoes
/// and the second it was created at — travel with the outcome rather than being read a second time
/// where the answer is written. A second read of the clock would put a different `created` on a
/// stream's frames and its closing frame.
struct ServedAnswer {
    outcome: ServingOutcome,
    dialect: WireDialect,
    model: String,
    created: u64,
    /// The served graph's position in [`GraphRoutes`] and the route, when this answer is a graph's
    /// (S4d E3): a tensor frame named with that graph's model, or a task route's JSON answer.
    graph: Option<(usize, GraphRoute)>,
}

/// **How long a write to a client may make no progress** on a seated loop (TF-P02-104, doorway
/// check of 2026-11-04): two seconds. A client that connects and stops reading fills its socket
/// buffer and would otherwise hold the loop that steps every decode for the idle bound (10 s).
pub const WRITE_STALL: Duration = Duration::from_secs(2);

/// The HTTP transport over the serving entry.
#[derive(Debug)]
pub struct HttpServer {
    pub(crate) listener: TcpListener,
    pub(crate) limits: HttpLimits,
    pub(crate) body_limits: GrammarLimits,
    /// The longest upload `/v1/audio/transcriptions` takes; `0` is a server that has no speech
    /// model, for which the route does not exist.
    speech_bound: u64,
}

impl HttpServer {
    /// The longest speech upload this server takes (`0`: none).
    pub(crate) const fn speech_bound(&self) -> u64 {
        self.speech_bound
    }

    /// Binds the listener, refusing rather than panicking when the address is taken.
    pub fn bound(address: &str, limits: HttpLimits) -> ServingResult<Self> {
        let listener = TcpListener::bind(address).map_err(|error| ServingRefusal::Transport {
            at: "bind",
            kind: error.kind(),
        })?;
        Ok(Self {
            // **The parser may not be stricter than the transport that already accepted the
            // bytes.** It was: the transport took a megabyte and the JSON reader refused past
            // sixty-four kibibytes, because it carried a grammar's source bound. A body that got
            // this far is a body this server said it would read.
            body_limits: GrammarLimits::for_request_body(limits.max_body_bytes),
            listener,
            limits,
            speech_bound: 0,
        })
    }

    /// [`Self::with_speech_uploads`] on a server already built.
    pub fn set_speech_uploads(&mut self, bytes: u64) {
        self.speech_bound = bytes;
    }

    /// Serves `/v1/audio/transcriptions` with uploads of at most `bytes` (`0` turns the route off).
    #[must_use]
    pub const fn with_speech_uploads(mut self, bytes: u64) -> Self {
        self.speech_bound = bytes;
        self
    }

    /// The address the listener actually took, which for port `0` is the one the host chose.
    pub fn address(&self) -> ServingResult<SocketAddr> {
        self.listener
            .local_addr()
            .map_err(|error| ServingRefusal::Transport {
                at: "local address",
                kind: error.kind(),
            })
    }

    /// **Whether the listener waits for a connection or answers that there is none.**
    ///
    /// A blocking listener is what a loop that seats one connection before accepting the next
    /// wants: it has nothing else to do, and waiting costs nothing. A loop that is *stepping*
    /// requests cannot afford to wait, because the turn it spends in `accept` is a turn it owes the
    /// clients it already has — so it turns this off, and [`Self::accept_and_read`] answers
    /// `Ok(None)` instead of blocking.
    ///
    /// It is a property of the listener rather than an argument to the accept, because that is what
    /// the operating system offers: the flag lives on the socket. Setting it per call would be a
    /// pair of syscalls around every accept and would still be the same flag.
    pub fn listen_without_blocking(&self, without_blocking: bool) -> ServingResult<()> {
        self.listener
            .set_nonblocking(without_blocking)
            .map_err(|error| ServingRefusal::Transport {
                at: "the listener's blocking mode",
                kind: error.kind(),
            })
    }

    /// Accepts one connection, serves the request on it and writes the answer.
    ///
    /// Returns what the entry produced, so a caller — a test, or a CLI running a one-shot server —
    /// can look at the trace of a request that came in over a socket and compare it with one that
    /// did not.
    ///
    /// `graphs` are the graph ports the binary routes answer with ([`GraphRoutes::none`] for a
    /// server that holds none); a graph request is served whole, on this call (S4d E7).
    #[allow(clippy::too_many_arguments)]
    pub fn accept_one<R: FlowRuntime, E: EncoderModel, C: EmbeddingResultCache>(
        &self,
        entry: &mut ServingEntry,
        ports: &InstalledPorts<'_>,
        runtime: &mut R,
        encoder: &mut E,
        results: &mut C,
        graphs: &mut GraphRoutes<'_>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<Option<ServingOutcome>> {
        let (mut stream, _peer) =
            self.listener
                .accept()
                .map_err(|error| ServingRefusal::Transport {
                    at: "accept",
                    kind: error.kind(),
                })?;
        // The whole-request deadline of a graph route counts from here (S4d E5).
        let accepted = Instant::now();
        self.answer(
            &mut stream,
            accepted,
            entry,
            ports,
            runtime,
            encoder,
            results,
            graphs,
            clock,
            audit,
        )
    }

    /// **One connection on a server that holds tensor graphs only** (S4d E1, E7): [`Self::accept_one`]
    /// with the entry's text ports as [`GraphOnly`], each of which refuses by naming its missing
    /// port. A graph request is served whole on this call; a JSON request reaches the entry and
    /// is refused there, since a graph server's catalog resolves no text model.
    #[allow(clippy::too_many_arguments)]
    pub fn accept_graphs(
        &self,
        entry: &mut ServingEntry,
        ports: &InstalledPorts<'_>,
        graphs: &mut GraphRoutes<'_>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<Option<ServingOutcome>> {
        let (mut runtime, mut encoder, mut results) = (GraphOnly, GraphOnly, GraphOnly);
        self.accept_one(
            entry,
            ports,
            &mut runtime,
            &mut encoder,
            &mut results,
            graphs,
            clock,
            audit,
        )
    }

    /// **Accepts one connection and reads it, without serving it.**
    ///
    /// The door for a caller that seats requests instead of answering them where they arrive:
    /// everything that can refuse before the entry still refuses here, in the same order and with the
    /// same status, so a malformed request gets an answer rather than a dropped connection whichever
    /// loop is driving.
    ///
    /// What comes back carries the transport this connection's dialect calls for — an event stream
    /// that **owns** a handle on the socket for a client that asked for one, a collector otherwise —
    /// and a second handle the caller keeps for the one body or the refusal it may still have to
    /// write. `started` is shared between the two, because once the head has gone out of the
    /// transport a refusal can no longer be answered with a status and the caller has to know.
    ///
    /// Returns `Ok(None)` when the listener is non-blocking and nothing is waiting, which is how a
    /// single-threaded loop asks "is there a new client?" without giving up the turn it owes the
    /// clients it already has.
    pub fn accept_and_read(&self, clock: &dyn SecureClock) -> ServingResult<Option<Arrived>> {
        let (stream, _peer) = match self.listener.accept() {
            Ok(accepted) => accepted,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => return Ok(None),
            Err(error) => {
                return Err(ServingRefusal::Transport {
                    at: "accept",
                    kind: error.kind(),
                });
            }
        };
        self.read_connection(stream, KeptConnection::closing(), None, clock)
            .map(Some)
    }

    /// **Reads a connection a [`crate::keepalive::Doorway`] handed over** — newly accepted, or a
    /// kept one whose next request has begun — exactly as [`Self::accept_and_read`] reads a newly
    /// accepted one: the same bounds, the same order, the same refusals, each written as a status
    /// with `Connection: close`. A request its gatherer already read ([`CarriedRead`]) is taken as
    /// read, after the same checks of the connection.
    ///
    /// # Errors
    /// Every refusal before the entry, already written to the connection.
    pub fn read_arrival(
        &self,
        arrival: Arrival,
        clock: &dyn SecureClock,
    ) -> ServingResult<Arrived> {
        let Arrival {
            stream,
            connection,
            read,
            ..
        } = arrival;
        self.read_connection(stream, connection, read, clock)
    }

    /// **Reads a transcription form whole, under the speech bound**: the media type names a boundary,
    /// `Content-Length` is declared and within the bound before any body byte is read, and the body
    /// arrives under the task floor. The credential is only carried; the loop authenticates it
    /// before the form is opened.
    fn read_speech(
        &self,
        head: HttpHead,
        reader: &mut BufReader<DeadlineReader<'_>>,
    ) -> ServingResult<SpeechAsk0> {
        let accepted = Instant::now();
        let voice = head.target() == crate::speech_route::SPEECH_ROUTE.1;
        let boundary = if voice {
            if !head
                .header("content-type")
                .is_some_and(|media| media.trim_start().starts_with("application/json"))
            {
                return Err(ServingRefusal::UnsupportedMediaType {
                    named: head.header("content-type").unwrap_or("<absent>").to_owned(),
                });
            }
            String::new()
        } else {
            head.header("content-type")
                .and_then(crate::multipart::form_boundary)
                .ok_or_else(|| ServingRefusal::UnsupportedMediaType {
                    named: head.header("content-type").unwrap_or("<absent>").to_owned(),
                })?
                .to_owned()
        };
        let length = head
            .content_length()?
            .ok_or(ServingRefusal::BodyLengthNotDeclared)?;
        let bound = if voice {
            self.speech_bound
                .min(crate::speech_route::SPEECH_REQUEST_BYTES)
        } else {
            self.speech_bound
        };
        if length > bound {
            return Err(ServingRefusal::BodyTooLarge {
                bytes: length,
                limit: bound,
            });
        }
        let capacity = usize::try_from(length).map_err(|_| ServingRefusal::BodyTooLarge {
            bytes: length,
            limit: bound,
        })?;
        let mut body = Vec::new();
        body.try_reserve_exact(capacity)
            .map_err(|_| ServingRefusal::BodyAllocationRefused { bytes: length })?;
        body.resize(capacity, 0);
        continue_if_expected(&head, reader.get_mut().stream())?;
        crate::http::read_body_before(
            reader,
            &mut body,
            task_request_deadline(accepted, length),
            0,
            length,
        )?;
        Ok(SpeechAsk0 {
            credential: PresentedCredential::presented(head.bearer()),
            body,
            boundary,
            translate: head.target() == crate::speech_route::TRANSLATIONS_ROUTE.1,
            voice,
        })
    }

    /// **Answers a transcription ask the loop has authenticated** (`auth` is that result): the form
    /// is read, the named speech model runs, and the body or the typed refusal is written. The
    /// connection closes after it. Returns the refusal when there was one, for the loop's report.
    pub fn serve_speech(
        mut ask: SpeechAsk,
        auth: ServingResult<()>,
        models: &mut [&mut dyn crate::speech_route::SpeechModel],
    ) -> ServingResult<()> {
        let task = if ask.translate {
            tenta_whisper::Task::Translate
        } else {
            tenta_whisper::Task::Transcribe
        };
        let response = if ask.voice {
            auth.and_then(|()| crate::speech_route::answer_voice(&ask.body, models))
                .map(|answer| {
                    HttpResponse::bytes(answer.content_type, answer.body)
                        .with_license(answer.license)
                        .with_voice_notes(answer.seed, answer.audio_millis)
                })
        } else {
            auth.and_then(|()| {
                crate::speech_route::answer_form(&ask.body, &ask.boundary, task, models)
            })
            .map(|answer| HttpResponse::of(answer.content_type, answer.body))
        };
        match response {
            Ok(response) => {
                // A client that went away is not the server's problem.
                drop(response.write_to(&mut ask.stream));
                Ok(())
            }
            Err(refusal) => {
                drop(crate::speech_route::refusal_response(&refusal).write_to(&mut ask.stream));
                Err(refusal)
            }
        }
    }

    /// One connection's request, read on the calling thread (the text loop, R8), or taken as its
    /// gatherer read it off the same bytes (`carried`).
    fn read_connection(
        &self,
        mut stream: TcpStream,
        mut connection: KeptConnection,
        carried: Option<CarriedRead>,
        clock: &dyn SecureClock,
    ) -> ServingResult<Arrived> {
        let mut dialect = WireDialect::Native;
        let started = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        // A seated loop serves text only: a graph route is answered whole by `accept_one` on a
        // server that holds graphs, and a CPU process never mixes the two (S4d E1, E7). Here the
        // binary routes do not exist, as on every server without graph ports.
        let carry = std::mem::take(&mut connection.carry);
        // The loop has the bytes now: the gatherers' budget gets them back.
        connection.held = None;
        let parsed = Self::bound_in_time(&stream, &self.limits).and_then(|()| {
            // A seated loop writes every answer itself, so a client that stops reading must not
            // hold it for the transport's idle bound: a write that makes no progress for
            // `WRITE_STALL` fails and the request is cancelled as a departed client's is.
            stream
                .set_write_timeout(Some(WRITE_STALL))
                .map_err(|error| ServingRefusal::Transport {
                    at: "write deadline",
                    kind: error.kind(),
                })?;
            // Read by its gatherer off the bytes this reader would have served: what it read stands.
            if let Some(carried) = carried {
                if let Some(persistent) = carried.persistent {
                    connection.persistent = persistent;
                }
                dialect = carried.dialect;
                connection.carry = carried.leftover;
                return carried.read;
            }
            // Without a deadline the reader is the socket under its idle bound, as it always was;
            // it serves the bytes a pipelining client sent with the previous request first (K7).
            let mut reader =
                BufReader::new(DeadlineReader::new(&mut stream, self.idle()).carrying(carry));
            let head = HttpHead::read_from(&mut reader, &self.limits)?;
            connection.persistent = head.persistent();
            let parsed = if speech_head(&head, self.speech_bound) {
                self.read_speech(head, &mut reader).map(Read::Speech)
            } else {
                Self::parse_read(
                    head,
                    &mut reader,
                    &mut dialect,
                    &self.limits,
                    &self.body_limits,
                )
            };
            connection.carry = leftover(reader);
            parsed
        });
        let parsed = match parsed {
            Ok(Read::Text(parsed)) => *parsed,
            Ok(Read::Speech(read)) => {
                return Ok(Arrived::Speech(SpeechAsk {
                    credential: read.credential,
                    body: read.body,
                    boundary: read.boundary,
                    translate: read.translate,
                    voice: read.voice,
                    stream,
                    connection,
                }));
            }
            Ok(Read::Stats(credential)) => {
                return Ok(Arrived::Stats(StatsAsk {
                    credential,
                    stream,
                    connection,
                }));
            }
            Ok(Read::Models(credential, id)) => {
                return Ok(Arrived::Models(ModelsAsk {
                    credential,
                    id,
                    stream,
                    connection,
                }));
            }
            Err(refusal) => {
                // Nothing has been written yet — the head is spent only by a fragment — so the
                // refusal is a status, exactly as it is on the one-request path.
                let response = refusal_response(&refusal, dialect);
                let _written = response.write_to(&mut stream);
                return Err(refusal);
            }
        };
        let created = created_at(clock);
        let writer = stream
            .try_clone()
            .map_err(|error| ServingRefusal::Transport {
                at: "the second handle a seated connection needs",
                kind: error.kind(),
            })?;
        let transport: Box<dyn OutputTransport> = if parsed.streaming {
            Box::new(
                EventStreamTransport::owning(
                    BoundedWrite::new(writer),
                    std::sync::Arc::clone(&started),
                    dialect,
                    &parsed.model,
                    created,
                )
                .finding_calls(crate::tool_calls::ToolSchemas::of(parsed.request.tools()))
                .including_usage(parsed.include_usage),
            )
        } else {
            // A plain request writes nothing until the end, so a departed client is found by
            // asking its connection (`WatchedTransport`); a connection that cannot be cloned
            // again is served unwatched, as it was.
            match stream.try_clone() {
                Ok(probe) => Box::new(crate::transport::WatchedTransport::over(
                    CollectingTransport::new(),
                    probe,
                )),
                Err(_) => Box::new(CollectingTransport::new()),
            }
        };
        Ok(Arrived::Request(Box::new(Accepted {
            request: parsed.request,
            transport,
            stream,
            dialect,
            model: parsed.model,
            created,
            started,
            streaming: parsed.streaming,
            include_usage: parsed.include_usage,
            connection,
        })))
    }

    /// Serves one already-accepted connection.
    #[allow(clippy::too_many_arguments)]
    fn answer<R: FlowRuntime, E: EncoderModel, C: EmbeddingResultCache>(
        &self,
        stream: &mut TcpStream,
        accepted: Instant,
        entry: &mut ServingEntry,
        ports: &InstalledPorts<'_>,
        runtime: &mut R,
        encoder: &mut E,
        results: &mut C,
        graphs: &mut GraphRoutes<'_>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<Option<ServingOutcome>> {
        // Everything that can refuse before the entry is refused here, and the answer is written
        // whatever happened: a client that sent something malformed gets a status, not a dropped
        // connection.
        //
        // The idle bound goes on **before** the first read, so a connection that never sends a
        // byte is refused by the reader rather than owning the accept loop.
        //
        // `started` is the one thing this function has to know that it cannot see: whether a
        // response head has already gone down the socket. A streamed answer spends the status on
        // its first fragment, so from that instant a refusal can no longer be *answered* with a
        // status and has to be written into the stream. It is set by
        // [`crate::stream::EventStreamTransport`] and read here, in both arms, because both arms
        // can be reached after the head has left.
        let mut started = false;
        // Which shape a **refusal** is written in. It is set the instant the route is resolved and
        // read here, because a body this server could not read is still a body that arrived on a
        // route, and answering a client of one shape in the other shape's error object would leave
        // it with an error it cannot surface.
        let mut dialect = WireDialect::Native;
        // Whether the request was routed to a graph route, whose refusal is written before its
        // body is read and so is followed by a lingering close (critic finding 3).
        let mut lingering = false;
        let outcome = Self::bound_in_time(stream, &self.limits).and_then(|()| {
            self.serve_stream(
                stream,
                accepted,
                &mut started,
                &mut dialect,
                &mut lingering,
                entry,
                ports,
                runtime,
                encoder,
                results,
                graphs,
                clock,
                audit,
            )
        });
        match outcome {
            Ok(served) => {
                if let Some((index, route)) = served.graph {
                    let model = graphs.graphs.get(index).map_or("", |graph| graph.model());
                    // A client that stops reading is cut at the answer's own deadline; the
                    // answer, and the funding it holds, go with this call's error.
                    match route {
                        GraphRoute::Tensors => {
                            Self::write_graph_answer(
                                stream,
                                &served.outcome,
                                model,
                                self.idle(),
                                graph_answer_deadline,
                                false,
                            )?;
                        }
                        GraphRoute::Ocr => {
                            return Err(ServingRefusal::TaskNotServed {
                                task: crate::ocr::VISION_OCR_TASK,
                            });
                        }
                        GraphRoute::Detect => {
                            let account = graphs.account.clone();
                            Self::write_detection_answer(
                                stream,
                                &served.outcome,
                                model,
                                account.as_ref(),
                                self.idle(),
                                graph_answer_deadline,
                                false,
                            )?;
                        }
                    }
                    return Ok(Some(served.outcome));
                }
                // A streamed answer has already written its head, its fragments and its closing
                // event. Writing a second body here would be two answers on one connection.
                if !started {
                    Self::write_answer(stream, &served)?;
                }
                Ok(Some(served.outcome))
            }
            Err(refusal) => {
                if started {
                    // Writing the event may itself fail on a socket whose peer is gone. The
                    // original refusal is what is returned either way.
                    let _written = write_error_event(stream, &refusal, dialect);
                } else {
                    let response = refusal_response(&refusal, dialect);
                    // Writing the refusal may itself fail on a closed socket. The original refusal
                    // is what is returned: the transport failure is a consequence of it, not the
                    // reason.
                    let _written = response.write_to(stream);
                    if lingering {
                        linger(stream);
                    }
                }
                Err(refusal)
            }
        }
    }

    /// **Everything a request is before the entry sees it**, split out so a caller that seats the
    /// request instead of serving it on the spot reads it the same way.
    ///
    /// The order is the contract and it is the order it always was: the route decides the dialect
    /// before anything else, because a body this server could not read is still a body that arrived
    /// on a route and answering it in the other shape's error object leaves a client with an error it
    /// cannot surface. Then the media type, then the credential, then the body.
    fn parse<S: std::io::Read>(
        &self,
        head: HttpHead,
        reader: &mut BufReader<S>,
        dialect: &mut WireDialect,
    ) -> ServingResult<Parsed> {
        // The JSON routes read their body as they always did, under their own bound; only the
        // graph routes are decided from the head before the body (`serve_graph_route`).
        let http = HttpRequest::with_body(head, reader, &self.limits)?;
        Self::parse_request(&http, dialect, &self.body_limits)
    }

    /// [`Self::parse`] for a loop that can also answer the statistics route: that one request is
    /// not a [`ServingRequest`], so it comes back as the credential it presented. Under a server's
    /// bounds and nothing else of it, so a gatherer reads a request with it as the loop does
    /// ([`read_carried`]).
    fn parse_read<S: std::io::Read>(
        head: HttpHead,
        reader: &mut BufReader<S>,
        dialect: &mut WireDialect,
        limits: &HttpLimits,
        body_limits: &GrammarLimits,
    ) -> ServingResult<Read> {
        let http = HttpRequest::with_body(head, reader, limits)?;
        if (http.method(), http.target()) == STATS_ROUTE {
            *dialect = WireDialect::Native;
            return Ok(Read::Stats(PresentedCredential::presented(http.bearer())));
        }
        if http.method() == MODELS_ROUTE.0 {
            let id = model_id_of(http.target());
            if id.is_some() || http.target() == MODELS_ROUTE.1 {
                *dialect = WireDialect::ChatCompletions;
                return Ok(Read::Models(
                    PresentedCredential::presented(http.bearer()),
                    id,
                ));
            }
        }
        Self::parse_request(&http, dialect, body_limits).map(|parsed| Read::Text(Box::new(parsed)))
    }

    /// [`Self::parse`] after the body is read: the route, the media type, the credential and the
    /// dialect's reader, under the JSON bound `body_limits`. Shared with a receiving server's loop
    /// (S4d2), whose reader thread reads the request and whose loop parses and serves it.
    pub(crate) fn parse_request(
        http: &HttpRequest,
        dialect: &mut WireDialect,
        body_limits: &GrammarLimits,
    ) -> ServingResult<Parsed> {
        let Some((_, _, resolved)) = ROUTES
            .iter()
            .find(|(method, target, _)| http.method() == *method && http.target() == *target)
        else {
            return Err(ServingRefusal::NoSuchRoute {
                method: http.method().to_owned(),
                target: http.target().to_owned(),
            });
        };
        *dialect = *resolved;
        // The statistics route is answered only by a loop that reports ([`Self::parse_read`]);
        // reaching it here is a server that does not, for which the target does not exist.
        if [STATS_ROUTE, MODELS_ROUTE].contains(&(http.method(), http.target())) {
            return Err(ServingRefusal::NoSuchRoute {
                method: http.method().to_owned(),
                target: http.target().to_owned(),
            });
        }
        match http.header("content-type") {
            Some(named) if named.starts_with("application/json") => {}
            Some(named) => {
                return Err(ServingRefusal::UnsupportedMediaType {
                    named: named.to_owned(),
                });
            }
            None => {
                return Err(ServingRefusal::UnsupportedMediaType {
                    named: "<absent>".to_owned(),
                });
            }
        }
        let credential = PresentedCredential::presented(http.bearer());
        // One reader per dialect, one request type out of both. Everything after this line is
        // identical for the two routes.
        //
        // Which transport the outbox dispatches into is the **only** other thing this branch
        // decides, and where it is decided differs by dialect because the two shapes ask for a
        // stream in different places. The native route reads `Accept`, before the credential and
        // before the body, because there it is a property of the connection. The
        // chat-completions shape defines `stream` as a field of the request, so on that route the
        // field is the answer and `Accept` is not consulted: a client that asked for `stream:
        // false` while advertising `text/event-stream` gets one object, which is what the shape it
        // chose says it gets. Neither flag reaches `ServingRequest`, and neither reaches the core.
        let (request, streaming, include_usage) = match *dialect {
            WireDialect::Native => (
                read_request(http.body(), credential, body_limits)?,
                asks_for_event_stream(http.header("accept")),
                false,
            ),
            WireDialect::ChatCompletions => {
                let intake = read_chat_completions(http.body(), credential, body_limits)?;
                (
                    intake.request().clone(),
                    intake.stream(),
                    intake.include_usage(),
                )
            }
            // An encoder answer is one object: neither encoder shape defines a stream.
            WireDialect::Embeddings { .. } => {
                let (request, encoding) = read_embeddings(http.body(), credential, body_limits)?;
                *dialect = WireDialect::Embeddings { encoding };
                (request, false, false)
            }
            WireDialect::Rerank { .. } => {
                let (request, top_n) = read_rerank(http.body(), credential, body_limits)?;
                *dialect = WireDialect::Rerank { top_n };
                (request, false, false)
            }
        };
        let model = request.model().to_owned();
        Ok(Parsed {
            request,
            streaming,
            include_usage,
            model,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn serve_stream<R: FlowRuntime, E: EncoderModel, C: EmbeddingResultCache>(
        &self,
        stream: &mut TcpStream,
        accepted: Instant,
        started: &mut bool,
        dialect: &mut WireDialect,
        lingering: &mut bool,
        entry: &mut ServingEntry,
        ports: &InstalledPorts<'_>,
        runtime: &mut R,
        encoder: &mut E,
        results: &mut C,
        graphs: &mut GraphRoutes<'_>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<ServedAnswer> {
        let parsed = {
            let holds_graphs = graphs.account.is_some() && !graphs.graphs.is_empty();
            let mut reader = BufReader::new(DeadlineReader::new(&mut *stream, self.idle()));
            // **A graph server bounds every head in time from accept** (critic finding 1): the
            // head is read before its route is known, and on a server that holds graphs a head
            // that trickles inside the idle bound would otherwise hold the one loop for as long as
            // its 24 KiB take. A text server reads its heads exactly as before.
            let head_deadline = holds_graphs
                .then(|| accepted.checked_add(Duration::from_secs(GRAPH_HEAD_SECONDS)))
                .flatten();
            if holds_graphs {
                // An unrepresentable deadline is fail-closed: `accepted`, already past.
                reader
                    .get_mut()
                    .set_deadline(Some(head_deadline.unwrap_or(accepted)))
                    .map_err(|error| ServingRefusal::Transport {
                        at: "read deadline",
                        kind: error.kind(),
                    })?;
            }
            let head = match HttpHead::read_from(&mut reader, &self.limits) {
                Ok(head) => head,
                Err(ServingRefusal::Transport { kind, .. })
                    if matches!(
                        kind,
                        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                    ) && reader
                        .get_ref()
                        .deadline()
                        .is_some_and(|deadline| Instant::now() >= deadline) =>
                {
                    return Err(ServingRefusal::RequestDeadlineExceeded {
                        at: "head",
                        received: 0,
                        expected: 0,
                    });
                }
                Err(refusal) => return Err(refusal),
            };
            let graph_route = GRAPH_ROUTES
                .iter()
                .find(|(method, target, _)| head.method() == *method && head.target() == *target)
                .map(|(_, _, route)| *route);
            match graph_route {
                Some(route) if holds_graphs => {
                    // A refusal written before the body is read leaves body bytes pending only
                    // when the head declares some (critic review of `a9a65652`, finding 4).
                    *lingering = head.content_length().ok().flatten().is_some_and(|n| n > 0);
                    return self.serve_graph_route(
                        route, reader, head, accepted, entry, ports, runtime, encoder, results,
                        graphs, clock, audit,
                    );
                }
                _ => {
                    reader.get_mut().set_deadline(None).map_err(|error| {
                        ServingRefusal::Transport {
                            at: "read deadline",
                            kind: error.kind(),
                        }
                    })?;
                    self.parse(head, &mut reader, dialect)?
                }
            }
        };
        let Parsed {
            request,
            streaming,
            include_usage,
            model,
        } = parsed;
        let created = created_at(clock);

        // One entry, one call, two sinks. Everything the request travels through — admission,
        // tokenization, the plan, sampling, detokenization, the commit and the outbox — is the same
        // code in both arms; what differs is where `OutboxDispatcher` puts a fragment it has
        // already decided to release. A second `serve` here, or a second composition, would be the
        // second path `ADR-0004` point 1 forbids.
        if streaming {
            let mut events = match *dialect {
                // Neither encoder shape asks for a stream, so `streaming` is never true for one;
                // the arm exists for exhaustiveness and takes the native stream's shape.
                WireDialect::Native
                | WireDialect::Embeddings { .. }
                | WireDialect::Rerank { .. } => EventStreamTransport::over(stream, started),
                WireDialect::ChatCompletions => {
                    EventStreamTransport::chat_completions(stream, started, &model, created)
                        .finding_calls(crate::tool_calls::ToolSchemas::of(request.tools()))
                        .including_usage(include_usage)
                }
            };
            let served = entry.serve(
                &request,
                ports,
                runtime,
                encoder,
                results,
                // The JSON routes build no tensor-graph request (the native grammar refuses the
                // class), so this server installs no graph port; the binary route is S4d's.
                None,
                clock,
                audit,
                &mut events,
            )?;
            // A client that went away mid-stream is not a refusal of the request: the request ran,
            // committed and finalised through steps 24 to 26 like any other. It is a **transport**
            // failure, and it surfaces here because the closing event cannot be written either —
            // the first failed write latched, so `finish` reports the same `ErrorKind` the fragment
            // met. The operator's log then says the answer never landed, which is the true thing to
            // say about it.
            events.finish(&served)?;
            return Ok(ServedAnswer {
                outcome: served,
                dialect: *dialect,
                model,
                created,
                graph: None,
            });
        }

        // The transport the outbox dispatches into for a client that asked for one body. It
        // collects, and `Self::write_answer` writes what it collected once the run has finished —
        // which is what this server did for every client before an event stream was an option, and
        // is byte for byte what such a client still gets.
        let mut collected = CollectingTransport::new();
        let served = entry.serve(
            &request,
            ports,
            runtime,
            encoder,
            results,
            None,
            clock,
            audit,
            &mut collected,
        )?;
        Ok(ServedAnswer {
            outcome: served,
            dialect: *dialect,
            model,
            created,
            graph: None,
        })
    }

    /// **A graph route, from its head to the entry's answer** (ADR-0047 §2–3, S4d E4/E5).
    ///
    /// Everything that can refuse before the body refuses before a body byte is read, in this
    /// order: the head's own deadline (one second from accept), the media type, the credential
    /// (the entry's gate, a check only), a declared `Content-Length`, and that length against the
    /// route's bound over every served graph. Then the body is **reserved at `Content-Length`**
    /// from the graphs' one account, allocated once at exactly that length, and received under
    /// the whole-request deadline: first the ≤ 288-byte prefix, whose name selects the graph and
    /// its tighter bound, then the rest. The body and its reservation move into the one request
    /// value; the run grows that reservation instead of reserving beside it, and both are given
    /// back when the request is dropped — before the answer is written. Every refusal gives the
    /// reservation back where it is raised.
    #[allow(clippy::too_many_arguments)]
    fn serve_graph_route<R: FlowRuntime, E: EncoderModel, C: EmbeddingResultCache>(
        &self,
        route: GraphRoute,
        mut reader: BufReader<DeadlineReader<'_>>,
        head: HttpHead,
        accepted: Instant,
        entry: &mut ServingEntry,
        ports: &InstalledPorts<'_>,
        runtime: &mut R,
        encoder: &mut E,
        results: &mut C,
        graphs: &mut GraphRoutes<'_>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<ServedAnswer> {
        let Some(account) = graphs.account.clone() else {
            return Err(ServingRefusal::PortNotInstalled {
                port: "the graph account",
            });
        };
        if accepted.elapsed() > std::time::Duration::from_secs(GRAPH_HEAD_SECONDS) {
            return Err(ServingRefusal::RequestDeadlineExceeded {
                at: "head",
                received: 0,
                expected: head.content_length().ok().flatten().unwrap_or(0),
            });
        }
        let media = head
            .header("content-type")
            .map(|named| named.split(';').next().unwrap_or_default().trim());
        let unsupported = || ServingRefusal::UnsupportedMediaType {
            named: head.header("content-type").unwrap_or("<absent>").to_owned(),
        };
        // A task route reads a form, whose boundary its media type names.
        let boundary = match route {
            GraphRoute::Tensors => match media {
                Some(named) if named.eq_ignore_ascii_case(TENSOR_FRAME_MEDIA_TYPE) => None,
                Some(_) | None => return Err(unsupported()),
            },
            GraphRoute::Detect | GraphRoute::Ocr => Some(
                head.header("content-type")
                    .and_then(crate::multipart::form_boundary)
                    .ok_or_else(unsupported)?,
            ),
        };
        // The inline path serves one model a request; the OCR route needs two and is answered by the receiving server alone.
        if route == GraphRoute::Ocr {
            return Err(ServingRefusal::TaskNotServed {
                task: crate::ocr::VISION_OCR_TASK,
            });
        }
        // The full authentication — expiry and the policy in force included — before anything
        // the body or its name could reveal (critic finding 2); no context is opened.
        let credential = PresentedCredential::presented(head.bearer());
        entry.check_credential(&credential, ports, clock, audit)?;
        let length = head
            .content_length()?
            .ok_or(ServingRefusal::BodyLengthNotDeclared)?;
        let route_bound = graphs.route_bound(route);
        if route.is_task() && route_bound == 0 {
            return Err(ServingRefusal::TaskNotServed {
                task: crate::entry::VISION_DETECT_TASK,
            });
        }
        if length > route_bound {
            return Err(ServingRefusal::BodyTooLarge {
                bytes: length,
                limit: route_bound,
            });
        }
        let capacity = usize::try_from(length).map_err(|_| ServingRefusal::BodyTooLarge {
            bytes: length,
            limit: route_bound,
        })?;
        let deadline = match route {
            GraphRoute::Tensors => graph_request_deadline(accepted, length),
            GraphRoute::Detect | GraphRoute::Ocr => task_request_deadline(accepted, length),
        };
        // Funded before it is allocated, and given back on every path below by its drop.
        let funding = account.reserve_transient(length).map_err(body_refusal)?;
        let mut body = Vec::new();
        body.try_reserve_exact(capacity)
            .map_err(|_| ServingRefusal::BodyAllocationRefused { bytes: length })?;
        body.resize(capacity, 0);
        // Everything that refuses before the body has refused: a client that waits for
        // `100 Continue` may send it now (critic finding 3).
        continue_if_expected(&head, reader.get_mut().stream())?;
        if let Some(boundary) = boundary {
            // A task route: the whole form under the deadline, then its fields, read in place.
            read_body_before(&mut reader, &mut body, deadline, 0, length)?;
            drop(reader);
            let (index, model, task) = {
                let form = crate::multipart::DetectionForm::read(&body, boundary)?;
                // A declared image type must agree with the file's own first bytes; any other
                // declaration (or none) leaves the file to name itself. Checked before the model
                // name, because it does not depend on it (critic review of `a9a65652`, finding 5).
                let sniffed = tenta_tensor_processors::ImageFormat::sniff(
                    body.get(form.file.clone()).unwrap_or_default(),
                );
                let declared = form
                    .file_type
                    .map(|t| t.split(';').next().unwrap_or_default().trim());
                let disagrees = match declared {
                    Some(t) if t.eq_ignore_ascii_case("image/jpeg") => {
                        sniffed != Some(tenta_tensor_processors::ImageFormat::Jpeg)
                    }
                    Some(t) if t.eq_ignore_ascii_case("image/png") => {
                        sniffed != Some(tenta_tensor_processors::ImageFormat::Png)
                    }
                    _ => false,
                };
                if disagrees {
                    return Err(ServingRefusal::UnsupportedMediaType {
                        named: form.file_type.unwrap_or_default().to_owned(),
                    });
                }
                let index = graphs
                    .graphs
                    .iter()
                    .position(|graph| graph.model() == form.model)
                    .ok_or_else(|| ServingRefusal::RequestFieldUnknownVariant {
                        field: "model",
                        named: form.model.to_owned(),
                        known: Vec::new(),
                    })?;
                // Another tenant's model is refused exactly as no model is (finding 5).
                entry.check_model_visible(&credential, form.model, ports, clock, audit)?;
                (
                    index,
                    form.model.to_owned(),
                    crate::request::DetectionTask {
                        start: form.file.start,
                        end: form.file.end,
                        score_threshold: form.score_threshold,
                        iou_threshold: form.iou_threshold,
                    },
                )
            };
            let request =
                ServingRequest::received_detection(credential, &model, body, funding, task)?;
            let created = clock.now().map_or(0, |now| now.seconds());
            let Some(graph) = graphs.graphs.get_mut(index) else {
                return Err(ServingRefusal::PortNotInstalled {
                    port: "tensor graph",
                });
            };
            let mut transport = CollectingTransport::new();
            let outcome = entry.serve(
                &request,
                ports,
                runtime,
                encoder,
                results,
                Some(&mut **graph),
                clock,
                audit,
                &mut transport,
            )?;
            // The form and its reservation go now, before the answer is written.
            drop(request);
            return Ok(ServedAnswer {
                outcome,
                dialect: WireDialect::Native,
                model,
                created,
                graph: Some((index, route)),
            });
        }
        let prefix = capacity.min(MAX_FRAME_PREFIX_BYTES);
        let (named, rest) = body.split_at_mut(prefix);
        read_body_before(&mut reader, named, deadline, 0, length)?;
        let index = {
            let model =
                TensorFrame::prefix_model(named).map_err(|_| ServingRefusal::TensorFrame)?;
            let index = graphs
                .graphs
                .iter()
                .position(|graph| graph.model() == model)
                // No list of the served names: a route answers what it was asked, not what else
                // it holds (critic finding 2).
                .ok_or_else(|| ServingRefusal::RequestFieldUnknownVariant {
                    field: "model",
                    named: model.to_owned(),
                    known: Vec::new(),
                })?;
            // Another tenant's model is refused exactly as no model is, before its own bound
            // could tell the two apart (critic review of `a9a65652`, finding 5).
            entry.check_model_visible(&credential, model, ports, clock, audit)?;
            index
        };
        let bound = graphs
            .graphs
            .get(index)
            .map_or(0, |graph| graph.frame_bound());
        if length > bound {
            return Err(ServingRefusal::BodyTooLarge {
                bytes: length,
                limit: bound,
            });
        }
        read_body_before(&mut reader, rest, deadline, prefix as u64, length)?;
        drop(reader);
        let request = ServingRequest::received_tensor_graph(credential, body, funding)?;
        let created = clock.now().map_or(0, |now| now.seconds());
        let Some(graph) = graphs.graphs.get_mut(index) else {
            return Err(ServingRefusal::PortNotInstalled {
                port: "tensor graph",
            });
        };
        let mut transport = CollectingTransport::new();
        let outcome = entry.serve(
            &request,
            ports,
            runtime,
            encoder,
            results,
            Some(&mut **graph),
            clock,
            audit,
            &mut transport,
        )?;
        // The body and its reservation go now, before the answer is written.
        drop(request);
        Ok(ServedAnswer {
            outcome,
            dialect: WireDialect::Native,
            model: String::new(),
            created,
            graph: Some((index, route)),
        })
    }

    /// **A tensor-graph answer as one canonical frame** (S4d E3): named with the served model, the
    /// outputs in port order with the extents and bytes the run wrote, status 200 and the frame
    /// media type. The response head and the frame's envelope are built in fixed stack buffers
    /// and the payloads are written from the answer's own buffers in one vectored stream, so
    /// serialization allocates nothing beside the answer's funded bytes. A frame that cannot be
    /// built (more than 32 outputs, a rank past eight) is the host's fault: 500, written before
    /// any answer byte.
    pub(crate) fn write_graph_answer(
        stream: &mut TcpStream,
        outcome: &ServingOutcome,
        model: &str,
        idle: Option<Duration>,
        answer_deadline: fn(Instant, u64) -> Instant,
        keep: bool,
    ) -> ServingResult<()> {
        let built = match outcome {
            ServingOutcome::Graph(answer) => answer.as_frame(model),
            _ => Err(ServingRefusal::WrongAnswerClass {
                subject: "a text answer cannot be written as a tensor frame",
            }),
        };
        let frame = match built {
            Ok(frame) => frame,
            Err(refusal) => {
                let _written = refusal_response(&refusal, WireDialect::Native).write_to(stream);
                return Err(refusal);
            }
        };
        let mut head = [0_u8; 192];
        let length = {
            use std::io::Write as _;
            let mut cursor = std::io::Cursor::new(&mut head[..]);
            write!(
                cursor,
                "HTTP/1.1 200 OK\r\nContent-Type: {TENSOR_FRAME_MEDIA_TYPE}\r\nContent-Length: \
                 {}\r\nConnection: {}\r\n\r\n",
                frame.encoded_len(),
                connection_token(keep)
            )
            .map_err(|error| ServingRefusal::Transport {
                at: "response head",
                kind: error.kind(),
            })?;
            usize::try_from(cursor.position()).unwrap_or(0)
        };
        // **The answer has a whole deadline of its own** (critic finding 1): one second and the
        // 50 MB/s floor over its length, every write bounded by what is left. A client that
        // stops reading is cut there, not after one idle bound per write.
        let deadline = answer_deadline(Instant::now(), frame.encoded_len() as u64);
        let mut sink = DeadlineWriter::new(stream, deadline, idle);
        frame
            .write_after(head.get(..length).unwrap_or_default(), &mut sink)
            .map_err(|error| ServingRefusal::Transport {
                at: if Instant::now() >= deadline {
                    "graph answer deadline"
                } else {
                    "graph answer"
                },
                kind: error.kind(),
            })
    }

    /// The connection's idle bound, `None` for the deliberate `0`.
    pub(crate) fn idle(&self) -> Option<Duration> {
        match self.limits.max_idle_millis {
            0 => None,
            millis => Some(Duration::from_millis(millis)),
        }
    }

    /// **A task route's JSON answer** (S4d step 4): [`crate::wire::write_detection`] into a
    /// string whose bound is reserved from the graph account before it is allocated, written under
    /// the answer's whole deadline, the reservation given back after the write.
    pub(crate) fn write_detection_answer(
        stream: &mut TcpStream,
        outcome: &ServingOutcome,
        model: &str,
        account: Option<&Arc<GraphCharges>>,
        idle: Option<Duration>,
        answer_deadline: fn(Instant, u64) -> Instant,
        keep: bool,
    ) -> ServingResult<()> {
        let built = (|| {
            let ServingOutcome::Graph(answer) = outcome else {
                return Err(ServingRefusal::WrongAnswerClass {
                    subject: "a text answer cannot be written as a detection",
                });
            };
            let detected = answer.detection().ok_or(ServingRefusal::WrongAnswerClass {
                subject: "a raw graph answer cannot be written as a detection",
            })?;
            let account = account.ok_or(ServingRefusal::PortNotInstalled {
                port: "the graph account",
            })?;
            let bound =
                crate::wire::detection_json_bound(model.len(), detected.answer().detections.len());
            let funding = account
                .reserve_transient(bound as u64)
                .map_err(body_refusal)?;
            let mut text = String::new();
            text.try_reserve_exact(bound)
                .map_err(|_| ServingRefusal::BodyAllocationRefused {
                    bytes: bound as u64,
                })?;
            crate::wire::write_detection(
                model,
                answer.request().get(),
                detected,
                answer.run_wall(),
                &mut text,
            )
            .map_err(|_| ServingRefusal::Processor {
                rule: "the detection answer",
            })?;
            if text.len() > bound {
                return Err(ServingRefusal::Processor {
                    rule: "the detection answer exceeded its bound",
                });
            }
            Ok((text, funding))
        })();
        let (text, funding) = match built {
            Ok(built) => built,
            Err(refusal) => {
                let _written = refusal_response(&refusal, WireDialect::Native).write_to(stream);
                return Err(refusal);
            }
        };
        let response = HttpResponse::json(200, "OK", text).keeping_alive(keep);
        let deadline = answer_deadline(Instant::now(), response.body().len() as u64);
        let mut sink = DeadlineWriter::new(stream, deadline, idle);
        let written = response.write_to(&mut sink);
        drop(response);
        drop(funding);
        written
    }

    /// **A finished JSON answer of a task route** (TF-P02-080 S8): the text, built under its funded bound, written under the
    /// answer's whole deadline, the reservation given back after the write.
    pub(crate) fn write_json_answer(
        stream: &mut TcpStream,
        text: String,
        funding: crate::graph_charges::TransientCharge,
        idle: Option<Duration>,
        answer_deadline: fn(Instant, u64) -> Instant,
        keep: bool,
    ) -> ServingResult<()> {
        let response = HttpResponse::json(200, "OK", text).keeping_alive(keep);
        let deadline = answer_deadline(Instant::now(), response.body().len() as u64);
        let mut sink = DeadlineWriter::new(stream, deadline, idle);
        let written = response.write_to(&mut sink);
        drop(response);
        drop(funding);
        written
    }

    /// **A JSON request a receiving server's reader read, served on the loop** (S4d2, PM decision
    /// R8): parsed exactly as [`Self::parse`] parses it, sent to the one entry, and rendered into
    /// the bytes the reader writes — the same status and body this server writes for it on its
    /// own loop. A graph server's catalog resolves no text model, so the entry refuses every such
    /// request before a fragment exists; the answer is therefore always one body, collected.
    pub(crate) fn serve_read_text(
        &self,
        http: &HttpRequest,
        entry: &mut ServingEntry,
        ports: &InstalledPorts<'_>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> (ServingResult<ServingOutcome>, Vec<u8>) {
        let mut dialect = WireDialect::Native;
        let served =
            Self::parse_request(http, &mut dialect, &self.body_limits).and_then(|parsed| {
                let created = created_at(clock);
                let (mut runtime, mut encoder, mut results) = (GraphOnly, GraphOnly, GraphOnly);
                let mut collected = CollectingTransport::new();
                let outcome = entry.serve(
                    &parsed.request,
                    ports,
                    &mut runtime,
                    &mut encoder,
                    &mut results,
                    None,
                    clock,
                    audit,
                    &mut collected,
                )?;
                Ok((outcome, parsed.model, created))
            });
        let mut bytes = Vec::new();
        let served = served.and_then(|(outcome, model, created)| {
            Self::write_outcome(&mut bytes, &outcome, dialect, &model, created, false)
                .map(|()| outcome)
        });
        if let Err(refusal) = &served {
            bytes.clear();
            let _written = refusal_response(refusal, dialect).write_to(&mut bytes);
        }
        (served, bytes)
    }

    /// Bounds one connection in time, both ways.
    ///
    /// The write side is bounded too, and for the same reason as the read side: a client that
    /// stops reading while the answer is being written blocks `write_all` exactly as a client that
    /// stops writing blocks `read`.
    ///
    /// `0` is the one value that means no bound, and it is a value a deployment writes on purpose:
    /// the platforms this runs on refuse a zero timeout, so `Some(Duration::ZERO)` would be an
    /// error rather than the infinity somebody meant.
    pub(crate) fn bound_in_time(stream: &TcpStream, limits: &HttpLimits) -> ServingResult<()> {
        // **A connection is read blocking, under the deadlines below.** On Linux an accepted socket
        // never inherits the listener's non-blocking flag; on macOS and the other BSDs it does, so
        // a loop that turned the listener non-blocking (`listen_without_blocking`) got connections
        // whose first read answered "would block" whenever the request line had not arrived yet —
        // the second of two concurrent clients on `tenta serve` on the M4 (TF-P02-077). Said
        // explicitly, so the platform's default is not what decides it.
        stream
            .set_nonblocking(false)
            .map_err(|error| ServingRefusal::Transport {
                at: "the connection's blocking mode",
                kind: error.kind(),
            })?;
        let idle = match limits.max_idle_millis {
            0 => None,
            millis => Some(Duration::from_millis(millis)),
        };
        stream
            .set_read_timeout(idle)
            .map_err(|error| ServingRefusal::Transport {
                at: "read deadline",
                kind: error.kind(),
            })?;
        stream
            .set_write_timeout(idle)
            .map_err(|error| ServingRefusal::Transport {
                at: "write deadline",
                kind: error.kind(),
            })
    }

    /// Writes a refusal to a connection a caller seated rather than served here.
    ///
    /// `head` is whether the response head has already gone out. Before it, a refusal is a status,
    /// which is what a client can act on; after it, the status is spent and the refusal has to be
    /// written into the stream as an `error` event. The same two arms `answer` has, for a caller
    /// whose transport lives in a seat.
    ///
    /// `keep` is whether the connection is kept for another request after it (keep-alive, K1);
    /// an event stream's error event always ends its connection.
    pub fn write_seated_refusal(
        stream: &mut TcpStream,
        refusal: &ServingRefusal,
        dialect: WireDialect,
        head: bool,
        keep: bool,
    ) -> ServingResult<()> {
        let mut stream = BoundedWrite::new(stream);
        if head {
            return write_error_event(&mut stream, refusal, dialect);
        }
        let response = refusal_response(refusal, dialect).keeping_alive(keep);
        response.write_to(&mut stream)
    }

    /// **Writes the statistics report** to the connection of a [`StatsAsk`] the loop has
    /// authenticated. One bounded JSON body; the connection is kept when `keep`.
    pub fn write_stats(
        stream: &mut TcpStream,
        report: &StatsReport,
        keep: bool,
    ) -> ServingResult<()> {
        HttpResponse::json(200, "OK", report.to_json())
            .keeping_alive(keep)
            .write_to(&mut BoundedWrite::new(stream))
    }

    /// **Writes the model list or the one model object** to the connection of a [`ModelsAsk`] the
    /// loop has authenticated. One bounded JSON body; the connection is kept when `keep`.
    pub fn write_models(stream: &mut TcpStream, body: String, keep: bool) -> ServingResult<()> {
        HttpResponse::json(200, "OK", body)
            .keeping_alive(keep)
            .write_to(&mut BoundedWrite::new(stream))
    }

    /// Writes the answer for a connection a caller seated rather than served here.
    ///
    /// The same bytes `write_answer` writes, from the same writer, for a caller that has the outcome
    /// and the connection but not the `ServedAnswer` this module builds internally. A streamed answer
    /// has already written its head, its fragments and its closing event, so `started` says whether
    /// there is a body left to write: writing a second one would be two answers on one connection.
    ///
    /// `keep` is whether the connection is kept for another request after it (keep-alive, K1).
    pub fn write_seated_answer(
        stream: &mut TcpStream,
        outcome: &ServingOutcome,
        dialect: WireDialect,
        model: &str,
        created: u64,
        started: bool,
        keep: bool,
    ) -> ServingResult<()> {
        if started {
            return Ok(());
        }
        Self::write_outcome(
            &mut BoundedWrite::new(stream),
            outcome,
            dialect,
            model,
            created,
            keep,
        )
    }

    fn write_answer(stream: &mut TcpStream, served: &ServedAnswer) -> ServingResult<()> {
        Self::write_outcome(
            &mut BoundedWrite::new(stream),
            &served.outcome,
            served.dialect,
            &served.model,
            served.created,
            false,
        )
    }

    fn write_outcome<W: std::io::Write>(
        stream: &mut W,
        outcome: &ServingOutcome,
        dialect: WireDialect,
        model: &str,
        created: u64,
        keep: bool,
    ) -> ServingResult<()> {
        let body = match (dialect, outcome) {
            (WireDialect::Native, ServingOutcome::Generated(answer)) => write_generation(
                answer.request().get(),
                answer.reasoning(),
                answer.text(),
                answer.prompt_tokens(),
                answer.generated_tokens(),
                &answer.trace().render(),
                answer.measurement_point(),
            ),
            (WireDialect::Native, ServingOutcome::Encoded(answer)) => write_encoder(
                answer.request().get(),
                answer.outcome().pooled(),
                answer.outcome().scores(),
                &answer.trace().render(),
                answer.measurement_point(),
            ),
            (WireDialect::ChatCompletions, ServingOutcome::Generated(answer)) => {
                let trace = answer.trace().render();
                write_chat_completion(&ChatCompletion::of(answer, model, created, trace.as_str()))
            }
            // Unreachable by construction: `/v1/chat/completions` builds a generation request and
            // an encoder answer cannot come back from one. Refused rather than rendered as a
            // completion with no content, for the reason `EventStreamTransport::finish` gives.
            (WireDialect::ChatCompletions, ServingOutcome::Encoded(_)) => {
                return Err(ServingRefusal::NotAnEncoderRequest {
                    subject: "an encoder answer cannot be written as a chat completion",
                });
            }
            (WireDialect::Embeddings { encoding }, ServingOutcome::Encoded(answer)) => {
                write_embeddings(
                    model,
                    answer.outcome().pooled(),
                    answer.outcome().prompt_tokens(),
                    encoding,
                )
            }
            (WireDialect::Rerank { top_n }, ServingOutcome::Encoded(answer)) => write_rerank(
                model,
                answer.outcome().scores(),
                top_n,
                answer.outcome().prompt_tokens(),
            ),
            // Unreachable by construction, as above: the two encoder routes build encoder requests.
            (
                WireDialect::Embeddings { .. } | WireDialect::Rerank { .. },
                ServingOutcome::Generated(_),
            ) => {
                return Err(ServingRefusal::NotAnEncoderRequest {
                    subject: "a generation answer cannot be written in an encoder shape",
                });
            }
            // No JSON dialect carries tensors (ADR-0047: one binary frame, never JSON numbers);
            // a graph answer is refused here rather than written as numbers.
            (
                WireDialect::Native
                | WireDialect::ChatCompletions
                | WireDialect::Embeddings { .. }
                | WireDialect::Rerank { .. },
                ServingOutcome::Graph(_),
            ) => {
                return Err(ServingRefusal::WrongAnswerClass {
                    subject: "a tensor-graph answer cannot be written as JSON",
                });
            }
        };
        HttpResponse::json(200, "OK", body)
            .keeping_alive(keep)
            .write_to(stream)
    }
}

/// **How long one `accept` of a stoppable acceptor waits at most** (security review of
/// `896cdcc0`, L-b): an acceptor sees a stop within this, whether or not the connection that wakes
/// it at once succeeds.
#[cfg(unix)]
pub(crate) const ACCEPT_POLL: Duration = Duration::from_millis(100);

/// **A listener whose every `accept` returns within [`ACCEPT_POLL`]** while this guard lives, and
/// waits without bound again after (`SO_RCVTIMEO`, which Linux applies to `accept`, set through a
/// duplicate of the listener's descriptor: safe code, no new `unsafe`). On a platform without it
/// the bound is not set and the stop relies on the wake alone, as before.
#[derive(Debug)]
pub(crate) struct AcceptPoll(Option<TcpStream>);

impl AcceptPoll {
    pub(crate) fn over(listener: &TcpListener) -> ServingResult<Self> {
        #[cfg(unix)]
        {
            let failed = |error: std::io::Error| ServingRefusal::Transport {
                at: "the listener's accept bound",
                kind: error.kind(),
            };
            let duplicate: std::os::fd::OwnedFd = listener.try_clone().map_err(failed)?.into();
            let handle = TcpStream::from(duplicate);
            handle.set_read_timeout(Some(ACCEPT_POLL)).map_err(failed)?;
            Ok(Self(Some(handle)))
        }
        #[cfg(not(unix))]
        {
            let _ = listener;
            Ok(Self(None))
        }
    }
}

impl Drop for AcceptPoll {
    fn drop(&mut self) {
        if let Some(handle) = &self.0 {
            let _unbounded = handle.set_read_timeout(None);
        }
    }
}

/// A body reservation the account refused (S4d E4): a closed account is the host's fault; a body
/// past the room cannot occur for a served graph (its load kept the largest frame free of held
/// bytes) and is the host's fault too; anything else is contention and clears by waiting.
pub(crate) fn body_refusal(refusal: HostTierRefusal) -> ServingRefusal {
    match refusal.fault {
        Some(fault) => ServingRefusal::GraphAccountFaulted(fault),
        None if refusal.exceeds_room() => ServingRefusal::GraphRunFault {
            subject: "the body exceeds the graph account",
        },
        None => ServingRefusal::GraphMemoryBusy(refusal),
    }
}
