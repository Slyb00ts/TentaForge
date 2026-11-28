// =============================================================================
// File: stream.rs
// Description: The event-stream transport: the same committed fragments the collecting transport
//              keeps, written to the socket at the instant the core hands each one over.
// Example: let mut events = EventStreamTransport::over(&mut socket, &mut started);
// =============================================================================

//! **Where the emission path used to stop.** `crate::entry::ServingEntry::serve` already drives
//! `RequestFlow::decode_once` and `RequestFlow::stream_outbox` one turn at a time, so a fragment is
//! handed to an [`OutputTransport`] immediately after the commit of the step that produced it and
//! after the streaming detokenizer has released it — that handover is
//! [`crate::measure::SERVING_EMISSION_POINT`]. Every piece of that machinery existed. What the
//! HTTP transport then did with it was put the fragment in a
//! [`crate::transport::CollectingTransport`] and write the whole body once the run had finished, so
//! the last mile — core to socket — was the one link that buffered.
//!
//! This module is that link. It is an `OutputTransport` like any other, reached through the same
//! dispatch, so **nothing about when a fragment is released changes**: the outbox is still the only
//! source, `OutboxDispatcher::attempt` still refuses a delivery past `committed_through` with
//! `EmissionBeforeCommit`, and this type has no method that takes text a commit did not carry.
//!
//! ## Why `text/event-stream` and not `Transfer-Encoding: chunked`
//!
//! Both would put the first bytes on the wire early, and only one of them is picked, because two
//! answer shapes are two things to keep in agreement by hand.
//!
//! **A chunk boundary is not a message boundary.** HTTP chunking is a transfer detail: a proxy, a
//! kernel or a client library may coalesce or re-split chunks at will, and every HTTP client in
//! common use hides the boundaries from the application on purpose. A client reading a chunked
//! answer would therefore have to invent its own framing *inside* the body to find where one
//! fragment ends — which is a second framing layer that this crate would then own anyway.
//!
//! **The wire format already has the field this architecture's output rule is defined on.** Output
//! here is at-least-once with an outbox, deduplicated by `(RequestId, OutputSequence)`; `id:` is a
//! first-class field of an event stream and `OutputSequence` goes in it unchanged. Chunked framing
//! has nowhere to put it.
//!
//! **A run can fail after the head has gone out, and a stream needs to be able to say so.** Once
//! `200 OK` is written the status is spent. An event stream has named events, so a refusal raised
//! at token 40 arrives as `event: error` carrying exactly the body a non-streaming refusal carries.
//! Chunked would need a sentinel invented in-band and a client that knew to look for it.
//!
//! There is no `Content-Length` and no chunk framing: the response says `Connection: close`, which
//! is what RFC 9112 §6.3 makes the body's terminator when neither of the other two is present. So
//! this writes one framing rather than two.
//!
//! ## A client that stops reading does not stop the server
//!
//! The accept loop is single-threaded, so a write that blocks is the whole server blocked — the
//! mirror image of the stalled reader `crate::http` records. `HttpServer::bound_in_time` puts
//! `HttpLimits::max_idle_millis` on the **write** side as well as the read side, so a socket whose
//! peer has stopped draining fails the write once the deadline passes instead of blocking forever.
//!
//! One deadline per run, not one per fragment: the first failed write **latches**. After it, every
//! `send` answers `DeliveryOutcome::Unknown` without touching the socket, so a run with 256 tokens
//! left cannot spend 256 deadlines dying. `Unknown` is the outcome the outbox already defines for
//! "nobody knows whether it arrived": the dispatcher stops the attempt there and offers the same
//! sequence again next turn, which costs one in-memory walk of the outbox per turn and no syscall.
//!
//! **What it does not do is abort the run.** The decode loop belongs to the entry and there is no
//! shape in `OutputTransport` for a transport to end one; the request finishes, commits every
//! token it was admitted for, releases its leases and its slot through the ordinary steps 24 to 26,
//! and the fragments after the break are simply never delivered. That is bounded work, not
//! unbounded, and it is recorded rather than implied.

use crate::entry::ServingOutcome;
use crate::error::{ServingRefusal, ServingResult};
use crate::tool_calls::{StreamPiece, ToolCallStream, ToolSchemas};
use crate::wire::{
    CHAT_STREAM_SENTINEL, ChatCompletion, WireDialect, write_chat_chunk, write_chat_final_chunk,
    write_chat_refusal, write_chat_tool_call_chunk, write_chat_usage_chunk, write_encoder,
    write_fragment, write_generation, write_refusal,
};
use std::io::Write;
use tenta_request_runtime::dispatch::{Delivery, DeliveryOutcome, OutputTransport};

/// The media type a client asks for a stream with, and the one this server answers it in.
pub const EVENT_STREAM_MEDIA_TYPE: &str = "text/event-stream";

/// Whether an `Accept` header asked for an event stream.
///
/// **An exact media type, never a wildcard.** `curl` sends `Accept: */*` by default, and a server
/// that read that as "a stream will do" would change the answer of every client that never asked
/// for one — which is the one thing this round promised not to do. So the header is split into its
/// media ranges, each range's parameters (`;q=0`, `;charset=`) are dropped, and one of them has to
/// be [`EVENT_STREAM_MEDIA_TYPE`] itself.
#[must_use]
pub fn asks_for_event_stream(accept: Option<&str>) -> bool {
    let Some(accept) = accept else {
        return false;
    };
    accept.split(',').any(|range| {
        range
            .split(';')
            .next()
            .is_some_and(|media| media.trim().eq_ignore_ascii_case(EVENT_STREAM_MEDIA_TYPE))
    })
}

/// The response head of an event stream, written once, before the first fragment.
///
/// `no-store` because a generated answer is not a cacheable document, and `Connection: close`
/// because that is what ends the body: this server does one request per connection and says so in
/// the header rather than half-doing keep-alive.
const HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: \
                    no-store\r\nConnection: close\r\n\r\n";

/// One fragment, one answer or one refusal, written to a client as it happens.
///
/// No `Debug`: `OutputTransport` does not require one and the sink is a socket.
/// Where the frames go, borrowed from the caller or owned by this transport.
///
/// **Owned exists because a seat outlives the call that created it.** `ConcurrentServing` holds
/// several requests at once, each with its own socket, so a transport it can put in a seat cannot
/// borrow one. The borrowed form stays because the one-request-at-a-time path has the socket on its
/// own stack and cloning it there would be a handle nobody needed.
///
/// One enum rather than two transports: everything about a frame — how it is rendered, when the head
/// is written with it, that the first failed write latches — is written once above and would have to
/// be written twice below.
pub enum FrameSink<'wire, W: Write> {
    Borrowed(&'wire mut W),
    Owned(W),
}

impl<W: Write> Write for FrameSink<'_, W> {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Borrowed(sink) => sink.write(buffer),
            Self::Owned(sink) => sink.write(buffer),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Borrowed(sink) => sink.flush(),
            Self::Owned(sink) => sink.flush(),
        }
    }
}

/// Whether the response head has gone out, as the caller can still read it.
///
/// The borrowed form is the original and its reason is unchanged: `HttpServer::answer` has to know,
/// because once the head is written a refusal can no longer be answered with a status. The shared
/// form is the same fact for a caller that no longer has the transport on its stack — a seat's
/// connection is written by the seat and refused by the accept loop, and both have to see the one
/// flag.
pub enum HeadWritten<'wire> {
    Borrowed(&'wire mut bool),
    Shared(std::sync::Arc<std::sync::atomic::AtomicBool>),
}

impl HeadWritten<'_> {
    fn get(&self) -> bool {
        match self {
            Self::Borrowed(flag) => **flag,
            Self::Shared(flag) => flag.load(std::sync::atomic::Ordering::SeqCst),
        }
    }

    fn set(&mut self) {
        match self {
            Self::Borrowed(flag) => **flag = true,
            Self::Shared(flag) => flag.store(true, std::sync::atomic::Ordering::SeqCst),
        }
    }
}

pub struct EventStreamTransport<'wire, W: Write> {
    sink: FrameSink<'wire, W>,
    /// Which shape the frames are written in. It selects a renderer and nothing else: the
    /// fragments, their order and the instant each one is handed over are the outbox's and are
    /// identical in both.
    dialect: WireDialect,
    /// The model name the chat-completions shape repeats on every frame. Empty for the native
    /// dialect, which does not name a model in a fragment.
    model: String,
    /// The `created` second the chat-completions shape stamps every frame of one answer with, read
    /// once from the secure clock so every frame of one stream carries the same one.
    created: u64,
    /// How many content frames have gone out.
    ///
    /// Read for its zero only: the chat-completions shape puts `"role":"assistant"` on the opening
    /// delta and on no other, which is a property of *which* frame this is and cannot be derived
    /// from the delivery.
    fragments: usize,
    /// Whether the response head has gone out.
    ///
    /// A borrow rather than a field, because the **caller** has to know: once the head is written
    /// the status is spent, so a refusal raised afterwards can no longer be answered with one and
    /// has to be written into the stream instead. `HttpServer::answer` owns that decision and this
    /// is how it learns which case it is in.
    started: HeadWritten<'wire>,
    /// The first write failure, latched. See the module docs.
    failure: Option<std::io::ErrorKind>,
    /// How many times this transport has actually written to the sink.
    ///
    /// Kept so a test can assert the latch rather than infer it: a transport that kept trying
    /// would keep raising this after the break.
    writes: usize,
    /// Separates function calls from the reply text, when the request declared functions.
    tools: Option<ToolCallStream>,
    /// How many calls have been delivered, for each call's `index`.
    calls_sent: usize,
    /// Whether the request asked, in `stream_options`, for a closing frame with the usage.
    include_usage: bool,
}

impl<'wire, W: Write> EventStreamTransport<'wire, W> {
    /// The same transport, putting `"usage":null` on every frame and the counts on a frame of
    /// their own before the sentinel, when the request asked for them (`stream_options`).
    #[must_use]
    pub const fn including_usage(mut self, include_usage: bool) -> Self {
        self.include_usage = include_usage;
        self
    }

    /// The same transport, delivering function calls the request's declarations allow as
    /// `tool_calls` deltas instead of as reply text.
    #[must_use]
    pub fn finding_calls(mut self, schemas: ToolSchemas) -> Self {
        if !schemas.is_empty() {
            self.tools = Some(ToolCallStream::new(schemas));
        }
        self
    }

    /// Wraps a sink, writing this server's own frames. Nothing is written until the first
    /// fragment, or until [`Self::finish`].
    pub fn over(sink: &'wire mut W, started: &'wire mut bool) -> Self {
        Self {
            sink: FrameSink::Borrowed(sink),
            dialect: WireDialect::Native,
            model: String::new(),
            created: 0,
            fragments: 0,
            started: HeadWritten::Borrowed(started),
            failure: None,
            writes: 0,
            tools: None,
            calls_sent: 0,
            include_usage: false,
        }
    }

    /// Wraps a sink, writing the chat-completions shape's frames.
    ///
    /// The model name and the `created` second are taken once, here, because the shape repeats
    /// both on every frame of one answer and a stream whose frames disagreed about when it was
    /// created would be a stream a client cannot treat as one answer.
    pub fn chat_completions(
        sink: &'wire mut W,
        started: &'wire mut bool,
        model: &str,
        created: u64,
    ) -> Self {
        Self {
            sink: FrameSink::Borrowed(sink),
            dialect: WireDialect::ChatCompletions,
            model: model.to_owned(),
            created,
            fragments: 0,
            started: HeadWritten::Borrowed(started),
            failure: None,
            writes: 0,
            tools: None,
            calls_sent: 0,
            include_usage: false,
        }
    }

    /// The same transport over a sink it **owns** and a flag it **shares**.
    ///
    /// For a caller that has to hand the transport somewhere it will outlive the call —
    /// `ConcurrentServing::seat`. `dialect`, `model` and `created` are the same three the two
    /// borrowing constructors set between them, taken here as arguments because an owning caller has
    /// already resolved the route and read the clock.
    pub fn owning(
        sink: W,
        started: std::sync::Arc<std::sync::atomic::AtomicBool>,
        dialect: WireDialect,
        model: &str,
        created: u64,
    ) -> Self {
        Self {
            sink: FrameSink::Owned(sink),
            dialect,
            model: model.to_owned(),
            created,
            fragments: 0,
            started: HeadWritten::Shared(started),
            failure: None,
            writes: 0,
            tools: None,
            calls_sent: 0,
            include_usage: false,
        }
    }

    /// The write failure that ended delivery, if one did.
    #[must_use]
    pub const fn failure(&self) -> Option<std::io::ErrorKind> {
        self.failure
    }

    /// How many writes reached the sink. For a test of the latch.
    #[must_use]
    pub const fn writes(&self) -> usize {
        self.writes
    }

    /// Writes the head if it has not gone out, then the bytes.
    ///
    /// Every failure is latched here and nowhere else, so there is one place that decides a broken
    /// stream stays broken.
    fn put(&mut self, bytes: &str) -> Result<(), std::io::ErrorKind> {
        if let Some(kind) = self.failure {
            return Err(kind);
        }
        // The head and the first event go out in **one** write, not two. Two writes are two
        // segments a client can read separately, and a client whose first read returned a head with
        // no event in it has learned nothing about whether anything was released — which is the
        // thing this whole module exists to make observable.
        // After the head, the frame is written as it is: no copy of every fragment a token.
        let headed;
        let payload = if self.started.get() {
            bytes
        } else {
            headed = format!("{HEAD}{bytes}");
            headed.as_str()
        };
        self.writes = self.writes.saturating_add(1);
        if let Err(error) = self.sink.write_all(payload.as_bytes()) {
            self.failure = Some(error.kind());
            return Err(error.kind());
        }
        self.started.set();
        // Flushed per event on purpose: a fragment sitting in a `BufWriter` is a fragment that has
        // not reached the client, and the whole point of this module is that it has.
        if let Err(error) = self.sink.flush() {
            self.failure = Some(error.kind());
            return Err(error.kind());
        }
        Ok(())
    }

    /// Closes the stream with the whole answer the non-streaming transport would have written.
    ///
    /// **The same bytes, from the same writer.** The `data:` of this event is exactly what
    /// `HttpServer::write_answer` puts in a `200` body — [`write_generation`] and [`write_encoder`]
    /// are called here, not copied — so the trace, the counts, the unfinished bytes and the
    /// measurement point cannot drift between the two shapes. A streaming client that ignores every
    /// fragment and reads only this event has the answer a non-streaming client has.
    ///
    /// It writes the head first if no fragment ever did. A run that committed nothing releasable
    /// still owes the client an event stream, because an event stream is what it asked for.
    pub fn finish(mut self, served: &ServingOutcome) -> ServingResult<()> {
        let frame = match self.dialect {
            // The encoder shapes are never streamed (their routes set no stream); were one to be,
            // its closing event would carry the native body, which holds the same answer.
            WireDialect::Native | WireDialect::Embeddings { .. } | WireDialect::Rerank { .. } => {
                let body = match served {
                    ServingOutcome::Generated(answer) => write_generation(
                        answer.request().get(),
                        answer.reasoning(),
                        answer.text(),
                        answer.prompt_tokens(),
                        answer.generated_tokens(),
                        &answer.trace().render(),
                        answer.measurement_point(),
                    ),
                    ServingOutcome::Encoded(answer) => write_encoder(
                        answer.request().get(),
                        answer.outcome().pooled(),
                        answer.outcome().scores(),
                        &answer.trace().render(),
                        answer.measurement_point(),
                    ),
                    // A graph answer is never streamed and never JSON (ADR-0047).
                    ServingOutcome::Graph(_) => {
                        return Err(ServingRefusal::WrongAnswerClass {
                            subject: "a tensor-graph answer cannot be streamed",
                        });
                    }
                };
                format!("event: answer\ndata: {body}\n\n")
            }
            // The chat-completions shape ends a stream with a frame carrying an empty delta and the
            // finish reason, and then with its sentinel. Both are unnamed `data:` frames: the shape
            // defines no event names, and a client that keys on `[DONE]` has to be able to find it.
            WireDialect::ChatCompletions => {
                let ServingOutcome::Generated(answer) = served else {
                    // Unreachable by construction — `/v1/chat/completions` builds a generation
                    // request and nothing else can arrive here — and refused rather than rendered
                    // as an empty completion, because an encoder answer written into this shape
                    // would be an answer with the embeddings missing and nothing saying so.
                    return Err(ServingRefusal::NotAnEncoderRequest {
                        subject: "an encoder answer cannot be written as a chat completion",
                    });
                };
                let trace = answer.trace().render();
                let completion =
                    ChatCompletion::of(answer, &self.model, self.created, trace.as_str());
                chat_closing(&completion, self.include_usage)
            }
        };
        match self.put(&frame) {
            Ok(()) => Ok(()),
            Err(kind) => Err(ServingRefusal::Transport {
                at: "event stream answer",
                kind,
            }),
        }
    }
}

impl<W: Write> OutputTransport for EventStreamTransport<'_, W> {
    fn peer_gone(&mut self) -> bool {
        // A write that failed is a peer that is gone: latched, so this is a field read. The first
        // write to a socket the peer just closed is accepted into the kernel and the reset comes
        // back on the next, so a departure is seen within two fragments.
        self.failure.is_some()
    }

    fn send(&mut self, delivery: &Delivery) -> DeliveryOutcome {
        // `id:` carries the `OutputSequence` in **both** dialects, and that is not decoration: the
        // outbox's deduplication key is `(RequestId, OutputSequence)` and this is the field an
        // event stream has for it. A client of the chat-completions shape ignores the line; a
        // client that wants to deduplicate has it without this server inventing a place to put it.
        let frame = match self.dialect {
            WireDialect::Native | WireDialect::Embeddings { .. } | WireDialect::Rerank { .. } => {
                format!(
                    "id: {}\nevent: fragment\ndata: {}\n\n",
                    delivery.sequence().get(),
                    write_fragment(
                        delivery.request().get(),
                        delivery.sequence().get(),
                        delivery.reasoning(),
                        delivery.text(),
                    )
                )
            }
            WireDialect::ChatCompletions => {
                // Reply text is run through the call filter when the request declared functions:
                // text goes out as content, a completed call as a `tool_calls` delta after it.
                let mut text = delivery.text().to_owned();
                let mut calls = Vec::new();
                if let Some(filter) = self.tools.as_mut() {
                    text.clear();
                    for piece in filter.push(delivery.text()) {
                        match piece {
                            StreamPiece::Content(part) => text.push_str(&part),
                            StreamPiece::Call(call) => calls.push(call),
                        }
                    }
                }
                let mut frame = format!(
                    "id: {}\ndata: {}\n\n",
                    delivery.sequence().get(),
                    write_chat_chunk(
                        delivery.request().get(),
                        &self.model,
                        self.created,
                        delivery.reasoning(),
                        &text,
                        self.fragments == 0,
                        self.include_usage,
                    )
                );
                for call in calls {
                    frame.push_str(&format!(
                        "data: {}\n\n",
                        write_chat_tool_call_chunk(
                            delivery.request().get(),
                            &self.model,
                            self.created,
                            self.calls_sent,
                            &call,
                            self.include_usage,
                        )
                    ));
                    self.calls_sent += 1;
                }
                frame
            }
        };
        match self.put(&frame) {
            Ok(()) => {
                self.fragments = self.fragments.saturating_add(1);
                DeliveryOutcome::Delivered
            }
            // Not `Delivered`: nobody knows whether it arrived. The dispatcher stops the attempt
            // here and offers this sequence again, which is the at-least-once rule doing its job.
            Err(_) => DeliveryOutcome::Unknown,
        }
    }
}

/// Writes a refusal into a stream whose head has already gone out.
///
/// The status is spent by then — `200 OK` was written when the first fragment left — so the class
/// and the status the client would have been told arrive as an event carrying the identical body
/// [`write_refusal`] renders for a non-streaming refusal. A client therefore reads the same object
/// either way and finds out *which* refusal it was rather than being left at an unexplained EOF.
/// What ends a chat-completions stream: the closing chunk, then the usage chunk when the request
/// asked for one, then the sentinel. The one place the three are put together, for the transport's
/// `finish` and for [`finish_seated`] alike.
fn chat_closing(completion: &ChatCompletion<'_>, include_usage: bool) -> String {
    let usage = if include_usage {
        format!("data: {}\n\n", write_chat_usage_chunk(completion))
    } else {
        String::new()
    };
    format!(
        "data: {}\n\n{usage}{CHAT_STREAM_SENTINEL}",
        write_chat_final_chunk(completion, include_usage)
    )
}

/// Closes a stream whose transport the caller no longer holds.
///
/// A seated connection's transport lives in the seat and is dropped when the seat closes, so the
/// closing event — the one that carries the counts and the finish reason a client needs to know
/// the answer is whole — has to be writable from the connection instead. The bytes are the ones
/// [`EventStreamTransport::finish`] writes, from the same writers.
pub fn finish_seated(
    sink: &mut impl Write,
    served: &ServingOutcome,
    dialect: WireDialect,
    model: &str,
    created: u64,
    include_usage: bool,
) -> std::io::Result<()> {
    let payload = match (dialect, served) {
        (WireDialect::ChatCompletions, ServingOutcome::Generated(answer)) => {
            let trace = answer.trace().render();
            let completion = ChatCompletion::of(answer, model, created, &trace);
            chat_closing(&completion, include_usage)
        }
        (WireDialect::ChatCompletions, ServingOutcome::Encoded(_)) => {
            CHAT_STREAM_SENTINEL.to_owned()
        }
        // A graph answer is never streamed and never JSON (ADR-0047).
        (
            WireDialect::Native
            | WireDialect::ChatCompletions
            | WireDialect::Embeddings { .. }
            | WireDialect::Rerank { .. },
            ServingOutcome::Graph(_),
        ) => {
            return Err(std::io::Error::other(
                "a tensor-graph answer cannot be streamed",
            ));
        }
        (
            WireDialect::Native | WireDialect::Embeddings { .. } | WireDialect::Rerank { .. },
            ServingOutcome::Generated(answer),
        ) => format!(
            "event: answer\ndata: {}\n\n",
            write_generation(
                answer.request().get(),
                answer.reasoning(),
                answer.text(),
                answer.prompt_tokens(),
                answer.generated_tokens(),
                &answer.trace().render(),
                answer.measurement_point(),
            )
        ),
        (
            WireDialect::Native | WireDialect::Embeddings { .. } | WireDialect::Rerank { .. },
            ServingOutcome::Encoded(answer),
        ) => format!(
            "event: answer\ndata: {}\n\n",
            write_encoder(
                answer.request().get(),
                answer.outcome().pooled(),
                answer.outcome().scores(),
                &answer.trace().render(),
                answer.measurement_point(),
            )
        ),
    };
    sink.write_all(payload.as_bytes())?;
    sink.flush()
}

pub fn write_error_event<W: Write>(
    sink: &mut W,
    refusal: &ServingRefusal,
    dialect: WireDialect,
) -> ServingResult<()> {
    let frame = match dialect {
        WireDialect::Native => format!("event: error\ndata: {}\n\n", write_refusal(refusal)),
        // No event name and no sentinel. The shape defines neither, and a client reading it finds
        // an `error` key where a chunk would have been — which is how every library that speaks
        // this shape learns a stream failed after its head went out.
        WireDialect::ChatCompletions
        | WireDialect::Embeddings { .. }
        | WireDialect::Rerank { .. } => {
            format!("data: {}\n\n", write_chat_refusal(refusal))
        }
    };
    sink.write_all(frame.as_bytes())
        .and_then(|()| sink.flush())
        .map_err(|error| ServingRefusal::Transport {
            at: "event stream refusal",
            kind: error.kind(),
        })
}
