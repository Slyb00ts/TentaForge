// =============================================================================
// File: transport.rs
// Description: The wrapper that timestamps a fragment at the instant the core hands it over, which
//              is the instant ADR-0004 measures TTFT and ITL against.
// Example: let mut measured = MeasuringTransport::around(&mut socket, &mut timeline);
// =============================================================================

//! The measurement point is not a place in the code somebody chose; it is the only place the rule
//! leaves. `ARCH-STEP-COMMIT` says a fragment reaches the client only after the commit of the step
//! that produced it, and `tenta-request-runtime`'s dispatcher reads its fragments out of the
//! committed outbox and nowhere else. So the instant the dispatcher calls
//! [`OutputTransport::send`] is, structurally, an instant after the commit — and that is the
//! instant [`MeasuringTransport`] writes down.
//!
//! It wraps rather than replaces. The real transport still does the sending, still decides whether
//! the delivery happened, and still gets to be a socket or a channel or a recorder; this one only
//! notes when it was called and with which [`OutputSequence`].
//!
//! **A committed step that released no text calls nothing.** There is no fragment, so the
//! dispatcher produces no `Delivery`, so `send` is not called, so no sample exists. That is
//! `ADR-0004` point 3's first consequence, and it holds because of what is absent here rather than
//! because of a filter.

use crate::measure::EmissionTimeline;
use crate::reasoning::{ReasoningChannel, ReasoningSplitter};
use std::time::Instant;
use tenta_request_runtime::dispatch::{Delivery, DeliveryOutcome, OutputTransport};

/// A transport that records when each fragment was handed over, and forwards it unchanged.
///
/// No `Debug`: `OutputTransport` does not require one, and adding the bound here would narrow whose
/// transport this can wrap for the sake of a formatting impl nothing needs.
pub struct MeasuringTransport<'wrapped> {
    inner: &'wrapped mut dyn OutputTransport,
    timeline: &'wrapped mut EmissionTimeline,
}

impl<'wrapped> MeasuringTransport<'wrapped> {
    #[must_use]
    pub fn around(
        inner: &'wrapped mut dyn OutputTransport,
        timeline: &'wrapped mut EmissionTimeline,
    ) -> Self {
        Self { inner, timeline }
    }
}

impl OutputTransport for MeasuringTransport<'_> {
    fn send(&mut self, delivery: &Delivery) -> DeliveryOutcome {
        // The instant is taken **before** the inner transport runs. What is being measured is when
        // the core released the fragment, not how long a socket took to accept it: the socket's
        // time is the network's, and putting it inside the interval would make ITL depend on the
        // client's link.
        let at = Instant::now();
        self.timeline.emitted(delivery.sequence(), at);
        self.inner.send(delivery)
    }
}

/// A transport that divides each delivery into a thinking model's reasoning and its reply, and
/// forwards one delivery carrying both halves.
///
/// **One delivery in, one delivery out.** A fragment that straddles the closing marker becomes a
/// single [`Delivery`] with text on both halves rather than two deliveries — two would repeat one
/// [`OutputSequence`], and a receiver deduplicating on `(RequestId, OutputSequence)` would drop the
/// second half of its own answer. A fragment that is entirely the beginning of a marker becomes a
/// delivery with **both halves empty**, which is a real delivery: the sequence still has to arrive
/// so that the receiver's cursor and the outbox's stay the same number, and the text arrives with
/// the sequence that completes the marker.
///
/// It sits between the flow and the caller's transport, installed by
/// [`crate::entry::ServingEntry::serve`] and by nobody else, so a run cannot have two transports
/// that divided its text differently.
pub struct SplittingTransport<'wrapped> {
    inner: &'wrapped mut dyn OutputTransport,
    splitter: ReasoningSplitter,
    /// Divisions computed but not yet known to have arrived.
    ///
    /// **The transport is at-least-once and the splitter is not idempotent.** A delivery re-offered
    /// after a `DeliveryOutcome::Unknown` must be forwarded with the *same* division it had the
    /// first time; feeding it to the splitter again would push its text through a second time and
    /// invent text the model never produced. So a division is remembered until the outcome says the
    /// delivery arrived, and a repeat is answered from here.
    ///
    /// Bounded by the un-acknowledged window rather than by the run: an entry is dropped the moment
    /// its delivery comes back `Delivered`, and the dispatcher stops offering at the first failure,
    /// so in an ordinary run this holds at most one division.
    pending: Vec<(u64, String, String)>,
    /// Whether a delivery with text in either half arrived ([`SplitState::has_given_text`]).
    given_text: bool,
}

/// A split in progress, kept by whoever outlives one call: the concurrent driver, which lends the
/// seat's transport to a splitting wrapper for one turn at a time and takes the state back.
#[derive(Debug)]
pub(crate) struct SplitState {
    splitter: ReasoningSplitter,
    pending: Vec<(u64, String, String)>,
    given_text: bool,
}

impl SplitState {
    pub(crate) const fn new(splitter: ReasoningSplitter) -> Self {
        Self {
            splitter,
            pending: Vec::new(),
            given_text: false,
        }
    }

    /// **Whether the client was given any text yet**, reasoning or answer. A delivery with both halves empty is none: a
    /// model that opens its reasoning with a marker of its own commits that marker first and gives its first text a step
    /// later.
    pub(crate) const fn has_given_text(&self) -> bool {
        self.given_text
    }

    /// Whatever the splitter was still holding when the run ended; see [`SplittingTransport::finish`].
    pub(crate) fn finish(&mut self) -> String {
        self.splitter
            .finish()
            .into_iter()
            .map(|(_, text)| text)
            .collect()
    }
}

impl<'wrapped> SplittingTransport<'wrapped> {
    /// The wrapper for one turn, continuing a split another turn began.
    pub(crate) fn resuming(inner: &'wrapped mut dyn OutputTransport, state: SplitState) -> Self {
        Self {
            inner,
            splitter: state.splitter,
            pending: state.pending,
            given_text: state.given_text,
        }
    }

    /// Ends the turn and hands the split back to be resumed.
    pub(crate) fn suspend(self) -> SplitState {
        SplitState {
            splitter: self.splitter,
            pending: self.pending,
            given_text: self.given_text,
        }
    }

    #[must_use]
    pub fn around(inner: &'wrapped mut dyn OutputTransport, splitter: ReasoningSplitter) -> Self {
        Self {
            inner,
            splitter,
            pending: Vec::new(),
            given_text: false,
        }
    }

    /// Whatever the splitter was still holding when the run ended.
    ///
    /// Held text that never became the closing marker is text the model produced, and there is no
    /// later token that could make it anything else. It has no sequence of its own — no commit
    /// produced it as a fragment — so it is handed back to the entry, which puts it on the answer
    /// and in the stream's closing frame rather than dropping it.
    pub fn finish(&mut self) -> String {
        self.splitter
            .finish()
            .into_iter()
            .map(|(_, text)| text)
            .collect()
    }
}

impl OutputTransport for SplittingTransport<'_> {
    fn send(&mut self, delivery: &Delivery) -> DeliveryOutcome {
        let sequence = delivery.sequence().get();
        let (reasoning, content) = match self
            .pending
            .iter()
            .find(|(remembered, _, _)| *remembered == sequence)
        {
            Some((_, reasoning, content)) => (reasoning.clone(), content.clone()),
            None => {
                let mut reasoning = String::new();
                let mut content = String::new();
                for (channel, text) in self.splitter.push(delivery.text()) {
                    match channel {
                        ReasoningChannel::Reasoning => reasoning.push_str(&text),
                        ReasoningChannel::Content => content.push_str(&text),
                    }
                }
                self.pending
                    .push((sequence, reasoning.clone(), content.clone()));
                (reasoning, content)
            }
        };
        let holds_text = !reasoning.is_empty() || !content.is_empty();
        let outcome = self.inner.send(&Delivery::split(
            delivery.request(),
            delivery.sequence(),
            reasoning,
            content,
        ));
        if outcome == DeliveryOutcome::Delivered {
            self.given_text |= holds_text;
            self.pending
                .retain(|(remembered, _, _)| *remembered != sequence);
        }
        outcome
    }
}

/// A transport that keeps every delivery, for a caller with nowhere to send one.
///
/// The CLI uses it, and so does every test that compares what two entrances produced. It is not a
/// second path: it is an `OutputTransport` like any other, reached through the same dispatch.
#[derive(Debug, Default)]
pub struct CollectingTransport {
    delivered: Vec<(u64, String)>,
    /// The reasoning half of each delivery, by the same sequence. Separate from `delivered` so that
    /// [`Self::text`] answers exactly what it answered before a reasoning span could be declared.
    reasoned: Vec<(u64, String)>,
}

impl CollectingTransport {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Every delivery, in the order the dispatcher produced it, including repeats.
    #[must_use]
    pub fn delivered(&self) -> &[(u64, String)] {
        &self.delivered
    }

    /// The text, deduplicated by sequence the way a receiver deduplicates it.
    #[must_use]
    pub fn text(&self) -> String {
        Self::deduplicated(&self.delivered)
    }

    /// The reasoning half, deduplicated the same way. Empty when nothing declared a span.
    #[must_use]
    pub fn reasoning(&self) -> String {
        Self::deduplicated(&self.reasoned)
    }

    fn deduplicated(parts: &[(u64, String)]) -> String {
        let mut seen: Vec<u64> = Vec::new();
        let mut text = String::new();
        for (sequence, fragment) in parts {
            if seen.contains(sequence) {
                continue;
            }
            seen.push(*sequence);
            text.push_str(fragment);
        }
        text
    }
}

impl OutputTransport for CollectingTransport {
    fn send(&mut self, delivery: &Delivery) -> DeliveryOutcome {
        self.delivered
            .push((delivery.sequence().get(), delivery.text().to_owned()));
        self.reasoned
            .push((delivery.sequence().get(), delivery.reasoning().to_owned()));
        DeliveryOutcome::Delivered
    }
}

/// **A [`CollectingTransport`] the caller keeps a handle to**, for a pass that seats several requests
/// in one driver (which owns each boxed transport) and reads what each was delivered afterwards.
#[derive(Debug, Clone)]
pub struct SharedCollectingTransport(std::rc::Rc<std::cell::RefCell<CollectingTransport>>);

impl SharedCollectingTransport {
    #[must_use]
    pub fn new() -> Self {
        Self(std::rc::Rc::new(std::cell::RefCell::new(
            CollectingTransport::new(),
        )))
    }

    /// The text delivered so far, deduplicated by sequence.
    #[must_use]
    pub fn text(&self) -> String {
        self.0.borrow().text()
    }

    /// The reasoning half delivered so far.
    #[must_use]
    pub fn reasoning(&self) -> String {
        self.0.borrow().reasoning()
    }
}

impl Default for SharedCollectingTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl OutputTransport for SharedCollectingTransport {
    fn send(&mut self, delivery: &Delivery) -> DeliveryOutcome {
        self.0.borrow_mut().send(delivery)
    }
}

/// **A transport over a connection the server can probe for a departed peer**, for a request that is
/// not streamed and so writes nothing until the end.
///
/// A streaming client is noticed by its failed writes; a plain request has none to fail, and its
/// generation would run to its `max_tokens` for a socket nobody reads. This asks the connection, at
/// most once a second, whether the peer has closed ([`peer_closed`]: a non-blocking peek of one
/// byte on a clone of the stream).
pub struct WatchedTransport<T: OutputTransport> {
    inner: T,
    probe: std::net::TcpStream,
    last: std::time::Instant,
    gone: bool,
}

impl<T: OutputTransport> WatchedTransport<T> {
    /// How often a quiet connection is asked.
    const EVERY: std::time::Duration = std::time::Duration::from_secs(1);

    #[must_use]
    pub fn over(inner: T, probe: std::net::TcpStream) -> Self {
        Self {
            inner,
            probe,
            last: std::time::Instant::now(),
            gone: false,
        }
    }
}

impl<T: OutputTransport> OutputTransport for WatchedTransport<T> {
    fn send(&mut self, delivery: &Delivery) -> DeliveryOutcome {
        self.inner.send(delivery)
    }

    fn peer_gone(&mut self) -> bool {
        if self.gone {
            return true;
        }
        if self.last.elapsed() < Self::EVERY {
            return false;
        }
        self.last = std::time::Instant::now();
        self.gone = peer_closed(&self.probe);
        self.gone
    }
}

/// **Whether the peer of `stream` has closed it**, asked without waiting: a peek of one byte with
/// the socket put in non-blocking mode for the call, where `Ok(0)` is the peer's end of stream,
/// bytes are a pipelined next request (alive) and `WouldBlock` is a quiet, open connection. The
/// mode is put back after. Used by [`WatchedTransport`] and by a server for a request that is still
/// queued, which has written nothing a failed write could report (TF-P02-026).
///
/// **A half-closed write side reads as gone.** From this side a peer that shut down only its
/// writing and a peer that closed the connection are the same end of stream, and nothing short of
/// writing to the socket tells them apart. HTTP/1.1 clients keep their side open until the answer
/// is read, so the end of stream is read as a departure; a client that half-closes after its request
/// is cancelled, queued or seated (merge review L4, documented rather than distinguished). A socket
/// whose blocking mode cannot be put back is answered gone too, so its connection is dropped rather
/// than served in a mode its writer does not expect (L5).
#[must_use]
pub fn peer_closed(stream: &std::net::TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return false;
    }
    let mut byte = [0_u8; 1];
    let gone = match stream.peek(&mut byte) {
        Ok(0) => true,
        Ok(_) => false,
        Err(error) => !matches!(
            error.kind(),
            std::io::ErrorKind::WouldBlock
                | std::io::ErrorKind::TimedOut
                | std::io::ErrorKind::Interrupted
        ),
    };
    if stream.set_nonblocking(false).is_err() {
        return true;
    }
    gone
}
