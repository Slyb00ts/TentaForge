// =============================================================================
// File: gather.rs
// Description: Receives one request's head and body for a text server OFF the serving loop, under
//              a head deadline and a body rate floor, and hands the loop the bytes.
// Example: let bytes = gather(&mut stream, Vec::new(), &limits); // None: answered and closed
// =============================================================================

//! **Gathering a request off the loop** (TF-P02-104, the accept-ahead doorway check of
//! 2026-11-04, `evidence/TF-P02-104/accept-ahead-doorway-text-server-20261104.md`).
//!
//! A text server's loop read every head and body itself, so one connection that sent nothing held
//! the decode of every other request for the socket's idle bound (10.7 s, then a `500`), and one
//! that trickled a byte at a time for as long as it trickled (20 s and more). Here a thread of the
//! [`crate::keepalive::Doorway`] reads the request first: the head under [`HEAD_SECONDS`], the
//! body under the task floor ([`crate::server::task_request_deadline`]), and only a request whose
//! bytes are all here is posted to the loop, as the *carried bytes* of its connection — the loop's
//! reader serves them before any byte of the socket (K7), so it parses exactly what it parsed
//! before and never waits on a client. A request that misses a deadline, or is malformed, is
//! answered here (`408`, `400`, `431`, ...) and closed; the loop never sees it.
//!
//! The head is read before the credential is checked, so the defence against a connection that
//! never authenticates is the deadline and the bound on gatherers ([`MAX_GATHERERS`]); past it the
//! acceptor answers `503` with `Retry-After: 1` and closes.
//!
//! A body is gathered only up to the larger of the JSON bound and the speech bound; a request
//! that declares more is posted with its head alone and the loop refuses it from the head, as it
//! always did. An `Expect: 100-continue` is answered here, before the body is read; the loop's own
//! reader writes the interim response again when it parses the head, which HTTP allows.

use crate::error::{ServingRefusal, ServingResult};
use crate::http::{DeadlineReader, HttpHead, HttpLimits};
use crate::server::{HttpServer, continue_if_expected, refusal_response, task_request_deadline};
use crate::wire::WireDialect;
use std::io::{BufReader, Read};
use std::net::{Shutdown, TcpStream};
use std::time::{Duration, Instant};

/// **How long a head may take from the first byte or the accept** (the graph servers' bound,
/// `crate::receive::RECEIVED_HEAD_SECONDS`): two seconds.
pub const HEAD_SECONDS: u64 = 2;

/// **How many requests are gathered at once** on one server. A connection past it is answered
/// `503` and closed by the acceptor.
pub const MAX_GATHERERS: usize = 64;

/// **How many body bytes all gatherers of one server hold at once** (256 MiB): a body is reserved
/// from it at its `Content-Length`, before any body byte is read and before the credential is
/// checked, and given back when the loop takes the request (or the connection goes). A request
/// that finds the budget spent is answered `503` by name. One request is at most its route's bound
/// (1 MiB for JSON, the speech bound for speech), so a legitimate request always fits an idle one.
pub const MAX_GATHERED_BYTES: u64 = 256 << 20;

/// The bytes gatherers hold, against [`MAX_GATHERED_BYTES`] (or a test's smaller bound).
#[derive(Clone, Debug)]
pub(crate) struct GatheredBytes {
    held: std::sync::Arc<std::sync::atomic::AtomicU64>,
    limit: u64,
}

impl GatheredBytes {
    pub(crate) fn new(limit: u64) -> Self {
        Self {
            held: std::sync::Arc::default(),
            limit,
        }
    }

    /// Reserves `bytes`, or `None` when that would pass the limit.
    pub(crate) fn reserve(&self, bytes: u64) -> Option<ByteHold> {
        self.held
            .try_update(
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
                |held| held.checked_add(bytes).filter(|total| *total <= self.limit),
            )
            .ok()
            .map(|_| ByteHold {
                held: std::sync::Arc::clone(&self.held),
                bytes,
            })
    }

    /// The most bytes it holds.
    pub(crate) const fn limit(&self) -> u64 {
        self.limit
    }

    #[cfg(test)]
    pub(crate) fn held(&self) -> u64 {
        self.held.load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// A reservation of body bytes, given back on drop on whichever thread drops it.
#[derive(Debug)]
pub(crate) struct ByteHold {
    held: std::sync::Arc<std::sync::atomic::AtomicU64>,
    bytes: u64,
}

impl Drop for ByteHold {
    fn drop(&mut self) {
        self.held
            .fetch_sub(self.bytes, std::sync::atomic::Ordering::SeqCst);
    }
}

/// What a gatherer reads under.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GatherLimits {
    /// The head's whole deadline.
    pub(crate) head: Duration,
    /// The transport's bounds, the same ones the loop's reader applies.
    pub(crate) http: HttpLimits,
    /// The longest body of a JSON route; a request declaring more is posted without its body.
    pub(crate) body_ceiling: u64,
    /// The longest speech upload (`0`: the server has no speech route), for the speech routes
    /// alone, so a JSON route never gathers more than `body_ceiling`.
    pub(crate) speech_bound: u64,
    /// The JSON bound the loop's reader parses a body under, so a gatherer parses it alike
    /// (`crate::server::read_carried`).
    pub(crate) body_limits: tenta_structured_output::limits::GrammarLimits,
}

impl GatherLimits {
    /// The limits of `server`: its transport bounds and the larger of its two body bounds.
    pub(crate) fn of(server: &HttpServer, head: Duration) -> Self {
        Self {
            head,
            http: server.limits,
            body_ceiling: server.limits.max_body_bytes,
            speech_bound: server.speech_bound(),
            body_limits: server.body_limits,
        }
    }
}

/// A reader that keeps every byte it passes on, so the loop can be handed the request whole.
struct Tee<'s> {
    inner: DeadlineReader<'s>,
    seen: Vec<u8>,
}

impl Read for Tee<'_> {
    fn read(&mut self, into: &mut [u8]) -> std::io::Result<usize> {
        let read = self.inner.read(into)?;
        if let Some(bytes) = into.get(..read) {
            self.seen.extend_from_slice(bytes);
        }
        Ok(read)
    }
}

/// **Reads one request's head and body from `stream`**, serving `carry` (bytes already taken off
/// the socket) first. `Some(bytes)` is everything read, the request first: the loop's reader
/// parses it without touching the socket. `None`: the connection missed a deadline, broke a bound
/// or went away, and has been answered where an answer could be written and closed.
pub(crate) fn gather(
    stream: &mut TcpStream,
    carry: Vec<u8>,
    limits: &GatherLimits,
    budget: &GatheredBytes,
) -> Option<(Vec<u8>, Option<ByteHold>)> {
    let started = Instant::now();
    if HttpServer::bound_in_time(stream, &limits.http).is_err() {
        close(stream);
        return None;
    }
    let idle = match limits.http.max_idle_millis {
        0 => None,
        millis => Some(Duration::from_millis(millis)),
    };
    let outcome = {
        let mut reader = BufReader::new(Tee {
            inner: DeadlineReader::new(stream, idle).carrying(carry),
            seen: Vec::new(),
        });
        let outcome = read_request(&mut reader, started, limits, budget);
        outcome.map(|hold| (reader.into_inner().seen, hold))
    };
    match outcome {
        Ok(bytes) => Some(bytes),
        Err(refusal) => {
            answer(stream, &refusal);
            None
        }
    }
}

fn read_request(
    reader: &mut BufReader<Tee<'_>>,
    started: Instant,
    limits: &GatherLimits,
    budget: &GatheredBytes,
) -> ServingResult<Option<ByteHold>> {
    let timed_out = |received: u64, expected: u64| ServingRefusal::RequestDeadlineExceeded {
        at: "request",
        received,
        expected,
    };
    let deadline = started.checked_add(limits.head).unwrap_or(started);
    reader
        .get_mut()
        .inner
        .set_deadline(Some(deadline))
        .map_err(|error| ServingRefusal::Transport {
            at: "read deadline",
            kind: error.kind(),
        })?;
    let head = HttpHead::read_from(reader, &limits.http).map_err(|refusal| match refusal {
        ServingRefusal::Transport { kind, .. } if is_timeout(kind) => timed_out(0, 0),
        other => other,
    })?;
    let length = head.content_length()?;
    let speech = limits.speech_bound > 0
        && [
            crate::speech_route::TRANSCRIPTIONS_ROUTE,
            crate::speech_route::TRANSLATIONS_ROUTE,
            crate::speech_route::SPEECH_ROUTE,
        ]
        .contains(&(head.method(), head.target()));
    let ceiling = if !speech {
        limits.body_ceiling
    } else if head.target() == crate::speech_route::SPEECH_ROUTE.1 {
        limits
            .speech_bound
            .min(crate::speech_route::SPEECH_REQUEST_BYTES)
    } else {
        limits.speech_bound
    };
    let Some(length) = length.filter(|length| *length > 0 && *length <= ceiling) else {
        return Ok(None);
    };
    // Reserved at the declared length, which the route bound has already capped, before a body
    // byte is read.
    let hold = budget
        .reserve(length)
        .ok_or(ServingRefusal::ReceiveCapacity {
            what: "the bytes of requests being received",
        })?;
    let wanted = usize::try_from(length).map_err(|_| ServingRefusal::BodyTooLarge {
        bytes: length,
        limit: ceiling,
    })?;
    reader
        .get_mut()
        .seen
        .try_reserve(wanted)
        .map_err(|_| ServingRefusal::BodyAllocationRefused { bytes: length })?;
    continue_if_expected(&head, reader.get_mut().inner.stream())?;
    let body_deadline = task_request_deadline(started, length);
    reader
        .get_mut()
        .inner
        .set_deadline(Some(body_deadline))
        .map_err(|error| ServingRefusal::Transport {
            at: "read deadline",
            kind: error.kind(),
        })?;
    let mut scratch = [0_u8; 8 * 1024];
    let mut received = 0_u64;
    while received < length {
        let want = usize::try_from(length - received)
            .map_or(scratch.len(), |left| left.min(scratch.len()));
        let Some(into) = scratch.get_mut(..want) else {
            break;
        };
        match reader.read(into) {
            Ok(0) => {
                return Err(ServingRefusal::Transport {
                    at: "request body",
                    kind: std::io::ErrorKind::UnexpectedEof,
                });
            }
            Ok(n) => received = received.saturating_add(n as u64),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) if is_timeout(error.kind()) => return Err(timed_out(received, length)),
            Err(error) => {
                return Err(ServingRefusal::Transport {
                    at: "request body",
                    kind: error.kind(),
                });
            }
        }
    }
    Ok(Some(hold))
}

const fn is_timeout(kind: std::io::ErrorKind) -> bool {
    matches!(
        kind,
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
    )
}

/// Writes `refusal`'s status where a status makes sense (not to a peer that reset or left), once,
/// under a short bound, and closes.
fn answer(stream: &mut TcpStream, refusal: &ServingRefusal) {
    let peer_gone = matches!(
        refusal,
        ServingRefusal::Transport { kind, .. }
            if !is_timeout(*kind) && *kind != std::io::ErrorKind::InvalidData
    );
    if !peer_gone {
        let mut bytes = Vec::new();
        if refusal_response(refusal, WireDialect::Native)
            .write_to(&mut bytes)
            .is_ok()
            && stream
                .set_write_timeout(Some(Duration::from_millis(500)))
                .is_ok()
        {
            let _written = std::io::Write::write_all(stream, &bytes);
        }
    }
    close(stream);
}

fn close(stream: &TcpStream) {
    let _shut = stream.shutdown(Shutdown::Both);
}

#[cfg(test)]
mod tests {
    use crate::http::HttpLimits;
    use crate::keepalive::{Doorway, KeepAliveLimits};
    use crate::server::{Arrived, HttpServer};
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    fn tenta_bounded(stream: &mut TcpStream) -> crate::http::BoundedWrite<&mut TcpStream> {
        crate::http::BoundedWrite::new(stream)
    }

    const STATS: &[u8] = b"GET /v1/stats HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer abc\r\n\r\n";

    /// What the loop saw while slow and silent clients were connected.
    #[cfg_attr(not(unix), allow(dead_code))]
    struct Report {
        /// The longest the loop's read of one posted connection took.
        loop_blocked_max: Duration,
        /// From the victim's send to its arrival at the loop (`None`: never within 3 s).
        victim_after: Option<Duration>,
        /// The slow clients that were answered `408` and closed within the time allowed.
        answered_408: usize,
        slow: usize,
    }

    /// `per_kind` silent, head-trickling and body-trickling connections, then one whole request;
    /// the test thread is the loop.
    fn beside_slow_clients(per_kind: usize, head: Duration) -> Report {
        let server = HttpServer::bound("127.0.0.1:0", HttpLimits::strict()).expect("a listener");
        let address = server.address().expect("the address");
        let doorway = Doorway::open_under(
            &server,
            KeepAliveLimits::production(),
            head,
            super::MAX_GATHERED_BYTES,
            crate::gathered_prompt::PromptMakers::none(),
        )
        .expect("a doorway");
        let stop = Arc::new(AtomicBool::new(false));
        let mut slow = Vec::new();
        for kind in 0..3 {
            for _ in 0..per_kind {
                let stop = Arc::clone(&stop);
                slow.push(std::thread::spawn(move || {
                    let mut stream = TcpStream::connect(address).expect("a slow client");
                    let _t = stream.set_read_timeout(Some(Duration::from_millis(20)));
                    let script: &[u8] = match kind {
                        0 => b"",
                        1 => b"POST /v1/serve HTTP/1.1\r\nHost: x\r\nX-Slow: aaaaaaaaaaaaaaaaaaaa",
                        _ => {
                            b"POST /v1/serve HTTP/1.1\r\nHost: x\r\nContent-Length: 100000\r\n\r\n{"
                        }
                    };
                    let mut sent = 0_usize;
                    // The body kind sends its head whole, so it is the body it trickles.
                    if kind == 2 && stream.write_all(script).is_ok() {
                        sent = script.len();
                    }
                    let started = Instant::now();
                    let mut answer = Vec::new();
                    while started.elapsed() < Duration::from_millis(4_500)
                        && !stop.load(Ordering::SeqCst)
                    {
                        // One byte per 100 ms until the script is spent (the body kind then keeps
                        // sending filler), nothing at all for the silent kind.
                        if kind != 0 {
                            let byte = script.get(sent).copied().unwrap_or(b'x');
                            if stream.write_all(&[byte]).is_err() {
                                break;
                            }
                            sent += 1;
                        }
                        let mut buffer = [0_u8; 256];
                        match stream.read(&mut buffer) {
                            Ok(0) => break,
                            Ok(n) => answer.extend_from_slice(buffer.get(..n).unwrap_or_default()),
                            Err(_) => {}
                        }
                        std::thread::sleep(Duration::from_millis(80));
                    }
                    // The body kind is answered at the body deadline, past this window (its own test
                    // below); here it only has to leave the loop free.
                    (kind != 2).then(|| answer.starts_with(b"HTTP/1.1 408"))
                }));
            }
        }
        std::thread::sleep(Duration::from_millis(300));
        let sent_at = Instant::now();
        let mut victim = TcpStream::connect(address).expect("the victim");
        victim.write_all(STATS).expect("the victim's request");
        let clock = crate::fixture::clock();
        let mut loop_blocked_max = Duration::ZERO;
        let mut victim_after = None;
        while sent_at.elapsed() < Duration::from_secs(3) {
            if let Some(arrival) = doorway.next(false) {
                let began = Instant::now();
                let arrived = server.read_arrival(arrival, &clock);
                loop_blocked_max = loop_blocked_max.max(began.elapsed());
                if matches!(arrived, Ok(Arrived::Stats(_))) {
                    victim_after = Some(sent_at.elapsed());
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        // Let the head deadline pass for the slow ones, then count who was answered.
        std::thread::sleep(Duration::from_millis(2_300));
        stop.store(true, Ordering::SeqCst);
        let judged: Vec<bool> = slow
            .into_iter()
            .filter_map(|client| client.join().ok().flatten())
            .collect();
        let total = judged.len();
        let answered_408 = judged.iter().filter(|answered| **answered).count();
        Report {
            loop_blocked_max,
            victim_after,
            answered_408,
            slow: total,
        }
    }

    /// **Silent, head-trickling and body-trickling connections never hold the loop** (the
    /// doorway check of 2026-11-04: one of them froze all decode for 10 to 27 s): 48 of them
    /// beside one whole request, the request reaches the loop at once, the loop's read of any
    /// posted connection takes milliseconds, and every slow connection is answered `408`.
    #[test]
    #[cfg(unix)]
    fn slow_connections_never_hold_the_loop_and_are_answered_408() {
        let report = beside_slow_clients(16, Duration::from_secs(super::HEAD_SECONDS));
        let after = report
            .victim_after
            .expect("the whole request reached the loop");
        assert!(
            after < Duration::from_millis(500),
            "victim arrived after {after:?}"
        );
        assert!(
            report.loop_blocked_max < Duration::from_millis(100),
            "the loop was held {:?}",
            report.loop_blocked_max
        );
        assert_eq!(
            report.answered_408, report.slow,
            "every slow connection gets a 408"
        );
    }

    /// The mutant of the test above: with the head deadline gone (60 s) the slow connections are
    /// never answered, which the assertion above refuses.
    #[test]
    fn without_the_head_deadline_the_slow_connections_stay_held() {
        let report = beside_slow_clients(2, Duration::from_secs(60));
        assert_eq!(
            report.answered_408, 0,
            "no deadline, no 408 within the time allowed"
        );
    }

    /// Past the gatherers' bound a connection is answered `503` and closed, not held.
    #[test]
    fn past_the_gatherers_a_connection_is_answered_503() {
        let server = HttpServer::bound("127.0.0.1:0", HttpLimits::strict()).expect("a listener");
        let address = server.address().expect("the address");
        let _doorway = Doorway::open_under(
            &server,
            KeepAliveLimits::production(),
            Duration::from_secs(30),
            super::MAX_GATHERED_BYTES,
            crate::gathered_prompt::PromptMakers::none(),
        )
        .expect("a doorway");
        let held: Vec<TcpStream> = (0..super::MAX_GATHERERS)
            .map(|_| TcpStream::connect(address).expect("a silent client"))
            .collect();
        std::thread::sleep(Duration::from_millis(400));
        let mut over = TcpStream::connect(address).expect("one more");
        over.set_read_timeout(Some(Duration::from_secs(2)))
            .expect("timeout");
        let mut answer = Vec::new();
        let _read = over.read_to_end(&mut answer);
        assert!(
            answer.starts_with(b"HTTP/1.1 503"),
            "answered {:?}",
            String::from_utf8_lossy(&answer)
        );
        drop(held);
    }

    /// **A client that stops reading never holds the loop past the write stall**: the answer's
    /// socket carries `WRITE_STALL`, so a write into a peer that reads nothing fails within a few
    /// seconds instead of the 10 s idle bound.
    #[test]
    fn a_client_that_never_reads_cannot_hold_the_loop_past_the_write_stall() {
        let server = HttpServer::bound("127.0.0.1:0", HttpLimits::strict()).expect("a listener");
        let address = server.address().expect("the address");
        let doorway = Doorway::open(
            &server,
            KeepAliveLimits::production(),
            crate::gathered_prompt::PromptMakers::none(),
        )
        .expect("a doorway");
        let mut client = TcpStream::connect(address).expect("the client");
        client.write_all(STATS).expect("the request");
        let clock = crate::fixture::clock();
        let arrival = loop {
            if let Some(arrival) = doorway.next(false) {
                break arrival;
            }
            std::thread::sleep(Duration::from_millis(2));
        };
        let Ok(Arrived::Stats(mut ask)) = server.read_arrival(arrival, &clock) else {
            panic!("a stats ask");
        };
        // Frames of a stream are small: 4 KiB written and flushed at a time, as many as it takes
        // to fill the buffers, whatever size the host gives them. The bound is a frame's own: the
        // frame that finds the buffers full fails within the stall, never several stalls.
        let mut sink = tenta_bounded(&mut ask.stream);
        let frame = [0_u8; 4096];
        let mut longest = Duration::ZERO;
        let mut failed = false;
        for _ in 0..262_144 {
            let began = Instant::now();
            let outcome = sink.write_all(&frame).and_then(|()| sink.flush());
            longest = longest.max(began.elapsed());
            if outcome.is_err() {
                failed = true;
                break;
            }
        }
        assert!(failed, "1 GiB went into a peer that reads nothing");
        assert!(
            longest < crate::server::WRITE_STALL + Duration::from_millis(1_000),
            "a frame held the loop {longest:?}"
        );
        drop(client);
    }

    /// **The body has a deadline of its own**, counted past the head's: a whole head with a body
    /// that stalls is answered `408` after the head deadline, at the task floor's grace. The
    /// mutant (no body deadline: the head's stays) answers it at the head's two seconds, which
    /// the lower bound refuses.
    #[test]
    fn a_stalled_body_is_answered_408_at_the_body_deadline_not_the_head_deadline() {
        let server = HttpServer::bound("127.0.0.1:0", HttpLimits::strict()).expect("a listener");
        let address = server.address().expect("the address");
        let _doorway = Doorway::open(
            &server,
            KeepAliveLimits::production(),
            crate::gathered_prompt::PromptMakers::none(),
        )
        .expect("a doorway");
        let mut client = TcpStream::connect(address).expect("the client");
        client
            .write_all(b"POST /v1/serve HTTP/1.1\r\nHost: x\r\nContent-Length: 10\r\n\r\nab")
            .expect("head and two body bytes");
        client
            .set_read_timeout(Some(Duration::from_secs(12)))
            .expect("timeout");
        let began = Instant::now();
        let mut answer = Vec::new();
        let _read = client.read_to_end(&mut answer);
        assert!(
            answer.starts_with(b"HTTP/1.1 408"),
            "{:?}",
            String::from_utf8_lossy(&answer)
        );
        assert!(
            began.elapsed() > Duration::from_millis(3_500),
            "answered at the head deadline: {:?}",
            began.elapsed()
        );
        assert!(
            began.elapsed() < Duration::from_secs(10),
            "late: {:?}",
            began.elapsed()
        );
    }

    /// **Gathered bodies are bounded in total, before the credential is checked**: with a budget
    /// of 4 MiB, 64 connections each declaring a 900 KiB body and sending a byte of it hold at
    /// most the budget (the rest are answered `503` by name at once), and a legitimate small
    /// request still gets through to the loop; every byte comes back when the clients go.
    #[test]
    fn sixty_four_large_body_connections_do_not_pass_the_budget_and_a_legitimate_request_gets_through()
     {
        let server = HttpServer::bound("127.0.0.1:0", HttpLimits::strict()).expect("a listener");
        let address = server.address().expect("the address");
        let budget = 4 << 20;
        let doorway = Doorway::open_under(
            &server,
            KeepAliveLimits::production(),
            Duration::from_secs(2),
            budget,
            crate::gathered_prompt::PromptMakers::none(),
        )
        .expect("a doorway");
        let large = b"POST /v1/serve HTTP/1.1\r\nHost: x\r\nContent-Length: 921600\r\n\r\nx";
        let mut clients: Vec<TcpStream> = (0..64)
            .map(|_| {
                let mut stream = TcpStream::connect(address).expect("a large-body client");
                stream.write_all(large).expect("the head and a byte");
                stream
                    .set_read_timeout(Some(Duration::from_millis(1_500)))
                    .expect("timeout");
                stream
            })
            .collect();
        std::thread::sleep(Duration::from_millis(600));
        assert!(
            doorway.gathered_bytes() <= budget,
            "held {}",
            doorway.gathered_bytes()
        );
        assert!(
            doorway.gathered_bytes() >= 900 * 1024,
            "something is reserved"
        );
        let refused = clients
            .iter_mut()
            .filter_map(|stream| {
                let mut answer = [0_u8; 12];
                (stream.read_exact(&mut answer).is_ok() && answer.starts_with(b"HTTP/1.1 503"))
                    .then_some(())
            })
            .count();
        assert!(refused >= 64 - 4, "{refused} of 64 refused by name");
        // A legitimate small request is not shut out by the slow large ones.
        let mut good = TcpStream::connect(address).expect("a good client");
        good.write_all(b"POST /v1/serve HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}")
            .expect("a small request");
        let clock = crate::fixture::clock();
        let began = Instant::now();
        let mut reached = false;
        while began.elapsed() < Duration::from_secs(2) && !reached {
            // Only the legitimate request can arrive: the large ones were refused or still wait.
            if let Some(arrival) = doorway.next(false) {
                let _read = server.read_arrival(arrival, &clock);
                reached = true;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(reached, "the legitimate request reached the loop");
        drop(clients);
        let began = Instant::now();
        while doorway.gathered_bytes() > 0 && began.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(doorway.gathered_bytes(), 0, "every reserved byte came back");
    }

    /// Waits (at most ten seconds) until `doorway` counts `n` requests on their way: a loaded machine delays the acceptor thread by more than any fixed sleep.
    fn wait_inbound(doorway: &Doorway, n: usize) {
        let began = Instant::now();
        while doorway.inbound() != n && began.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(doorway.inbound(), n, "requests on their way");
    }

    /// **The loop's hold for the rest of a burst never delays a lone request and waits only while a request is on its way**: with nothing inbound `next_until` returns at once
    /// (a deadline a second away is not waited for); with a head still arriving it returns the connection as soon as it is whole; with one that never completes it gives up at
    /// the deadline, and a request that completes after the deadline is simply there for the next look.
    #[test]
    fn the_hold_waits_only_while_a_request_is_on_its_way() {
        let server = HttpServer::bound("127.0.0.1:0", HttpLimits::strict()).expect("a listener");
        let address = server.address().expect("the address");
        let doorway = Doorway::open(
            &server,
            KeepAliveLimits::production(),
            crate::gathered_prompt::PromptMakers::none(),
        )
        .expect("a doorway");
        // nothing on its way: at once
        let began = Instant::now();
        assert!(doorway.next_until(began + Duration::from_secs(1)).is_none());
        assert!(
            began.elapsed() < Duration::from_millis(50),
            "{:?}",
            began.elapsed()
        );
        // a head that completes 30 ms later: returned when whole, well before a generous deadline
        let mut slow = TcpStream::connect(address).expect("a client");
        slow.write_all(b"GET /v1/stats HTTP/1.1\r\nHost: x\r\n")
            .expect("half a head");
        wait_inbound(&doorway, 1);
        let finisher = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            slow.write_all(b"Authorization: Bearer abc\r\n\r\n")
                .expect("the rest");
            slow
        });
        let began = Instant::now();
        let arrival = doorway.next_until(began + Duration::from_secs(1));
        assert!(arrival.is_some(), "the completed request arrives");
        assert!(
            began.elapsed() < Duration::from_millis(500),
            "{:?}",
            began.elapsed()
        );
        let _slow = finisher.join().expect("the client");
        // the first request's gatherer has finished before the next one is counted
        wait_inbound(&doorway, 0);
        // a head that never completes: the hold gives up at its deadline (2 s head deadline is later)
        let mut stuck = TcpStream::connect(address).expect("a client");
        stuck
            .write_all(b"GET /v1/stats HTTP/1.1\r\n")
            .expect("a start");
        wait_inbound(&doorway, 1);
        let began = Instant::now();
        assert!(
            doorway
                .next_until(began + Duration::from_millis(40))
                .is_none()
        );
        let waited = began.elapsed();
        assert!(
            waited >= Duration::from_millis(35) && waited < Duration::from_millis(200),
            "{waited:?}"
        );
    }
}
