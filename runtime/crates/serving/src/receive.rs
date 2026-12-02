// =============================================================================
// File: receive.rs
// Description: S4d2: a graph server whose bodies are received, and whose images are decoded, on
//              bounded reader threads, while every entry and plugin call stays on the one loop.
// Example: server.serve_receiving(&mut entry, &ports, &mut routes, &clock, &mut audit,
//              ReceiveLimits::production(), 0, |result| println!("{result:?}"))?;
// =============================================================================

//! **The receiving server** (TF-P02-080 S4d2; PM decisions R1–R11 and B1–B5 of 2026-10-09,
//! `evidence/TF-P02-080/s4d2-design-20261009/README.md`).
//!
//! The single serving loop used to read every head and body and decode every image itself, so one
//! slow uploader held every other request for its whole funded deadline (S4-C42 baseline: a fast
//! request waited 6.85 s behind three slow uploads, for 0.44 s of its own service). Here:
//!
//! - **An acceptor thread** accepts connections. Each takes a **head reader** (at most
//!   [`ReceiveLimits::head_readers`]); with none free, the acceptor writes one `503` with
//!   `Retry-After: 1`, shuts the socket and moves on — it never lingers (B2).
//! - **A reader thread per connection** reads the head under its own deadline, then asks the loop
//!   to authenticate, to grant a **body reader** (at most [`ReceiveLimits::body_readers`], and at
//!   most [`ReceiveLimits::readers_per_tenant`] per tenant, B3) and, above
//!   [`ReceiveLimits::large_body_bytes`], a **large-body slot** (at most
//!   [`ReceiveLimits::large_slots`], one per tenant, R2), and to reserve the body. Its wait is
//!   bounded by the head deadline and [`ReceiveLimits::loop_wait`] (R3). It then receives the body
//!   under a deadline counted from the grant, and — for a task route — decodes and prepares the
//!   image between the loop's admission (phase 1) and the run (phase 2) (R6), and writes the
//!   answer (R7).
//! - **The loop** (the caller's thread) owns the entry, the audit sink and every graph; it is the
//!   only thread that calls the entry or a plugin (`ServedGraph` is not `Send`). It answers readers
//!   through unbounded channels and never waits on one.
//!
//! - **Keep-alive** (`ReceiveLimits::keep_alive`, K1-K11 of
//!   `evidence/TF-P02-080/keepalive-20261013/README.md`): after a whole answer an HTTP/1.1
//!   connection's reader takes a place in the bounded idle set, gives its reader back and waits
//!   for the next request's first byte; it then takes a head reader as a fresh connection would
//!   and reads that request under a head deadline counted from the wake. Every request is
//!   authenticated and admitted on its own.
//!
//! Every reservation, slot and admission hold is an owned value that releases on drop, on any
//! thread, so a reader that panics, a client that leaves and a request the loop never reaches all
//! give everything back (R10). Text routes on a graph server reach the entry through a reader too
//! and are answered with the same bytes as before (R8); a text server is unchanged.

use crate::PresentedCredential;
use crate::entry::{AdmittedDetection, DetectionStop, PreparedDetection, ServingEntry};
use crate::entry::{ServingOutcome, VISION_DETECT_TASK};
use crate::error::{ServingRefusal, ServingResult};
use crate::grant_queue::{Acquisition, Bounds, Departed, GrantQueue};
use crate::graph_charges::{GraphCharges, TransientCharge};
use crate::http::{DeadlineReader, HttpHead, HttpRequest, leftover, linger, read_body_before};
use crate::keepalive::{Idle, IdleSet, KeepAliveLimits, Wake};
use crate::ports::{GraphModel, InstalledPorts};
use crate::request::{DetectionTask, ServingRequest, ServingTrace};
use crate::server::{
    GRAPH_ROUTES, GraphRoute, GraphRoutes, HttpServer, TASK_BODY_FLOOR_BYTES_PER_SECOND,
    TASK_BODY_GRACE_SECONDS, TENSOR_FRAME_MEDIA_TYPE, body_refusal, continue_if_expected,
    refusal_response,
};
use crate::tensor_frame::{MAX_FRAME_PREFIX_BYTES, TensorFrame};
use crate::wire::WireDialect;
use std::cell::Cell;
use std::collections::{BTreeMap, VecDeque};
use std::io::{BufReader, Write as _};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};
use tenta_core_types::SecureClock;
use tenta_security::AuditSink;

/// **How long a head may take from accept, off the loop** (S4d2, PM decision R4): two seconds.
pub const RECEIVED_HEAD_SECONDS: u64 = 2;

/// `/v1/tensors`' grace before its body floor, counted from the loop's grant (R4).
pub const RECEIVED_TENSORS_GRACE_SECONDS: u64 = 2;

/// **`/v1/tensors`' body floor off the loop** (R4): 8 MiB/s, so a 48 MiB frame arrives within
/// about 8 s and YuNet's 4.9 MB frame within about 2.6 s — a 100 Mbit/s client is answered. The
/// on-loop 50 MB/s floor shut out every client below about 400 Mbit/s only because the loop was at
/// stake. Task routes keep the PM's phone-upload floor,
/// [`crate::server::TASK_BODY_FLOOR_BYTES_PER_SECOND`].
pub const RECEIVED_TENSORS_FLOOR_BYTES_PER_SECOND: u64 = 8 << 20;

/// `grant + grace + length / floor`, fail-closed: an unrepresentable deadline is `granted` itself.
fn after(granted: Instant, grace_seconds: u64, length: u64, floor: u64) -> Instant {
    let nanos = u128::from(length) * 1_000_000_000 / u128::from(floor);
    let budget = Duration::from_secs(grace_seconds).saturating_add(Duration::from_nanos(
        u64::try_from(nanos).unwrap_or(u64::MAX),
    ));
    granted.checked_add(budget).unwrap_or(granted)
}

/// **The body deadline of a received request**, counted from the loop's grant, so the loop's own
/// latency is never charged to the client (R3/R4): `/v1/tensors` `2 s + length / 8 MiB/s`; task
/// routes `5 s + length / 512 KiB/s`.
#[must_use]
pub fn received_body_deadline(granted: Instant, task_route: bool, length: u64) -> Instant {
    if task_route {
        after(
            granted,
            TASK_BODY_GRACE_SECONDS,
            length,
            TASK_BODY_FLOOR_BYTES_PER_SECOND,
        )
    } else {
        after(
            granted,
            RECEIVED_TENSORS_GRACE_SECONDS,
            length,
            RECEIVED_TENSORS_FLOOR_BYTES_PER_SECOND,
        )
    }
}

/// **The answer deadline of a received request** (R4, R7): `2 s + length / 8 MiB/s` from the
/// first answer byte, written by the reader, never by the loop.
#[must_use]
pub fn received_answer_deadline(started: Instant, length: u64) -> Instant {
    after(
        started,
        RECEIVED_TENSORS_GRACE_SECONDS,
        length,
        RECEIVED_TENSORS_FLOOR_BYTES_PER_SECOND,
    )
}

/// A fault a control injects into a reader (fixture builds only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReceiveFault {
    None,
    /// The reader panics after phase 1 admitted its detection request, before the decode.
    PanicBetweenPhases,
    /// The acceptor is never woken by a connection to its own listener: shutdown must not depend
    /// on that connection (security review of `896cdcc0`, L-b).
    NoWake,
}

/// **The receiving server's bounds** (S4d2, PM decisions R2, R3, B3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReceiveLimits {
    /// Connections reading their head, unauthenticated (B3: at most 8).
    pub head_readers: usize,
    /// Authenticated connections receiving a body, decoding or waiting for their answer.
    pub body_readers: usize,
    /// Body readers one tenant may hold (B3: 4).
    pub readers_per_tenant: usize,
    /// Bodies above [`Self::large_body_bytes`] received at once (R2: 2).
    pub large_slots: usize,
    /// Large bodies one tenant may receive at once (R2: 1).
    pub large_slots_per_tenant: usize,
    /// A body above this takes a large-body slot (R2: 1 MiB).
    pub large_body_bytes: u64,
    /// **How long a reader waits for the loop's grant beyond its head deadline** (R3): one run's
    /// bound. YuNet's run is 0.42–0.44 s in a release build and about 0.7 s in a debug build; the
    /// loop never decodes, so its longest turn is one run. A reader that waits longer answers
    /// `503`, and the grant the loop sends later is dropped, giving its reservation back.
    pub loop_wait: Duration,
    /// **How long a reader waits for the loop at each later step** — the `/v1/tensors` name
    /// check and run, a task route's phase 1, phase 2 and a stop's settlement (R3; independent
    /// review round 2, finding 3). The loop answers every message in at most one run, and the
    /// messages queued ahead of a step are at most one run per other body reader (a body reader has
    /// one message in flight; a head reader's grant or text request runs no graph), so a step
    /// waits at most `body_readers + 1` turns of [`Self::loop_wait`] each: 34 s in production.
    /// Past it the reader answers `503`; what the loop sends later is dropped, and with it every
    /// reservation, slot and admission hold in it. A request whose phase 1 or run answer comes too
    /// late stays spent (it was admitted), as for a client that leaves.
    pub step_wait: Duration,
    /// **Keep-alive** (owner decision 2026-10-13, K1-K11): `None` answers every request
    /// `Connection: close` and ends its connection, as before; `Some` keeps an HTTP/1.1
    /// connection for its next request under these bounds. `tenta serve` switches it on.
    pub keep_alive: Option<KeepAliveLimits>,
    /// **Requests that may wait for a reader, a large-body slot or graph memory** (TF-P02-104):
    /// the grant queue's length. A waiter holds a thread, its head and one place, no body bytes.
    /// Past it a request is `503`.
    pub queue_max: usize,
    /// Places one tenant may hold of [`Self::queue_max`].
    pub queue_per_tenant: usize,
    /// **A waiting request is never refused before this** (the text server's rule,
    /// [`crate::drain::DRAIN_STALL_LIMIT`]).
    pub queue_stall: Duration,
    /// **The longest a request waits however well the readers drain**
    /// ([`crate::drain::DRAIN_HARD_LIMIT`]).
    pub queue_hard: Duration,
    fault: ReceiveFault,
}

impl ReceiveLimits {
    /// The PM's bounds (2026-10-09; head readers 64 and the grant queue, TF-P02-104): 64 head
    /// readers, 16 body readers, 4 per tenant, 2 large-body
    /// slots and 1 per tenant above 1 MiB, a two-second wait for the loop's grant and a
    /// 34-second wait for each later step.
    ///
    /// Sixteen body readers since 2026-12-01: the readers are a server's requests in flight, so
    /// eight fed a card like eight clients however many came. On the R9700 at 32 and 64 clients
    /// sixteen answered MoveNet 16 % and the palm detector 5 to 6 % more requests a second
    /// than eight, and 32 no more than sixteen (`evidence/TF-P02-104/body-readers-20261201.md`).
    #[must_use]
    pub const fn production() -> Self {
        const LOOP_WAIT: Duration = Duration::from_secs(2);
        const BODY_READERS: usize = 16;
        Self {
            head_readers: 64,
            body_readers: BODY_READERS,
            readers_per_tenant: 4,
            large_slots: 2,
            large_slots_per_tenant: 1,
            large_body_bytes: 1 << 20,
            loop_wait: LOOP_WAIT,
            step_wait: Duration::from_secs(LOOP_WAIT.as_secs() * (BODY_READERS as u64 + 1)),
            keep_alive: None,
            queue_max: 256,
            queue_per_tenant: 128,
            queue_stall: crate::drain::DRAIN_STALL_LIMIT,
            queue_hard: crate::drain::DRAIN_HARD_LIMIT,
            fault: ReceiveFault::None,
        }
    }

    /// The same bounds, keeping connections alive under `keep_alive` (K9).
    #[must_use]
    pub const fn keeping_alive(mut self, keep_alive: KeepAliveLimits) -> Self {
        self.keep_alive = Some(keep_alive);
        self
    }

    /// **The PM's bounds for a deployment of `tenants` tenants** (PM decision 2026-10-09,
    /// independent review round 2, finding 4). The per-tenant caps of B3 and R2 keep one tenant
    /// from holding every reader or large-body slot against the others; with exactly one tenant
    /// there are no others, and those caps would only become smaller global caps (in `tenta
    /// serve` every client authenticates as the one operator tenant). So with one tenant a tenant
    /// may hold every body reader and every large-body slot; with more than one, B3's caps apply
    /// ([`Self::production`]).
    #[must_use]
    pub const fn for_tenants(tenants: usize) -> Self {
        let mut limits = Self::production();
        if tenants == 1 {
            limits.readers_per_tenant = limits.body_readers;
            limits.large_slots_per_tenant = limits.large_slots;
            limits.queue_per_tenant = limits.queue_max;
        }
        limits
    }

    /// The same bounds, with every reader panicking between phase 1 and the decode (a control of
    /// R10 and B1).
    #[cfg(feature = "fixture")]
    #[must_use]
    pub const fn panicking_between_phases(mut self) -> Self {
        self.fault = ReceiveFault::PanicBetweenPhases;
        self
    }

    /// The same bounds, with the acceptor never woken by a connection to its own listener (a
    /// control that shutdown does not depend on that connection succeeding).
    #[cfg(feature = "fixture")]
    #[must_use]
    pub const fn without_wake(mut self) -> Self {
        self.fault = ReceiveFault::NoWake;
        self
    }
}

// ---- slots ----------------------------------------------------------------------------------

/// The readers and large-body slots in use, overall and per tenant.
#[derive(Debug, Default)]
struct SlotState {
    bodies: usize,
    large: usize,
    /// Per tenant: (body readers, large-body slots).
    tenants: BTreeMap<u64, (usize, usize)>,
    /// Places taken in the grant queue, overall and per tenant.
    queued: usize,
    queued_tenants: BTreeMap<u64, usize>,
}

/// **The receiving server's reader and slot table** (B3, R2), shared by the acceptor, the
/// readers and the loop. Every count is released by a guard's drop.
#[derive(Debug)]
struct Slots {
    limits: ReceiveLimits,
    heads: AtomicUsize,
    table: Mutex<SlotState>,
}

impl Slots {
    fn new(limits: ReceiveLimits) -> Arc<Self> {
        Arc::new(Self {
            limits,
            heads: AtomicUsize::new(0),
            table: Mutex::new(SlotState::default()),
        })
    }

    /// The table, recovering a poisoned lock: every write is one counter step under the lock, so
    /// a panic while holding it left consistent counts (as `GraphCharges::lock`).
    fn lock(&self) -> MutexGuard<'_, SlotState> {
        match self.table.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn head(self: &Arc<Self>) -> Option<HeadSlot> {
        self.heads
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |held| {
                (held < self.limits.head_readers).then_some(held + 1)
            })
            .ok()
            .map(|_| HeadSlot(Arc::clone(self)))
    }

    /// A body reader for `tenant`, and a large-body slot when `large`; otherwise what blocked it.
    /// A per-tenant cap as large as its pool is no limit of its own (a deployment of one tenant,
    /// [`ReceiveLimits::for_tenants`]): that tenant meets only the server's caps.
    fn try_body(self: &Arc<Self>, tenant: u64, large: bool) -> Result<BodySlot, Blocked> {
        let limits = self.limits;
        let mut table = self.lock();
        let (readers, large_held) = table.tenants.get(&tenant).copied().unwrap_or((0, 0));
        if limits.readers_per_tenant < limits.body_readers && readers >= limits.readers_per_tenant {
            return Err(Blocked::Tenant);
        }
        if large
            && limits.large_slots_per_tenant < limits.large_slots
            && large_held >= limits.large_slots_per_tenant
        {
            return Err(Blocked::Tenant);
        }
        if table.bodies >= limits.body_readers || (large && table.large >= limits.large_slots) {
            return Err(Blocked::Shared);
        }
        table.bodies += 1;
        table.large += usize::from(large);
        let entry = table.tenants.entry(tenant).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += usize::from(large);
        drop(table);
        Ok(BodySlot {
            slots: Arc::clone(self),
            tenant,
            large,
        })
    }

    /// A place in the grant queue for `tenant`, or the server's (`503`) or the tenant's (`429`)
    /// bound.
    fn queue_place(self: &Arc<Self>, tenant: u64) -> ServingResult<QueuePlace> {
        let limits = self.limits;
        let mut table = self.lock();
        if table.queued >= limits.queue_max {
            return Err(ServingRefusal::ReceiveCapacity {
                what: "the grant queue",
            });
        }
        let held = table.queued_tenants.get(&tenant).copied().unwrap_or(0);
        if limits.queue_per_tenant < limits.queue_max && held >= limits.queue_per_tenant {
            return Err(ServingRefusal::ReceiveTenantBusy {
                what: "the tenant's places in the grant queue",
            });
        }
        table.queued += 1;
        *table.queued_tenants.entry(tenant).or_insert(0) += 1;
        drop(table);
        Ok(QueuePlace {
            slots: Arc::clone(self),
            tenant,
        })
    }
}

/// What blocked a grant: the caller's own tenant cap (the queue passes over it) or a resource the
/// whole server shares (the queue waits for it in order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Blocked {
    Tenant,
    Shared,
}

/// One place in the grant queue, released on drop.
#[derive(Debug)]
struct QueuePlace {
    slots: Arc<Slots>,
    tenant: u64,
}

impl Drop for QueuePlace {
    fn drop(&mut self) {
        let mut table = self.slots.lock();
        table.queued = table.queued.saturating_sub(1);
        if let Some(held) = table.queued_tenants.get_mut(&self.tenant) {
            *held = held.saturating_sub(1);
            if *held == 0 {
                table.queued_tenants.remove(&self.tenant);
            }
        }
    }
}

/// One head reader, released on drop.
#[derive(Debug)]
struct HeadSlot(Arc<Slots>);

impl Drop for HeadSlot {
    fn drop(&mut self) {
        let _released = self
            .0
            .heads
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |held| {
                Some(held.saturating_sub(1))
            });
    }
}

/// **The one reader slot a connection holds, to its very end** (independent review round 2,
/// finding 1): its head reader until the loop grants a body reader, then that body reader. It is
/// released only after the connection's last write and lingering close, so a reader thread never
/// outlives its slot and the reader threads stay bounded by the head and body pools.
#[derive(Debug)]
struct Holding {
    _head: Option<HeadSlot>,
    _body: Option<BodySlot>,
    /// Tells the loop a body reader went back, so the grant queue is served at once.
    wake: Sender<ToLoop>,
}

impl Holding {
    const fn head(head: HeadSlot, wake: Sender<ToLoop>) -> Self {
        Self {
            _head: Some(head),
            _body: None,
            wake,
        }
    }

    /// The body reader goes back, and the loop is told.
    fn give_back_body(&mut self) {
        if self._body.take().is_some() {
            let _told = self.wake.send(ToLoop::Freed);
        }
    }

    /// From here the connection holds a body reader, not a head reader (B3).
    fn granted(&mut self, body: BodySlot) {
        self._body = Some(body);
        self._head = None;
    }

    /// The connection waits in the grant queue: it reads no head, so its head reader goes back.
    fn queued(&mut self) {
        self._head = None;
    }

    /// A kept connection's next request begins: it holds a head reader again (K2).
    fn next_request(&mut self, head: HeadSlot) {
        self._head = Some(head);
        self.give_back_body();
    }

    /// The connection is idle and holds an idle place instead (K2): both readers go back.
    fn release(&mut self) {
        self._head = None;
        self.give_back_body();
    }
}

impl Drop for Holding {
    fn drop(&mut self) {
        self.release();
    }
}

// ---- the request budget ---------------------------------------------------------------------

/// **The requests a receiving server still serves** (`requests`; `0`: until the process ends).
/// Each newly accepted connection claims one for its first request and each kept connection one
/// for every further request, so `tenta serve --requests N` counts requests (K8). Without
/// keep-alive only the acceptor claims, exactly as it counted connections before.
#[derive(Debug)]
struct Budget {
    limited: bool,
    left: AtomicUsize,
}

/// What a claim on the [`Budget`] answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Claim {
    /// A request may be served; `last` when it was the budget's last.
    Granted { last: bool },
    /// The server serves no further request.
    Spent,
}

impl Budget {
    fn new(requests: usize) -> Self {
        Self {
            limited: requests > 0,
            left: AtomicUsize::new(requests),
        }
    }

    fn claim(&self) -> Claim {
        if !self.limited {
            return Claim::Granted { last: false };
        }
        match self
            .left
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                left.checked_sub(1)
            }) {
            Ok(before) => Claim::Granted { last: before == 1 },
            Err(_) => Claim::Spent,
        }
    }

    fn spent(&self) -> bool {
        self.limited && self.left.load(Ordering::SeqCst) == 0
    }
}

/// **What a reader learned about one request that decides whether its connection is kept**
/// (K1).
#[derive(Clone, Copy, Debug, Default)]
struct Turn {
    /// Keep-alive is on, the request is HTTP/1.1 without `Connection: close`, the connection is
    /// under its request bound, and the server is neither stopping nor out of budget.
    may_keep: bool,
    /// The client asked to keep the connection (whatever the server decides).
    persistent: bool,
    /// The tenant the loop's grant authenticated for this request.
    tenant: Option<u64>,
    /// The request's body was read whole: nothing of it is left on the stream.
    complete: bool,
}

impl Turn {
    /// A whole answer keeps the connection.
    const fn keeps_answer(&self) -> bool {
        self.may_keep && self.complete && self.tenant.is_some()
    }

    /// A refusal written after the whole body keeps it, unless it is the server's fault (`5xx`)
    /// or an authentication or authorization refusal (`401`, `403`), which closes as on the text
    /// server (K1; security review of `896cdcc0`, L-a).
    fn keeps_refusal(&self, refusal: &ServingRefusal) -> bool {
        let status = refusal.http_status();
        self.keeps_answer() && status < 500 && status != 401 && status != 403
    }
}

/// One body reader of a tenant, with its large-body slot if it took one; released on drop.
#[derive(Debug)]
struct BodySlot {
    slots: Arc<Slots>,
    tenant: u64,
    large: bool,
}

impl Drop for BodySlot {
    fn drop(&mut self) {
        let mut table = self.slots.lock();
        table.bodies = table.bodies.saturating_sub(1);
        if self.large {
            table.large = table.large.saturating_sub(1);
        }
        let emptied = match table.tenants.get_mut(&self.tenant) {
            Some(entry) => {
                entry.0 = entry.0.saturating_sub(1);
                if self.large {
                    entry.1 = entry.1.saturating_sub(1);
                }
                *entry == (0, 0)
            }
            None => false,
        };
        if emptied {
            table.tenants.remove(&self.tenant);
        }
    }
}

// ---- messages -------------------------------------------------------------------------------

/// What the loop gives a reader before its body: the body's reservation and its body reader.
#[derive(Debug)]
struct Grant {
    funding: TransientCharge,
    slot: BodySlot,
}

/// What the loop tells a reader that asked for a grant.
enum GrantAnswer {
    /// The request waits in the grant queue and is refused if it waits past `deadline`.
    Queued { deadline: Instant },
    /// The grant, or why there is none.
    Final(ServingResult<Grant>),
}

/// A request in the grant queue: authenticated, holding nothing but its place.
struct Waiting {
    credential: PresentedCredential,
    length: u64,
    tenant: u64,
    verified: Cell<Instant>,
    reply: Reply<GrantAnswer>,
    _place: QueuePlace,
}

/// A served answer travelling back to its reader, named for its writer.
type Answered = ServingResult<(ServingOutcome, String)>;

/// **A reply to one reader, and whether that reader still waits for it** (independent review
/// round 2, finding 6): a reader that has stopped waiting (its bound passed) has dropped the only
/// strong count, so the loop skips the work it asked for — no authentication, audit, admission or
/// run for a request nobody will read.
struct Reply<T> {
    sender: Sender<T>,
    waiting: Weak<()>,
}

impl<T> Reply<T> {
    /// The reader stopped waiting.
    fn gone(&self) -> bool {
        self.waiting.strong_count() == 0
    }

    fn send(self, answer: T) -> Result<(), std::sync::mpsc::SendError<T>> {
        self.sender.send(answer)
    }

    /// An answer that is not the last one.
    fn notify(&self, answer: T) {
        let _sent = self.sender.send(answer);
    }
}

/// What a reader asks of the loop. Every reply is sent on an unbounded channel, so the loop never
/// waits on a reader; a reader that has gone drops what the loop sends, and with it every
/// reservation, slot and hold in it.
enum ToLoop {
    /// Authenticate, check the length against the route, grant a reader and slot, reserve.
    Grant {
        route: GraphRoute,
        credential: PresentedCredential,
        length: ServingResult<Option<u64>>,
        reply: Reply<GrantAnswer>,
    },
    /// A reader gave a body reader back: the grant queue may move.
    Freed,
    /// `/v1/tensors`: the prefix's model — ownership, then its own bound.
    Name {
        credential: PresentedCredential,
        model: String,
        length: u64,
        reply: Reply<ServingResult<usize>>,
    },
    /// `/v1/vision/ocr`: whether the recognition model is served as the CTC pick recognizer, before the detector runs; the answer is
    /// the most requests its plugin call carries.
    Recogniser {
        credential: PresentedCredential,
        model: String,
        reply: Reply<ServingResult<usize>>,
    },
    /// `/v1/tensors`: the whole request, served by the entry.
    Tensors {
        request: ServingRequest,
        index: usize,
        reply: Reply<Answered>,
    },
    /// The lines of one OCR image, or any requests of one graph a reader has ready together: all
    /// served in one call (G2), each answered in its place.
    TensorsMany {
        requests: Vec<ServingRequest>,
        index: usize,
        reply: Reply<Vec<Answered>>,
    },
    /// A task route: ownership of the named model and phase 1, in one round trip (R3).
    Admit {
        request: ServingRequest,
        reply: Reply<ServingResult<(usize, AdmittedDetection<ServingRequest>)>>,
    },
    /// A task route: phase 2.
    Run {
        index: usize,
        prepared: Box<PreparedDetection<ServingRequest>>,
        reply: Reply<Answered>,
    },
    /// A task route stopped between the phases: settled or refunded on the loop.
    Stopped {
        stop: Box<DetectionStop>,
        reply: Reply<ServingRefusal>,
    },
    /// A JSON route on a graph server, read whole by its reader.
    Text {
        http: HttpRequest,
        reply: Reply<Vec<u8>>,
    },
    /// A connection is finished: its result, for the caller's report.
    Done(ServingResult<ServingOutcome>),
}

impl ToLoop {
    /// A request whose reader no longer waits, so the loop drops it unserved: the drop releases
    /// its body, reservation and slot, and settles an admitted request at zero tokens. A stop is
    /// always settled, and a finished connection always reported.
    fn unwaited(&self) -> bool {
        match self {
            Self::Grant { reply, .. } => reply.gone(),
            Self::Name { reply, .. } => reply.gone(),
            Self::Recogniser { reply, .. } => reply.gone(),
            Self::Tensors { reply, .. } | Self::Run { reply, .. } => reply.gone(),
            Self::TensorsMany { reply, .. } => reply.gone(),
            Self::Admit { reply, .. } => reply.gone(),
            Self::Text { reply, .. } => reply.gone(),
            Self::Stopped { .. } | Self::Done(_) | Self::Freed => false,
        }
    }
}

// ---- the server -----------------------------------------------------------------------------

/// The sockets of the readers in flight, so a loop that stops early can shut them (B4).
#[derive(Debug, Default)]
struct Sockets {
    next: usize,
    open: BTreeMap<usize, TcpStream>,
}

/// Shuts every registered socket and stops the acceptor when the loop leaves, however it leaves.
struct Closing<'a> {
    stopping: &'a AtomicBool,
    /// Set by the acceptor as it leaves; a finished acceptor is not woken, so no stray connection
    /// is left in the listener's backlog for the next call.
    accepting_done: &'a AtomicBool,
    sockets: &'a Mutex<Sockets>,
    /// The listener's own address for the wake; `None` never wakes (the acceptor still sees the
    /// stop within [`crate::server::ACCEPT_POLL`]).
    address: Option<std::net::SocketAddr>,
}

impl Drop for Closing<'_> {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::SeqCst);
        let sockets = match self.sockets.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        for socket in sockets.open.values() {
            let _shut = socket.shutdown(Shutdown::Both);
        }
        drop(sockets);
        // An acceptor blocked in `accept` is woken at once by one connection to its own listener;
        // should that connection fail, its accept returns within `ACCEPT_POLL` anyway.
        if let Some(address) = self
            .address
            .filter(|_| !self.accepting_done.load(Ordering::SeqCst))
        {
            let _woken = TcpStream::connect_timeout(&address, Duration::from_millis(200));
        }
    }
}

/// What every reader shares.
struct Shared<'s> {
    server: &'s HttpServer,
    slots: Arc<Slots>,
    account: Arc<GraphCharges>,
    sockets: &'s Mutex<Sockets>,
    limits: ReceiveLimits,
    budget: &'s Budget,
    /// Where kept connections wait (K2); `None` without keep-alive.
    idle: Option<Arc<IdleSet>>,
    stopping: &'s AtomicBool,
    accepting_done: &'s AtomicBool,
    address: Option<std::net::SocketAddr>,
}

impl HttpServer {
    /// **Serves graph routes with receive, decode and answer writing off the loop** (S4d2).
    ///
    /// Not generic, so the one composition that reaches `ServingEntry::serve` from here is this
    /// crate's own (the binary's entry-reference census, S4d E6).
    ///
    /// The calling thread is the loop: it alone calls `entry` and every graph in `graphs`. The
    /// call serves `requests` requests (`0`: until the process ends) — without keep-alive one per
    /// accepted connection, as before; with it a kept connection's further requests count too
    /// (K8) — then drains: every connection already accepted is answered, every idle one closed,
    /// and every admitted request is either run through phase 2 or settled, before this returns
    /// (B4). `report` sees each request's result on the loop thread.
    ///
    /// # Errors
    /// A server without a graph account, or the listener failing to accept.
    #[allow(clippy::too_many_arguments)]
    pub fn serve_receiving(
        &self,
        entry: &mut ServingEntry,
        ports: &InstalledPorts<'_>,
        graphs: &mut GraphRoutes<'_>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
        limits: ReceiveLimits,
        requests: usize,
        report: &mut dyn FnMut(ServingResult<ServingOutcome>),
    ) -> ServingResult<()> {
        let Some(account) = graphs.account.clone() else {
            return Err(ServingRefusal::PortNotInstalled {
                port: "the graph account",
            });
        };
        self.listen_without_blocking(false)?;
        // Every accept returns within `ACCEPT_POLL` when nothing arrives, so the acceptor sees a
        // stop or a spent budget without being woken (security review of `896cdcc0`, L-b); the
        // bound is lifted again when this call returns, however it returns.
        let _polled = crate::server::AcceptPoll::over(&self.listener)?;
        let slots = Slots::new(limits);
        let stopping = AtomicBool::new(false);
        let accepting_done = AtomicBool::new(false);
        let sockets = Mutex::new(Sockets::default());
        let budget = Budget::new(requests);
        // The receiver is moved into the loop, so a loop that panics drops it while unwinding,
        // with every queued message and its reply sender: each waiting reader is answered at
        // once, the scoped threads end, and the panic propagates (R10; independent review round
        // 2, finding 2).
        let (to_loop, from_readers) = channel::<ToLoop>();
        let shared = Shared {
            server: self,
            slots: Arc::clone(&slots),
            account,
            sockets: &sockets,
            limits,
            budget: &budget,
            idle: limits.keep_alive.map(IdleSet::new),
            stopping: &stopping,
            accepting_done: &accepting_done,
            address: self
                .address()
                .ok()
                .filter(|_| limits.fault != ReceiveFault::NoWake),
        };
        std::thread::scope(|scope| {
            let accepting = to_loop;
            let shared = &shared;
            let stopping = &stopping;
            let accepting_done = &accepting_done;
            scope.spawn(move || {
                while !shared.budget.spent() && !stopping.load(Ordering::SeqCst) {
                    let (stream, _peer) = match shared.server.listener.accept() {
                        Ok(accepted) => accepted,
                        // Nothing arrived within `ACCEPT_POLL`: look at the stop and the budget.
                        Err(error)
                            if matches!(
                                error.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                            ) =>
                        {
                            continue;
                        }
                        // A failed accept (out of descriptors, a connection reset in the
                        // backlog) is retried after a pause, never in a busy loop, and not at
                        // all once the loop has left (independent review round 2, finding 1).
                        Err(_) => {
                            if stopping.load(Ordering::SeqCst) {
                                break;
                            }
                            std::thread::sleep(ACCEPT_RETRY);
                            continue;
                        }
                    };
                    if stopping.load(Ordering::SeqCst) {
                        break;
                    }
                    // A connection accepted after a kept request spent the budget (or the wake
                    // of `spent`) is closed unanswered: the server serves no further request.
                    match shared.budget.claim() {
                        Claim::Spent => break,
                        Claim::Granted { last } => {
                            if last {
                                shared.close_idle();
                            }
                        }
                    }
                    let at = Instant::now();
                    match shared.slots.head() {
                        Some(head) => {
                            let to_loop = accepting.clone();
                            scope.spawn(move || shared.connection(stream, at, head, &to_loop));
                        }
                        None => {
                            let refusal = ServingRefusal::ReceiveCapacity {
                                what: "every head reader",
                            };
                            refuse_at_capacity(stream, &refusal);
                            let _reported = accepting.send(ToLoop::Done(Err(refusal)));
                        }
                    }
                }
                accepting_done.store(true, Ordering::SeqCst);
            });
            let _closing = Closing {
                stopping,
                accepting_done,
                sockets: &sockets,
                address: shared.address,
            };
            self.run_loop(
                entry,
                ports,
                graphs,
                clock,
                audit,
                &slots,
                from_readers,
                report,
            );
        });
        Ok(())
    }

    /// The loop: every message answered at once, on the thread that owns the entry and graphs.
    /// Ends when the acceptor and every reader have gone. It owns the receiver: a panic here drops
    /// every queued message, and with it every reply sender a reader waits on.
    #[allow(clippy::too_many_arguments)]
    fn run_loop(
        &self,
        entry: &mut ServingEntry,
        ports: &InstalledPorts<'_>,
        graphs: &mut GraphRoutes<'_>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
        slots: &Arc<Slots>,
        from_readers: Receiver<ToLoop>,
        report: &mut dyn FnMut(ServingResult<ServingOutcome>),
    ) {
        let mut queue = GrantQueue::new();
        let bounds = Bounds {
            stall: slots.limits.queue_stall,
            hard: slots.limits.queue_hard,
        };
        // Device work set aside while a call gathered its own: answered next, in its order.
        let mut backlog: VecDeque<ToLoop> = VecDeque::new();
        // **The detection call left in flight** (ABI 67): settled right after the next call is put on its way, before any
        // other device work, and at once when nothing waits behind it, so a lone request is never held.
        let mut held: Option<HeldCall> = None;
        loop {
            // a call is held only while a message waits behind it; one that is not is answered before the loop waits
            if held.is_some() && backlog.is_empty() {
                settle_held(entry, graphs, clock, audit, &mut held);
            }
            let received = if let Some(message) = backlog.pop_front() {
                Some(message)
            } else if queue.is_empty() {
                match from_readers.recv() {
                    Ok(message) => Some(message),
                    Err(_) => break,
                }
            } else {
                match from_readers.recv_timeout(GRANT_QUEUE_TICK) {
                    Ok(message) => Some(message),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            };
            if let Some(message) = received {
                // A detection run, or a raw tensor request, reads everything that is waiting before
                // its plugin call ([`read_the_waiting`]): the requests waiting for the same graph
                // ride the call, what runs nothing on a device is answered at once, and other
                // device work is answered after it, in order. Nothing waits for more to arrive.
                let message = match message {
                    ToLoop::Run {
                        index,
                        prepared,
                        reply,
                    } if !reply.gone() => {
                        let width = graphs
                            .graphs
                            .get(index)
                            .map_or(1, |graph| graph.run_width())
                            .max(1);
                        let mut group = vec![(prepared, reply)];
                        read_the_waiting(
                            &mut backlog,
                            from_readers.try_iter(),
                            ToLoop::runs_nothing,
                            |message| match message {
                                ToLoop::Run {
                                    index: other,
                                    prepared,
                                    reply,
                                } if other == index && group.len() < width && !reply.gone() => {
                                    group.push((prepared, reply));
                                    None
                                }
                                other => Some(other),
                            },
                            |message| {
                                self.handle(
                                    message, entry, ports, graphs, clock, audit, slots, &mut queue,
                                    report,
                                );
                            },
                        );
                        if !queue.is_empty() {
                            pump_queue(
                                &mut queue, entry, ports, graphs, slots, clock, audit, bounds,
                            );
                        }
                        // **while the held call still runs, the next grows toward its width** from what arrives: a call put
                        // on its way at once runs narrower, and on a graph the device bounds that costs more than the
                        // overlap saves. Other device work stops the gathering, so it keeps its order.
                        while group.len() < width
                            && backlog.is_empty()
                            && !held_finished(graphs, &held)
                        {
                            match from_readers.recv_timeout(GATHER_TICK) {
                                Ok(ToLoop::Run {
                                    index: other,
                                    prepared,
                                    reply,
                                }) if other == index && !reply.gone() => {
                                    group.push((prepared, reply));
                                }
                                Ok(message) if message.runs_nothing() => {
                                    self.handle(
                                        message, entry, ports, graphs, clock, audit, slots,
                                        &mut queue, report,
                                    );
                                    if !queue.is_empty() {
                                        pump_queue(
                                            &mut queue, entry, ports, graphs, slots, clock, audit,
                                            bounds,
                                        );
                                    }
                                }
                                Ok(message) => backlog.push_back(message),
                                Err(RecvTimeoutError::Timeout) => {}
                                Err(RecvTimeoutError::Disconnected) => break,
                            }
                        }
                        // **a held call that has finished is answered before a short call goes**: the device is idle
                        // either way, and the requests its answers release join the next call instead of following it
                        // in a narrow one (the GB10's YOLOX-tiny at eight clients, run widths of one beside four). The
                        // gathering goes on while each tick brings a request.
                        if group.len() < width && held.is_some() && backlog.is_empty() {
                            settle_held(entry, graphs, clock, audit, &mut held);
                            while group.len() < width && backlog.is_empty() {
                                match from_readers.recv_timeout(GATHER_TICK) {
                                    Ok(ToLoop::Run {
                                        index: other,
                                        prepared,
                                        reply,
                                    }) if other == index && !reply.gone() => {
                                        group.push((prepared, reply));
                                    }
                                    Ok(message) if message.runs_nothing() => {
                                        self.handle(
                                            message, entry, ports, graphs, clock, audit, slots,
                                            &mut queue, report,
                                        );
                                        // a released client's grant goes at once, so its upload can join this call
                                        if !queue.is_empty() {
                                            pump_queue(
                                                &mut queue, entry, ports, graphs, slots, clock,
                                                audit, bounds,
                                            );
                                        }
                                    }
                                    Ok(message) => backlog.push_back(message),
                                    Err(RecvTimeoutError::Timeout)
                                    | Err(RecvTimeoutError::Disconnected) => break,
                                }
                            }
                        }
                        let next = submit_together(entry, graphs, clock, audit, index, group);
                        // the call before is answered once this one is on its way
                        settle_held(entry, graphs, clock, audit, &mut held);
                        if let Some(next) = next {
                            // what runs nothing is answered while the call is on the device; the call is held only for
                            // device work that waits behind it
                            let mut device_work_waits = !backlog.is_empty();
                            // drained only while the call still runs: one that has finished is answered now
                            while next.held.in_flight()
                                && !device_work_waits
                                && !graphs
                                    .graphs
                                    .get_mut(index)
                                    .is_none_or(|graph| next.held.finished(&mut **graph))
                            {
                                match from_readers.try_recv() {
                                    Ok(message) if message.runs_nothing() => self.handle(
                                        message, entry, ports, graphs, clock, audit, slots,
                                        &mut queue, report,
                                    ),
                                    Ok(message) => {
                                        backlog.push_back(message);
                                        device_work_waits = true;
                                    }
                                    Err(_) => break,
                                }
                            }
                            if !queue.is_empty() {
                                pump_queue(
                                    &mut queue, entry, ports, graphs, slots, clock, audit, bounds,
                                );
                            }
                            if next.held.in_flight() && device_work_waits {
                                held = Some(next);
                            } else {
                                finish_together(entry, graphs, clock, audit, next);
                            }
                        }
                        None
                    }
                    message @ (ToLoop::Tensors { .. } | ToLoop::TensorsMany { .. })
                        if !message.unwaited() =>
                    {
                        let index = match &message {
                            ToLoop::Tensors { index, .. } | ToLoop::TensorsMany { index, .. } => {
                                *index
                            }
                            _ => 0,
                        };
                        let width = graphs
                            .graphs
                            .get(index)
                            .map_or(1, |graph| graph.run_width())
                            .max(1);
                        let mut work = vec![TensorWork::of(message)];
                        let mut total = work.first().map_or(0, |item| item.requests.len());
                        read_the_waiting(
                            &mut backlog,
                            from_readers.try_iter(),
                            ToLoop::runs_nothing,
                            |message| {
                                if total < width && message.same_graph(index) && !message.unwaited()
                                {
                                    let more = TensorWork::of(message);
                                    total += more.requests.len();
                                    work.push(more);
                                    None
                                } else {
                                    Some(message)
                                }
                            },
                            |message| {
                                self.handle(
                                    message, entry, ports, graphs, clock, audit, slots, &mut queue,
                                    report,
                                );
                            },
                        );
                        if !queue.is_empty() {
                            pump_queue(
                                &mut queue, entry, ports, graphs, slots, clock, audit, bounds,
                            );
                        }
                        settle_held(entry, graphs, clock, audit, &mut held);
                        serve_tensors_together(entry, ports, graphs, clock, audit, index, work);
                        None
                    }
                    message => Some(message),
                };
                if let Some(message) = message {
                    if !message.runs_nothing() {
                        settle_held(entry, graphs, clock, audit, &mut held);
                    }
                    self.handle(
                        message, entry, ports, graphs, clock, audit, slots, &mut queue, report,
                    );
                }
            }
            if !queue.is_empty() {
                pump_queue(
                    &mut queue, entry, ports, graphs, slots, clock, audit, bounds,
                );
            }
        }
        // the loop's end answers a call it still holds
        settle_held(entry, graphs, clock, audit, &mut held);
    }

    /// One message, answered on the loop.
    #[allow(clippy::too_many_arguments)]
    fn handle(
        &self,
        message: ToLoop,
        entry: &mut ServingEntry,
        ports: &InstalledPorts<'_>,
        graphs: &mut GraphRoutes<'_>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
        slots: &Arc<Slots>,
        queue: &mut GrantQueue<Waiting>,
        report: &mut dyn FnMut(ServingResult<ServingOutcome>),
    ) {
        {
            if message.unwaited() {
                drop(message);
                return;
            }
            match message {
                ToLoop::Grant {
                    route,
                    credential,
                    length,
                    reply,
                } => {
                    let vetted = vet(
                        entry,
                        ports,
                        graphs,
                        clock,
                        audit,
                        route,
                        &credential,
                        length,
                    )
                    .and_then(|(tenant, length)| {
                        slots
                            .queue_place(tenant)
                            .map(|place| (tenant, length, place))
                    });
                    match vetted {
                        Ok((tenant, length, place)) => queue.push(
                            Waiting {
                                credential,
                                length,
                                tenant,
                                verified: Cell::new(Instant::now()),
                                reply,
                                _place: place,
                            },
                            Instant::now(),
                        ),
                        Err(refusal) => {
                            let _sent = reply.send(GrantAnswer::Final(Err(refusal)));
                        }
                    }
                }
                ToLoop::Freed => queue.released(Instant::now()),
                ToLoop::Name {
                    credential,
                    model,
                    length,
                    reply,
                } => {
                    let named = name(
                        entry,
                        ports,
                        graphs,
                        clock,
                        audit,
                        &credential,
                        &model,
                        length,
                    );
                    let _sent = reply.send(named);
                }
                ToLoop::Recogniser {
                    credential,
                    model,
                    reply,
                } => {
                    let checked =
                        recogniser(entry, ports, graphs, clock, audit, &credential, &model);
                    let _sent = reply.send(checked);
                }
                ToLoop::Tensors {
                    request,
                    index,
                    reply,
                } => {
                    let served = match graphs.graphs.get_mut(index) {
                        Some(graph) => {
                            let model = graph.model().to_owned();
                            let (mut runtime, mut encoder, mut results) = (
                                crate::ports::GraphOnly,
                                crate::ports::GraphOnly,
                                crate::ports::GraphOnly,
                            );
                            let mut transport = crate::transport::CollectingTransport::new();
                            entry
                                .serve(
                                    &request,
                                    ports,
                                    &mut runtime,
                                    &mut encoder,
                                    &mut results,
                                    Some(&mut **graph),
                                    clock,
                                    audit,
                                    &mut transport,
                                )
                                .map(|outcome| (outcome, model))
                        }
                        None => Err(ServingRefusal::PortNotInstalled {
                            port: "tensor graph",
                        }),
                    };
                    // The body and its reservation go now, before the answer is written.
                    drop(request);
                    let _sent = reply.send(served);
                }
                ToLoop::TensorsMany {
                    requests,
                    index,
                    reply,
                } => serve_tensors_together(
                    entry,
                    ports,
                    graphs,
                    clock,
                    audit,
                    index,
                    vec![TensorWork {
                        requests,
                        reply: TensorReply::Many(reply),
                    }],
                ),
                ToLoop::Admit { request, reply } => {
                    let admitted = admit(entry, ports, graphs, clock, audit, request);
                    let _sent = reply.send(admitted);
                }
                ToLoop::Run {
                    index,
                    prepared,
                    reply,
                } => {
                    let served = match graphs.graphs.get_mut(index) {
                        Some(graph) => {
                            let model = graph.model().to_owned();
                            entry
                                .run_detection(*prepared, &mut **graph, clock, audit)
                                .map(|answer| (ServingOutcome::Graph(Box::new(answer)), model))
                        }
                        None => {
                            // Unreachable: the index came from phase 1 on this loop. The token
                            // is settled by its drop.
                            drop(prepared);
                            Err(ServingRefusal::PortNotInstalled {
                                port: "tensor graph",
                            })
                        }
                    };
                    let _sent = reply.send(served);
                }
                ToLoop::Stopped { stop, reply } => {
                    let refusal = entry.settle_detection_stop(*stop);
                    let _sent = reply.send(refusal);
                }
                ToLoop::Text { http, reply } => {
                    let (served, bytes) = self.serve_read_text(&http, entry, ports, clock, audit);
                    let _sent = reply.send(bytes);
                    report(served);
                }
                ToLoop::Done(result) => report(result),
            }
        }
    }
}

/// **A detection call the loop holds** (ABI 67): the graph it runs on, the model its answers name, the requests on their
/// way, and their replies.
struct HeldCall {
    index: usize,
    model: String,
    held: crate::entry::HeldDetections<ServingRequest>,
    replies: Vec<Reply<Answered>>,
}

/// **Phase 2 of the detection requests of one graph, put on their way** in one plugin call
/// ([`ServingEntry::submit_detections`]); their answers are [`finish_together`]'s. `None` once a graph that is not
/// installed has answered every request.
fn submit_together(
    entry: &mut ServingEntry,
    graphs: &mut GraphRoutes<'_>,
    clock: &dyn SecureClock,
    audit: &mut dyn AuditSink,
    index: usize,
    group: Vec<(Box<PreparedDetection<ServingRequest>>, Reply<Answered>)>,
) -> Option<HeldCall> {
    let Some(graph) = graphs.graphs.get_mut(index) else {
        // Unreachable: the index came from phase 1 on this loop. Each token is settled by its drop.
        for (prepared, reply) in group {
            drop(prepared);
            let _sent = reply.send(Err(ServingRefusal::PortNotInstalled {
                port: "tensor graph",
            }));
        }
        return None;
    };
    let model = graph.model().to_owned();
    let (prepared, replies): (Vec<_>, Vec<_>) = group
        .into_iter()
        .map(|(prepared, reply)| (*prepared, reply))
        .unzip();
    let held = entry.submit_detections(prepared, &mut **graph, clock, audit);
    Some(HeldCall {
        index,
        model,
        held,
        replies,
    })
}

/// **A held call answered**: collected, every request finished, and each reply sent.
fn finish_together(
    entry: &mut ServingEntry,
    graphs: &mut GraphRoutes<'_>,
    clock: &dyn SecureClock,
    audit: &mut dyn AuditSink,
    call: HeldCall,
) {
    let HeldCall {
        index,
        model,
        held,
        replies,
    } = call;
    let Some(graph) = graphs.graphs.get_mut(index) else {
        // Unreachable: a graph stays installed for the loop's whole life.
        drop(held);
        for reply in replies {
            let _sent = reply.send(Err(ServingRefusal::PortNotInstalled {
                port: "tensor graph",
            }));
        }
        return;
    };
    let answers = entry.finish_detections(held, &mut **graph, clock, audit);
    for (reply, answer) in replies.into_iter().zip(answers) {
        let _sent = reply
            .send(answer.map(|answer| (ServingOutcome::Graph(Box::new(answer)), model.clone())));
    }
}

/// **Whether the call the loop holds has finished on the device** (no wait), or there is none.
fn held_finished(graphs: &mut GraphRoutes<'_>, held: &Option<HeldCall>) -> bool {
    held.as_ref().is_none_or(|call| {
        graphs
            .graphs
            .get_mut(call.index)
            .is_none_or(|graph| call.held.finished(&mut **graph))
    })
}

/// Answers the call the loop holds, if any.
fn settle_held(
    entry: &mut ServingEntry,
    graphs: &mut GraphRoutes<'_>,
    clock: &dyn SecureClock,
    audit: &mut dyn AuditSink,
    held: &mut Option<HeldCall>,
) {
    if let Some(call) = held.take() {
        finish_together(entry, graphs, clock, audit, call);
    }
}

/// **Everything waiting when a plugin call is about to start, read before it.** A message `join`
/// takes rides the call (it hands back the ones it does not take): first the ones set aside in
/// `backlog`, which are older, then `waiting` in its order. A waiting message that runs nothing on a device is answered at once, in its own
/// order, so its reader reads and prepares its request while the device runs this call instead of
/// standing behind every run queued before it. Any other device work is kept in `backlog`, behind
/// what was already there.
///
/// Each state this reaches the arrival order already reached (a grant or an admission that
/// arrived just ahead of a run was answered before it); what changes is how often: under load a
/// call now regularly starts with the waiting grants' bodies reserved.
fn read_the_waiting<M>(
    backlog: &mut VecDeque<M>,
    waiting: impl Iterator<Item = M>,
    runs_nothing: impl Fn(&M) -> bool,
    mut join: impl FnMut(M) -> Option<M>,
    mut answer: impl FnMut(M),
) {
    for message in std::mem::take(backlog) {
        if let Some(message) = join(message) {
            backlog.push_back(message);
        }
    }
    for message in waiting {
        if runs_nothing(&message) {
            answer(message);
        } else if let Some(message) = join(message) {
            backlog.push_back(message);
        }
    }
}

impl ToLoop {
    /// Whether answering this message runs nothing on a device, so it may be answered before
    /// device work that arrived ahead of it: every arm is named, a new message is placed here.
    const fn runs_nothing(&self) -> bool {
        match self {
            Self::Grant { .. }
            | Self::Freed
            | Self::Name { .. }
            | Self::Recogniser { .. }
            | Self::Admit { .. }
            | Self::Stopped { .. }
            | Self::Done(_) => true,
            Self::Tensors { .. }
            | Self::TensorsMany { .. }
            | Self::Run { .. }
            | Self::Text { .. } => false,
        }
    }

    /// Whether this is a raw tensor message for graph `index`.
    fn same_graph(&self, wanted: usize) -> bool {
        matches!(
            self,
            Self::Tensors { index, .. } | Self::TensorsMany { index, .. } if *index == wanted
        )
    }
}

/// Where the answers of a raw tensor message go.
enum TensorReply {
    One(Reply<Answered>),
    Many(Reply<Vec<Answered>>),
}

/// The requests of one raw tensor message and where to answer them.
struct TensorWork {
    requests: Vec<ServingRequest>,
    reply: TensorReply,
}

impl TensorWork {
    /// The work of a `Tensors` or `TensorsMany` message.
    fn of(message: ToLoop) -> Self {
        match message {
            ToLoop::Tensors { request, reply, .. } => Self {
                requests: vec![request],
                reply: TensorReply::One(reply),
            },
            ToLoop::TensorsMany {
                requests, reply, ..
            } => Self {
                requests,
                reply: TensorReply::Many(reply),
            },
            _ => Self {
                requests: Vec::new(),
                reply: TensorReply::Many(Reply {
                    sender: channel().0,
                    waiting: Weak::new(),
                }),
            },
        }
    }
}

/// The raw tensor requests `work` of graph `index`, together in one call, each answered to its own
/// reader. The bodies and their reservations go before an answer is written.
fn serve_tensors_together(
    entry: &mut ServingEntry,
    ports: &InstalledPorts<'_>,
    graphs: &mut GraphRoutes<'_>,
    clock: &dyn SecureClock,
    audit: &mut dyn AuditSink,
    index: usize,
    work: Vec<TensorWork>,
) {
    let Some(graph) = graphs.graphs.get_mut(index) else {
        for item in work {
            let missing = || {
                Err(ServingRefusal::PortNotInstalled {
                    port: "tensor graph",
                })
            };
            match item.reply {
                TensorReply::One(reply) => {
                    let _sent = reply.send(missing());
                }
                TensorReply::Many(reply) => {
                    let _sent = reply.send(item.requests.iter().map(|_| missing()).collect());
                }
            }
        }
        return;
    };
    let model = graph.model().to_owned();
    let all: Vec<&ServingRequest> = work.iter().flat_map(|item| item.requests.iter()).collect();
    let mut outcomes = entry
        .serve_tensors(&all, ports, Some(&mut **graph), clock, audit)
        .into_iter()
        .map(|outcome| outcome.map(|outcome| (outcome, model.clone())));
    let mut answered: Vec<(TensorReply, Vec<Answered>)> = Vec::with_capacity(work.len());
    let mut bodies = Vec::with_capacity(work.len());
    for item in work {
        let mine: Vec<Answered> = outcomes.by_ref().take(item.requests.len()).collect();
        bodies.push(item.requests);
        answered.push((item.reply, mine));
    }
    drop(bodies);
    for (reply, mut mine) in answered {
        match reply {
            TensorReply::One(reply) => {
                if let Some(one) = mine.pop() {
                    let _sent = reply.send(one);
                }
            }
            TensorReply::Many(reply) => {
                let _sent = reply.send(mine);
            }
        }
    }
}

/// Whether the client has sent bytes this server has not read (a pipelined request behind a
/// closing answer, K7); a socket whose mode cannot be changed counts as having some.
fn unread(stream: &TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return true;
    }
    let mut byte = [0_u8; 1];
    let pending = matches!(stream.peek(&mut byte), Ok(read) if read > 0);
    let _blocking = stream.set_nonblocking(false);
    pending
}

/// How long the acceptor waits before it retries a failed `accept`.
const ACCEPT_RETRY: Duration = Duration::from_millis(50);

/// The acceptor's refusal when every head reader is taken (B2): one write under a short bound,
/// then both halves shut. No lingering: the acceptor is never held by a client.
pub(crate) fn refuse_at_capacity(mut stream: TcpStream, refusal: &ServingRefusal) {
    refuse_at_capacity_on(&mut stream, refusal);
}

/// [`refuse_at_capacity`] on a connection the caller keeps (a kept connection whose next request
/// found no head reader free, K2): the same one write and the same shut.
fn refuse_at_capacity_on(stream: &mut TcpStream, refusal: &ServingRefusal) {
    let mut bytes = Vec::new();
    if refusal_response(refusal, WireDialect::Native)
        .write_to(&mut bytes)
        .is_ok()
        && stream
            .set_write_timeout(Some(Duration::from_millis(100)))
            .is_ok()
    {
        let _written = stream.write(&bytes);
    }
    let _shut = stream.shutdown(Shutdown::Both);
}

/// How often the loop looks at the grant queue when nothing wakes it: a body reader given back
/// wakes it at once; this covers a grant dropped unread on a reader's thread, a reader that left
/// and a deadline.
const GRANT_QUEUE_TICK: Duration = Duration::from_millis(50);

/// **How often the loop asks whether its held call has finished while the next gathers requests** (ABI 67): short
/// beside a call's device time (a millisecond and more), so the next call starts within this of the device going idle.
const GATHER_TICK: Duration = Duration::from_micros(100);

/// How often a request waiting in the grant queue asks whether its client has gone.
const QUEUE_PROBE: Duration = Duration::from_secs(1);

/// How long a queued request's credential stands before it is checked again at its grant
/// (authorisation is live; a revocation during a long wait refuses).
const CREDENTIAL_RECHECK: Duration = Duration::from_secs(1);

/// The loop's vetting of a grant request (R3): the full authentication, the tenant, the declared
/// length against the route's bound over every served graph. Everything that refuses here is final.
#[allow(clippy::too_many_arguments)]
fn vet(
    entry: &mut ServingEntry,
    ports: &InstalledPorts<'_>,
    graphs: &GraphRoutes<'_>,
    clock: &dyn SecureClock,
    audit: &mut dyn AuditSink,
    route: GraphRoute,
    credential: &PresentedCredential,
    length: ServingResult<Option<u64>>,
) -> ServingResult<(u64, u64)> {
    let tenant = entry.credential_tenant(credential, ports, clock, audit)?;
    let length = length?.ok_or(ServingRefusal::BodyLengthNotDeclared)?;
    let route_bound = graphs.route_bound(route);
    if route.is_task() && route_bound == 0 {
        return Err(ServingRefusal::TaskNotServed {
            task: if route == GraphRoute::Ocr {
                crate::ocr::VISION_OCR_TASK
            } else {
                VISION_DETECT_TASK
            },
        });
    }
    if length > route_bound {
        return Err(ServingRefusal::BodyTooLarge {
            bytes: length,
            limit: route_bound,
        });
    }
    if graphs.account.is_none() {
        return Err(ServingRefusal::PortNotInstalled {
            port: "the graph account",
        });
    }
    Ok((tenant.get(), length))
}

/// One try at a queued request's readers, slot and body reservation. A cap of the caller's own
/// tenant is skipped; a shared resource, or graph memory that other requests' bytes hold, stops
/// the scan; a refusal that waiting cannot clear is the waiter's answer.
fn acquire(
    graphs: &GraphRoutes<'_>,
    slots: &Arc<Slots>,
    waiting: &Waiting,
) -> Acquisition<ServingResult<Grant>> {
    let Some(account) = graphs.account.as_ref() else {
        return Acquisition::Granted(Err(ServingRefusal::PortNotInstalled {
            port: "the graph account",
        }));
    };
    let slot = match slots.try_body(
        waiting.tenant,
        waiting.length > slots.limits.large_body_bytes,
    ) {
        Ok(slot) => slot,
        Err(Blocked::Tenant) => return Acquisition::Skip,
        Err(Blocked::Shared) => return Acquisition::Stop,
    };
    match account.reserve_transient(waiting.length) {
        Ok(funding) => Acquisition::Granted(Ok(Grant { funding, slot })),
        Err(refused) if !refused.exceeds_room() => Acquisition::Stop,
        Err(refused) => Acquisition::Granted(Err(body_refusal(refused))),
    }
}

/// **One pass over the grant queue** on the loop: the waiters whose readers left go, the first
/// that can be served is, in order, and those past the bound are refused. A grant is checked once
/// more for the credential when the last check is old.
#[allow(clippy::too_many_arguments)]
fn pump_queue(
    queue: &mut GrantQueue<Waiting>,
    entry: &mut ServingEntry,
    ports: &InstalledPorts<'_>,
    graphs: &GraphRoutes<'_>,
    slots: &Arc<Slots>,
    clock: &dyn SecureClock,
    audit: &mut dyn AuditSink,
    bounds: Bounds,
) {
    let now = Instant::now();
    let departed = queue.pump(
        now,
        bounds,
        |waiting| waiting.reply.gone(),
        |waiting| match acquire(graphs, slots, waiting) {
            Acquisition::Granted(Ok(grant)) => {
                if waiting.verified.get().elapsed() < CREDENTIAL_RECHECK {
                    return Acquisition::Granted(Ok(grant));
                }
                waiting.verified.set(Instant::now());
                match entry.credential_tenant(&waiting.credential, ports, clock, audit) {
                    Ok(tenant) if tenant.get() == waiting.tenant => Acquisition::Granted(Ok(grant)),
                    Ok(_) => Acquisition::Granted(Err(ServingRefusal::CredentialRefused)),
                    Err(refusal) => Acquisition::Granted(Err(refusal)),
                }
            }
            other => other,
        },
    );
    for departure in departed {
        match departure {
            Departed::Granted(waiting, granted) => {
                let _sent = waiting.reply.send(GrantAnswer::Final(granted));
            }
            Departed::Gone(waiting) => drop(waiting),
            Departed::Expired {
                waiter,
                waited,
                expected,
            } => {
                let _sent = waiter.reply.send(GrantAnswer::Final(Err(
                    ServingRefusal::GraphQueueDrainBound {
                        waited_secs: waited.as_secs(),
                        expected_secs: expected.map(|expected| expected.as_secs()),
                    },
                )));
            }
        }
    }
    queue.announce(|waiting, since| {
        waiting.reply.notify(GrantAnswer::Queued {
            deadline: since.checked_add(bounds.hard).unwrap_or(since),
        });
    });
}

/// `/v1/tensors`' named model: refused exactly as no model is unless the caller may name it, then
/// against that graph's own bound (ADR-0047 §2).
#[allow(clippy::too_many_arguments)]
fn name(
    entry: &mut ServingEntry,
    ports: &InstalledPorts<'_>,
    graphs: &GraphRoutes<'_>,
    clock: &dyn SecureClock,
    audit: &mut dyn AuditSink,
    credential: &PresentedCredential,
    model: &str,
    length: u64,
) -> ServingResult<usize> {
    let index = graphs
        .graphs
        .iter()
        .position(|graph| graph.model() == model)
        .ok_or_else(|| undisclosed(model))?;
    entry.check_model_visible(credential, model, ports, clock, audit)?;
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
    Ok(index)
}

/// `/v1/vision/ocr`'s recognition model: refused exactly as no model is unless the caller may name it (as `name` does), and then unless it is served as
/// the CTC pick recognizer, by the field `recognition_model`.
fn recogniser(
    entry: &mut ServingEntry,
    ports: &InstalledPorts<'_>,
    graphs: &GraphRoutes<'_>,
    clock: &dyn SecureClock,
    audit: &mut dyn AuditSink,
    credential: &PresentedCredential,
    model: &str,
) -> ServingResult<usize> {
    let index = graphs
        .graphs
        .iter()
        .position(|graph| graph.model() == model)
        .ok_or_else(|| undisclosed(model))?;
    entry.check_model_visible(credential, model, ports, clock, audit)?;
    crate::ocr::check_recognizer(
        model,
        graphs
            .graphs
            .iter()
            .map(|graph| &**graph as &dyn GraphModel),
    )?;
    Ok(graphs
        .graphs
        .get(index)
        .map_or(1, |graph| graph.run_width()))
}

/// A task route's ownership check and phase 1, in one round trip (R3).
fn admit(
    entry: &mut ServingEntry,
    ports: &InstalledPorts<'_>,
    graphs: &GraphRoutes<'_>,
    clock: &dyn SecureClock,
    audit: &mut dyn AuditSink,
    request: ServingRequest,
) -> ServingResult<(usize, AdmittedDetection<ServingRequest>)> {
    let model = request.model().to_owned();
    let index = graphs
        .graphs
        .iter()
        .position(|graph| graph.model() == model)
        .ok_or_else(|| undisclosed(&model))?;
    entry.check_model_visible(request.credential(), &model, ports, clock, audit)?;
    let graph = graphs
        .graphs
        .get(index)
        .map(|graph| &**graph as &dyn GraphModel);
    let admitted =
        entry.admit_detection(request, ports, graph, clock, audit, ServingTrace::new())?;
    Ok((index, admitted))
}

fn undisclosed(model: &str) -> ServingRefusal {
    ServingRefusal::RequestFieldUnknownVariant {
        field: "model",
        named: model.to_owned(),
        known: Vec::new(),
    }
}

// ---- the reader -----------------------------------------------------------------------------

/// A reader's request to the loop, and its wait for the answer, never past `until` (R3; round 2,
/// finding 3): a loop that has gone, or has not answered in time, is `503`.
fn ask<T>(
    to_loop: &Sender<ToLoop>,
    message: impl FnOnce(Reply<T>) -> ToLoop,
    until: Instant,
) -> ServingResult<T> {
    let (sender, answer) = channel();
    let gone = || ServingRefusal::ReceiveCapacity {
        what: "the serving loop",
    };
    // Held while this reader waits; dropped when it stops, which the loop sees (finding 6).
    let waiting = Arc::new(());
    let reply = Reply {
        sender,
        waiting: Arc::downgrade(&waiting),
    };
    to_loop.send(message(reply)).map_err(|_| gone())?;
    let left = until.saturating_duration_since(Instant::now());
    let answered = match answer.recv_timeout(left) {
        Ok(answered) => Ok(answered),
        Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => Err(gone()),
    };
    drop(waiting);
    answered
}

/// What a reader did with its connection: the result to report (`None`: the loop reported it),
/// and whether a refusal is still to be written (and, before the body was read, followed by a
/// lingering close).
struct Finished {
    result: Option<ServingResult<ServingOutcome>>,
    /// The answer or a refusal was already written.
    written: bool,
    lingering: bool,
}

impl Shared<'_> {
    /// **A reader's request for its body reader and reservation, and its wait for them**
    /// (TF-P02-104). The loop answers at once (a refusal, the grant, or `Queued`); a queued request
    /// gives its head reader back and waits for the grant until the queue's bound, asking once a
    /// second whether its client has gone and whether the server is stopping. Past the bound the
    /// loop answers it; the reader's own limit is only the loop's silence.
    #[allow(clippy::too_many_arguments)]
    fn await_grant(
        &self,
        to_loop: &Sender<ToLoop>,
        route: GraphRoute,
        credential: &PresentedCredential,
        length: ServingResult<Option<u64>>,
        head_deadline: Instant,
        holding: &mut Holding,
        stream: &TcpStream,
    ) -> ServingResult<Grant> {
        let gone = || ServingRefusal::ReceiveCapacity {
            what: "the serving loop",
        };
        let (sender, answers) = channel();
        let waiting = Arc::new(());
        let reply = Reply {
            sender,
            waiting: Arc::downgrade(&waiting),
        };
        to_loop
            .send(ToLoop::Grant {
                route,
                credential: credential.clone(),
                length,
                reply,
            })
            .map_err(|_| gone())?;
        let mut until = head_deadline + self.limits.loop_wait;
        let mut queued = false;
        loop {
            let left = until.saturating_duration_since(Instant::now());
            let slice = if queued { left.min(QUEUE_PROBE) } else { left };
            match answers.recv_timeout(slice) {
                Ok(GrantAnswer::Final(granted)) => return granted,
                Ok(GrantAnswer::Queued { deadline }) => {
                    queued = true;
                    holding.queued();
                    until = deadline
                        .checked_add(self.limits.loop_wait)
                        .unwrap_or(deadline);
                }
                Err(RecvTimeoutError::Timeout) => {
                    if !queued || Instant::now() >= until || !self.serves_on_loop() {
                        return Err(gone());
                    }
                    if crate::transport::peer_closed(stream) {
                        return Err(ServingRefusal::ClientDeparted {
                            during: "while its request waited for a reader",
                        });
                    }
                }
                Err(RecvTimeoutError::Disconnected) => return Err(gone()),
            }
        }
    }

    /// Whether the server is not stopping (a waiting request gives up when it is).
    fn serves_on_loop(&self) -> bool {
        !self.stopping.load(Ordering::SeqCst)
    }

    /// The latest answer a step sent now may wait for ([`ReceiveLimits::step_wait`]).
    fn step(&self) -> Instant {
        let now = Instant::now();
        now.checked_add(self.limits.step_wait).unwrap_or(now)
    }

    /// **The budget is spent** (K8): every idle connection is closed now, not at its idle
    /// timeout, so the drain of B4 does not wait for them.
    fn close_idle(&self) {
        if let Some(idle) = &self.idle {
            idle.close_all();
        }
    }

    /// The budget was spent by a kept connection's request: the idle connections close, and an
    /// acceptor waiting in `accept` is woken by one connection to its own listener (closed
    /// unanswered), so it sees the spent budget and leaves.
    fn spent_by_a_kept_request(&self) {
        self.close_idle();
        if let Some(address) = self
            .address
            .filter(|_| !self.accepting_done.load(Ordering::SeqCst))
        {
            let _woken = TcpStream::connect_timeout(&address, Duration::from_millis(200));
        }
    }

    /// Whether this request may keep its connection, as far as its head and the bounds decide
    /// (K1, K6, K8).
    fn may_keep(&self, served: usize, head: &HttpHead) -> bool {
        self.limits
            .keep_alive
            .is_some_and(|keep| keep.carries_another(served))
            && head.persistent()
            && self.serves_on()
    }

    /// Whether the server still serves further requests: not stopping, budget not spent. Asked
    /// again just before an answer is written, so an answer written after another request spent
    /// the budget says `close` (critic review of `e0f2a4de`, L4).
    fn serves_on(&self) -> bool {
        !self.stopping.load(Ordering::SeqCst) && !self.budget.spent()
    }

    /// **One connection, on its own reader thread** (R1, R10): each request under
    /// `catch_unwind`, so a panic releases its reservation and admission hold by unwinding, and is
    /// answered `500` while the socket can still be written. The connection's reader slot
    /// ([`Holding`]) is released last, after the refusal and its lingering close (round 2,
    /// finding 1). With keep-alive a kept connection waits for its next request in the idle set
    /// and serves it on this same thread ([`Self::rest`], K2).
    fn connection(
        &self,
        stream: TcpStream,
        accepted: Instant,
        head: HeadSlot,
        to_loop: &Sender<ToLoop>,
    ) {
        // **No Nagle delay on an answer** (TF-P02-080 HTTP overhead, 2026-10-13): every answer and
        // refusal is complete when it is written, so nothing is gained by holding a short segment
        // for an acknowledgement. A refusal of the option leaves the connection as it was, slower
        // at worst, so it is not a reason to refuse the request.
        let _no_delay = stream.set_nodelay(true);
        let registered = stream.try_clone().ok().map(|clone| {
            let mut sockets = match self.sockets.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            let key = sockets.next;
            sockets.next += 1;
            sockets.open.insert(key, clone);
            key
        });
        let mut control = stream.try_clone().ok();
        let mut stream = stream;
        let mut holding = Holding::head(head, to_loop.clone());
        let mut at = accepted;
        let mut served = 0_usize;
        let mut carry = Vec::new();
        let result = loop {
            let mut turn = Turn::default();
            let finished = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut lingering = false;
                let result = self.receive(
                    &mut stream,
                    at,
                    &mut holding,
                    to_loop,
                    &mut lingering,
                    served,
                    &mut turn,
                    &mut carry,
                );
                match result {
                    Ok(outcome) => Finished {
                        result: outcome.map(Ok),
                        written: true,
                        lingering,
                    },
                    Err((refusal, written)) => Finished {
                        result: Some(Err(refusal)),
                        written,
                        lingering,
                    },
                }
            }));
            let mut lingered = false;
            let (result, kept) = match finished {
                Ok(Finished {
                    result,
                    written,
                    lingering,
                }) => {
                    let mut kept = matches!(result, Some(Ok(_))) && turn.keeps_answer();
                    // a client that closed its connection is written nothing: there is no peer
                    if let (Some(Err(refusal)), false) = (&result, written)
                        && !matches!(refusal, ServingRefusal::ClientDeparted { .. })
                    {
                        let keep = turn.keeps_refusal(refusal) && self.serves_on();
                        let written = refusal_response(refusal, WireDialect::Native)
                            .keeping_alive(keep)
                            .write_to(&mut stream);
                        kept = keep && written.is_ok();
                        if lingering {
                            linger(&mut stream);
                            lingered = true;
                        }
                    }
                    (result, kept)
                }
                Err(_panic) => {
                    let refusal = ServingRefusal::Processor {
                        rule: "a receiving thread panicked",
                    };
                    if let Some(control) = control.as_mut() {
                        let _written =
                            refusal_response(&refusal, WireDialect::Native).write_to(control);
                    }
                    (Some(Err(refusal)), false)
                }
            };
            let tenant = turn.tenant.filter(|_| kept);
            let Some(tenant) = tenant else {
                // **A closing answer after which the client may already be sending** (K7): a
                // pipelined request, or a client that asked to keep the connection. Its unread
                // bytes would make the close a reset that can destroy the answer, so the write
                // side is shut and what it sends is drained first. Only with keep-alive on:
                // without it every connection closes as before.
                if self.idle.is_some()
                    && !lingered
                    && (!carry.is_empty() || turn.persistent || unread(&stream))
                {
                    linger(&mut stream);
                }
                break result;
            };
            if let Some(result) = result {
                let _reported = to_loop.send(ToLoop::Done(result));
            }
            served += 1;
            match self.rest(&mut stream, tenant, !carry.is_empty(), &mut holding) {
                Ok(Some(woke)) => at = woke,
                Ok(None) => break None,
                Err(refusal) => break Some(Err(refusal)),
            }
        };
        if let Some(control) = control {
            let _shut = control.shutdown(Shutdown::Both);
        }
        // The slot goes only now, after every write and the lingering close.
        drop(holding);
        if let Some(key) = registered {
            let mut sockets = match self.sockets.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            sockets.open.remove(&key);
        }
        if let Some(result) = result {
            let _reported = to_loop.send(ToLoop::Done(result));
        }
    }

    /// **A kept connection between its requests** (K2, K3, K8): it takes an idle place and gives
    /// its reader back, waits for the next request's first byte (none when bytes of it are already
    /// carried), claims the budget, then takes a head reader and gives the idle place back. The
    /// next request's head deadline counts from that wake (K5). `Ok(None)`: the connection closes
    /// unanswered (no place, idle timeout, a client close, an eviction, a spent budget); `Err`: no
    /// head reader was free and the `503` was written, as at accept (B2).
    fn rest(
        &self,
        stream: &mut TcpStream,
        tenant: u64,
        pipelined: bool,
        holding: &mut Holding,
    ) -> Result<Option<Instant>, ServingRefusal> {
        let Some(idle) = &self.idle else {
            return Ok(None);
        };
        let place: Option<Idle> = if pipelined {
            None
        } else {
            let Some(place) = idle.park(tenant, stream) else {
                return Ok(None);
            };
            // Idle: no reader is held from here (K2).
            holding.release();
            // A request that has begun is never evicted (K4; critic review of `e0f2a4de`, L2).
            if place.wait(stream) != Wake::Ready || !place.mark_ready() {
                return Ok(None);
            }
            Some(place)
        };
        let woke = Instant::now();
        // The head reader is taken before the idle place goes, so this thread always holds one
        // place in one bounded pool; the place goes before the budget is claimed, so a claim that
        // spends the budget closes the other idle connections, not this one. The request counts
        // whether it is read or refused, as one at accept does.
        let head = self.slots.head();
        drop(place);
        match self.budget.claim() {
            Claim::Spent => return Ok(None),
            Claim::Granted { last } => {
                if last {
                    self.spent_by_a_kept_request();
                }
            }
        }
        let Some(head) = head else {
            let refusal = ServingRefusal::ReceiveCapacity {
                what: "every head reader",
            };
            refuse_at_capacity_on(stream, &refusal);
            return Err(refusal);
        };
        holding.next_request(head);
        Ok(Some(woke))
    }

    /// The connection's work. An `Err` carries whether the refusal was already written.
    ///
    /// `accepted` is when the request's first byte could arrive: the accept, or a kept
    /// connection's wake (K5). `served` counts the requests the connection served before this one;
    /// `turn` collects what decides whether it is kept; `carry` holds the bytes of this request a
    /// previous one read, and on return those of the next (K7).
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn receive(
        &self,
        stream: &mut TcpStream,
        accepted: Instant,
        holding: &mut Holding,
        to_loop: &Sender<ToLoop>,
        lingering: &mut bool,
        served: usize,
        turn: &mut Turn,
        carry: &mut Vec<u8>,
    ) -> Result<Option<ServingOutcome>, (ServingRefusal, bool)> {
        let unwritten = |refusal| (refusal, false);
        HttpServer::bound_in_time(stream, &self.server.limits).map_err(unwritten)?;
        let idle = self.server.idle();
        let head_deadline = accepted
            .checked_add(Duration::from_secs(RECEIVED_HEAD_SECONDS))
            .unwrap_or(accepted);
        let mut reader =
            BufReader::new(DeadlineReader::new(&mut *stream, idle).carrying(std::mem::take(carry)));
        reader
            .get_mut()
            .set_deadline(Some(head_deadline))
            .map_err(|error| {
                unwritten(ServingRefusal::Transport {
                    at: "read deadline",
                    kind: error.kind(),
                })
            })?;
        let head = match HttpHead::read_from(&mut reader, &self.server.limits) {
            Ok(head) => head,
            Err(ServingRefusal::Transport { kind, .. })
                if matches!(
                    kind,
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) && Instant::now() + crate::http::OS_TIMEOUT_EARLY >= head_deadline =>
            {
                return Err(unwritten(ServingRefusal::RequestDeadlineExceeded {
                    at: "head",
                    received: 0,
                    expected: 0,
                }));
            }
            Err(refusal) => return Err(unwritten(refusal)),
        };
        turn.persistent = head.persistent();
        turn.may_keep = self.may_keep(served, &head);
        let route = GRAPH_ROUTES
            .iter()
            .find(|(method, target, _)| head.method() == *method && head.target() == *target)
            .map(|(_, _, route)| *route);
        let Some(route) = route else {
            // A JSON route on a graph server (R8): read whole under the head's deadline and a
            // tensors-rate body floor, then parsed, served and rendered on the loop.
            let length = head.content_length().ok().flatten().unwrap_or(0);
            let deadline = after(
                head_deadline,
                RECEIVED_TENSORS_GRACE_SECONDS,
                length,
                RECEIVED_TENSORS_FLOOR_BYTES_PER_SECOND,
            );
            reader
                .get_mut()
                .set_deadline(Some(deadline))
                .map_err(|error| {
                    unwritten(ServingRefusal::Transport {
                        at: "read deadline",
                        kind: error.kind(),
                    })
                })?;
            let http = HttpRequest::with_body(head, &mut reader, &self.server.limits)
                .map_err(unwritten)?;
            drop(reader);
            // One loop turn from the end of the body, or of the head when the body came first:
            // a body still legal after the head deadline plus the loop wait would otherwise be
            // `503` without the loop being asked (round 2, finding 5).
            let bytes = ask(
                to_loop,
                |reply| ToLoop::Text { http, reply },
                Instant::now().max(head_deadline) + self.limits.loop_wait,
            )
            .map_err(unwritten)?;
            let answer_deadline = received_answer_deadline(Instant::now(), bytes.len() as u64);
            let mut sink = crate::http::DeadlineWriter::new(stream, answer_deadline, idle);
            let _written = sink.write_all(&bytes);
            // The loop reported the text request's result itself.
            return Ok(None);
        };
        *lingering = head.content_length().ok().flatten().is_some_and(|n| n > 0);
        let media = head
            .header("content-type")
            .map(|named| named.split(';').next().unwrap_or_default().trim());
        let unsupported = || ServingRefusal::UnsupportedMediaType {
            named: head.header("content-type").unwrap_or("<absent>").to_owned(),
        };
        let boundary = match route {
            GraphRoute::Tensors => match media {
                Some(named) if named.eq_ignore_ascii_case(TENSOR_FRAME_MEDIA_TYPE) => None,
                Some(_) | None => return Err(unwritten(unsupported())),
            },
            GraphRoute::Detect | GraphRoute::Ocr => Some(
                head.header("content-type")
                    .and_then(crate::multipart::form_boundary)
                    .ok_or_else(unsupported)
                    .map_err(unwritten)?
                    .to_owned(),
            ),
        };
        let credential = PresentedCredential::presented(head.bearer());
        let declared = head.content_length();
        let length_declared = declared.as_ref().ok().copied().flatten();
        let Grant { funding, slot } = self
            .await_grant(
                to_loop,
                route,
                &credential,
                declared,
                head_deadline,
                holding,
                reader.get_mut().stream(),
            )
            .map_err(unwritten)?;
        // The body reader is held to the end of this request, its answer's write and any
        // lingering close included.
        turn.tenant = Some(slot.tenant);
        holding.granted(slot);
        let granted = Instant::now();
        let length = length_declared.unwrap_or(0);
        let capacity = usize::try_from(length).map_err(|_| {
            unwritten(ServingRefusal::BodyTooLarge {
                bytes: length,
                limit: length,
            })
        })?;
        let mut body = Vec::new();
        body.try_reserve_exact(capacity)
            .map_err(|_| unwritten(ServingRefusal::BodyAllocationRefused { bytes: length }))?;
        body.resize(capacity, 0);
        continue_if_expected(&head, reader.get_mut().stream()).map_err(unwritten)?;
        let deadline = received_body_deadline(granted, route.is_task(), length);
        let idle_writer = idle;
        match boundary {
            None => {
                let prefix = capacity.min(MAX_FRAME_PREFIX_BYTES);
                {
                    let (named, _) = body.split_at_mut(prefix);
                    read_body_before(&mut reader, named, deadline, 0, length).map_err(unwritten)?;
                }
                let model = TensorFrame::prefix_model(body.get(..prefix).unwrap_or_default())
                    .map_err(|_| unwritten(ServingRefusal::TensorFrame))?
                    .to_owned();
                let index = ask(
                    to_loop,
                    |reply| ToLoop::Name {
                        credential: credential.clone(),
                        model,
                        length,
                        reply,
                    },
                    self.step(),
                )
                .and_then(|named| named)
                .map_err(unwritten)?;
                {
                    let (_, rest) = body.split_at_mut(prefix);
                    read_body_before(&mut reader, rest, deadline, prefix as u64, length)
                        .map_err(unwritten)?;
                }
                *carry = leftover(reader);
                turn.complete = true;
                *lingering = false;
                let request = ServingRequest::received_tensor_graph(credential, body, funding)
                    .map_err(unwritten)?;
                let (outcome, model) = ask(
                    to_loop,
                    |reply| ToLoop::Tensors {
                        request,
                        index,
                        reply,
                    },
                    self.step(),
                )
                .and_then(|served| served)
                .map_err(unwritten)?;
                turn.may_keep = turn.may_keep && self.serves_on();
                HttpServer::write_graph_answer(
                    stream,
                    &outcome,
                    &model,
                    idle_writer,
                    received_answer_deadline,
                    turn.keeps_answer(),
                )
                .map_err(|refusal| (refusal, true))?;
                Ok(Some(outcome))
            }
            Some(boundary) => {
                read_body_before(&mut reader, &mut body, deadline, 0, length).map_err(unwritten)?;
                *carry = leftover(reader);
                turn.complete = true;
                *lingering = false;
                if route == GraphRoute::Ocr {
                    return self.answer_ocr(
                        stream,
                        credential,
                        body,
                        funding,
                        &boundary,
                        to_loop,
                        turn,
                        idle_writer,
                    );
                }
                let request = detection_request(credential, body, funding, &boundary, false)
                    .map_err(unwritten)?
                    .0;
                let (index, admitted) = ask(
                    to_loop,
                    |reply| ToLoop::Admit { request, reply },
                    self.step(),
                )
                .and_then(|admitted| admitted)
                .map_err(unwritten)?;
                assert!(
                    self.limits.fault != ReceiveFault::PanicBetweenPhases,
                    "an injected reader panic between phase 1 and the decode"
                );
                // the decode and the input half, on the fast cores while the decodes in flight fit them
                let prepared = {
                    let _turn = tenta_cpu_simd::FastCoreTurn::take();
                    admitted.prepare()
                };
                let prepared = match prepared {
                    Ok(prepared) => prepared,
                    Err(stop) => {
                        let refusal = ask(
                            to_loop,
                            |reply| ToLoop::Stopped { stop, reply },
                            self.step(),
                        )
                        .unwrap_or_else(|refusal| refusal);
                        return Err(unwritten(refusal));
                    }
                };
                let (outcome, model) = ask(
                    to_loop,
                    |reply| ToLoop::Run {
                        index,
                        prepared: Box::new(prepared),
                        reply,
                    },
                    self.step(),
                )
                .and_then(|served| served)
                .and_then(|(outcome, model)| Ok((outcome.completed()?, model)))
                .map_err(unwritten)?;
                turn.may_keep = turn.may_keep && self.serves_on();
                HttpServer::write_detection_answer(
                    stream,
                    &outcome,
                    &model,
                    Some(&self.account),
                    idle_writer,
                    received_answer_deadline,
                    turn.keeps_answer(),
                )
                .map_err(|refusal| (refusal, true))?;
                Ok(Some(outcome))
            }
        }
    }
}

impl Shared<'_> {
    /// **`/v1/vision/ocr`, on the reader** (TF-P02-080 S8): the detection request goes through the loop exactly as `/v1/vision/detect`'s
    /// does; the reader then decodes its copy of the file, crops each detected region and asks the loop for one graph run of the
    /// recognition model a line, each as its own admitted tensor-graph request (ownership, bound, seat and pins checked by the entry
    /// as for `/v1/tensors`), and CTC-decodes the outputs. The loop is never held across lines.
    #[allow(clippy::too_many_arguments)]
    fn answer_ocr(
        &self,
        stream: &mut TcpStream,
        credential: PresentedCredential,
        body: Vec<u8>,
        funding: TransientCharge,
        boundary: &str,
        to_loop: &Sender<ToLoop>,
        turn: &mut Turn,
        idle: Option<Duration>,
    ) -> Result<Option<ServingOutcome>, (ServingRefusal, bool)> {
        let unwritten = |refusal| (refusal, false);
        let started = Instant::now();
        // The reader's own copy of the file, funded, for the crops.
        let (recognition, run_width, file, file_funding) = {
            let (form, recognition) =
                crate::multipart::DetectionForm::read_ocr(&body, boundary).map_err(unwritten)?;
            // A recognition model that is not the pick recognizer is refused here, before the file is copied and before the detector runs.
            let run_width = ask(
                to_loop,
                |reply| ToLoop::Recogniser {
                    credential: credential.clone(),
                    model: recognition.to_owned(),
                    reply,
                },
                self.step(),
            )
            .and_then(|checked| checked)
            .map_err(unwritten)?;
            let span = body.get(form.file.clone()).unwrap_or_default();
            let file_funding = self
                .account
                .reserve_transient(span.len() as u64)
                .map_err(|refusal| unwritten(body_refusal(refusal)))?;
            let mut file = Vec::new();
            file.try_reserve_exact(span.len()).map_err(|_| {
                unwritten(ServingRefusal::BodyAllocationRefused {
                    bytes: span.len() as u64,
                })
            })?;
            file.extend_from_slice(span);
            (recognition.to_owned(), run_width, file, file_funding)
        };
        let request = detection_request(credential.clone(), body, funding, boundary, true)
            .map_err(unwritten)?
            .0;
        // The crops' full decode needs only the file, so it runs on its own thread while the detector prepares and runs. The decode's reservation
        // is held beside the detector's: a file whose header or funding is refused here, or a thread the host cannot start, is decoded after the
        // detector as before, so its refusals keep their order. The guard joins the thread on every return, so the file's bytes are gone
        // before `file_funding` is given back.
        let file = std::sync::Arc::new(file);
        let decoding = DecodeThread::start(&file, &self.account);
        let detect_started = Instant::now();
        let (index, admitted) = ask(
            to_loop,
            |reply| ToLoop::Admit { request, reply },
            self.step(),
        )
        .and_then(|admitted| admitted)
        .map_err(unwritten)?;
        // the detector's decode and input half, on the fast cores while the decodes in flight fit them
        let prepared = {
            let _turn = tenta_cpu_simd::FastCoreTurn::take();
            admitted.prepare()
        };
        let prepared = match prepared {
            Ok(prepared) => prepared,
            Err(stop) => {
                let refusal = ask(
                    to_loop,
                    |reply| ToLoop::Stopped { stop, reply },
                    self.step(),
                )
                .unwrap_or_else(|refusal| refusal);
                return Err(unwritten(refusal));
            }
        };
        let (outcome, detection_model) = ask(
            to_loop,
            |reply| ToLoop::Run {
                index,
                prepared: Box::new(prepared),
                reply,
            },
            self.step(),
        )
        .and_then(|served| served)
        .and_then(|(outcome, model)| Ok((outcome.completed()?, model)))
        .map_err(unwritten)?;
        let detect_wall = detect_started.elapsed();
        let ServingOutcome::Graph(answer) = &outcome else {
            return Err(unwritten(ServingRefusal::WrongAnswerClass {
                subject: "a text answer cannot be written as OCR",
            }));
        };
        let detected = answer.detection().ok_or_else(|| {
            unwritten(ServingRefusal::WrongAnswerClass {
                subject: "a raw graph answer cannot be written as OCR",
            })
        })?;

        let (image, decode_funding, decode_wall) = match decoding.finish() {
            Some(decoded) => {
                let (image, funding, wall) =
                    decoded.map_err(|rule| unwritten(ServingRefusal::Processor { rule }))?;
                (image.map_err(unwritten)?, funding, wall)
            }
            None => {
                let decode_started = Instant::now();
                let demand = crate::ocr::decode_demand(&file).map_err(unwritten)?;
                let funding = self
                    .account
                    .reserve_transient(demand)
                    .map_err(|refusal| unwritten(body_refusal(refusal)))?;
                let image = {
                    let _turn = tenta_cpu_simd::FastCoreTurn::take();
                    crate::ocr::decode_upright(&file)
                }
                .map_err(unwritten)?;
                (image, funding, decode_started.elapsed())
            }
        };
        drop(file);
        drop(file_funding);

        let recognise_started = Instant::now();
        let recognised = crate::ocr::recognise(
            &recognition,
            &detected.answer().detections,
            &image.rgb,
            image.width,
            image.height,
            run_width,
            |frames: Vec<Vec<u8>>| {
                let longest = frames.iter().map(Vec::len).max().unwrap_or(0);
                let at = ask(
                    to_loop,
                    |reply| ToLoop::Name {
                        credential: credential.clone(),
                        model: recognition.clone(),
                        length: longest as u64,
                        reply,
                    },
                    self.step(),
                )
                .and_then(|named| named)?;
                // The frames the account funds together go as one message; one it cannot fund beside
                // them waits for the next, as it would run alone.
                let mut waiting: std::collections::VecDeque<Vec<u8>> = frames.into();
                let mut outputs = Vec::with_capacity(waiting.len());
                while !waiting.is_empty() {
                    let mut requests = Vec::new();
                    while let Some(frame) = waiting.pop_front() {
                        match self.account.reserve_transient(frame.capacity() as u64) {
                            Ok(funding) => requests.push(ServingRequest::received_tensor_graph(
                                credential.clone(),
                                frame,
                                funding,
                            )?),
                            Err(refusal) if requests.is_empty() => {
                                return Err(body_refusal(refusal));
                            }
                            Err(_) => {
                                waiting.push_front(frame);
                                break;
                            }
                        }
                    }
                    let answers = ask(
                        to_loop,
                        |reply| ToLoop::TensorsMany {
                            requests,
                            index: at,
                            reply,
                        },
                        self.step(),
                    )?;
                    for served in answers {
                        outputs.push(served.and_then(|(run, _model)| {
                            crate::ocr::GraphRunOutput::from_outcome(run)
                        })?);
                    }
                }
                Ok(outputs)
            },
        )
        .map_err(unwritten)?;
        let recognise_wall = recognise_started.elapsed();
        drop(image);
        drop(decode_funding);

        let text_bytes: usize = recognised.lines.iter().map(|line| line.text.len()).sum();
        let bound = crate::ocr::ocr_json_bound(
            detection_model.len(),
            recognition.len(),
            recognised.lines.len(),
            text_bytes,
        );
        let answer_funding = self
            .account
            .reserve_transient(bound as u64)
            .map_err(|refusal| unwritten(body_refusal(refusal)))?;
        let mut text = String::new();
        text.try_reserve_exact(bound).map_err(|_| {
            unwritten(ServingRefusal::BodyAllocationRefused {
                bytes: bound as u64,
            })
        })?;
        let (width, height) = detected.size();
        crate::ocr::write_ocr(
            &detection_model,
            &recognition,
            answer.request().get(),
            (
                detected.format().name(),
                width,
                height,
                detected.orientation(),
            ),
            &recognised,
            [
                detect_wall.as_micros(),
                decode_wall.as_micros(),
                recognise_wall.as_micros(),
                started.elapsed().as_micros(),
            ],
            &mut text,
        )
        .map_err(|_| {
            unwritten(ServingRefusal::Processor {
                rule: "the OCR answer",
            })
        })?;
        if text.len() > bound {
            return Err(unwritten(ServingRefusal::Processor {
                rule: "the OCR answer exceeded its bound",
            }));
        }
        turn.may_keep = turn.may_keep && self.serves_on();
        HttpServer::write_json_answer(
            stream,
            text,
            answer_funding,
            idle,
            received_answer_deadline,
            turn.keeps_answer(),
        )
        .map_err(|refusal| (refusal, true))?;
        Ok(Some(outcome))
    }
}

/// What the crops' decode thread answers: the pixels (or the refusal), the reservation that funds them and the time the decode took (the
/// work alone, which overlaps the detector's time).
type Decoded = (
    ServingResult<tenta_tensor_processors::DecodedImage>,
    TransientCharge,
    Duration,
);

/// The crops' decode on a thread of its own. Dropping it waits for the thread, so the file the thread reads outlives nothing that funds it.
struct DecodeThread(Option<std::thread::JoinHandle<Decoded>>);

impl DecodeThread {
    /// Reserves the decode and starts it; `None` inside when the header, the reservation or the thread is refused (the caller then decodes
    /// after the detector).
    fn start(
        file: &std::sync::Arc<Vec<u8>>,
        account: &std::sync::Arc<crate::graph_charges::GraphCharges>,
    ) -> Self {
        let started = crate::ocr::decode_demand(file)
            .ok()
            .and_then(|demand| account.reserve_transient(demand).ok())
            .and_then(|funding| {
                let file = Arc::clone(file);
                std::thread::Builder::new()
                    .name("ocr-decode".to_owned())
                    .spawn(move || {
                        let started = Instant::now();
                        let image = {
                            let _turn = tenta_cpu_simd::FastCoreTurn::take();
                            crate::ocr::decode_upright(&file)
                        };
                        (image, funding, started.elapsed())
                    })
                    .ok()
            });
        Self(started)
    }

    /// The thread's answer, `Some(Err)` when it panicked, `None` when none was started.
    fn finish(mut self) -> Option<Result<Decoded, &'static str>> {
        self.0
            .take()
            .map(|handle| handle.join().map_err(|_| "image decode"))
    }
}

impl Drop for DecodeThread {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            let _ = handle.join();
        }
    }
}

/// A task route's form, read in place (amendment §2): the fields, the declared file type against
/// the file's own first bytes, then the request over the funded body. `ocr` reads the OCR route's form and answers
/// its recognition model's name beside the detection request. Pure: no entry call.
fn detection_request(
    credential: PresentedCredential,
    body: Vec<u8>,
    funding: TransientCharge,
    boundary: &str,
    ocr: bool,
) -> ServingResult<(ServingRequest, Option<String>)> {
    let (model, task, recognition) = {
        let (form, recognition) = if ocr {
            let (form, recognition) = crate::multipart::DetectionForm::read_ocr(&body, boundary)?;
            (form, Some(recognition.to_owned()))
        } else {
            (
                crate::multipart::DetectionForm::read(&body, boundary)?,
                None,
            )
        };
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
        (
            form.model.to_owned(),
            DetectionTask {
                start: form.file.start,
                end: form.file.end,
                score_threshold: form.score_threshold,
                iou_threshold: form.iou_threshold,
            },
            recognition,
        )
    };
    ServingRequest::received_detection(credential, &model, body, funding, task)
        .map(|request| (request, recognition))
}

#[cfg(test)]
mod keep_alive_tests {
    use super::{Budget, Claim, Turn};
    use crate::error::ServingRefusal;

    /// **A turn keeps its connection only after a whole request of a known tenant, and never after
    /// a `5xx`** (K1). Mutations: drop any one condition, or keep after a `5xx`: a row fails.
    #[test]
    fn a_turn_keeps_only_a_whole_authenticated_request() {
        let whole = Turn {
            may_keep: true,
            persistent: true,
            tenant: Some(7),
            complete: true,
        };
        assert!(whole.keeps_answer());
        let busy = ServingRefusal::ReceiveCapacity { what: "x" };
        let refused = ServingRefusal::RequestFieldUnknownVariant {
            field: "model",
            named: "m".to_owned(),
            known: Vec::new(),
        };
        assert!(whole.keeps_refusal(&refused));
        assert!(!whole.keeps_refusal(&busy), "a 5xx closes");
        assert!(
            !whole.keeps_refusal(&ServingRefusal::CredentialRefused),
            "a 401 closes"
        );
        for turn in [
            Turn {
                may_keep: false,
                ..whole
            },
            Turn {
                tenant: None,
                ..whole
            },
            Turn {
                complete: false,
                ..whole
            },
        ] {
            assert!(!turn.keeps_answer(), "{turn:?}");
            assert!(!turn.keeps_refusal(&refused), "{turn:?}");
        }
    }

    /// **The budget counts requests and names its last** (K8).
    #[test]
    fn the_budget_names_its_last_request_and_then_refuses() {
        let budget = Budget::new(2);
        assert_eq!(budget.claim(), Claim::Granted { last: false });
        assert!(!budget.spent());
        assert_eq!(budget.claim(), Claim::Granted { last: true });
        assert!(budget.spent());
        assert_eq!(budget.claim(), Claim::Spent);
        let unlimited = Budget::new(0);
        for _ in 0..5 {
            assert_eq!(unlimited.claim(), Claim::Granted { last: false });
        }
        assert!(!unlimited.spent());
    }
}

#[cfg(test)]
mod waiting_tests {
    use super::{Reply, ToLoop, read_the_waiting};
    use crate::error::ServingRefusal;
    use crate::http::{HttpLimits, HttpRequest};
    use std::collections::VecDeque;
    use std::sync::Arc;
    use std::sync::mpsc::channel;

    /// **Only a message that runs nothing on a device is answered ahead of device work**: a freed
    /// reader and a finished connection are; requests of a graph and a JSON route are not.
    ///
    /// Mutations: class `TensorsMany` or `Text` as running nothing: its row fails.
    #[test]
    fn device_work_is_never_answered_ahead_of_its_turn() {
        let waiting = Arc::new(());
        assert!(ToLoop::Freed.runs_nothing());
        assert!(
            ToLoop::Done(Err(ServingRefusal::PortNotInstalled { port: "a test" })).runs_nothing()
        );
        let (sender, _answers) = channel();
        let many = ToLoop::TensorsMany {
            requests: Vec::new(),
            index: 0,
            reply: Reply {
                sender,
                waiting: Arc::downgrade(&waiting),
            },
        };
        assert!(!many.runs_nothing(), "requests of a graph are device work");
        let http = HttpRequest::read_from(
            &mut &b"GET /v1/models HTTP/1.1\r\nHost: a\r\n\r\n"[..],
            &HttpLimits::strict(),
        )
        .expect("a request");
        let (sender, _answers) = channel();
        let text = ToLoop::Text {
            http,
            reply: Reply {
                sender,
                waiting: Arc::downgrade(&waiting),
            },
        };
        assert!(!text.runs_nothing(), "a JSON route may run a model");
    }

    /// A message of the test: a run of a graph, an admission, or other device work.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Message {
        Run(char, u32),
        Admission(u32),
        Text(u32),
    }

    /// **Before a call, what runs nothing is answered at once, the same graph's runs ride the
    /// call oldest first up to its width, and other device work keeps its order behind it.**
    ///
    /// The call is graph `a`'s, of width three, with one run already in it. Set aside earlier: a
    /// text, a run of `a`, a run of `b`. Waiting: an admission, a run of `a`, a text, an
    /// admission, a run of `a` past the width, a run of `b`.
    ///
    /// Mutations: keep an admission for after the call (it is not in `answered`); leave the
    /// backlog unread (the call takes the younger run and the older one is lost); put kept work
    /// ahead of the backlog's (the order differs).
    #[test]
    fn what_waits_before_a_call_is_answered_joined_or_kept_in_order() {
        use Message::{Admission, Run, Text};
        let mut backlog: VecDeque<Message> = [Text(1), Run('a', 2), Run('b', 3)].into();
        let waiting = [
            Admission(4),
            Run('a', 5),
            Text(6),
            Admission(7),
            Run('a', 8),
            Run('b', 9),
        ];
        let width = 3;
        let mut group = vec![Run('a', 0)];
        let mut answered = Vec::new();
        read_the_waiting(
            &mut backlog,
            waiting.into_iter(),
            |message| matches!(message, Admission(_)),
            |message| match message {
                Run('a', _) if group.len() < width => {
                    group.push(message);
                    None
                }
                other => Some(other),
            },
            |message| answered.push(message),
        );
        assert_eq!(answered, [Admission(4), Admission(7)]);
        assert_eq!(group, [Run('a', 0), Run('a', 2), Run('a', 5)]);
        assert_eq!(
            Vec::from(backlog),
            [Text(1), Run('b', 3), Text(6), Run('a', 8), Run('b', 9)]
        );
    }

    /// **Nothing waiting and nothing set aside changes nothing.**
    #[test]
    fn an_empty_wait_leaves_the_call_alone() {
        let mut backlog: VecDeque<u32> = VecDeque::new();
        let (mut joined, mut answered) = (0, 0);
        read_the_waiting(
            &mut backlog,
            std::iter::empty(),
            |_| true,
            |_| {
                joined += 1;
                None
            },
            |_| answered += 1,
        );
        assert_eq!((joined, answered, backlog.len()), (0, 0, 0));
    }
}

#[cfg(test)]
mod slot_tests {
    use super::{Blocked, BodySlot, Holding, ReceiveLimits, Slots, ToLoop};
    use std::sync::Arc;
    use std::sync::mpsc::channel;

    fn orders(count: usize) -> Vec<Vec<usize>> {
        fn extend(chosen: &mut Vec<usize>, count: usize, all: &mut Vec<Vec<usize>>) {
            if chosen.len() == count {
                all.push(chosen.clone());
                return;
            }
            for next in 0..count {
                if !chosen.contains(&next) {
                    chosen.push(next);
                    extend(chosen, count, all);
                    chosen.pop();
                }
            }
        }
        let mut all = Vec::new();
        extend(&mut Vec::new(), count, &mut all);
        all
    }

    fn empty(slots: &Arc<Slots>) -> bool {
        let table = slots.lock();
        table.bodies == 0 && table.large == 0 && table.tenants.is_empty() && table.queued == 0
    }

    /// Two large requests of two tenants and two small ones are admitted; a third tenant's large
    /// request is blocked by the shared large pool.
    fn admitted(slots: &Arc<Slots>) -> Vec<BodySlot> {
        let held = vec![
            slots.try_body(1, true).expect("tenant 1, large"),
            slots.try_body(2, true).expect("tenant 2, large"),
            slots.try_body(1, false).expect("tenant 1, small"),
            slots.try_body(2, false).expect("tenant 2, small"),
        ];
        assert_eq!(
            slots.try_body(3, true).err(),
            Some(Blocked::Shared),
            "a third large body waits for the pool"
        );
        assert_eq!(
            slots.try_body(1, true).err(),
            Some(Blocked::Tenant),
            "a second large body of one tenant is its own cap"
        );
        held
    }

    /// **The body readers, large-body slots, head readers and queue places return to zero whatever
    /// the order of the releases** (the capacity accounting of the large-body pool): two large
    /// requests and two small ones, each also holding a queue place and, in the last mode, a head
    /// reader that was never granted, are released one by one in each of the 24 orders, by a plain
    /// drop of the connection's `Holding` (a peer that disconnects mid-body ends its reader thread
    /// this way), by the connection giving its body reader back first, and with the loop already
    /// gone (the `Freed` notice cannot be delivered). Every time the table is empty and the pool
    /// admits the same four again.
    ///
    /// **Mutation.** Skip the `large` decrement in `BodySlot::drop`: the table is not empty and
    /// the second admission is refused.
    #[test]
    fn the_slot_counters_return_to_zero_in_every_release_order() {
        for mode in ["drop", "give back", "loop gone", "head not granted"] {
            for order in orders(4) {
                let slots = Slots::new(ReceiveLimits::production());
                let held = admitted(&slots);
                let (wake, loop_side) = channel::<ToLoop>();
                let mut places = Vec::new();
                let mut held: Vec<Option<Holding>> = held
                    .into_iter()
                    .enumerate()
                    .map(|(index, body)| {
                        places.push(slots.queue_place(index as u64 % 2 + 1).expect("a place"));
                        let head = slots.head().expect("a head reader");
                        let mut holding = Holding::head(head, wake.clone());
                        if mode != "head not granted" {
                            holding.granted(body);
                        } else {
                            drop(body);
                        }
                        Some(holding)
                    })
                    .collect();
                assert_eq!(slots.lock().queued, 4, "{mode}: four places are held");
                let loop_side = (mode != "loop gone").then_some(loop_side);
                for &index in &order {
                    let mut holding = held[index].take().expect("not yet released");
                    if mode == "give back" {
                        holding.give_back_body();
                    }
                    drop(holding);
                    drop(places.remove(0));
                }
                drop(loop_side);
                assert!(empty(&slots), "{mode}, order {order:?}");
                assert_eq!(slots.heads.load(std::sync::atomic::Ordering::SeqCst), 0);
                let again = admitted(&slots);
                drop(again);
                assert!(empty(&slots), "{mode}, order {order:?}, after readmission");
            }
        }
    }
}
