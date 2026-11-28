// =============================================================================
// File: keepalive.rs
// Description: HTTP/1.1 keep-alive: the bounded idle set where a kept connection waits for its
//              next request without holding a reader, and the text server's doorway (acceptor
//              and idle waiters feeding the one loop).
// Example: let idle = IdleSet::new(KeepAliveLimits::production());
//              let place = idle.park(tenant, &stream)?; place.wait(&stream)
// =============================================================================

//! **Keep-alive** (owner decision 2026-10-13; design K1-K11 in
//! `evidence/TF-P02-080/keepalive-20261013/README.md`).
//!
//! A kept connection waits for its next request in an [`IdleSet`]: a bounded table, one per
//! server, separate from the S4d2 head and body reader pools, so an idle connection never holds a
//! reader (K2). It waits in a `peek` of one byte under [`KeepAliveLimits::idle`] (K3) and is
//! evicted, oldest first, when its tenant or the server reaches its cap (K4). Nothing here reads a
//! request, authenticates or calls the entry: a woken connection's next request is read and
//! authenticated exactly as a fresh connection's first (K5).
//!
//! The graph server's reader threads park themselves (`crate::receive`). A text server, whose loop
//! parses and serves every request itself, uses a [`Doorway`]: an acceptor thread, a gatherer
//! thread per accepted connection (at most [`crate::gather::MAX_GATHERERS`]) and one waiter thread
//! per idle connection. A gatherer reads a request whole, under a head deadline and a body floor
//! (`crate::gather`), before posting it to the queue the loop takes connections from, so the loop
//! never waits on a client's socket.

use crate::error::{ServingRefusal, ServingResult};
use crate::gather::{
    ByteHold, GatherLimits, GatheredBytes, HEAD_SECONDS, MAX_GATHERED_BYTES, MAX_GATHERERS, gather,
};
use crate::server::HttpServer;
use std::collections::VecDeque;
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// **How long a kept connection may wait for its next request** (K3): five seconds.
pub const IDLE_SECONDS: u64 = 5;

/// **The bounds of keep-alive** (K3, K4, K6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeepAliveLimits {
    /// How long a kept connection waits for the first byte of its next request (K3).
    pub idle: Duration,
    /// Idle connections one server holds at most (K4).
    pub idle_connections: usize,
    /// Idle connections one tenant holds at most (K4).
    pub idle_per_tenant: usize,
    /// Requests one connection carries at most; the last one is answered `Connection: close`
    /// (K6).
    pub requests_per_connection: usize,
}

impl KeepAliveLimits {
    /// The bounds of the design (2026-10-13): a five-second idle timeout, 32 idle connections per
    /// server and 8 per tenant, 1,000 requests per connection.
    #[must_use]
    pub const fn production() -> Self {
        Self {
            idle: Duration::from_secs(IDLE_SECONDS),
            idle_connections: 32,
            idle_per_tenant: 8,
            requests_per_connection: 1_000,
        }
    }

    /// **The bounds for a deployment of `tenants` tenants** (K4): with exactly one tenant there is
    /// no other tenant to keep an idle place for, so that tenant may hold every place — B3's rule
    /// for the reader pools (`ReceiveLimits::for_tenants`).
    #[must_use]
    pub const fn for_tenants(tenants: usize) -> Self {
        let mut limits = Self::production();
        if tenants == 1 {
            limits.idle_per_tenant = limits.idle_connections;
        }
        limits
    }

    /// Whether a connection that has served `served` requests before this one may carry another
    /// after it (K6).
    #[must_use]
    pub const fn carries_another(&self, served: usize) -> bool {
        served.saturating_add(1) < self.requests_per_connection
    }
}

// ---- the idle set ---------------------------------------------------------------------------

/// One idle connection: whose it is, a handle to shut it with, and whether its next request has
/// already begun (a ready connection is never evicted).
#[derive(Debug)]
struct Parked {
    key: u64,
    tenant: u64,
    socket: TcpStream,
    ready: bool,
}

#[derive(Debug)]
struct IdleState {
    next: u64,
    /// Set by [`IdleSet::close_all`]: the server serves no further request, nothing parks.
    closed: bool,
    /// Oldest first; never longer than the global cap, allocated once.
    parked: VecDeque<Parked>,
}

/// **The bounded set of idle kept-alive connections of one server** (K2, K4).
#[derive(Debug)]
pub(crate) struct IdleSet {
    limits: KeepAliveLimits,
    state: Mutex<IdleState>,
}

/// How an idle connection's wait ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wake {
    /// The first byte of the next request is there.
    Ready,
    /// The client closed (or the socket failed).
    Closed,
    /// Nothing arrived within the idle timeout.
    TimedOut,
    /// Evicted for a newer idle connection, or closed by the server's shutdown.
    Evicted,
}

impl IdleSet {
    /// An empty set under `limits`, its table allocated once for the global cap (K10).
    #[must_use]
    pub(crate) fn new(limits: KeepAliveLimits) -> Arc<Self> {
        Arc::new(Self {
            limits,
            state: Mutex::new(IdleState {
                next: 0,
                closed: false,
                parked: VecDeque::with_capacity(limits.idle_connections),
            }),
        })
    }

    /// The bounds this set keeps.
    #[must_use]
    pub(crate) const fn limits(&self) -> KeepAliveLimits {
        self.limits
    }

    /// The table, recovering a poisoned lock: every write is one step under the lock, so a panic
    /// while holding it left a consistent table (as `GraphCharges::lock`).
    fn lock(&self) -> MutexGuard<'_, IdleState> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// **A place for `stream`, idle under `tenant`** (K4): the oldest idle connection of the
    /// tenant, then of the server, is evicted while a cap is reached. `None` — the connection is to
    /// be closed — when the set is closed, a cap is zero, every place a cap counts is ready (never
    /// evicted), or the socket cannot be duplicated.
    #[must_use]
    pub(crate) fn park(self: &Arc<Self>, tenant: u64, stream: &TcpStream) -> Option<Idle> {
        let mut state = self.lock();
        if state.closed {
            return None;
        }
        while state
            .parked
            .iter()
            .filter(|parked| parked.tenant == tenant)
            .count()
            >= self.limits.idle_per_tenant
        {
            let oldest = state
                .parked
                .iter()
                .position(|parked| parked.tenant == tenant && !parked.ready)?;
            evict(&mut state, oldest);
        }
        while state.parked.len() >= self.limits.idle_connections {
            let oldest = state.parked.iter().position(|parked| !parked.ready)?;
            evict(&mut state, oldest);
        }
        let socket = stream.try_clone().ok()?;
        let key = state.next;
        state.next = state.next.wrapping_add(1);
        state.parked.push_back(Parked {
            key,
            tenant,
            socket,
            ready: false,
        });
        drop(state);
        Some(Idle {
            set: Arc::clone(self),
            key,
        })
    }

    /// **Closes every idle connection and admits no more** (K8): the server serves no further
    /// request. Ready connections are shut too.
    pub(crate) fn close_all(&self) {
        let mut state = self.lock();
        state.closed = true;
        while !state.parked.is_empty() {
            evict(&mut state, 0);
        }
    }

    /// (idle connections, those of `tenant`) — for the controls.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn counts(&self, tenant: u64) -> (usize, usize) {
        let state = self.lock();
        (
            state.parked.len(),
            state
                .parked
                .iter()
                .filter(|parked| parked.tenant == tenant)
                .count(),
        )
    }
}

/// Removes the place at `at` and shuts its socket, which ends its wait.
fn evict(state: &mut IdleState, at: usize) {
    if let Some(parked) = state.parked.remove(at) {
        let _shut = parked.socket.shutdown(Shutdown::Both);
    }
}

/// **One connection's place in an [`IdleSet`]**, given back on drop.
#[derive(Debug)]
pub(crate) struct Idle {
    set: Arc<IdleSet>,
    key: u64,
}

impl Idle {
    /// Whether this place is still in the set (not evicted, not closed).
    fn present(&self) -> bool {
        self.set
            .lock()
            .parked
            .iter()
            .any(|parked| parked.key == self.key)
    }

    /// Marks the place ready (its next request has begun): it is no longer evicted. `false` when it
    /// was evicted first.
    pub(crate) fn mark_ready(&self) -> bool {
        let mut state = self.set.lock();
        match state
            .parked
            .iter_mut()
            .find(|parked| parked.key == self.key)
        {
            Some(parked) => {
                parked.ready = true;
                true
            }
            None => false,
        }
    }

    /// **Waits for the first byte of the next request** under the idle timeout, reading nothing
    /// (`peek`). The socket's read timeout is changed; the next request's reader sets its own.
    #[must_use]
    pub(crate) fn wait(&self, stream: &TcpStream) -> Wake {
        let until = Instant::now()
            .checked_add(self.set.limits.idle)
            .unwrap_or_else(Instant::now);
        let mut byte = [0_u8; 1];
        loop {
            let Some(left) = until
                .checked_duration_since(Instant::now())
                .filter(|left| !left.is_zero())
            else {
                return if self.present() {
                    Wake::TimedOut
                } else {
                    Wake::Evicted
                };
            };
            // macOS refuses a read timeout on a socket already shut down (EINVAL), as the server's
            // own eviction leaves it: the answer is then the same one a peek of end-of-file gives.
            if stream.set_read_timeout(Some(left)).is_err() {
                return if self.present() {
                    Wake::Closed
                } else {
                    Wake::Evicted
                };
            }
            match stream.peek(&mut byte) {
                Ok(0) => {
                    return if self.present() {
                        Wake::Closed
                    } else {
                        Wake::Evicted
                    };
                }
                Ok(_) => {
                    return if self.present() {
                        Wake::Ready
                    } else {
                        Wake::Evicted
                    };
                }
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::Interrupted
                            | std::io::ErrorKind::WouldBlock
                            | std::io::ErrorKind::TimedOut
                    ) => {}
                Err(_) => {
                    return if self.present() {
                        Wake::Closed
                    } else {
                        Wake::Evicted
                    };
                }
            }
        }
    }
}

impl Drop for Idle {
    fn drop(&mut self) {
        let mut state = self.set.lock();
        if let Some(at) = state
            .parked
            .iter()
            .position(|parked| parked.key == self.key)
        {
            // Given back, not evicted: the socket goes on.
            let _given = state.parked.remove(at);
        }
    }
}

// ---- a connection between requests ------------------------------------------------------------

/// **What a kept connection carries from one request to the next** (K6, K7): how many requests it
/// has served, the bytes of the next request already read, and whether this request lets the
/// connection stay open.
#[derive(Debug, Default)]
pub struct KeptConnection {
    pub(crate) served: usize,
    pub(crate) carry: Vec<u8>,
    pub(crate) persistent: bool,
    /// Whether this server keeps connections at all (a doorway delivered it).
    pub(crate) kept: bool,
    /// The body bytes the gatherer reserved for the carried request, given back when the loop
    /// takes the carry.
    pub(crate) held: Option<ByteHold>,
}

impl KeptConnection {
    /// A connection this server closes after its one request (no keep-alive).
    #[must_use]
    pub fn closing() -> Self {
        Self::default()
    }

    /// Whether the connection carries another request after this one's answer, as far as the
    /// request and the bounds decide (K1, K6): keep-alive on, an HTTP/1.1 request without
    /// `Connection: close`, and the request bound not reached. The caller adds what only it knows
    /// (a streamed answer, a refusal, the tenant).
    #[must_use]
    pub fn continues(&self, limits: &KeepAliveLimits) -> bool {
        self.kept && self.persistent && limits.carries_another(self.served)
    }

    /// Requests this connection served before this one.
    #[must_use]
    pub const fn served(&self) -> usize {
        self.served
    }

    /// Whether the client sent bytes past this request (pipelining, K7).
    #[must_use]
    pub fn pipelined(&self) -> bool {
        !self.carry.is_empty()
    }
}

// ---- the text server's doorway ---------------------------------------------------------------

/// **A connection for the text loop to read** — newly accepted, or a kept one whose next request
/// has begun (still holding its idle place until the loop takes it).
#[derive(Debug)]
pub struct Arrival {
    pub(crate) stream: TcpStream,
    place: Option<Idle>,
    pub(crate) connection: KeptConnection,
    fresh: bool,
}

#[derive(Debug)]
struct DoorShared {
    idle: Arc<IdleSet>,
    stopping: AtomicBool,
    accepting_done: AtomicBool,
    /// How many accepted connections the acceptor holds that the loop has not taken (at most
    /// [`ACCEPT_AHEAD`]).
    fresh: Mutex<usize>,
    taken: Condvar,
    address: Option<SocketAddr>,
    /// What a gatherer reads a request under.
    gather: GatherLimits,
    /// Requests being gathered now (at most [`MAX_GATHERERS`]).
    gatherers: AtomicUsize,
    /// The body bytes the gatherers hold (see [`MAX_GATHERED_BYTES`]).
    budget: GatheredBytes,
    /// Requests on their way to the loop: a connection being gathered (its head or body not yet whole) or woken from the idle set and being gathered.
    inbound: AtomicUsize,
}

/// A request on its way to the loop, counted in [`Doorway::inbound`] from the moment its gatherer starts until it is posted (or gone).
struct Inbound(Arc<DoorShared>);

impl Inbound {
    fn start(shared: &Arc<DoorShared>) -> Self {
        shared.inbound.fetch_add(1, Ordering::SeqCst);
        Self(Arc::clone(shared))
    }
}

impl Drop for Inbound {
    fn drop(&mut self) {
        self.0.inbound.fetch_sub(1, Ordering::SeqCst);
    }
}

/// One place among [`MAX_GATHERERS`], given back on drop on whichever thread drops it.
struct Gathering(Arc<DoorShared>);

impl Gathering {
    fn take(shared: &Arc<DoorShared>) -> Option<Self> {
        shared
            .gatherers
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |held| {
                (held < MAX_GATHERERS).then_some(held + 1)
            })
            .ok()
            .map(|_| Self(Arc::clone(shared)))
    }
}

impl Drop for Gathering {
    fn drop(&mut self) {
        self.0.gatherers.fetch_sub(1, Ordering::SeqCst);
    }
}

impl DoorShared {
    fn fresh(&self) -> MutexGuard<'_, usize> {
        match self.fresh.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

/// **The text server's door with keep-alive** (K2): an acceptor thread and the idle waiters post
/// connections to the one queue the loop takes them from. The loop reads, authenticates and serves
/// every request itself (R8); nothing here does.
#[derive(Debug)]
pub struct Doorway {
    shared: Arc<DoorShared>,
    arrivals: Receiver<Arrival>,
    post: Sender<Arrival>,
    acceptor: Option<JoinHandle<()>>,
    waiters: std::cell::RefCell<Vec<JoinHandle<()>>>,
    /// Bounds the acceptor's every `accept` while the doorway is open (security review of
    /// `896cdcc0`, L-b).
    _polled: crate::server::AcceptPoll,
    /// Whether the drop wakes the acceptor with a connection to its own listener (a control turns
    /// it off: the stop must not depend on it).
    wake: bool,
}

/// **How many accepted connections the acceptor holds ahead of the loop** (TF-P02-105). With one,
/// every connection of a burst went through a hand-off of its own (the loop takes it, the acceptor
/// wakes, accepts the next, posts it) and the loop, which reads again at once, found the queue
/// empty after every first request: a burst of simultaneous clients reached the loop one request a
/// round, so nothing could be answered together. The acceptor now runs ahead by this many, and the
/// kernel's listen queue holds a larger burst until the loop takes some. The bound is what keeps
/// the unread connections (a file descriptor each, nothing read from them) finite; it is twice
/// the 32 clients the encoder series measures, and a round's reading is bounded by the model's
/// holding room all the same.
const ACCEPT_AHEAD: usize = 64;

/// A waiter blocks in one `peek`; it needs little stack.
const WAITER_STACK: usize = 64 << 10;

/// How long the acceptor waits for a free gatherer before it answers `503`.
const GATHER_PATIENCE: Duration = Duration::from_millis(300);

/// How long the acceptor waits before it retries a failed `accept`.
const ACCEPT_RETRY: Duration = Duration::from_millis(50);

impl Doorway {
    /// **Opens the doorway over `server`'s listener** under `limits`: the listener is put back to
    /// blocking (the acceptor waits in `accept`) and the acceptor starts.
    ///
    /// # Errors
    /// The listener cannot be duplicated, set to blocking, or the acceptor not started.
    pub fn open(server: &HttpServer, limits: KeepAliveLimits) -> ServingResult<Self> {
        Self::open_under(
            server,
            limits,
            Duration::from_secs(HEAD_SECONDS),
            MAX_GATHERED_BYTES,
        )
    }

    /// [`Self::open`] with a head deadline of `head` and a body budget of `budget` bytes (the
    /// tests' mutant lengthens the one and shrinks the other).
    pub(crate) fn open_under(
        server: &HttpServer,
        limits: KeepAliveLimits,
        head: Duration,
        budget: u64,
    ) -> ServingResult<Self> {
        let failed = |at: &'static str| {
            move |error: std::io::Error| ServingRefusal::Transport {
                at,
                kind: error.kind(),
            }
        };
        let listener: TcpListener = server
            .listener
            .try_clone()
            .map_err(failed("the doorway's listener"))?;
        listener
            .set_nonblocking(false)
            .map_err(failed("the listener's blocking mode"))?;
        let polled = crate::server::AcceptPoll::over(&listener)?;
        let shared = Arc::new(DoorShared {
            idle: IdleSet::new(limits),
            stopping: AtomicBool::new(false),
            accepting_done: AtomicBool::new(false),
            fresh: Mutex::new(0),
            taken: Condvar::new(),
            address: server.address().ok(),
            gather: GatherLimits::of(server, head),
            gatherers: AtomicUsize::new(0),
            budget: GatheredBytes::new(budget),
            inbound: AtomicUsize::new(0),
        });
        let (post, arrivals) = channel();
        let acceptor = {
            let shared = Arc::clone(&shared);
            let post = post.clone();
            std::thread::Builder::new()
                .name("tenta-acceptor".to_owned())
                .spawn(move || accept_loop(&listener, &shared, &post))
                .map_err(failed("the acceptor thread"))?
        };
        Ok(Self {
            shared,
            arrivals,
            post,
            acceptor: Some(acceptor),
            waiters: std::cell::RefCell::new(Vec::new()),
            _polled: polled,
            wake: true,
        })
    }

    /// The body bytes gatherers hold now.
    #[cfg(test)]
    pub(crate) fn gathered_bytes(&self) -> u64 {
        self.shared.budget.held()
    }

    /// The bounds this doorway keeps.
    #[must_use]
    pub fn limits(&self) -> KeepAliveLimits {
        self.shared.idle.limits()
    }

    /// **The next connection to read**: waits for one when `block`, answers `None` at once
    /// otherwise. A kept connection evicted after it was posted is skipped (its socket is shut).
    #[must_use]
    pub fn next(&self, block: bool) -> Option<Arrival> {
        loop {
            let arrival = if block {
                self.arrivals.recv().ok()?
            } else {
                match self.arrivals.try_recv() {
                    Ok(arrival) => arrival,
                    Err(TryRecvError::Empty | TryRecvError::Disconnected) => return None,
                }
            };
            if let Some(taken) = self.taken_by_loop(arrival) {
                return Some(taken);
            }
        }
    }

    /// **The next connection, waiting at most `wait`** (ADR-0069 step 3's host row 3.7): `None` once `wait` passes with
    /// nothing arrived. The serve loop's idle wait while a move is in flight, so the move is collected while nobody
    /// connects; [`Self::next`] with `block` otherwise.
    #[must_use]
    pub fn next_within(&self, wait: Duration) -> Option<Arrival> {
        let deadline = Instant::now() + wait;
        loop {
            let left = deadline.checked_duration_since(Instant::now())?;
            match self.arrivals.recv_timeout(left) {
                Ok(arrival) => {
                    if let Some(taken) = self.taken_by_loop(arrival) {
                        return Some(taken);
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => return None,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return None,
            }
        }
    }

    /// **How many requests are on their way to the loop**: connections whose head or body is being read by a gatherer. The loop asks it before it starts a pass with the one request it
    /// has, to hold the pass a moment for the others of a burst.
    #[must_use]
    pub fn inbound(&self) -> usize {
        self.shared.inbound.load(Ordering::SeqCst)
    }

    /// **The next connection, waiting no later than `deadline` and only while a request is on its way** ([`Self::inbound`]): `None` when nothing is on its way or the deadline passes.
    /// The loop's hold for the rest of a burst: with nothing in progress it returns at once, so a lone request is never delayed.
    #[must_use]
    pub fn next_until(&self, deadline: Instant) -> Option<Arrival> {
        loop {
            let inbound = self.inbound();
            if let Some(arrival) = self.next(false) {
                return Some(arrival);
            }
            let left = deadline.checked_duration_since(Instant::now())?;
            if inbound == 0 || left.is_zero() {
                return None;
            }
            match self
                .arrivals
                .recv_timeout(left.min(Duration::from_micros(200)))
            {
                Ok(arrival) => {
                    if let Some(taken) = self.taken_by_loop(arrival) {
                        return Some(taken);
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return None,
            }
        }
    }

    /// An arrival the loop takes: the fresh count and the idle place settled; `None` for a kept connection evicted after it was posted (its socket is shut).
    fn taken_by_loop(&self, arrival: Arrival) -> Option<Arrival> {
        if arrival.fresh {
            let mut fresh = self.shared.fresh();
            *fresh = fresh.saturating_sub(1);
            drop(fresh);
            self.shared.taken.notify_all();
        }
        let Arrival {
            stream,
            place,
            connection,
            fresh,
        } = arrival;
        // The connection is the loop's from here: its idle place goes back.
        if let Some(place) = place {
            if !place.present() {
                return None;
            }
            drop(place);
        }
        Some(Arrival {
            stream,
            place: None,
            connection,
            fresh,
        })
    }

    /// **Keeps `stream` for its next request** under `tenant` (K2, K4): a waiter thread holds its
    /// idle place and posts it when the next request's first byte arrives — at once when bytes of
    /// it are already carried. A connection the set will not take (closed, caps of ready places) is
    /// closed here.
    pub fn park(&self, stream: TcpStream, mut connection: KeptConnection, tenant: u64) {
        connection.served = connection.served.saturating_add(1);
        connection.persistent = false;
        connection.kept = true;
        let Some(place) = self.shared.idle.park(tenant, &stream) else {
            let _shut = stream.shutdown(Shutdown::Both);
            return;
        };
        let post = self.post.clone();
        let shared = Arc::clone(&self.shared);
        let mut waiters = self.waiters.borrow_mut();
        waiters.retain(|waiter| !waiter.is_finished());
        let spawned = std::thread::Builder::new()
            .name("tenta-idle".to_owned())
            .stack_size(WAITER_STACK)
            .spawn(move || {
                let mut stream = stream;
                let mut connection = connection;
                // Bytes of the next request already read (a pipelining client) need no wait; any
                // other kept connection waits for the first byte of its next request. Either way
                // the request is then read whole, under the head deadline, before the loop sees it.
                if !connection.pipelined() && place.wait(&stream) != Wake::Ready {
                    let _shut = stream.shutdown(Shutdown::Both);
                    return;
                }
                let _inbound = Inbound::start(&shared);
                // The place is marked ready before the request is read, so the idle set never
                // evicts a connection whose request is arriving (it did, while the loop read it).
                if !place.mark_ready() {
                    let _shut = stream.shutdown(Shutdown::Both);
                    return;
                }
                let carry = std::mem::take(&mut connection.carry);
                let Some((carry, held)) =
                    gather(&mut stream, carry, &shared.gather, &shared.budget)
                else {
                    return;
                };
                connection.carry = carry;
                connection.held = held;
                let _posted = post.send(Arrival {
                    stream,
                    place: Some(place),
                    connection,
                    fresh: false,
                });
            });
        // A waiter that cannot start leaves the connection to its drop, which closes it.
        if let Ok(waiter) = spawned {
            waiters.push(waiter);
        }
    }
}

/// The acceptor: one accepted connection at a time is handed to the loop; the next is accepted
/// only once the loop took it, so the kernel backlog holds the rest as before.
fn accept_loop(listener: &TcpListener, shared: &Arc<DoorShared>, post: &Sender<Arrival>) {
    loop {
        {
            let mut fresh = shared.fresh();
            while *fresh >= ACCEPT_AHEAD && !shared.stopping.load(Ordering::SeqCst) {
                fresh = match shared.taken.wait(fresh) {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
            }
        }
        if shared.stopping.load(Ordering::SeqCst) {
            break;
        }
        let stream = match listener.accept() {
            Ok((stream, _peer)) => stream,
            // Nothing within `ACCEPT_POLL`: look at the stop again.
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                continue;
            }
            Err(_) => {
                if shared.stopping.load(Ordering::SeqCst) {
                    break;
                }
                std::thread::sleep(ACCEPT_RETRY);
                continue;
            }
        };
        if shared.stopping.load(Ordering::SeqCst) {
            break;
        }
        // The request is read on a thread of its own, under the head deadline, and posted once its
        // bytes are all here: the loop never waits on a client's socket. With every place taken
        // the connection is answered `503` and closed, never held.
        // A burst past the places waits briefly for one (a connection pool opening 128 at once
        // is not an attack: each sends its head within milliseconds); only a place still taken
        // after `GATHER_PATIENCE` is refused.
        let patience = Instant::now();
        let mut place = Gathering::take(shared);
        while place.is_none()
            && patience.elapsed() < GATHER_PATIENCE
            && !shared.stopping.load(Ordering::SeqCst)
        {
            std::thread::sleep(Duration::from_millis(5));
            place = Gathering::take(shared);
        }
        let Some(place) = place else {
            crate::receive::refuse_at_capacity(
                stream,
                &ServingRefusal::ReceiveCapacity {
                    what: "every request reader",
                },
            );
            continue;
        };
        let inbound = Inbound::start(shared);
        let (shared, post) = (Arc::clone(shared), post.clone());
        let _started = std::thread::Builder::new()
            .name("tenta-gather".to_owned())
            .stack_size(WAITER_STACK)
            .spawn(move || {
                let _inbound = inbound;
                let mut stream = stream;
                let Some((carry, held)) =
                    gather(&mut stream, Vec::new(), &shared.gather, &shared.budget)
                else {
                    return;
                };
                drop(place);
                {
                    let mut fresh = shared.fresh();
                    *fresh = fresh.saturating_add(1);
                }
                let _posted = post.send(Arrival {
                    stream,
                    place: None,
                    connection: KeptConnection {
                        kept: true,
                        carry,
                        held,
                        ..KeptConnection::default()
                    },
                    fresh: true,
                });
            });
    }
    shared.accepting_done.store(true, Ordering::SeqCst);
}

impl Drop for Doorway {
    /// Closes every idle connection, stops the acceptor and joins every thread (K8).
    fn drop(&mut self) {
        // Set under the lock the acceptor tests it under, so its wait cannot miss the
        // notification (critic review of `e0f2a4de`, L1).
        {
            let _fresh = self.shared.fresh();
            self.shared.stopping.store(true, Ordering::SeqCst);
        }
        self.shared.taken.notify_all();
        self.shared.idle.close_all();
        if let Some(address) = self
            .shared
            .address
            .filter(|_| self.wake && !self.shared.accepting_done.load(Ordering::SeqCst))
        {
            let _woken = TcpStream::connect_timeout(&address, Duration::from_millis(200));
        }
        if let Some(acceptor) = self.acceptor.take() {
            let _joined = acceptor.join();
        }
        for waiter in self.waiters.borrow_mut().drain(..) {
            let _joined = waiter.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{IdleSet, KeepAliveLimits, Wake};
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::time::{Duration, Instant};

    fn pair(listener: &TcpListener) -> (TcpStream, TcpStream) {
        let client = TcpStream::connect(listener.local_addr().expect("address")).expect("connect");
        let (server, _) = listener.accept().expect("accept");
        (client, server)
    }

    fn limits(global: usize, per_tenant: usize) -> KeepAliveLimits {
        KeepAliveLimits {
            idle: Duration::from_millis(300),
            idle_connections: global,
            idle_per_tenant: per_tenant,
            requests_per_connection: 3,
        }
    }

    fn closed(client: &mut TcpStream) -> bool {
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("timeout");
        let mut byte = [0_u8; 1];
        matches!(client.read(&mut byte), Ok(0) | Err(_))
    }

    /// **The global cap evicts the oldest idle connection; the per-tenant cap the tenant's oldest**
    /// (K4). Mutations: evict the newest, or count the tenant cap over every tenant: the wrong
    /// socket is shut.
    #[test]
    fn caps_evict_the_oldest_idle_connection_of_the_tenant_then_the_server() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bound");
        let set = IdleSet::new(limits(3, 2));
        let mut pairs: Vec<_> = (0..5).map(|_| pair(&listener)).collect();
        let a0 = set.park(1, &pairs[0].1).expect("a0");
        let b0 = set.park(2, &pairs[1].1).expect("b0");
        let a1 = set.park(1, &pairs[2].1).expect("a1");
        assert_eq!(set.counts(1), (3, 2));
        // A third of tenant 1: its oldest (a0) goes, not b0.
        let a2 = set.park(1, &pairs[3].1).expect("a2");
        assert!(closed(&mut pairs[0].0), "a0 evicted");
        assert_eq!(a0.wait(&pairs[0].1), Wake::Evicted);
        assert_eq!(set.counts(1), (3, 2));
        assert_eq!(set.counts(2), (3, 1));
        // A third tenant at the global cap: the server's oldest (b0) goes.
        let c0 = set.park(3, &pairs[4].1).expect("c0");
        assert!(closed(&mut pairs[1].0), "b0 evicted");
        assert_eq!(b0.wait(&pairs[1].1), Wake::Evicted);
        assert_eq!(set.counts(3), (3, 1));
        // a1 is still parked: a byte from its client wakes it.
        pairs[2].0.write_all(b"P").expect("a byte");
        assert_eq!(a1.wait(&pairs[2].1), Wake::Ready);
        drop((a1, a2, c0));
        assert_eq!(set.counts(1), (0, 0), "dropped places go back");
    }

    /// **A ready place is never evicted; with every place ready the newcomer is refused.**
    #[test]
    fn ready_places_are_not_evicted() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bound");
        let set = IdleSet::new(limits(1, 1));
        let (_c0, s0) = pair(&listener);
        let (_c1, s1) = pair(&listener);
        let first = set.park(7, &s0).expect("parked");
        assert!(first.mark_ready());
        assert!(set.park(7, &s1).is_none(), "every place is ready");
        drop(first);
        assert!(set.park(7, &s1).is_some(), "a place is free again");
    }

    /// **An idle connection times out, and a client close is seen as a close.**
    #[test]
    fn a_wait_ends_at_the_timeout_or_the_close() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bound");
        let set = IdleSet::new(limits(4, 4));
        let (_client, server) = pair(&listener);
        let place = set.park(1, &server).expect("parked");
        let started = Instant::now();
        assert_eq!(place.wait(&server), Wake::TimedOut);
        let waited = started.elapsed();
        assert!(
            waited >= Duration::from_millis(290) && waited < Duration::from_secs(2),
            "{waited:?}"
        );
        let (client, server) = pair(&listener);
        let place = set.park(1, &server).expect("parked");
        drop(client);
        assert_eq!(place.wait(&server), Wake::Closed);
    }

    /// **Closing the set evicts everything and admits nothing** (K8).
    #[test]
    fn close_all_shuts_every_idle_connection() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bound");
        let set = IdleSet::new(limits(4, 4));
        let (mut client, server) = pair(&listener);
        let place = set.park(1, &server).expect("parked");
        set.close_all();
        assert!(closed(&mut client));
        assert_eq!(place.wait(&server), Wake::Evicted);
        assert!(set.park(1, &server).is_none());
    }

    /// **A doorway closes without the wake that connects to its own listener** (security review
    /// of `896cdcc0`, L-b): its acceptor waits in `accept` with nothing arriving and the wake
    /// switched off; the drop still ends within about one `ACCEPT_POLL`, and the listener waits
    /// without bound again afterwards. Mutation: no accept bound — the drop hangs (the control's
    /// own watchdog fails it after 5 s).
    // Linux only: the bound is `SO_RCVTIMEO` on a duplicate of the listener, which `accept` honours
    // on Linux and ignores on macOS; there the stop relies on the wake alone (`AcceptPoll`).
    #[cfg(target_os = "linux")]
    #[test]
    fn a_doorway_closes_without_its_wake() {
        let server =
            crate::server::HttpServer::bound("127.0.0.1:0", crate::http::HttpLimits::strict())
                .expect("bound");
        let mut doorway =
            super::Doorway::open(&server, KeepAliveLimits::production()).expect("open");
        doorway.wake = false;
        std::thread::sleep(Duration::from_millis(250));
        let (done, finished) = std::sync::mpsc::channel();
        let started = Instant::now();
        std::thread::spawn(move || {
            drop(doorway);
            let _ = done.send(());
        });
        finished
            .recv_timeout(Duration::from_secs(5))
            .expect("the doorway closed without its wake");
        let took = started.elapsed();
        assert!(took < Duration::from_secs(1), "{took:?}");
        // The listener waits without bound again: a connection made after 300 ms is accepted.
        let address = server.address().expect("address");
        let late = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            TcpStream::connect(address).expect("connected")
        });
        assert!(server.listener.accept().is_ok(), "no bound left on accept");
        drop(late.join());
    }

    /// **A timed wait for the next connection ends when its time passes, and takes one that arrives** (ADR-0069 step 3's
    /// host row 3.7: the serve loop's idle wait while a move is in flight): with nothing connecting it answers `None`
    /// after about its wait and not long after; a connection made meanwhile is answered.
    ///
    /// **Mutation (run).** Block in `recv` instead: the first wait never ends (the control's watchdog fails it).
    #[test]
    fn a_timed_wait_for_the_next_connection_ends_on_time_or_takes_one() {
        let server =
            crate::server::HttpServer::bound("127.0.0.1:0", crate::http::HttpLimits::strict())
                .expect("bound");
        let doorway = super::Doorway::open(&server, KeepAliveLimits::production()).expect("open");
        let started = Instant::now();
        assert!(doorway.next_within(Duration::from_millis(20)).is_none());
        let took = started.elapsed();
        assert!(
            took >= Duration::from_millis(20) && took < Duration::from_secs(2),
            "{took:?}"
        );
        let address = server.address().expect("address");
        let client = std::thread::spawn(move || {
            let mut stream = TcpStream::connect(address).expect("connected");
            std::io::Write::write_all(&mut stream, b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n")
                .expect("written");
            std::thread::sleep(Duration::from_millis(500));
        });
        let mut arrived = None;
        for _ in 0..200 {
            arrived = doorway.next_within(Duration::from_millis(10));
            if arrived.is_some() {
                break;
            }
        }
        assert!(
            arrived.is_some(),
            "a connection made during the waits was not taken"
        );
        drop(client.join());
    }

    /// The request bound (K6) and the one-tenant rule (K4).
    #[test]
    fn the_request_bound_and_the_one_tenant_caps() {
        let limits = KeepAliveLimits::production();
        assert!(limits.carries_another(998));
        assert!(!limits.carries_another(999), "the 1,000th request closes");
        assert_eq!(KeepAliveLimits::for_tenants(1).idle_per_tenant, 32);
        assert_eq!(KeepAliveLimits::for_tenants(2), limits);
        assert_eq!(limits.idle, Duration::from_secs(5));
    }
}
