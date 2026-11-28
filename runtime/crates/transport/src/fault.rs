// =============================================================================
// File: fault.rs
// Description: A relay that sits between two real sockets and does to frames what a network does:
//              drops them, delays them, duplicates them, and lets them overtake one another.
// Example: let relay = FrameRelay::start(upstream, profile)?;
// =============================================================================

use crate::error::{TransportError, TransportErrorKind, TransportResult};
use crate::frame::{FrameField, FrameKind, HEADER_BYTES};
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// What the relay does to the frames going through it.
///
/// The probabilities are per mille and the decisions come from a seeded generator, so a run is
/// replayable from `seed` alone. Every field is a number the report records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultProfile {
    pub seed: u64,
    /// Frames discarded outright, per mille.
    pub drop_per_mille: u16,
    /// Frames written twice, per mille.
    pub duplicate_per_mille: u16,
    /// Frames held back and released after later ones, per mille.
    pub reorder_per_mille: u16,
    /// How long **every** data frame waits before it is written, in milliseconds. Real sleeping,
    /// not a simulated clock: the receiver's read timeout has to be the thing that copes with it.
    ///
    /// **This is latency, not reordering, and the distinction is deliberate.** The relay is one
    /// thread reading frames in the order they arrive, so a delay applied uniformly to every frame
    /// cannot change the order they are written in — no value of `delay_ms` could. Reordering is
    /// what `reorder_per_mille` and `hold_capacity` are for: they hold a frame back until later
    /// ones have gone past it, which is the only mechanism here that can produce an out-of-order
    /// arrival. What a delay decides is whether the gap between consecutive frames stays inside
    /// the receiver's read timeout, and that is what `FaultLog::frames_delayed` and
    /// `FaultLog::delay_applied_us` are counted for.
    pub delay_ms: u64,
    /// How many frames may be held back at once. Bounded, like everything else here.
    pub hold_capacity: usize,
}

impl FaultProfile {
    /// A profile that changes nothing. The control for every failure-injection run.
    #[must_use]
    pub const fn faultless(seed: u64) -> Self {
        Self {
            seed,
            drop_per_mille: 0,
            duplicate_per_mille: 0,
            reorder_per_mille: 0,
            delay_ms: 0,
            hold_capacity: 0,
        }
    }

    /// Checks the profile. A per-mille above 1000 is a mistake, not a certainty, and a reorder
    /// probability with no capacity to hold anything cannot reorder.
    pub fn validate(&self) -> TransportResult<()> {
        for value in [
            self.drop_per_mille,
            self.duplicate_per_mille,
            self.reorder_per_mille,
        ] {
            if value > 1_000 {
                return Err(TransportError::new(TransportErrorKind::QueueFull {
                    capacity: 1_000,
                    occupancy: value as usize,
                }));
            }
        }
        if self.reorder_per_mille > 0 && self.hold_capacity == 0 {
            return Err(TransportError::new(
                TransportErrorKind::ReorderWindowExceeded { window: 0, gap: 0 },
            ));
        }
        Ok(())
    }
}

/// What the relay actually did. Recorded rather than assumed: a profile asking for ten per cent
/// drops on a nine-frame transfer may drop none, and a report that printed the *intent* would be a
/// number nobody measured.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaultLog {
    pub frames_seen: u64,
    pub frames_dropped: u64,
    pub frames_duplicated: u64,
    pub frames_reordered: u64,
    pub frames_forwarded: u64,
    /// Frames the relay committed to sleeping on before writing.
    ///
    /// Added 2026-08-22. Until then the delay mode was the one fault with no counter at all: it
    /// slept and recorded nothing, so its test's only "the injection happened" guard was
    /// `frames_forwarded > 0`, which a faultless run satisfies too. A count of the sleeps is the
    /// only number that separates a delayed run from a control.
    pub frames_delayed: u64,
    /// How long those sleeps actually took, in microseconds — **measured**, not `delay_ms` times
    /// the count. Added after each sleep returns, so at a teardown that interrupts one it can lag
    /// `frames_delayed` by a single frame. A relay that asked for a delay and did not take one is exactly the failure this
    /// number exists to expose, and asking it to report its own intent would hide it.
    pub delay_applied_us: u64,
}

#[derive(Debug, Default)]
struct FaultCounters {
    seen: AtomicU64,
    dropped: AtomicU64,
    duplicated: AtomicU64,
    reordered: AtomicU64,
    forwarded: AtomicU64,
    delayed: AtomicU64,
    delay_applied_us: AtomicU64,
}

impl FaultCounters {
    fn snapshot(&self) -> FaultLog {
        FaultLog {
            frames_seen: self.seen.load(Ordering::Relaxed),
            frames_dropped: self.dropped.load(Ordering::Relaxed),
            frames_duplicated: self.duplicated.load(Ordering::Relaxed),
            frames_reordered: self.reordered.load(Ordering::Relaxed),
            frames_forwarded: self.forwarded.load(Ordering::Relaxed),
            frames_delayed: self.delayed.load(Ordering::Relaxed),
            delay_applied_us: self.delay_applied_us.load(Ordering::Relaxed),
        }
    }
}

/// xorshift64*, so a seed reproduces a run exactly. The algorithm itself is in [`crate::rng`],
/// written once for this crate rather than copied into both users of it.
#[derive(Debug)]
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(crate::rng::nonzero_seed(seed))
    }

    fn next_u64(&mut self) -> u64 {
        crate::rng::xorshift64star(&mut self.0)
    }

    /// True with probability `per_mille`/1000.
    fn chance(&mut self, per_mille: u16) -> bool {
        if per_mille == 0 {
            return false;
        }
        (self.next_u64() % 1_000) < u64::from(per_mille)
    }
}

/// Reads one whole frame as bytes, without interpreting it beyond the two header fields the relay
/// needs: the kind, and the payload length.
///
/// Both are read through [`FrameField::offset`], the same table the real parser uses. The relay has
/// no offsets of its own — if the layout changed and the relay had remembered one, this is exactly
/// the pair that would drift.
fn read_raw_frame(stream: &mut TcpStream) -> std::io::Result<Option<(Option<FrameKind>, Vec<u8>)>> {
    let mut header = [0_u8; HEADER_BYTES];
    match stream.read_exact(&mut header) {
        Ok(()) => {}
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::UnexpectedEof | std::io::ErrorKind::ConnectionReset
            ) =>
        {
            return Ok(None);
        }
        Err(error) => return Err(error),
    }

    let kind_at = FrameField::Kind.offset();
    let length_at = FrameField::PayloadLength.offset();
    let mut kind_bytes = [0_u8; 2];
    let mut length_bytes = [0_u8; 4];
    let Some(slice) = header.get(kind_at..kind_at + 2) else {
        return Err(std::io::Error::other(
            "frame header shorter than its own table",
        ));
    };
    kind_bytes.copy_from_slice(slice);
    let Some(slice) = header.get(length_at..length_at + 4) else {
        return Err(std::io::Error::other(
            "frame header shorter than its own table",
        ));
    };
    length_bytes.copy_from_slice(slice);

    let length = u32::from_be_bytes(length_bytes) as usize;
    // The relay is a hostile-ish middlebox but not an unbounded one: it refuses to allocate on a
    // length it did not sanity-check, exactly like the real reader.
    if length as u64 > crate::frame::MAX_FRAME_PAYLOAD_BYTES {
        return Err(std::io::Error::other(
            "relayed frame declares an impossible length",
        ));
    }
    let mut frame = Vec::with_capacity(HEADER_BYTES + length);
    frame.extend_from_slice(&header);
    let mut payload = vec![0_u8; length];
    stream.read_exact(&mut payload)?;
    frame.extend_from_slice(&payload);

    // An unknown kind is not the relay's business to refuse; it forwards the bytes and lets the
    // real parser answer. What it must not do is *guess*, so an unrecognised code stays `None`
    // rather than being reported as some kind the relay would then act on.
    let kind = FrameKind::from_code(u16::from_be_bytes(kind_bytes)).ok();
    Ok(Some((kind, frame)))
}

/// A fault-injecting relay between a client and a real listener.
///
/// It is not a mock. Both sides are real TCP sockets, the bytes are the real protocol's bytes, and
/// the faults happen to whole frames on the wire. **Handshake frames are forwarded untouched**: a
/// relay that dropped a `Hello` would test connection setup, not delivery semantics, and that
/// limitation is stated rather than left to be discovered.
///
/// **The relay is serial in the client-to-server direction.** One thread reads a frame, decides
/// what to do to it, and writes it. That is what makes `delay_ms` a latency knob and not a
/// reordering one — see [`FaultProfile::delay_ms`] — and it is why `hold_capacity` exists at all.
#[derive(Debug)]
pub struct FrameRelay {
    address: SocketAddr,
    counters: Arc<FaultCounters>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl FrameRelay {
    /// Starts the relay. It accepts one connection, dials `upstream`, and pumps both directions
    /// until either end closes.
    pub fn start(upstream: SocketAddr, profile: FaultProfile) -> TransportResult<Arc<Self>> {
        profile.validate()?;
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let address = listener.local_addr()?;
        let relay = Arc::new(Self {
            address,
            counters: Arc::new(FaultCounters::default()),
            workers: Mutex::new(Vec::new()),
        });
        let counters = Arc::clone(&relay.counters);
        let handle = thread::spawn(move || {
            let Ok((downstream, _)) = listener.accept() else {
                return;
            };
            let Ok(up) = TcpStream::connect(upstream) else {
                return;
            };
            if downstream.set_nodelay(true).is_err() || up.set_nodelay(true).is_err() {
                return;
            }
            let Ok(down_read) = downstream.try_clone() else {
                return;
            };
            let Ok(up_write) = up.try_clone() else {
                return;
            };

            // Client to server: the direction the faults act on.
            let forward = thread::spawn(move || {
                pump_with_faults(down_read, up_write, profile, &counters);
            });
            // Server to client: untouched, so an acknowledgement is never the thing that failed.
            let back = thread::spawn(move || {
                pump_plain(up, downstream);
            });
            // A worker that panicked has nothing to report to from here; the relay's counters are
            // what the test reads, and they are `Arc`-shared rather than returned.
            drop(forward.join());
            drop(back.join());
        });
        relay
            .workers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(handle);
        Ok(relay)
    }

    /// Where a client should connect to reach the relay.
    #[must_use]
    pub const fn address(&self) -> SocketAddr {
        self.address
    }

    /// What the relay actually did.
    #[must_use]
    pub fn log(&self) -> FaultLog {
        self.counters.snapshot()
    }
}

fn pump_with_faults(
    mut source: TcpStream,
    mut sink: TcpStream,
    profile: FaultProfile,
    counters: &Arc<FaultCounters>,
) {
    let mut rng = Rng::new(profile.seed);
    let mut held: Vec<Vec<u8>> = Vec::new();
    let mut handshake_done = false;

    while let Ok(Some((kind, bytes))) = read_raw_frame(&mut source) {
        counters.seen.fetch_add(1, Ordering::Relaxed);

        // Handshake frames pass straight through, in order and exactly once.
        if !handshake_done || kind != Some(FrameKind::Data) {
            if kind == Some(FrameKind::Ack) {
                handshake_done = true;
            }
            if sink.write_all(&bytes).is_err() {
                break;
            }
            counters.forwarded.fetch_add(1, Ordering::Relaxed);
            continue;
        }

        if rng.chance(profile.drop_per_mille) {
            counters.dropped.fetch_add(1, Ordering::Relaxed);
            continue;
        }

        if held.len() < profile.hold_capacity && rng.chance(profile.reorder_per_mille) {
            held.push(bytes);
            counters.reordered.fetch_add(1, Ordering::Relaxed);
            continue;
        }

        if profile.delay_ms > 0 {
            // The count goes up **before** the sleep and the microseconds after it. That is not
            // tidiness: a run whose receiver gives up on the delay tears its sockets down while
            // this thread is still inside `sleep`, and a counter incremented afterwards would
            // report zero for the very frame the delay was applied to. So `frames_delayed` counts
            // frames the relay committed to delaying, `delay_applied_us` counts time it finished
            // waiting, and at a teardown the two may differ by the one frame in flight.
            counters.delayed.fetch_add(1, Ordering::Relaxed);
            // Measured around the sleep, so the number the test reads is elapsed time and not the
            // profile's request repeated back to it.
            let started = Instant::now();
            thread::sleep(Duration::from_millis(profile.delay_ms));
            // Saturating rather than refusing: `as_micros` is a `u128`, and a sleep longer
            // than 584 000 years is not a case this relay needs an error path for.
            let waited = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            counters
                .delay_applied_us
                .fetch_add(waited, Ordering::Relaxed);
        }
        if sink.write_all(&bytes).is_err() {
            break;
        }
        counters.forwarded.fetch_add(1, Ordering::Relaxed);

        if rng.chance(profile.duplicate_per_mille) {
            if sink.write_all(&bytes).is_err() {
                break;
            }
            counters.duplicated.fetch_add(1, Ordering::Relaxed);
        }

        // Release a held frame, so it arrives after frames that were sent later than it was.
        if let Some(late) = held.pop() {
            if sink.write_all(&late).is_err() {
                break;
            }
            counters.forwarded.fetch_add(1, Ordering::Relaxed);
        }
    }

    // Anything still held is released at the end, still out of order.
    for late in held.drain(..) {
        if sink.write_all(&late).is_err() {
            break;
        }
        counters.forwarded.fetch_add(1, Ordering::Relaxed);
    }
    // Teardown: the peer may already be gone, and there is nobody left to report to.
    drop(sink.flush());
    drop(sink.shutdown(Shutdown::Write));
}

fn pump_plain(mut source: TcpStream, mut sink: TcpStream) {
    let mut buffer = [0_u8; 8_192];
    loop {
        match source.read(&mut buffer) {
            Ok(0) | Err(_) => break,
            Ok(read) => {
                let Some(slice) = buffer.get(..read) else {
                    break;
                };
                if sink.write_all(slice).is_err() {
                    break;
                }
            }
        }
    }
    drop(sink.flush());
    drop(sink.shutdown(Shutdown::Write));
}
