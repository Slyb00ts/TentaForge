// =============================================================================
// File: failure_injection.rs
// Description: Frames dropped, delayed, duplicated and reordered on a real socket by a real relay,
//              and the delivery contract asserted after each run.
// =============================================================================
//
// The relay is not a mock. It binds its own loopback port, dials the listener, and does what a
// network does to whole frames of the real protocol. What it may not do is touch the handshake:
// dropping a `Hello` would be a test about connection setup, not about delivery, and that boundary
// is stated in `fault.rs` rather than left to be discovered.

mod common;

use common::{SECRET, contract, node, ticket};
use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tenta_core_types::{SecurityContextId, TenantId};
use tenta_transport::auth::{PeerCredential, SeededChallenges};
use tenta_transport::fault::{FaultLog, FaultProfile, FrameRelay};
use tenta_transport::frame::TransferIdentity;
use tenta_transport::plane::{ControlEpoch, FencingToken};
use tenta_transport::portable::{PortableConfig, PortableConnection, PortableListener};
use tenta_transport::transfer::{AssemblerLimits, Idempotent, OutboundSend, SendRequest};
use tenta_transport::{TransportError, TransportErrorKind, TransportResult};

/// The base seed for every run in this file. Every derived seed is `BASE_SEED + run`, so a failure
/// names the exact seed that produced it and the run is replayable from this constant alone.
const BASE_SEED: u64 = 0x5EED_0000_0000_0025;

/// How many runs each failure mode gets. Recorded in the evidence beside the seed.
const RUNS: u64 = 8;

/// Transfers per run.
const TRANSFERS: u64 = 6;

/// Bytes per transfer. At a 64-byte block that is eight frames each, so there is something for the
/// relay to act on within one transfer as well as between transfers.
const PAYLOAD_BYTES: usize = 512;

fn served() -> TransferIdentity {
    TransferIdentity {
        tenant: TenantId::new(7).expect("nonzero"),
        security_context: SecurityContextId::new(70).expect("nonzero"),
    }
}

fn limits(reorder_window: usize) -> AssemblerLimits {
    AssemblerLimits::new(1 << 16, 256, reorder_window, 8, 64).expect("no zero anywhere")
}

/// The read timeout every mode but the latency one uses. Short, because a dropped frame is
/// *supposed* to end in a timeout and the suite should not spend a second and a half proving it
/// each time.
const READ_TIMEOUT_MS: u64 = 350;

/// The per-frame delay the sub-timeout latency run injects. Eight frames a transfer, so a transfer
/// takes at least `8 × DELAY_MS` to cross the relay — well inside `READ_TIMEOUT_MS`, which is the
/// point.
const DELAY_MS: u64 = 2;

/// Data frames per run: `TRANSFERS` transfers of `PAYLOAD_BYTES` at a 64-byte block.
const DATA_FRAMES: u64 = TRANSFERS * (PAYLOAD_BYTES as u64 / 64);

fn config(reorder_window: usize, read_timeout_ms: u64) -> PortableConfig {
    PortableConfig {
        identity: served(),
        credential: PeerCredential::new(SECRET.to_vec()).expect("nonempty"),
        limits: limits(reorder_window),
        block_bytes: 64,
        read_timeout_ms,
        pin_budget_bytes: 1 << 20,
    }
}

fn payload_of(transfer: u64) -> Vec<u8> {
    (0..PAYLOAD_BYTES)
        .map(|index| ((index as u64).wrapping_mul(31).wrapping_add(transfer * 7) % 251) as u8)
        .collect()
}

fn send(transfer: u64) -> OutboundSend {
    OutboundSend::Idempotent(
        SendRequest::<Idempotent>::new(
            ticket(served()),
            contract(),
            transfer,
            payload_of(transfer),
            5_000,
        )
        .expect("a valid send"),
    )
}

fn fencing() -> FencingToken {
    FencingToken::new(ControlEpoch::from_raw(2), node(1))
}

struct RunOutcome {
    delivered: Vec<(u64, Vec<u8>)>,
    refusals: Vec<TransportError>,
    log: FaultLog,
    exposed_bytes: u64,
    deliveries: u64,
    /// Wall clock from the first byte sent to the last transfer taken back. Real elapsed time, so
    /// an injected delay that never actually happened cannot hide behind a counter.
    elapsed: Duration,
}

/// One run: listener, relay, client, `TRANSFERS` transfers, then read until the receiver stops.
fn run(profile: FaultProfile, reorder_window: usize, read_timeout_ms: u64) -> RunOutcome {
    let listener =
        PortableListener::bind(("127.0.0.1", 0), config(reorder_window, read_timeout_ms))
            .expect("bind");
    let upstream: SocketAddr = listener.local_address().expect("assigned");
    let relay = FrameRelay::start(upstream, profile).expect("a valid profile");

    let server: JoinHandle<TransportResult<PortableConnection>> = thread::spawn(move || {
        let mut challenges = SeededChallenges::new(profile.seed ^ 0xA11C);
        listener.accept(&mut challenges)
    });

    let mut challenges = SeededChallenges::new(profile.seed ^ 0xB0B0);
    let mut client = PortableConnection::connect(
        relay.address(),
        &config(reorder_window, read_timeout_ms),
        &mut challenges,
    )
    .expect("the handshake is forwarded untouched");
    let mut server = server
        .join()
        .expect("no panic")
        .expect("the handshake completed");

    // The clock starts after the handshake, which the relay forwards untouched, so the elapsed
    // time it measures is delivery time and nothing else.
    let started = Instant::now();
    for transfer in 1..=TRANSFERS {
        client
            .send_transfer(&send(transfer), fencing())
            .expect("the bytes went out");
    }

    let mut delivered = Vec::new();
    let mut refusals = Vec::new();
    for _ in 0..TRANSFERS * 2 {
        match server.receive_transfer() {
            Ok(payload) => delivered.push((payload.transfer(), payload.bytes().to_vec())),
            Err(error) => {
                refusals.push(error);
                break;
            }
        }
        if delivered.len() as u64 == TRANSFERS {
            break;
        }
    }

    let elapsed = started.elapsed();

    RunOutcome {
        delivered,
        refusals,
        log: relay.log(),
        exposed_bytes: server.exposed_payload_bytes(),
        deliveries: server.deliveries(),
        elapsed,
    }
}

/// The contract every run has to satisfy, whatever the relay did.
///
/// **Exact or absent.** A delivered transfer is byte-identical to the one that was sent; a transfer
/// that did not arrive whole produces a named refusal and no bytes. Nothing in between: no prefix,
/// no merge, no second copy.
fn assert_delivery_contract(outcome: &RunOutcome, seed: u64) {
    // Printed so the evidence records what the relay *did*, not what the profile asked for. A run
    // that asked for drops and dropped nothing is a run that proved nothing, and the only way to
    // tell them apart is the counter.
    println!(
        "seed={seed:#018x} seen={} dropped={} duplicated={} reordered={} delayed={} \
         delay_us={} forwarded={} delivered={} refusals={} exposed_bytes={} elapsed_us={}",
        outcome.log.frames_seen,
        outcome.log.frames_dropped,
        outcome.log.frames_duplicated,
        outcome.log.frames_reordered,
        outcome.log.frames_delayed,
        outcome.log.delay_applied_us,
        outcome.log.frames_forwarded,
        outcome.delivered.len(),
        outcome.refusals.len(),
        outcome.exposed_bytes,
        outcome.elapsed.as_micros(),
    );
    let mut seen = BTreeSet::new();
    let mut exact_bytes = 0_u64;
    for (transfer, bytes) in &outcome.delivered {
        assert_eq!(
            bytes.as_slice(),
            payload_of(*transfer).as_slice(),
            "seed {seed:#x}: transfer {transfer} was delivered with different bytes than were sent"
        );
        assert!(
            seen.insert(*transfer),
            "seed {seed:#x}: transfer {transfer} was delivered twice"
        );
        exact_bytes += bytes.len() as u64;
    }
    assert_eq!(
        outcome.exposed_bytes, exact_bytes,
        "seed {seed:#x}: the receiver exposed bytes that were not part of a delivered transfer"
    );
    assert_eq!(
        outcome.deliveries,
        outcome.delivered.len() as u64,
        "seed {seed:#x}: the delivery counter and the deliveries disagree"
    );
    for refusal in &outcome.refusals {
        assert!(
            matches!(
                refusal.kind(),
                TransportErrorKind::PartialTransfer { .. }
                    | TransportErrorKind::TransferTimeout { .. }
                    | TransportErrorKind::TruncatedFrame { .. }
                    | TransportErrorKind::ConnectionLost
                    | TransportErrorKind::ReorderWindowExceeded { .. }
            ),
            "seed {seed:#x}: an unexpected refusal escaped the transport: {refusal:?}"
        );
    }
}

#[test]
fn dropped_frames_do_not_lose_transfer_semantics() {
    let mut runs_with_a_drop = 0_u64;
    let mut total_delivered = 0_usize;
    for run_index in 0..RUNS {
        let seed = BASE_SEED + run_index;
        let outcome = run(
            FaultProfile {
                seed,
                drop_per_mille: 120,
                ..FaultProfile::faultless(seed)
            },
            64,
            READ_TIMEOUT_MS,
        );
        assert_delivery_contract(&outcome, seed);
        if outcome.log.frames_dropped > 0 {
            runs_with_a_drop += 1;
            // A run that dropped a frame cannot have delivered every transfer.
            assert!(
                (outcome.delivered.len() as u64) < TRANSFERS,
                "seed {seed:#x}: {} frames were dropped and every transfer still arrived",
                outcome.log.frames_dropped
            );
            assert!(
                !outcome.refusals.is_empty(),
                "seed {seed:#x}: frames were dropped and the caller was told nothing"
            );
        }
        total_delivered += outcome.delivered.len();
    }
    assert!(
        runs_with_a_drop >= RUNS / 2,
        "only {runs_with_a_drop} of {RUNS} runs dropped anything; the injection did not happen"
    );
    // And the control: some transfers did get through, so the test is not passing by everything
    // failing.
    assert!(
        total_delivered > 0,
        "no transfer survived any run; the relay is not a network, it is a wall"
    );
}

/// The delay mode's injection guard, in one place so the control below can fail it.
///
/// **What a delay is and is not, decided 2026-08-22.** `delay_ms` is latency. It is applied to
/// every data frame by a relay that is one thread reading in order, so it cannot reorder anything
/// and no value of it ever could; reordering is `reorder_per_mille` plus `hold_capacity`, which
/// hold a frame back until later ones overtake it. So this guard asserts the three things a
/// latency injection can actually be held to:
///
/// 1. **every** data frame was slept on — a count, from the relay, not from the profile;
/// 2. the sleeps took at least the time they asked for — measured microseconds, not `delay_ms`
///    multiplied back out;
/// 3. the run itself took at least that long — so the latency reached the delivery path rather
///    than being absorbed by a buffer somewhere.
///
/// A faultless run fails (1) at zero. `a_faultless_run_cannot_pass_the_delay_guard` runs exactly
/// that and requires the panic, which is what makes the counter something other than decoration.
fn assert_delay_was_injected(outcome: &RunOutcome, seed: u64, delay_ms: u64) {
    assert_eq!(
        outcome.log.frames_delayed, DATA_FRAMES,
        "seed {seed:#x}: the delay was not injected — {} of {DATA_FRAMES} data frames were slept on",
        outcome.log.frames_delayed
    );
    let owed_us = DATA_FRAMES * delay_ms * 1_000;
    assert!(
        outcome.log.delay_applied_us >= owed_us,
        "seed {seed:#x}: the delay was not injected — {DATA_FRAMES} frames at {delay_ms} ms owe \
         {owed_us} us and the relay measured {}",
        outcome.log.delay_applied_us
    );
    assert!(
        outcome.elapsed >= Duration::from_micros(outcome.log.delay_applied_us),
        "seed {seed:#x}: the run took {} us but the relay claims it slept {} us inside it; the \
         delay did not reach the delivery path",
        outcome.elapsed.as_micros(),
        outcome.log.delay_applied_us
    );
}

#[test]
fn delayed_frames_do_not_reorder_delivery() {
    // Latency below the receiver's read timeout. Every transfer must arrive, whole, and in the
    // order it was sent — and the delay must be shown to have happened, which is the half this
    // test did not have until 2026-08-22.
    //
    // The order assertion is kept because the criterion names it, but it is **not** what makes
    // this test mean something and it is not a reordering proof: a uniform delay on a serial relay
    // preserves order by construction. `reordered_frames_are_restored_or_refused` is the test that
    // can see an out-of-order arrival. What is load-bearing here is `assert_delay_was_injected`
    // and the timeout half below.
    for run_index in 0..RUNS {
        let seed = BASE_SEED + 0x100 + run_index;
        let outcome = run(
            FaultProfile {
                seed,
                delay_ms: DELAY_MS,
                ..FaultProfile::faultless(seed)
            },
            64,
            READ_TIMEOUT_MS,
        );
        assert_delivery_contract(&outcome, seed);
        assert_delay_was_injected(&outcome, seed, DELAY_MS);
        assert_eq!(
            outcome.delivered.len() as u64,
            TRANSFERS,
            "seed {seed:#x}: delay alone lost a transfer"
        );
        let order: Vec<u64> = outcome.delivered.iter().map(|(id, _)| *id).collect();
        assert_eq!(
            order,
            (1..=TRANSFERS).collect::<Vec<_>>(),
            "seed {seed:#x}: delay changed the order transfers were delivered in"
        );
        assert_eq!(outcome.exposed_bytes, TRANSFERS * PAYLOAD_BYTES as u64);
    }
}

#[test]
#[should_panic(expected = "the delay was not injected")]
fn a_faultless_run_cannot_pass_the_delay_guard() {
    // The control for the guard, in the shape `tests/allocation.rs` already uses for its counting
    // allocator: a measurement is worth nothing until a run that did *not* inject is shown to fail
    // it. This run is a good one by every other measure — the relay forwards everything, all six
    // transfers arrive, in order, byte-exact — and it still cannot satisfy the delay guard.
    //
    // Before 2026-08-22 the delay test's only "the injection happened" guard was
    // `frames_forwarded > 0`, which a faultless run satisfies. This test would have **passed**
    // instead of panicking, and that is precisely the defect the panel found.
    let seed = BASE_SEED + 0x600;
    let outcome = run(FaultProfile::faultless(seed), 64, READ_TIMEOUT_MS);
    assert_delivery_contract(&outcome, seed);
    assert_eq!(outcome.delivered.len() as u64, TRANSFERS);
    assert!(outcome.log.frames_forwarded > 0, "the old guard, satisfied");
    assert_delay_was_injected(&outcome, seed, DELAY_MS);
}

#[test]
fn delay_beyond_the_read_timeout_is_refused_not_truncated() {
    // The other half of what a latency injection is for, and the one a zero-delay run cannot
    // reach: when the gap between consecutive frames exceeds the receiver's read timeout, the
    // transfer must end in a **named refusal** with no bytes exposed — never a prefix, never a
    // merge, never a transfer assembled out of what did arrive.
    //
    // `LATE_DELAY_MS` is three times `SHORT_TIMEOUT_MS`, so the first data frame is already past
    // the timeout when the receiver starts reading. The handshake is forwarded untouched and is
    // not affected.
    const SHORT_TIMEOUT_MS: u64 = 100;
    const LATE_DELAY_MS: u64 = 300;

    let mut runs_timed_out = 0_u64;
    for run_index in 0..RUNS {
        let seed = BASE_SEED + 0x700 + run_index;
        let outcome = run(
            FaultProfile {
                seed,
                delay_ms: LATE_DELAY_MS,
                ..FaultProfile::faultless(seed)
            },
            64,
            SHORT_TIMEOUT_MS,
        );
        assert_delivery_contract(&outcome, seed);
        assert!(
            outcome.log.frames_delayed > 0,
            "seed {seed:#x}: the delay was not injected at all"
        );
        assert!(
            outcome.elapsed >= Duration::from_millis(SHORT_TIMEOUT_MS),
            "seed {seed:#x}: the run finished in {} us, sooner than the {SHORT_TIMEOUT_MS} ms \
             timeout it is supposed to have hit",
            outcome.elapsed.as_micros()
        );
        assert!(
            (outcome.delivered.len() as u64) < TRANSFERS,
            "seed {seed:#x}: a {LATE_DELAY_MS} ms per-frame delay against a {SHORT_TIMEOUT_MS} ms \
             read timeout still delivered every transfer; the timeout is not being applied"
        );
        assert!(
            outcome
                .refusals
                .iter()
                .any(|error| matches!(error.kind(), TransportErrorKind::TransferTimeout { .. })),
            "seed {seed:#x}: the receiver waited past its own timeout and said nothing: {:?}",
            outcome.refusals
        );
        // Exact or absent: the timed-out transfers left no bytes behind. `assert_delivery_contract`
        // already ties `exposed_bytes` to the delivered list; this states the number.
        assert_eq!(
            outcome.exposed_bytes,
            outcome.delivered.len() as u64 * PAYLOAD_BYTES as u64,
            "seed {seed:#x}: a partially-arrived transfer exposed bytes"
        );
        runs_timed_out += 1;
    }
    assert_eq!(
        runs_timed_out, RUNS,
        "not every run reached the timeout branch"
    );
}

#[test]
fn duplicate_frames_are_deduplicated_by_idempotency_key() {
    // Every single data frame written twice. Each transfer must be delivered exactly once.
    for run_index in 0..RUNS {
        let seed = BASE_SEED + 0x200 + run_index;
        let outcome = run(
            FaultProfile {
                seed,
                duplicate_per_mille: 1_000,
                ..FaultProfile::faultless(seed)
            },
            64,
            READ_TIMEOUT_MS,
        );
        assert_delivery_contract(&outcome, seed);
        assert!(
            outcome.log.frames_duplicated >= TRANSFERS * 8,
            "seed {seed:#x}: only {} frames were duplicated; the injection did not happen",
            outcome.log.frames_duplicated
        );
        assert_eq!(
            outcome.delivered.len() as u64,
            TRANSFERS,
            "seed {seed:#x}: duplication lost a transfer"
        );
        // The decisive number: twice the frames went in, and the payload came out once.
        assert_eq!(
            outcome.exposed_bytes,
            TRANSFERS * PAYLOAD_BYTES as u64,
            "seed {seed:#x}: a duplicate reached the caller"
        );
        assert_eq!(outcome.deliveries, TRANSFERS);
    }
}

#[test]
fn reordered_frames_are_restored_or_refused() {
    // Case one: a reassembly window wide enough to restore the order. **Restored**, not
    // "everything arrives": the relay holds a frame back until a later one goes past it, so a
    // frame held past the end of the run is a frame the receiver never gets, and that shows up as
    // a timeout refusal rather than as a corrupted delivery. Both outcomes are legal and the
    // contract is that nothing in between happens.
    let mut runs_reordered = 0_u64;
    let mut runs_fully_restored = 0_u64;
    for run_index in 0..RUNS {
        let seed = BASE_SEED + 0x300 + run_index;
        let outcome = run(
            FaultProfile {
                seed,
                reorder_per_mille: 400,
                hold_capacity: 4,
                ..FaultProfile::faultless(seed)
            },
            64,
            READ_TIMEOUT_MS,
        );
        assert_delivery_contract(&outcome, seed);
        if outcome.log.frames_reordered > 0 {
            runs_reordered += 1;
            if outcome.delivered.len() as u64 == TRANSFERS {
                runs_fully_restored += 1;
            }
        }
    }
    assert!(
        runs_reordered >= RUNS / 2,
        "only {runs_reordered} of {RUNS} runs reordered anything"
    );
    // The restoration branch has to actually happen. Without this the test would pass on a
    // transport that refused every reordered transfer, which is not what the criterion asks for.
    assert!(
        runs_fully_restored > 0,
        "no run restored a reordered transfer in full; only the refusal branch was exercised"
    );

    // Case two: the same reordering against a window of two frames. The other half of the
    // criterion — when the displacement is beyond what the bounded window can hold, the transfer is
    // refused, and the refusal names the window rather than the receiver growing to fit.
    let mut saw_window_refusal = false;
    for run_index in 0..RUNS {
        let seed = BASE_SEED + 0x400 + run_index;
        let outcome = run(
            FaultProfile {
                seed,
                reorder_per_mille: 900,
                hold_capacity: 6,
                ..FaultProfile::faultless(seed)
            },
            2,
            READ_TIMEOUT_MS,
        );
        assert_delivery_contract(&outcome, seed);
        if outcome.refusals.iter().any(|error| {
            matches!(
                error.kind(),
                TransportErrorKind::ReorderWindowExceeded { .. }
            )
        }) {
            saw_window_refusal = true;
        }
    }
    assert!(
        saw_window_refusal,
        "no run displaced a frame past the two-frame window; the refusal branch was not exercised"
    );
}

#[test]
fn the_faultless_control_delivers_everything() {
    // The control for all four. If a run with no faults did not deliver everything, the assertions
    // above would be measuring the relay's own defects rather than the transport's behaviour.
    for run_index in 0..RUNS {
        let seed = BASE_SEED + 0x500 + run_index;
        let outcome = run(FaultProfile::faultless(seed), 64, READ_TIMEOUT_MS);
        assert_delivery_contract(&outcome, seed);
        assert_eq!(
            outcome.delivered.len() as u64,
            TRANSFERS,
            "seed {seed:#x}: the faultless relay lost a transfer"
        );
        assert_eq!(outcome.log.frames_dropped, 0);
        assert_eq!(outcome.log.frames_duplicated, 0);
        assert_eq!(outcome.log.frames_reordered, 0);
        // Every counter, including the two added on 2026-08-22 — a control that did not cover the
        // delay counters would leave a counter that is always on indistinguishable from one that
        // works.
        assert_eq!(outcome.log.frames_delayed, 0);
        assert_eq!(outcome.log.delay_applied_us, 0);
        assert_eq!(outcome.exposed_bytes, TRANSFERS * PAYLOAD_BYTES as u64);
    }
}
