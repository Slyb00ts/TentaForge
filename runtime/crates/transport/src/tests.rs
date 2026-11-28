// =============================================================================
// File: tests.rs
// Description: The unit half of the card's evidence. The socket half is in `tests/`.
// =============================================================================

use super::*;
use crate::access::{PathAbsence, PathAvailability};
use crate::auth::{
    CHALLENGE_BYTES, GREETING_BYTES, GREETING_FIELDS, GreetingField, HandshakeGreeting,
    HandshakeTranscript, LOCAL_PROTOCOL_VERSION, LOCAL_STATE_SCHEMA_VERSION, NegotiatedProtocol,
    PeerCredential, PeerRole, constant_time_eq, decode_proof, hmac_sha256, negotiate_protocol,
    negotiate_state_schema,
};
use crate::egress::{
    EgressPolicy, EgressResolver, FetchLimits, Quarantine, RequestUrl, TlsRequirement,
    blocked_class,
};
use crate::error::Retryability;
use crate::frame::{FRAME_FIELDS, MAX_CONTROL_PAYLOAD_BYTES, encode_frame};
use crate::registration::{MemoryVisibility, RemotePermissions, TransferOrdering};
use crate::transfer::{AtMostOnce, Idempotent, SendRequest, SendSemanticsKind};
use std::collections::BTreeSet;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::{Arc, Barrier};
use std::thread;
use tenta_core_types::{SecurityContextId, TenantId};

fn identity(tenant: u64, context: u64) -> TransferIdentity {
    TransferIdentity {
        tenant: TenantId::new(tenant).expect("nonzero"),
        security_context: SecurityContextId::new(context).expect("nonzero"),
    }
}

fn node(raw: u64) -> TransportNodeId {
    TransportNodeId::new(raw).expect("nonzero")
}

fn gate_with_route(identity: TransferIdentity) -> ControlGate {
    let mut gate =
        ControlGate::new(node(1), 100, DegradationPolicy::Suspend).expect("ttl is not zero");
    gate.apply(
        &ControlMessage {
            epoch: ControlEpoch::from_raw(1),
            decision: ControlDecision::OwnerGrant { owner: node(1) },
            payload: ControlPayload::new(Vec::new()).expect("empty is under the limit"),
        },
        LogicalTime::origin(),
    )
    .expect("epoch 1 is newer than 0");
    gate.apply(
        &ControlMessage {
            epoch: ControlEpoch::from_raw(2),
            decision: ControlDecision::RouteAssignment {
                identity,
                target: node(2),
            },
            payload: ControlPayload::new(Vec::new()).expect("empty is under the limit"),
        },
        LogicalTime::origin(),
    )
    .expect("epoch 2 is newer than 1");
    gate
}

fn ticket_for(identity: TransferIdentity) -> RouteTicket {
    match gate_with_route(identity)
        .admit(identity, LogicalTime::from_raw(1))
        .expect("the route was decided")
    {
        DistributedAdmission::Admitted(ticket) => ticket,
        other => panic!("the control plane was reachable and routed: {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Plane separation
// ---------------------------------------------------------------------------

#[test]
fn control_plane_rejects_bulk_payload() {
    // The typed half. A body one byte over the limit has no constructor, so a caller holding a
    // tensor cannot produce a `ControlPayload` at all.
    let at_limit = vec![7_u8; MAX_CONTROL_PAYLOAD_BYTES as usize];
    assert!(ControlPayload::new(at_limit).is_ok());

    let over = vec![7_u8; MAX_CONTROL_PAYLOAD_BYTES as usize + 1];
    let refusal = ControlPayload::new(over).expect_err("one byte over the limit");
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::ControlPayloadTooLarge {
            declared: MAX_CONTROL_PAYLOAD_BYTES + 1,
            limit: MAX_CONTROL_PAYLOAD_BYTES,
        }
    );

    // And the wire half, without a socket: a control frame carrying a data-plane-sized payload is
    // refused by the framer before it is written, so no peer can be handed one either.
    let identity = identity(1, 1);
    let header = FrameHeader {
        protocol_version: LOCAL_PROTOCOL_VERSION,
        kind: FrameKind::Control,
        flags: FrameFlags::NONE,
        epoch: 1,
        identity,
        transfer: 1,
        sequence: 0,
        total_frames: 1,
        payload_length: 0,
        idempotency: IdempotencyKey::from_bytes([0; 32]),
        payload_checksum: BlockChecksum::from_bytes([0; 32]),
    };
    let bulk = vec![3_u8; MAX_CONTROL_PAYLOAD_BYTES as usize + 1];
    let refusal = encode_frame(&header, &bulk).expect_err("a control frame does not carry bulk");
    assert!(matches!(
        refusal.kind(),
        TransportErrorKind::ControlPayloadTooLarge { .. }
    ));
    // The same bytes as a data frame are fine: the limit is the plane's, not the framer's.
    assert!(
        encode_frame(
            &FrameHeader {
                kind: FrameKind::Data,
                ..header
            },
            &bulk
        )
        .is_ok()
    );
}

#[test]
fn data_plane_cannot_express_tenant_routing() {
    // The compile-time half is the `compile_fail` doctest on `RouteTicket`. This is the runtime
    // half: the only way to obtain a ticket is a control decision, and the ticket's target is
    // whatever that decision said — a data-plane caller has no input into it.
    let served = identity(10, 20);
    let ticket = ticket_for(served);
    assert_eq!(ticket.target(), node(2));
    assert_eq!(ticket.identity(), served);

    // A send request takes the ticket and cannot name anything else. Its own accessors expose the
    // ticket, the contract, the payload and the key — and no node, endpoint, address or policy.
    let request = SendRequest::<Idempotent>::new(
        ticket,
        TransferContract {
            ordering: TransferOrdering::Fenced,
            visibility: MemoryVisibility::AfterFence,
        },
        1,
        b"bytes".to_vec(),
        1_000,
    )
    .expect("a valid send");
    assert_eq!(request.ticket().target(), node(2));

    // And a gate with no route for an identity mints nothing, rather than falling back to a
    // default node.
    let unrouted = identity(11, 21);
    match gate_with_route(served)
        .admit(unrouted, LogicalTime::from_raw(1))
        .expect("the decision is a value")
    {
        DistributedAdmission::Suspended { reason } => {
            assert_eq!(reason, SuspensionReason::NoRouteForIdentity);
        }
        other => panic!("an unrouted identity was admitted: {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Epochs, fencing, degradation
// ---------------------------------------------------------------------------

#[test]
fn stale_epoch_decision_is_rejected() {
    let served = identity(1, 1);
    let mut gate = gate_with_route(served);
    assert_eq!(gate.applied_epoch(), ControlEpoch::from_raw(2));

    // A decision from an older epoch, arriving late. It must not be applied — and specifically it
    // must not be applied "harmlessly": this one would move the route to a third node.
    let stale = ControlMessage {
        epoch: ControlEpoch::from_raw(1),
        decision: ControlDecision::RouteAssignment {
            identity: served,
            target: node(3),
        },
        payload: ControlPayload::new(Vec::new()).expect("empty"),
    };
    let refusal = gate
        .apply(&stale, LogicalTime::from_raw(1))
        .expect_err("epoch 1 is not newer than 2");
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::StaleEpoch {
            applied: 2,
            offered: 1
        }
    );
    assert_eq!(refusal.retryability(), Retryability::Never);
    assert_eq!(refusal.invalidates(), ResourceInvalidation::Lease);

    // The same epoch is refused too — a repeat is not newer.
    let repeat = ControlMessage {
        epoch: ControlEpoch::from_raw(2),
        decision: ControlDecision::Fence {
            fenced_through: ControlEpoch::from_raw(2),
        },
        payload: ControlPayload::new(Vec::new()).expect("empty"),
    };
    assert!(gate.apply(&repeat, LogicalTime::from_raw(1)).is_err());

    // And the route did not move.
    match gate
        .admit(served, LogicalTime::from_raw(1))
        .expect("still routed")
    {
        DistributedAdmission::Admitted(ticket) => assert_eq!(ticket.target(), node(2)),
        other => panic!("the stale decision changed the outcome: {other:?}"),
    }
}

#[test]
fn fenced_epoch_cannot_publish() {
    let served = identity(1, 1);
    let mut gate = gate_with_route(served);
    let old = FencingToken::new(ControlEpoch::from_raw(2), node(1));
    gate.check_not_fenced(old).expect("not fenced yet");

    gate.apply(
        &ControlMessage {
            epoch: ControlEpoch::from_raw(3),
            decision: ControlDecision::Fence {
                fenced_through: ControlEpoch::from_raw(2),
            },
            payload: ControlPayload::new(Vec::new()).expect("empty"),
        },
        LogicalTime::from_raw(1),
    )
    .expect("epoch 3 is newer");

    let refusal = gate.check_not_fenced(old).expect_err("epoch 2 is fenced");
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::FencedEpoch {
            fencing: 2,
            current: 2
        }
    );
    // A newer token still publishes: fencing is a floor, not a stop.
    gate.check_not_fenced(FencingToken::new(ControlEpoch::from_raw(3), node(1)))
        .expect("epoch 3 is above the fence");
}

#[test]
fn routing_cache_expiry_and_control_plane_loss_are_declared_outcomes() {
    let served = identity(5, 6);
    let mut gate = gate_with_route(served);

    // Inside the TTL: routed.
    assert!(matches!(
        gate.admit(served, LogicalTime::from_raw(50)),
        Ok(DistributedAdmission::Admitted(_))
    ));
    // Past the TTL: a named suspension, not a stale route and not silence.
    match gate
        .admit(served, LogicalTime::from_raw(100))
        .expect("a value")
    {
        DistributedAdmission::Suspended { reason } => {
            assert_eq!(reason, SuspensionReason::RoutingCacheExpired);
        }
        other => panic!("an expired cache entry was used: {other:?}"),
    }

    // Control plane down, entry still fresh: new leases stop.
    gate.set_health(ControlPlaneHealth::Unreachable);
    match gate
        .admit(served, LogicalTime::from_raw(50))
        .expect("a value")
    {
        DistributedAdmission::Suspended { reason } => {
            assert_eq!(reason, SuspensionReason::ControlPlaneUnreachable);
        }
        other => panic!("a new lease was issued with no control plane: {other:?}"),
    }

    // And the node whose policy says so degrades to local instead — a different declared value,
    // reached by configuration rather than by inference.
    let mut local = ControlGate::new(node(1), 100, DegradationPolicy::FallBackToLocal)
        .expect("ttl is not zero");
    local
        .apply(
            &ControlMessage {
                epoch: ControlEpoch::from_raw(1),
                decision: ControlDecision::OwnerGrant { owner: node(1) },
                payload: ControlPayload::new(Vec::new()).expect("empty"),
            },
            LogicalTime::origin(),
        )
        .expect("newer");
    match local
        .admit(served, LogicalTime::from_raw(1))
        .expect("a value")
    {
        DistributedAdmission::DegradedToLocal { reason } => {
            assert_eq!(reason, SuspensionReason::NoRouteForIdentity);
        }
        other => panic!("the degradation policy was not honoured: {other:?}"),
    }
}

#[test]
fn ticket_freshness_is_checked_against_logical_time_only() {
    let served = identity(1, 1);
    let ticket = ticket_for(served);
    ticket
        .check_fresh(LogicalTime::from_raw(99))
        .expect("inside ttl");
    let refusal = ticket
        .check_fresh(LogicalTime::from_raw(100))
        .expect_err("the ttl is 100 ticks from origin");
    assert!(matches!(
        refusal.kind(),
        TransportErrorKind::RoutingCacheExpired { .. }
    ));
    // The lease logic reads no wall clock at all. The source says so, so nobody re-introduces one.
    // The needles are assembled from halves so this test does not match its own text, and so the
    // doc comment in `plane.rs` that *names* the rule is not mistaken for a violation of it.
    fn needle(head: &str, tail: &str) -> String {
        format!("{head}{tail}")
    }
    let source = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/plane.rs"))
        .expect("the crate can read its own sources");
    let code_only: String = source
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    for forbidden in [
        needle("System", "Time::"),
        needle("Instant", "::now"),
        needle("UNIX_", "EPOCH"),
        needle("std::", "time::"),
    ] {
        assert!(
            !code_only.contains(forbidden.as_str()),
            "plane.rs names `{forbidden}`: chapter 30 says correctness rests on fencing tokens, \
             not on clocks agreeing"
        );
    }
}

// ---------------------------------------------------------------------------
// Frame layout
// ---------------------------------------------------------------------------

#[test]
fn frame_layout_table_names_each_field_once() {
    // What this test checks: no two entries of `FRAME_FIELDS` share a name, and the table has as
    // many distinct names as entries.
    //
    // **What it does not check, corrected 2026-08-22.** This test was called
    // `frame_layout_table_lists_every_field` and was named by `FrameField::offset`'s refusal as
    // the proof that the refusal is unreachable. It could not be: its second half compared the
    // table against a **hand-written list of fifteen variants**, so a sixteenth variant added to
    // the enum and omitted from both left the test green and the `panic!` live. The critic panel
    // of 2026-08-22 reproduced exactly that.
    //
    // The claim now belongs to the compiler. `frame.rs` expands the enum, the table, `width()` and
    // `as_str()` from one `frame_fields!` list, so a variant outside the table is not writable, and
    // the macro emits `const _: usize = FrameField::<variant>.offset()` per variant, which
    // const-evaluates the refusal branch at build time. The hand-written list is gone rather than
    // corrected, because a list that has to be kept in step is the defect.
    let mut seen = BTreeSet::new();
    for field in FRAME_FIELDS {
        assert!(seen.insert(field.as_str()), "{field:?} appears twice");
    }
    assert_eq!(seen.len(), FRAME_FIELDS.len());
}

#[test]
fn frame_layout_matches_single_source_constant() {
    // 1. The table tiles the header exactly: no gap, no overlap, and the sum is `HEADER_BYTES`.
    let mut cursor = 0_usize;
    for field in FRAME_FIELDS {
        assert_eq!(
            field.offset(),
            cursor,
            "{field:?} does not start where the fields before it end"
        );
        cursor += field.width();
    }
    assert_eq!(cursor, HEADER_BYTES);

    // 2. The writer and the reader agree byte for byte. Every header byte is perturbed one at a
    //    time and the decoded value has to change — which is what fails if the encoder writes a
    //    field at one offset and the decoder reads it at another.
    let served = identity(0x1122_3344_5566_7788, 0x0102_0304_0506_0708);
    let header = FrameHeader {
        protocol_version: 1,
        kind: FrameKind::Data,
        flags: FrameFlags::for_semantics(SendSemanticsKind::AtMostOnce),
        epoch: 0xdead_beef_cafe_0001,
        identity: served,
        transfer: 0x1111_2222_3333_4444,
        sequence: 3,
        total_frames: 9,
        payload_length: 0,
        idempotency: IdempotencyKey::from_bytes([0x5a; 32]),
        payload_checksum: BlockChecksum::of(&[]),
    };
    let encoded = header.encode().expect("a valid header");
    assert_eq!(encoded.len(), HEADER_BYTES);
    let decoded = FrameHeader::decode(&encoded).expect("its own bytes");
    assert_eq!(decoded, header);

    for index in 0..HEADER_BYTES {
        let mut corrupted = encoded;
        // Flip one bit. Every byte of the header is covered either by the seal or, for the seal
        // itself, by the comparison against it — so every single-byte change must be refused.
        let byte = corrupted.get_mut(index).expect("in range");
        *byte ^= 0x01;
        assert!(
            FrameHeader::decode(&corrupted).is_err(),
            "byte {index} of the header is not covered by any check"
        );
    }

    // 3. And the relay reads the two fields it needs through the same table — no second copy of an
    //    offset anywhere in the crate. Written as a source scan because that is the only way to
    //    catch a literal somebody typed rather than computed.
    for file in ["frame.rs", "portable.rs", "fault.rs"] {
        let path = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src")).join(file);
        let source = std::fs::read_to_string(&path).expect("a readable source file");
        assert!(
            !source.contains("HEADER_BYTES - "),
            "{file} computes an offset from HEADER_BYTES by hand"
        );
    }
}

#[test]
fn malformed_header_fields_are_refused_before_anything_is_used() {
    let served = identity(1, 1);
    let mut header = FrameHeader {
        protocol_version: 1,
        kind: FrameKind::Data,
        flags: FrameFlags::for_semantics(SendSemanticsKind::Idempotent),
        epoch: 1,
        identity: served,
        transfer: 1,
        sequence: 0,
        total_frames: 1,
        payload_length: 0,
        idempotency: IdempotencyKey::from_bytes([1; 32]),
        payload_checksum: BlockChecksum::of(&[]),
    };

    // A length nobody could honour, refused on the declaration.
    header.payload_length = u32::MAX;
    let bytes = header.encode().expect("the header itself encodes");
    let refusal = FrameHeader::decode(&bytes).expect_err("u32::MAX is not a payload length");
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::PayloadTooLarge {
            declared: u64::from(u32::MAX),
            limit: MAX_FRAME_PAYLOAD_BYTES,
        }
    );

    // A sequence outside the transfer it claims to belong to.
    header.payload_length = 0;
    header.sequence = 9;
    header.total_frames = 4;
    let bytes = header.encode().expect("encodes");
    assert_eq!(
        FrameHeader::decode(&bytes)
            .expect_err("frame 9 of 4")
            .kind(),
        TransportErrorKind::FrameSequenceOutOfRange {
            sequence: 9,
            total: 4
        }
    );

    // A truncated header. Every prefix, not just one.
    header.sequence = 0;
    header.total_frames = 1;
    let bytes = header.encode().expect("encodes");
    for length in 0..HEADER_BYTES {
        let prefix = bytes.get(..length).expect("in range");
        assert!(
            matches!(
                FrameHeader::decode(prefix).map_err(|error| error.kind()),
                Err(TransportErrorKind::TruncatedFrame { .. })
            ),
            "a {length}-byte prefix decoded as a frame"
        );
    }

    // Wrong magic, and a reserved field somebody used.
    let mut wrong_magic = bytes;
    *wrong_magic.get_mut(0).expect("in range") = b'X';
    assert_eq!(
        FrameHeader::decode(&wrong_magic)
            .expect_err("not this protocol")
            .kind(),
        TransportErrorKind::BadMagic
    );

    // A zero tenant: the vacant slot, refused rather than decoded as a live identity.
    let mut zeroed = header.encode().expect("encodes");
    let at = FrameField::Tenant.offset();
    for offset in at..at + FrameField::Tenant.width() {
        *zeroed.get_mut(offset).expect("in range") = 0;
    }
    // Reseal so the failure is the identity check and not the checksum.
    let resealed = reseal(&zeroed);
    assert_eq!(
        FrameHeader::decode(&resealed)
            .expect_err("tenant zero")
            .kind(),
        TransportErrorKind::ZeroIdentityField { field: "tenant" }
    );
}

/// Recomputes the header seal after a test has edited a field, so the failure under test is the one
/// the test is about rather than the checksum catching it first.
fn reseal(header: &[u8; HEADER_BYTES]) -> [u8; HEADER_BYTES] {
    use sha2::{Digest, Sha256};
    let mut out = *header;
    let mut hasher = Sha256::new();
    hasher.update(b"tenta-transport-header-v1\0");
    hasher.update(
        header
            .get(..FrameField::HeaderChecksum.offset())
            .expect("in range"),
    );
    let seal: [u8; 32] = hasher.finalize().into();
    let at = FrameField::HeaderChecksum.offset();
    for (index, byte) in seal.iter().enumerate() {
        *out.get_mut(at + index).expect("in range") = *byte;
    }
    out
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[test]
fn transport_error_preserves_cause_chain() {
    use std::error::Error;

    let original = std::io::Error::new(std::io::ErrorKind::ConnectionReset, "peer went away");
    let mapped = TransportError::from(original);
    assert_eq!(mapped.kind(), TransportErrorKind::ConnectionLost);

    // The original is reachable, is the same error, and is not a summary of it.
    let cause = mapped.source().expect("the original is kept");
    let io = cause
        .downcast_ref::<std::io::Error>()
        .expect("the original is still an io::Error");
    assert_eq!(io.kind(), std::io::ErrorKind::ConnectionReset);
    assert!(io.to_string().contains("peer went away"));

    // Two layers deep: this layer mapping its own refusal onto another keeps the first one.
    let outer = TransportError::new(TransportErrorKind::EgressRedirectOutsideAllowlist).with_cause(
        TransportError::new(TransportErrorKind::EgressHostNotAllowed),
    );
    let inner = outer
        .source()
        .expect("kept")
        .downcast_ref::<TransportError>()
        .expect("still a TransportError");
    assert_eq!(inner.kind(), TransportErrorKind::EgressHostNotAllowed);

    // A refusal with no cause has none. `Some(a synthesised one)` would be a lie the next reader
    // would chase.
    assert!(
        TransportError::new(TransportErrorKind::TenantMismatch)
            .source()
            .is_none()
    );
}

#[test]
fn every_refusal_declares_retryability_scope_and_invalidation() {
    // Each of the three is computed by an exhaustive match, so a new kind cannot be added without
    // being classified. This checks the classification is not uniform — a match that answered the
    // same thing everywhere would compile and mean nothing.
    let samples = [
        TransportError::new(TransportErrorKind::TenantMismatch),
        TransportError::new(TransportErrorKind::QueueFull {
            capacity: 4,
            occupancy: 4,
        }),
        TransportError::new(TransportErrorKind::ConnectionLost),
        TransportError::new(TransportErrorKind::RegistrationInvalidated),
        TransportError::new(TransportErrorKind::LeaseExpired {
            lease: 1,
            deadline: 2,
            now: 3,
        }),
    ];
    let retry: BTreeSet<_> = samples
        .iter()
        .map(|e| format!("{:?}", e.retryability()))
        .collect();
    let scope: BTreeSet<_> = samples.iter().map(|e| format!("{:?}", e.scope())).collect();
    let invalid: BTreeSet<_> = samples
        .iter()
        .map(|e| format!("{:?}", e.invalidates()))
        .collect();
    assert!(retry.len() >= 2, "retryability is uniform: {retry:?}");
    assert!(scope.len() >= 2, "scope is uniform: {scope:?}");
    assert!(invalid.len() >= 3, "invalidation is uniform: {invalid:?}");

    // The specific claims that matter.
    assert_eq!(
        TransportError::new(TransportErrorKind::ResourceStillLeased { outstanding: 1 })
            .retryability(),
        Retryability::Never
    );
    assert_eq!(
        TransportError::new(TransportErrorKind::PartialTransfer {
            expected: 4,
            received: 3
        })
        .retryability(),
        Retryability::IfIdempotent
    );
}

// ---------------------------------------------------------------------------
// Registration, leases, invariant 13
// ---------------------------------------------------------------------------

fn buffer(id: u64, bytes: u64) -> BufferRef {
    BufferRef::new(id, bytes).expect("nonzero")
}

fn access(offset: u64, length: u64) -> RemoteAccess {
    RemoteAccess {
        permissions: RemotePermissions::read_only(),
        offset,
        length,
    }
}

#[test]
fn registration_publish_is_atomic_under_race() {
    // Two writers publishing and invalidating, two readers looking up what was *just* published,
    // all released together by a barrier on one table. Every record a reader observes has to be a
    // whole one: the seal covers every field, so a record whose keys were in place before its
    // permissions were would fail `is_whole`.
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    let table = Arc::new(RegistrationTable::new(1 << 20));
    let barrier = Arc::new(Barrier::new(5));
    // The identifier a writer published a moment ago. The readers aim at exactly that, because the
    // instant after publication is the only instant at which a partial record could be seen.
    let last_published = Arc::new(AtomicU64::new(0));
    let writers_done = Arc::new(AtomicUsize::new(0));
    let rounds = 200_usize;

    let mut handles = Vec::new();
    for writer in 0..2_u64 {
        let table = Arc::clone(&table);
        let barrier = Arc::clone(&barrier);
        let last_published = Arc::clone(&last_published);
        let writers_done = Arc::clone(&writers_done);
        handles.push(thread::spawn(move || {
            barrier.wait();
            let mut ids = std::collections::VecDeque::new();
            for round in 0..rounds as u64 {
                if let Ok(record) =
                    table.register(buffer(writer * 1_000 + round + 1, 4_096), access(0, 64))
                {
                    last_published.store(record.id().get(), Ordering::Release);
                    ids.push_back(record.id());
                }
                // Invalidate the oldest while the readers are looking, so publication and
                // invalidation are happening at the same time on the same table. The most recent
                // sixteen per writer stay live, which is what the readers aim at.
                if ids.len() > 16
                    && let Some(id) = ids.pop_front()
                {
                    drop(table.release_registration(id));
                }
            }
            writers_done.fetch_add(1, Ordering::Release);
        }));
    }

    let observations = Arc::new(AtomicU64::new(0));
    for _ in 0..2 {
        let table = Arc::clone(&table);
        let barrier = Arc::clone(&barrier);
        let observations = Arc::clone(&observations);
        let last_published = Arc::clone(&last_published);
        let writers_done = Arc::clone(&writers_done);
        handles.push(thread::spawn(move || {
            barrier.wait();
            // Keep going for a while after the writers stop, so the observation count does not
            // depend on how the scheduler interleaved the threads. The race is still the race;
            // this only removes the way the *assertion* could be flaky.
            let mut after_writers = 0_usize;
            loop {
                let raw = last_published.load(Ordering::Acquire);
                if raw != 0
                    && let Ok(record) = table.lookup(RegistrationId::from_raw(raw))
                {
                    // `is_whole` is a *construction* proof and says so: the record is
                    // immutable and published complete, so it holds for every value that can
                    // exist. The assertion a race can actually falsify is the one below it — the
                    // pin charge and the registered set have to move in one critical section, and
                    // an implementation that published the record and then charged the budget is
                    // observable here.
                    assert!(
                        record.is_whole(),
                        "a half-published registration was observed: {record:?}"
                    );
                    assert!(
                        table.pin_accounting_is_consistent(),
                        "the pin charge and the registered set were observed disagreeing"
                    );
                    assert_eq!(record.id().get(), raw);
                    assert_ne!(record.local_key().get(), record.remote_key().get());
                    assert_eq!(record.access().length, 64);
                    observations.fetch_add(1, Ordering::Relaxed);
                }
                if writers_done.load(Ordering::Acquire) == 2 {
                    after_writers += 1;
                    if after_writers > 64 {
                        break;
                    }
                }
            }
        }));
    }

    barrier.wait();
    for handle in handles {
        handle.join().expect("no worker panicked");
    }
    assert!(
        observations.load(Ordering::Relaxed) > 0,
        "the readers never saw a registration, so nothing was checked"
    );
    // The budget accounting survived the race: never negative, never over the limit.
    assert!(table.pinned_bytes() <= table.pin_budget_bytes());
    assert_eq!(table.live_lease_count(), 0);
}

#[test]
fn a_data_frame_without_declared_semantics_is_refused() {
    // The wire had no semantics field at all and the flag word was decoded, stored and never
    // looked at. Both halves are closed here: a data frame must declare semantics this build
    // knows, and every other kind must leave the word alone.
    let served = identity(3, 33);
    let header = FrameHeader {
        protocol_version: LOCAL_PROTOCOL_VERSION,
        kind: FrameKind::Data,
        flags: FrameFlags::from_bits(0),
        epoch: 1,
        identity: served,
        transfer: 1,
        sequence: 0,
        total_frames: 1,
        payload_length: 0,
        idempotency: IdempotencyKey::from_bytes([4; 32]),
        payload_checksum: BlockChecksum::of(&[]),
    };
    let bytes = header.encode().expect("the header itself seals");
    assert_eq!(
        FrameHeader::decode(&bytes)
            .expect_err("a data frame that declares nothing")
            .kind(),
        TransportErrorKind::UndeclaredSendSemantics { flags: 0 }
    );

    // An unknown code is refused too — the third value of two bits is not "probably idempotent".
    let unknown = FrameHeader {
        flags: FrameFlags::from_bits(3),
        ..header
    };
    assert_eq!(
        FrameHeader::decode(&unknown.encode().expect("seals"))
            .expect_err("code 3 names nothing")
            .kind(),
        TransportErrorKind::UndeclaredSendSemantics { flags: 3 }
    );

    // Bits outside the semantics are reserved, like the `Reserved` field beside them.
    let noisy = FrameHeader {
        flags: FrameFlags::from_bits(0xbeef),
        ..header
    };
    assert_eq!(
        FrameHeader::decode(&noisy.encode().expect("seals"))
            .expect_err("nobody defined those bits")
            .kind(),
        TransportErrorKind::ReservedFieldNotZero
    );

    // A non-data frame carrying the semantics bits is refused rather than quietly carrying a
    // meaning its plane has no use for.
    let control = FrameHeader {
        kind: FrameKind::Control,
        flags: FrameFlags::for_semantics(SendSemanticsKind::Idempotent),
        ..header
    };
    assert_eq!(
        FrameHeader::decode(&control.encode().expect("seals"))
            .expect_err("a control frame declares no send semantics")
            .kind(),
        TransportErrorKind::ReservedFieldNotZero
    );

    // Both declarations round-trip, so the refusals above are the codes and not the field.
    for semantics in [SendSemanticsKind::Idempotent, SendSemanticsKind::AtMostOnce] {
        let declared = FrameHeader {
            flags: FrameFlags::for_semantics(semantics),
            ..header
        };
        let decoded = FrameHeader::decode(&declared.encode().expect("seals")).expect("declared");
        assert_eq!(decoded.flags.semantics().expect("known"), semantics);
    }
}

#[test]
fn an_undelivered_transfer_can_be_delivered_again() {
    // A completed payload the caller could not hand on has **not** been delivered. Leaving its key
    // in the dedup set made every retransmission answer `Duplicate`, so the bytes were unreachable
    // for ever — which is what happened when a full inbox met a committed delivery record.
    let served = identity(5, 55);
    let limits = AssemblerLimits::new(1 << 16, 16, 8, 4, 8).expect("no zero anywhere");
    let mut assembler = TransferAssembler::new(served, limits);
    let payload = b"the bytes a full inbox used to swallow".to_vec();
    let header = FrameHeader {
        protocol_version: LOCAL_PROTOCOL_VERSION,
        kind: FrameKind::Data,
        flags: FrameFlags::for_semantics(SendSemanticsKind::Idempotent),
        epoch: 4,
        identity: served,
        transfer: 2,
        sequence: 0,
        total_frames: 1,
        payload_length: u32::try_from(payload.len()).expect("fits"),
        idempotency: IdempotencyKey::derive(served, 2, &payload),
        payload_checksum: BlockChecksum::of(&payload),
    };

    let delivered = assembler.accept(&header, &payload).expect("complete");
    let AcceptOutcome::Complete(first) = delivered else {
        panic!("the transfer did not complete");
    };
    assert_eq!(first.bytes(), payload.as_slice());
    // Both values the receive path used to invent are carried out of the reassembler instead.
    assert_eq!(first.epoch(), 4);
    assert_eq!(first.semantics(), SendSemanticsKind::Idempotent);
    assert_eq!(first.frames(), 1);

    // A retransmission is a duplicate, as it should be, while the delivery stands.
    assert!(matches!(
        assembler.accept(&header, &payload).expect("accepted"),
        AcceptOutcome::Duplicate { .. }
    ));

    // Un-record the delivery and the very same retransmission is delivered whole.
    assert!(assembler.forget_delivered(header.idempotency));
    assert!(!assembler.forget_delivered(header.idempotency));
    let AcceptOutcome::Complete(again) = assembler.accept(&header, &payload).expect("complete")
    else {
        panic!("the retransmission was still collapsed as a duplicate");
    };
    assert_eq!(again.bytes(), payload.as_slice());
}

#[test]
fn frames_of_one_transfer_must_agree_on_epoch_and_semantics() {
    // The epoch and the semantics leave the reassembler on the delivered payload, so "every frame
    // agreed" is what makes them reportable at all. An injected frame that differs on either is a
    // different transfer wearing the same number.
    let served = identity(6, 66);
    let limits = AssemblerLimits::new(1 << 16, 16, 8, 4, 8).expect("no zero anywhere");
    let payload = vec![1_u8; 128];
    let first = FrameHeader {
        protocol_version: LOCAL_PROTOCOL_VERSION,
        kind: FrameKind::Data,
        flags: FrameFlags::for_semantics(SendSemanticsKind::Idempotent),
        epoch: 7,
        identity: served,
        transfer: 3,
        sequence: 0,
        total_frames: 2,
        payload_length: 64,
        idempotency: IdempotencyKey::derive(served, 3, &payload),
        payload_checksum: BlockChecksum::of(&payload[..64]),
    };

    for second in [
        FrameHeader {
            sequence: 1,
            epoch: 8,
            payload_checksum: BlockChecksum::of(&payload[64..]),
            ..first
        },
        FrameHeader {
            sequence: 1,
            flags: FrameFlags::for_semantics(SendSemanticsKind::AtMostOnce),
            payload_checksum: BlockChecksum::of(&payload[64..]),
            ..first
        },
    ] {
        let mut assembler = TransferAssembler::new(served, limits);
        assembler
            .accept(&first, &payload[..64])
            .expect("the first frame");
        let refusal = assembler
            .accept(&second, &payload[64..])
            .expect_err("the second frame disagrees");
        assert!(
            matches!(refusal.kind(), TransportErrorKind::PartialTransfer { .. }),
            "unexpected refusal: {refusal:?}"
        );
        assert_eq!(assembler.exposed_payload_bytes(), 0);
    }
}

#[test]
fn a_later_fence_cannot_lower_the_watermark() {
    // `apply` guards the message epoch, not the watermark inside it. A newer decision carrying a
    // lower `fenced_through` used to un-fence everything between the two.
    let mut gate = ControlGate::new(node(1), 100, DegradationPolicy::Suspend).expect("ttl");
    let fence = |through: u64, epoch: u64| ControlMessage {
        epoch: ControlEpoch::from_raw(epoch),
        decision: ControlDecision::Fence {
            fenced_through: ControlEpoch::from_raw(through),
        },
        payload: ControlPayload::new(Vec::new()).expect("empty"),
    };
    gate.apply(&fence(10, 5), LogicalTime::origin())
        .expect("newer");
    let fenced = FencingToken::new(ControlEpoch::from_raw(4), node(2));
    assert!(gate.check_not_fenced(fenced).is_err());

    // A newer decision, a lower watermark. It is accepted as a decision and changes nothing about
    // what is already fenced.
    gate.apply(&fence(1, 6), LogicalTime::origin())
        .expect("newer");
    assert_eq!(
        gate.check_not_fenced(fenced)
            .expect_err("epoch 4 was fenced and stays fenced")
            .kind(),
        TransportErrorKind::FencedEpoch {
            fencing: 4,
            current: 10
        }
    );
    // And the watermark still rises when a decision raises it.
    gate.apply(&fence(20, 7), LogicalTime::origin())
        .expect("newer");
    assert_eq!(
        gate.check_not_fenced(FencingToken::new(ControlEpoch::from_raw(15), node(2)))
            .expect_err("15 is at or below 20")
            .kind(),
        TransportErrorKind::FencedEpoch {
            fencing: 15,
            current: 20
        }
    );
}

#[test]
fn lease_protected_transfer_blocks_release() {
    let table = RegistrationTable::new(1 << 16);
    let record = table
        .register(buffer(1, 4_096), access(0, 1_024))
        .expect("within budget");
    let lease = table
        .acquire_lease(
            record.id(),
            FencingToken::new(ControlEpoch::from_raw(1), node(1)),
            LogicalTime::from_raw(100),
        )
        .expect("the registration is live");

    // Invariant 13: nothing is released while a lease protects it.
    let refusal = table
        .release_registration(record.id())
        .expect_err("a lease still holds it");
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::ResourceStillLeased { outstanding: 1 }
    );
    // And it really is still usable, which is the half a "returns an error" test would miss.
    assert_eq!(
        table.lookup(record.id()).expect("still there").id(),
        record.id()
    );
    assert_eq!(table.pinned_bytes(), 1_024);

    table.release_lease(lease.id()).expect("the lease is live");
    assert_eq!(
        table.release_registration(record.id()).expect("now free"),
        1_024
    );
    assert_eq!(table.pinned_bytes(), 0);
}

#[test]
fn registration_is_invalidated_after_lease_expiry() {
    let table = RegistrationTable::new(1 << 16);
    let record = table
        .register(buffer(1, 4_096), access(0, 2_048))
        .expect("within budget");
    let lease = table
        .acquire_lease(
            record.id(),
            FencingToken::new(ControlEpoch::from_raw(1), node(1)),
            LogicalTime::from_raw(10),
        )
        .expect("live");

    table
        .check_lease(lease.id(), LogicalTime::from_raw(9))
        .expect("inside");
    let refusal = table
        .check_lease(lease.id(), LogicalTime::from_raw(10))
        .expect_err("the deadline is 10");
    assert!(matches!(
        refusal.kind(),
        TransportErrorKind::LeaseExpired { .. }
    ));

    let report = table.sweep_expired(LogicalTime::from_raw(10));
    assert_eq!(report.leases_expired, 1);
    assert_eq!(report.registrations_invalidated, 1);
    assert_eq!(report.pin_bytes_returned, 2_048);
    assert_eq!(table.pinned_bytes(), 0);

    // The registration is gone, and specifically it is *invalidated* rather than merely absent:
    // the caller's recovery differs between the two.
    assert_eq!(
        table.lookup(record.id()).expect_err("swept").kind(),
        TransportErrorKind::RegistrationInvalidated
    );
    // And a new lease on it cannot be taken.
    assert_eq!(
        table
            .acquire_lease(
                record.id(),
                FencingToken::new(ControlEpoch::from_raw(2), node(1)),
                LogicalTime::from_raw(100)
            )
            .expect_err("invalidated")
            .kind(),
        TransportErrorKind::RegistrationInvalidated
    );
}

#[test]
fn pin_budget_and_least_privilege_are_enforced() {
    let table = RegistrationTable::new(4_096);
    let first = table
        .register(buffer(1, 8_192), access(0, 4_000))
        .expect("within budget");
    let refusal = table
        .register(buffer(2, 8_192), access(0, 1_000))
        .expect_err("only 96 bytes of budget left");
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::PinBudgetExhausted {
            requested: 1_000,
            remaining: 96
        }
    );

    // Least privilege: a read-only registration refuses a write, refuses the wrong key, and
    // refuses a window outside the grant.
    let write = RemotePermissions {
        remote_read: false,
        remote_write: true,
        remote_atomic: false,
    };
    assert_eq!(
        first
            .authorize(first.remote_key(), write, 0, 16)
            .expect_err("read-only")
            .kind(),
        TransportErrorKind::PermissionNotGranted
    );
    assert_eq!(
        first
            .authorize(
                RemoteKey::from_raw(999),
                RemotePermissions::read_only(),
                0,
                16
            )
            .expect_err("wrong key")
            .kind(),
        TransportErrorKind::PermissionNotGranted
    );
    assert!(matches!(
        first
            .authorize(
                first.remote_key(),
                RemotePermissions::read_only(),
                3_990,
                20
            )
            .expect_err("past the granted window")
            .kind(),
        TransportErrorKind::RegionOutOfBounds { .. }
    ));
    // The overflow pair, which is the one an attacker picks.
    assert_eq!(
        first
            .authorize(
                first.remote_key(),
                RemotePermissions::read_only(),
                u64::MAX,
                2
            )
            .expect_err("offset + length wraps")
            .kind(),
        TransportErrorKind::HeaderArithmeticOverflow
    );
    first
        .authorize(first.remote_key(), RemotePermissions::read_only(), 0, 16)
        .expect("in range, right key, granted permission");
}

#[test]
fn scatter_gather_list_cannot_hold_an_unauthorised_entry() {
    let table = RegistrationTable::new(1 << 16);
    let record = table
        .register(buffer(1, 4_096), access(0, 1_024))
        .expect("within budget");
    let good = ScatterGatherEntry {
        registration: record.id(),
        key: record.remote_key(),
        offset: 0,
        length: 512,
    };
    let list = ScatterGatherList::build(
        &table,
        RemotePermissions::read_only(),
        vec![
            good,
            ScatterGatherEntry {
                offset: 512,
                ..good
            },
        ],
    )
    .expect("both entries are in range");
    assert_eq!(list.total_bytes(), 1_024);
    assert_eq!(list.entries().len(), 2);

    // One bad entry refuses the whole list, rather than the list being built with a hole in it.
    let bad = ScatterGatherEntry {
        offset: 1_000,
        length: 512,
        ..good
    };
    assert!(
        ScatterGatherList::build(&table, RemotePermissions::read_only(), vec![good, bad]).is_err()
    );
    assert!(ScatterGatherList::build(&table, RemotePermissions::read_only(), Vec::new()).is_err());
}

// ---------------------------------------------------------------------------
// Backpressure
// ---------------------------------------------------------------------------

#[test]
fn bounded_queue_propagates_backpressure() {
    let mut queue = BoundedQueue::<u32>::new(4).expect("capacity is not zero");
    let mut fills = Vec::new();
    for value in 0..4_u32 {
        fills.push(queue.push(value).expect("under capacity"));
    }
    assert_eq!(
        fills.iter().map(|fill| fill.occupancy).collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
    // The fill reaches the caller on every push, not only on the last one — that is what makes it
    // propagate rather than announce.
    assert_eq!(fills.first().expect("pushed").percent(), 25);
    assert!(fills.last().expect("pushed").at_or_above(100));

    // Full. The item comes back rather than being swallowed.
    let (returned, refusal) = queue.push(99).expect_err("the queue is full");
    assert_eq!(returned, 99);
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::QueueFull {
            capacity: 4,
            occupancy: 4
        }
    );
    // And it did not grow: this is the assertion that says "bounded".
    assert_eq!(queue.len(), 4);
    assert_eq!(queue.capacity(), 4);

    // Ten thousand more attempts do not move it either.
    for value in 0..10_000_u32 {
        assert!(queue.push(value).is_err());
    }
    assert_eq!(queue.len(), 4);

    // Draining one makes room for exactly one.
    assert_eq!(queue.pop(), Some(0));
    assert!(queue.push(5).is_ok());
    assert!(queue.push(6).is_err());
    assert_eq!(queue.len(), 4);

    assert!(BoundedQueue::<u32>::new(0).is_err());
}

#[test]
fn completion_queue_is_bounded_and_carries_refusals() {
    let mut queue = CompletionQueue::new(2).expect("depth is not zero");
    queue
        .post(Completion {
            transfer: 1,
            bytes: 10,
            outcome: CompletionOutcome::Delivered,
        })
        .expect("room");
    queue
        .post(Completion {
            transfer: 2,
            bytes: 0,
            outcome: CompletionOutcome::Refused(TransportErrorKind::PayloadChecksumMismatch),
        })
        .expect("room");
    assert!(matches!(
        queue
            .post(Completion {
                transfer: 3,
                bytes: 0,
                outcome: CompletionOutcome::Delivered,
            })
            .expect_err("full")
            .kind(),
        TransportErrorKind::QueueFull { .. }
    ));
    assert_eq!(queue.fill().occupancy, 2);
    assert_eq!(queue.reap().map(|c| c.transfer), Some(1));
    // A refusal reaches the reaper as a completion, not as silence.
    match queue.reap().expect("second").outcome {
        CompletionOutcome::Refused(kind) => {
            assert_eq!(kind, TransportErrorKind::PayloadChecksumMismatch);
        }
        CompletionOutcome::Delivered => panic!("the refusal was reported as a delivery"),
    }
    assert_eq!(queue.reaped_count(), 2);
}

// ---------------------------------------------------------------------------
// Retry semantics
// ---------------------------------------------------------------------------

#[test]
fn non_idempotent_operation_cannot_be_retried() {
    // The compile-time half is the `compile_fail` doctest on `SendRequest` and in the crate docs:
    // `retry_attempt` exists only on `SendRequest<Idempotent>`. This is the value-level half, for a
    // ticket that has outlived its request and no longer carries the type parameter.
    let served = identity(1, 1);
    let ticket = ticket_for(served);
    let contract = TransferContract {
        ordering: TransferOrdering::Unordered,
        visibility: MemoryVisibility::AfterCompletion,
    };

    let idempotent =
        SendRequest::<Idempotent>::new(ticket, contract, 1, b"abc".to_vec(), 1_000).expect("valid");
    let at_most_once =
        SendRequest::<AtMostOnce>::new(ticket, contract, 2, b"abc".to_vec(), 1_000).expect("valid");
    assert_eq!(idempotent.semantics(), SendSemanticsKind::Idempotent);
    assert_eq!(at_most_once.semantics(), SendSemanticsKind::AtMostOnce);

    // A retry keeps the key. That is what makes the repetition safe.
    let second = idempotent.retry_attempt().expect("attempt 2");
    assert_eq!(second.idempotency(), idempotent.idempotency());
    assert_eq!(second.attempt(), 2);
    assert_eq!(second.payload(), idempotent.payload());

    let good = TransportTransferTicket {
        transfer: 1,
        identity: served,
        idempotency: idempotent.idempotency(),
        semantics: SendSemanticsKind::Idempotent,
        contract,
        fencing: FencingToken::new(ControlEpoch::from_raw(1), node(1)),
        frames: 1,
        bytes: 3,
    };
    good.permit_retry().expect("idempotent");
    let bad = TransportTransferTicket {
        semantics: SendSemanticsKind::AtMostOnce,
        ..good
    };
    assert_eq!(
        bad.permit_retry().expect_err("not idempotent").kind(),
        TransportErrorKind::RetryNotIdempotent
    );

    // Two different payloads under one transfer number get two different keys, so a retry cannot
    // be forged by re-deriving one.
    let other =
        SendRequest::<Idempotent>::new(ticket, contract, 1, b"abd".to_vec(), 1_000).expect("valid");
    assert_ne!(other.idempotency(), idempotent.idempotency());
}

// ---------------------------------------------------------------------------
// Access classes
// ---------------------------------------------------------------------------

#[test]
fn missing_transport_library_is_absent_path_not_startup_error() {
    // Every non-portable path missing. Building the set still succeeds — that is the whole claim.
    let paths = TransportPathSet::probe(&|class| match class {
        TransportAccessClass::SystemLibrary => {
            PathAvailability::Absent(PathAbsence::LibraryNotPresent)
        }
        TransportAccessClass::DriverDirect => {
            PathAvailability::Absent(PathAbsence::DeviceNotPresent)
        }
        TransportAccessClass::VendorProvider => {
            PathAvailability::Absent(PathAbsence::NotImplementedInThisBuild)
        }
        TransportAccessClass::Portable => PathAvailability::Available,
    });
    assert_eq!(paths.available(), vec![TransportAccessClass::Portable]);
    assert_eq!(
        paths.availability(TransportAccessClass::SystemLibrary),
        PathAvailability::Absent(PathAbsence::LibraryNotPresent)
    );
    // Asking for the missing path is a typed refusal, not a panic and not a silent substitution of
    // the portable one — and the refusal carries the reason the prober gave, not a claim that this
    // build does not know the class. Until 2026-08-25 this assertion pinned
    // `UnknownAccessClass { code }` here, so the test proved the reason existed two assertions
    // earlier and then required it to be thrown away.
    assert_eq!(
        paths
            .require(TransportAccessClass::SystemLibrary)
            .expect_err("absent")
            .kind(),
        TransportErrorKind::PathAbsent {
            class: TransportAccessClass::SystemLibrary,
            reason: PathAbsence::LibraryNotPresent
        }
    );
    // A second class, absent for a different reason, so the assertion above cannot be satisfied by
    // a constant. These two are the operator's fork: one is an install, the other is not.
    assert_eq!(
        paths
            .require(TransportAccessClass::DriverDirect)
            .expect_err("absent")
            .kind(),
        TransportErrorKind::PathAbsent {
            class: TransportAccessClass::DriverDirect,
            reason: PathAbsence::DeviceNotPresent
        }
    );
    // And the sentence an operator actually reads no longer says the build does not know the class.
    let message = paths
        .require(TransportAccessClass::SystemLibrary)
        .expect_err("absent")
        .to_string();
    assert!(
        message.contains("runtime library is not present"),
        "the refusal does not name the reason: {message}"
    );
    assert!(
        !message.contains("not known to this build"),
        "the refusal still claims the class is unknown: {message}"
    );
    paths
        .require(TransportAccessClass::Portable)
        .expect("always available");

    // The prober is not allowed to remove the portable path either: chapter 28.3 calls it the
    // always-available fallback, so a probe that says otherwise is ignored by construction.
    let hostile =
        TransportPathSet::probe(&|_| PathAvailability::Absent(PathAbsence::DisabledByPolicy));
    assert_eq!(hostile.available(), vec![TransportAccessClass::Portable]);
}

#[test]
fn access_class_codes_round_trip_and_refuse_the_unknown() {
    let mut codes = BTreeSet::new();
    for class in TransportAccessClass::ALL {
        assert!(codes.insert(class.code()), "two classes share a code");
        assert_eq!(TransportAccessClass::from_code(class.code()), Ok(class));
    }
    assert_eq!(
        TransportAccessClass::from_code(0)
            .expect_err("zero is not a class")
            .kind(),
        TransportErrorKind::UnknownAccessClass { code: 0 }
    );
    assert!(TransportAccessClass::from_code(u16::MAX).is_err());

    let mut kinds = BTreeSet::new();
    for kind in FrameKind::ALL {
        assert!(kinds.insert(kind.code()));
        assert_eq!(FrameKind::from_code(kind.code()), Ok(kind));
    }
    assert!(FrameKind::from_code(0).is_err());
    assert!(FrameKind::from_code(u16::MAX).is_err());
}

#[test]
fn a_data_class_requiring_encryption_does_not_use_a_path_without_it() {
    let capabilities = TransportCapabilities {
        access_class: TransportAccessClass::Portable,
        max_payload_bytes: 1 << 20,
        max_block_bytes: 4_096,
        scatter_gather: true,
        remote_atomics: false,
        zero_copy_registration: false,
        encryption_in_transit: EncryptionInTransit::NotOffered,
        max_concurrent_transfers: 4,
        completion_queue_depth: 4,
    };
    assert_eq!(
        capabilities
            .admit_data_class(EncryptionRequirement::RequiredByPolicy)
            .expect_err("this path cannot encrypt")
            .kind(),
        TransportErrorKind::EgressTlsRequired
    );
    assert_eq!(
        capabilities.admit_data_class(EncryptionRequirement::NotRequired),
        Ok(EncryptionInTransit::NotOffered)
    );
}

// ---------------------------------------------------------------------------
// Authentication and negotiation
// ---------------------------------------------------------------------------

#[test]
fn hmac_matches_rfc_4231_vectors() {
    // Published vectors, not this implementation's own output. Test case 1, 2 and 3 of RFC 4231,
    // plus case 6, which is the one that exercises the "key longer than the block" branch.
    let case1 = hmac_sha256(&[0x0b; 20], b"Hi There");
    assert_eq!(
        hex(&case1),
        "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
    );
    let case2 = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
    assert_eq!(
        hex(&case2),
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    );
    let case3 = hmac_sha256(&[0xaa; 20], &[0xdd; 50]);
    assert_eq!(
        hex(&case3),
        "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe"
    );
    let case6 = hmac_sha256(
        &[0xaa; 131],
        b"Test Using Larger Than Block-Size Key - Hash Key First",
    );
    assert_eq!(
        hex(&case6),
        "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
    );
}

fn hex(bytes: &[u8; 32]) -> String {
    let mut text = String::with_capacity(64);
    for byte in bytes {
        text.push_str(&format!("{byte:02x}"));
    }
    text
}

/// A transcript for the credential tests. Both challenges, the negotiation and the identity — the
/// whole of what a proof is bound to.
fn transcript(initiator: u8, responder: u8) -> HandshakeTranscript {
    HandshakeTranscript {
        initiator_challenge: [initiator; CHALLENGE_BYTES],
        responder_challenge: [responder; CHALLENGE_BYTES],
        negotiated: NegotiatedProtocol {
            protocol_version: LOCAL_PROTOCOL_VERSION,
            state_schema_version: LOCAL_STATE_SCHEMA_VERSION,
        },
        identity: identity(7, 70),
    }
}

#[test]
fn a_wrong_or_replayed_proof_does_not_authenticate() {
    let credential = PeerCredential::new(b"a shared secret".to_vec()).expect("nonempty");
    let session = transcript(9, 11);
    let proof = credential.answer(PeerRole::Initiator, &session);
    credential
        .verify(PeerRole::Initiator, &session, &proof)
        .expect("its own answer");

    // A different challenge on either side, a different secret, a different negotiation and a
    // different identity all fail. The last two are why the proof is bound to more than a nonce.
    assert!(
        credential
            .verify(PeerRole::Initiator, &transcript(8, 11), &proof)
            .is_err()
    );
    assert!(
        credential
            .verify(PeerRole::Initiator, &transcript(9, 12), &proof)
            .is_err()
    );
    let other = PeerCredential::new(b"another secret".to_vec()).expect("nonempty");
    assert!(other.verify(PeerRole::Initiator, &session, &proof).is_err());
    let elsewhere = HandshakeTranscript {
        negotiated: NegotiatedProtocol {
            state_schema_version: LOCAL_STATE_SCHEMA_VERSION + 1,
            ..session.negotiated
        },
        ..session
    };
    assert!(
        credential
            .verify(PeerRole::Initiator, &elsewhere, &proof)
            .is_err()
    );
    let elsewhere = HandshakeTranscript {
        identity: identity(8, 70),
        ..session
    };
    assert!(
        credential
            .verify(PeerRole::Initiator, &elsewhere, &proof)
            .is_err()
    );

    assert!(PeerCredential::new(Vec::new()).is_err());
    // The secret does not appear in the debug rendering, which is how it would reach a log.
    assert!(!format!("{credential:?}").contains("shared secret"));

    assert!(constant_time_eq(&proof, &proof));
    assert!(!constant_time_eq(&proof, &[0; 32]));
}

#[test]
fn a_reflected_proof_does_not_authenticate() {
    // The 2026-08-24 finding, at the level it lives: `answer` and `verify` were one function over
    // one key with no role in the message, so the two ends of a handshake produced **the same 32
    // bytes** for one transcript. Anything either end emitted was therefore a valid proof for the
    // other, and the listener — which signed the caller's challenge before the caller had shown
    // anything — was an oracle for it.
    let credential = PeerCredential::new(b"the two ends share this".to_vec()).expect("nonempty");
    let session = transcript(0xa1, 0xb2);

    let initiator_proof = credential.answer(PeerRole::Initiator, &session);
    let responder_proof = credential.answer(PeerRole::Responder, &session);

    // The two roles do not produce the same value over one and the same transcript.
    assert_ne!(
        initiator_proof, responder_proof,
        "both roles signed the same bytes, so either proof authenticates the other end"
    );

    // Reflection, both directions, is a refusal and not a distinguishable one.
    assert_eq!(
        credential
            .verify(PeerRole::Initiator, &session, &responder_proof)
            .expect_err("the responder's proof is not an initiator's")
            .kind(),
        TransportErrorKind::PeerUnauthenticated
    );
    assert_eq!(
        credential
            .verify(PeerRole::Responder, &session, &initiator_proof)
            .expect_err("the initiator's proof is not a responder's")
            .kind(),
        TransportErrorKind::PeerUnauthenticated
    );

    // Each still verifies in its own direction, so the refusal above is the role and not a broken
    // construction.
    credential
        .verify(PeerRole::Initiator, &session, &initiator_proof)
        .expect("its own role");
    credential
        .verify(PeerRole::Responder, &session, &responder_proof)
        .expect("its own role");

    // And the role really is domain separation, not a byte appended somewhere a length could move
    // it: the tags differ and neither is a prefix of the other.
    assert_ne!(PeerRole::Initiator.tag(), PeerRole::Responder.tag());
}

#[test]
fn handshake_greeting_layout_matches_single_source_constant() {
    // The handshake body used to be four literal offsets in four functions, two of which parse
    // bytes from a peer that has not authenticated. It now comes out of the same `wire_layout!`
    // macro as the frame header, and this is the round trip that fails if the writer and the reader
    // ever disagree.
    let mut cursor = 0_usize;
    for field in GREETING_FIELDS {
        assert_eq!(
            field.offset(),
            cursor,
            "{field:?} does not start where the fields before it end"
        );
        cursor += field.width();
    }
    assert_eq!(cursor, GREETING_BYTES);
    assert_eq!(GreetingField::Challenge.width(), CHALLENGE_BYTES);

    let greeting = HandshakeGreeting {
        protocol_version: 0x1234,
        state_schema_version: 0x89ab_cdef,
        challenge: [0x5a; CHALLENGE_BYTES],
    };
    let encoded = greeting.encode();
    assert_eq!(encoded.len(), GREETING_BYTES);
    assert_eq!(
        HandshakeGreeting::decode(&encoded).expect("its own bytes"),
        greeting
    );

    // Every byte of the body reaches the decoded value: flip one and the greeting changes. A writer
    // that put a field at one offset while the reader took it from another would leave a byte that
    // changes nothing.
    for index in 0..GREETING_BYTES {
        let mut corrupted = encoded;
        let byte = corrupted.get_mut(index).expect("in range");
        *byte ^= 0x01;
        assert_ne!(
            HandshakeGreeting::decode(&corrupted).expect("still the right length"),
            greeting,
            "byte {index} of the greeting reaches no field"
        );
    }

    // A body of the wrong length is a refusal, not a prefix somebody guessed the meaning of.
    assert!(HandshakeGreeting::decode(&encoded[..GREETING_BYTES - 1]).is_err());
    let mut too_long = encoded.to_vec();
    too_long.push(0);
    assert!(HandshakeGreeting::decode(&too_long).is_err());
    assert!(decode_proof(&[0_u8; 31]).is_err());
    assert!(decode_proof(&[0_u8; 33]).is_err());
    assert_eq!(
        decode_proof(&[7_u8; 32]).expect("exactly one digest"),
        [7; 32]
    );
}

#[test]
fn version_negotiation_refuses_rather_than_downgrading() {
    assert_eq!(
        negotiate_protocol(LOCAL_PROTOCOL_VERSION),
        Ok(LOCAL_PROTOCOL_VERSION)
    );
    assert_eq!(
        negotiate_protocol(LOCAL_PROTOCOL_VERSION + 1)
            .expect_err("from the future")
            .kind(),
        TransportErrorKind::UnsupportedProtocolVersion {
            local: LOCAL_PROTOCOL_VERSION,
            peer: LOCAL_PROTOCOL_VERSION + 1
        }
    );
    assert!(negotiate_protocol(0).is_err());

    assert_eq!(
        negotiate_state_schema(LOCAL_STATE_SCHEMA_VERSION),
        Ok(LOCAL_STATE_SCHEMA_VERSION)
    );
    assert_eq!(
        negotiate_state_schema(LOCAL_STATE_SCHEMA_VERSION + 1)
            .expect_err("a different schema")
            .kind(),
        TransportErrorKind::IncompatibleStateSchemaVersion {
            local: LOCAL_STATE_SCHEMA_VERSION,
            peer: LOCAL_STATE_SCHEMA_VERSION + 1
        }
    );
}

// ---------------------------------------------------------------------------
// Egress / SSRF
// ---------------------------------------------------------------------------

/// A resolver whose answer changes between calls. That is the whole point: a policy that resolved
/// once and cached would pass the first call and fail the second, and this is what makes the
/// difference visible.
struct ScriptedResolver {
    answers: Vec<Vec<IpAddr>>,
    calls: usize,
}

impl ScriptedResolver {
    fn new(answers: Vec<Vec<IpAddr>>) -> Self {
        Self { answers, calls: 0 }
    }
}

impl EgressResolver for ScriptedResolver {
    fn resolve(&mut self, _host: &str) -> TransportResult<Vec<IpAddr>> {
        let answer = self
            .answers
            .get(self.calls)
            .cloned()
            .unwrap_or_else(|| self.answers.last().cloned().unwrap_or_default());
        self.calls += 1;
        Ok(answer)
    }
}

fn policy() -> EgressPolicy {
    EgressPolicy::new(
        &["https"],
        &["weights.example", "mirror.example"],
        TlsRequirement::RequiredWithHostnameVerification,
        FetchLimits::new(1 << 20, 30_000, 3, 1 << 30).expect("nonzero"),
    )
    .expect("a non-empty allowlist")
}

#[test]
fn egress_policy_blocks_metadata_ip() {
    let url = RequestUrl::parse("https://weights.example/model.gguf").expect("a valid url");
    let mut resolver =
        ScriptedResolver::new(vec![vec![IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254))]]);
    assert_eq!(
        policy()
            .approve(&url, &mut resolver)
            .expect_err("the metadata address")
            .kind(),
        TransportErrorKind::EgressAddressBlocked {
            class: BlockedAddressClass::Metadata
        }
    );

    // A name answering with one good address and one blocked one is refused, not partly used.
    let mut mixed = ScriptedResolver::new(vec![vec![
        IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
        IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)),
    ]]);
    assert!(policy().approve(&url, &mut mixed).is_err());

    // Every blocked class, by its own name, including the IPv4-mapped spelling of loopback that a
    // class check written only for `Ipv6Addr` would miss.
    let cases: [(IpAddr, BlockedAddressClass); 8] = [
        (
            IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
            BlockedAddressClass::Loopback,
        ),
        (
            IpAddr::V4(Ipv4Addr::new(169, 254, 1, 1)),
            BlockedAddressClass::LinkLocal,
        ),
        (
            IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)),
            BlockedAddressClass::Private,
        ),
        (
            IpAddr::V4(Ipv4Addr::new(100, 64, 0, 1)),
            BlockedAddressClass::Private,
        ),
        (
            IpAddr::V4(Ipv4Addr::new(0, 0, 0, 0)),
            BlockedAddressClass::Unspecified,
        ),
        (
            IpAddr::V6(Ipv6Addr::LOCALHOST),
            BlockedAddressClass::Loopback,
        ),
        (
            IpAddr::V6(
                "::ffff:127.0.0.1"
                    .parse::<Ipv6Addr>()
                    .expect("a mapped address"),
            ),
            BlockedAddressClass::Loopback,
        ),
        (
            IpAddr::V6(
                "fd00:ec2::254"
                    .parse::<Ipv6Addr>()
                    .expect("the ipv6 metadata address"),
            ),
            BlockedAddressClass::Metadata,
        ),
    ];
    for (address, expected) in cases {
        assert_eq!(
            blocked_class(address),
            Some(expected),
            "{address} misclassified"
        );
    }
    // A public address is not in a blocked class — and that is not the same as being allowed.
    assert_eq!(
        blocked_class(IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))),
        None
    );

    // An explicitly permitted administrative endpoint is the documented exception, and it takes a
    // deliberate entry rather than a flag.
    let mut permitted = policy();
    permitted.permit_address(IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)));
    let mut resolver =
        ScriptedResolver::new(vec![vec![IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254))]]);
    assert!(permitted.approve(&url, &mut resolver).is_ok());
}

#[test]
fn egress_policy_blocks_redirect_outside_allowlist() {
    let good = IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34));
    let mut resolver = ScriptedResolver::new(vec![vec![good]]);

    // A redirect to a host that is not on the allowlist.
    let refusal = policy()
        .approve_redirect("https://evil.example/payload", 0, &mut resolver)
        .expect_err("not on the allowlist");
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::EgressRedirectOutsideAllowlist
    );
    // The original reason is kept, so the audit record says *why* it was outside.
    use std::error::Error;
    let cause = refusal
        .source()
        .expect("kept")
        .downcast_ref::<TransportError>()
        .expect("a TransportError");
    assert_eq!(cause.kind(), TransportErrorKind::EgressHostNotAllowed);

    // A redirect to an allowlisted host is fine.
    assert!(
        policy()
            .approve_redirect("https://mirror.example/payload", 0, &mut resolver)
            .is_ok()
    );
    // A redirect to a scheme change is not.
    assert!(
        policy()
            .approve_redirect("http://mirror.example/payload", 0, &mut resolver)
            .is_err()
    );
    // Nor is one whose authority hides the real host behind userinfo.
    assert!(
        policy()
            .approve_redirect(
                "https://mirror.example@169.254.169.254/payload",
                0,
                &mut resolver
            )
            .is_err()
    );
    // And the count is bounded.
    assert_eq!(
        policy()
            .approve_redirect("https://mirror.example/x", 3, &mut resolver)
            .expect_err("four redirects")
            .kind(),
        TransportErrorKind::EgressRedirectLimitExceeded { limit: 3 }
    );
}

#[test]
fn egress_policy_revalidates_dns_per_connection() {
    // The classic rebind: the first answer is a public address and the second is the metadata
    // service. A policy that resolved once and reused the answer would allow the second connection.
    let url = RequestUrl::parse("https://weights.example/model.gguf").expect("valid");
    let mut resolver = ScriptedResolver::new(vec![
        vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))],
        vec![IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254))],
        vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))],
    ]);
    let policy = policy();

    let first = policy
        .approve(&url, &mut resolver)
        .expect("a public address");
    assert_eq!(first.address, IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)));

    let second = policy
        .approve(&url, &mut resolver)
        .expect_err("the name now answers with the metadata address");
    assert_eq!(
        second.kind(),
        TransportErrorKind::EgressAddressBlocked {
            class: BlockedAddressClass::Metadata
        }
    );

    // A redirect resolves again too, which is the second half of "per connection".
    let third = policy
        .approve_redirect("https://weights.example/other", 0, &mut resolver)
        .expect("the third answer is public again");
    assert_eq!(third.address, IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)));
    assert_eq!(resolver.calls, 3, "the policy resolved once per attempt");
}

#[test]
fn egress_limits_and_quarantine() {
    let policy = policy();
    policy.check_body(1_000, 10).expect("small and quick");
    assert!(matches!(
        policy
            .check_body((1 << 20) + 1, 10)
            .expect_err("over the size limit")
            .kind(),
        TransportErrorKind::EgressSizeLimitExceeded { .. }
    ));
    assert!(matches!(
        policy
            .check_body(10, 30_001)
            .expect_err("over the time limit")
            .kind(),
        TransportErrorKind::EgressTimeLimitExceeded { .. }
    ));

    // Quarantine: the bytes leave only against the digest the caller declared.
    let held = Quarantine::new(b"the weights".to_vec());
    let digest = held.digest();
    assert_eq!(
        Quarantine::new(b"the weights".to_vec())
            .publish(&[0; 32])
            .expect_err("a digest nobody computed")
            .kind(),
        TransportErrorKind::EgressDigestMismatch
    );
    assert_eq!(
        Quarantine::new(b"the weights".to_vec())
            .publish(&digest)
            .expect("the declared digest"),
        b"the weights".to_vec()
    );
    // One flipped byte is a different digest.
    assert!(
        Quarantine::new(b"the weighto".to_vec())
            .publish(&digest)
            .is_err()
    );

    // Zero is not "unlimited".
    assert!(FetchLimits::new(0, 1, 1, 1).is_err());
    assert!(FetchLimits::new(1, 0, 1, 1).is_err());
    assert!(FetchLimits::new(1, 1, 1, 0).is_err());
    assert!(
        EgressPolicy::new(
            &[],
            &["a"],
            TlsRequirement::NotRequired,
            FetchLimits::new(1, 1, 1, 1).expect("ok")
        )
        .is_err()
    );
}

#[test]
fn url_parser_refuses_what_it_does_not_understand() {
    assert!(RequestUrl::parse("https://host.example/path").is_ok());
    assert_eq!(
        RequestUrl::parse("https://host.example:8443/p")
            .expect("valid")
            .port(),
        Some(8_443)
    );
    assert_eq!(
        RequestUrl::parse("https://[::1]:8443/p")
            .expect("valid")
            .host(),
        "::1"
    );
    for hostile in [
        "",
        "host.example/path",
        "https:///path",
        "https://user@host.example/",
        "https://host.example:99999/",
        "ht tps://host.example/",
        "https://host.example/\u{7f}",
        "https://хост.example/",
    ] {
        assert!(
            RequestUrl::parse(hostile).is_err(),
            "{hostile:?} parsed as a url"
        );
    }
    // A url longer than the bound.
    let long = format!("https://host.example/{}", "a".repeat(4_096));
    assert!(RequestUrl::parse(&long).is_err());
}
