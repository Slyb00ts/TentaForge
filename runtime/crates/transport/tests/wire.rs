// =============================================================================
// File: wire.rs
// Description: The socket half of the card's evidence. Every test here puts bytes on a real TCP
//              connection; none of them hands a pre-built struct to a mock.
// =============================================================================

mod common;

use common::{SECRET, config, connected, contract, gate, identity, serve_once, ticket, write_raw};
use std::io::Write;
use std::net::TcpStream;
use tenta_transport::access::{PointToPointTransport, ReceiveRequest};
use tenta_transport::auth::{LOCAL_PROTOCOL_VERSION, LOCAL_STATE_SCHEMA_VERSION};
use tenta_transport::frame::TransferIdentity;
use tenta_transport::frame::{
    BlockChecksum, FrameFlags, FrameHeader, FrameKind, IdempotencyKey, MAX_CONTROL_PAYLOAD_BYTES,
};
use tenta_transport::plane::{ControlEpoch, FencingToken, LogicalTime};
use tenta_transport::portable::{
    PortableConnection, PortableListener, PortableTransport, ReceiveGuard,
};
use tenta_transport::registration::{
    BufferRef, RegistrationTable, RemoteAccess, RemotePermissions,
};
use tenta_transport::transfer::{AssemblerLimits, Idempotent, OutboundSend, SendRequest};
use tenta_transport::{TransportErrorKind, frame};

const SERVED: (u64, u64) = (7, 70);

fn send(payload: Vec<u8>, transfer: u64) -> OutboundSend {
    let served = identity(SERVED.0, SERVED.1);
    OutboundSend::Idempotent(
        SendRequest::<Idempotent>::new(ticket(served), contract(), transfer, payload, 5_000)
            .expect("a valid send"),
    )
}

/// The flags a data frame has to carry: this transfer's retry semantics, declared by the sender.
fn data_flags() -> FrameFlags {
    FrameFlags::for_semantics(tenta_transport::SendSemanticsKind::Idempotent)
}

fn fencing() -> FencingToken {
    FencingToken::new(ControlEpoch::from_raw(2), common::node(1))
}

/// A registration table with one live lease, for the guarded receive path.
fn leased(deadline: u64) -> (RegistrationTable, tenta_transport::RegistrationLeaseId) {
    let table = RegistrationTable::new(1 << 20);
    let record = table
        .register(
            BufferRef::new(1, 8_192).expect("nonzero"),
            RemoteAccess {
                permissions: RemotePermissions::read_only(),
                offset: 0,
                length: 4_096,
            },
        )
        .expect("within budget");
    let lease = table
        .acquire_lease(record.id(), fencing(), LogicalTime::from_raw(deadline))
        .expect("live");
    (table, lease.id())
}

#[test]
fn a_transfer_round_trips_over_a_real_socket() {
    let served = identity(SERVED.0, SERVED.1);
    let mut pair = connected(served, served, SECRET, SECRET).expect("both ends authenticate");
    assert_eq!(
        pair.client.negotiated().protocol_version,
        LOCAL_PROTOCOL_VERSION
    );

    // 512 bytes at a 64-byte block size: eight frames, each with its own checksum.
    let payload: Vec<u8> = (0..512_u32).map(|index| (index % 251) as u8).collect();
    let ticket = pair
        .client
        .send_transfer(&send(payload.clone(), 1), fencing())
        .expect("the bytes went out");
    assert_eq!(ticket.frames(), 8);
    assert_eq!(ticket.bytes(), 512);

    let received = pair.server.receive_transfer().expect("the bytes arrived");
    assert_eq!(received.bytes(), payload.as_slice());
    assert_eq!(received.identity(), served);
    assert_eq!(pair.server.exposed_payload_bytes(), 512);
    assert_eq!(pair.server.deliveries(), 1);
}

#[test]
fn unauthenticated_peer_is_refused_before_payload_visible() {
    let served = identity(SERVED.0, SERVED.1);
    // The client holds a different secret. Everything else about it is correct.
    let refusal = connected(served, served, SECRET, b"the wrong secret")
        .expect_err("the proofs do not check out");
    let (client_error, server_error) = refusal;

    // The client refuses the server's proof first, and the server refuses the client's.
    let client_kind = client_error.map(|error| error.kind());
    let server_kind = server_error.map(|error| error.kind());
    assert!(
        client_kind == Some(TransportErrorKind::PeerUnauthenticated)
            || server_kind == Some(TransportErrorKind::PeerUnauthenticated),
        "neither end refused the peer: client={client_kind:?} server={server_kind:?}"
    );

    // And structurally: `accept` returned before a `PortableConnection` existed, so there is no
    // assembler on the server and no `ReceivedPayload` was ever constructed. The next test proves
    // the same property with a counter, on a connection that *does* exist.
    //
    // The stronger version: a client that authenticates badly and then writes a whole valid
    // transfer anyway gets nothing through.
    let (address, handle) = serve_once(config(served, SECRET), 0x0BAD_0001);
    let mut raw = TcpStream::connect(address).expect("the listener is up");
    let hello = {
        let mut body = Vec::new();
        body.extend_from_slice(&LOCAL_PROTOCOL_VERSION.to_be_bytes());
        body.extend_from_slice(&LOCAL_STATE_SCHEMA_VERSION.to_be_bytes());
        body.extend_from_slice(&[0x11_u8; 32]);
        body
    };
    write_raw(
        &mut raw,
        &encoded(FrameKind::Hello, served, 0, 0, 1, &hello),
    );
    // Skip reading the server's HelloAck; answer with a proof that is simply wrong, then push a
    // full data frame straight behind it.
    let bogus_proof = [0x22_u8; 32];
    let mut hostile = encoded(FrameKind::Ack, served, 0, 0, 1, &bogus_proof);
    hostile.extend_from_slice(&encoded(
        FrameKind::Data,
        served,
        2,
        0,
        1,
        b"secret payload",
    ));
    // The server may already have closed by the time this is written; either is a refusal.
    drop(raw.write_all(&hostile));
    drop(raw.flush());

    let outcome = handle.join().expect("no panic");
    let kind = outcome
        .map(|_| ())
        .expect_err("the peer never authenticated");
    assert_eq!(kind.kind(), TransportErrorKind::PeerUnauthenticated);
}

#[test]
fn tenant_mismatch_is_refused_before_payload_visible() {
    let served = identity(SERVED.0, SERVED.1);
    let mut pair = connected(served, served, SECRET, SECRET).expect("authenticated");

    // A frame that authenticated as tenant 7 and then claims tenant 8. Written as bytes onto the
    // established socket, which is the only way this attack exists.
    let other = identity(8, SERVED.1);
    let payload = b"a payload the caller must never see".to_vec();
    let bytes = encoded(FrameKind::Data, other, 2, 0, 1, &payload);
    write_raw(pair.client.stream_mut(), &bytes);

    let refusal = pair
        .server
        .receive_transfer()
        .expect_err("tenant 8 is not this connection's tenant");
    assert_eq!(refusal.kind(), TransportErrorKind::TenantMismatch);
    // The number that says "no byte was visible": it is incremented in exactly one place, where a
    // `ReceivedPayload` is built.
    assert_eq!(pair.server.exposed_payload_bytes(), 0);
    assert_eq!(pair.server.deliveries(), 0);

    // The same again for the security context, so neither half is carrying the other.
    let mut pair = connected(served, served, SECRET, SECRET).expect("authenticated");
    let other_context = identity(SERVED.0, 71);
    let bytes = encoded(FrameKind::Data, other_context, 3, 0, 1, &payload);
    write_raw(pair.client.stream_mut(), &bytes);
    assert_eq!(
        pair.server
            .receive_transfer()
            .expect_err("context 71 is not this connection's")
            .kind(),
        TransportErrorKind::SecurityContextMismatch
    );
    assert_eq!(pair.server.exposed_payload_bytes(), 0);
}

#[test]
fn expired_lease_is_refused_before_payload_visible() {
    let served = identity(SERVED.0, SERVED.1);
    let mut pair = connected(served, served, SECRET, SECRET).expect("authenticated");
    let gate = gate(served);
    let (table, lease) = leased(10);

    // A whole, valid transfer is on the wire before the receive is even attempted.
    let payload = b"an entirely valid payload".to_vec();
    pair.client
        .send_transfer(&send(payload.clone(), 1), fencing())
        .expect("sent");

    // The lease expired at logical time 10. The guarded receive checks it first and returns
    // without reading a byte off the socket.
    let refusal = pair
        .server
        .receive_transfer_guarded(&ReceiveGuard {
            gate: &gate,
            registrations: &table,
            lease,
            now: LogicalTime::from_raw(10),
        })
        .expect_err("the lease is expired");
    assert!(matches!(
        refusal.kind(),
        TransportErrorKind::LeaseExpired { .. }
    ));
    assert_eq!(pair.server.exposed_payload_bytes(), 0);

    // With a live lease the very same bytes, still sitting in the socket buffer, are delivered.
    // That is what makes the refusal above a decision rather than a broken connection.
    let received = pair
        .server
        .receive_transfer_guarded(&ReceiveGuard {
            gate: &gate,
            registrations: &table,
            lease,
            now: LogicalTime::from_raw(9),
        })
        .expect("the lease is live");
    assert_eq!(received.bytes(), payload.as_slice());
    assert_eq!(pair.server.exposed_payload_bytes(), payload.len() as u64);
}

#[test]
fn a_fenced_epoch_is_refused_before_payload_visible() {
    let served = identity(SERVED.0, SERVED.1);
    let mut pair = connected(served, served, SECRET, SECRET).expect("authenticated");
    let mut gate = gate(served);
    gate.apply(
        &tenta_transport::plane::ControlMessage {
            epoch: ControlEpoch::from_raw(3),
            decision: tenta_transport::plane::ControlDecision::Fence {
                fenced_through: ControlEpoch::from_raw(2),
            },
            payload: tenta_transport::plane::ControlPayload::new(Vec::new()).expect("empty"),
        },
        LogicalTime::from_raw(1),
    )
    .expect("newer");
    let (table, lease) = leased(1_000);

    // The sender is still using epoch 2, which has just been fenced.
    pair.client
        .send_transfer(
            &send(b"a write from a fenced writer".to_vec(), 1),
            fencing(),
        )
        .expect("the bytes went out");

    let refusal = pair
        .server
        .receive_transfer_guarded(&ReceiveGuard {
            gate: &gate,
            registrations: &table,
            lease,
            now: LogicalTime::from_raw(1),
        })
        .expect_err("epoch 2 is fenced");
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::FencedEpoch {
            fencing: 2,
            current: 2
        }
    );
    assert_eq!(pair.server.exposed_payload_bytes(), 0);
}

#[test]
fn incompatible_state_schema_version_refuses_transfer() {
    let served = identity(SERVED.0, SERVED.1);
    let (address, handle) = serve_once(config(served, SECRET), 0x0005_C4E1);

    // A peer from a build with a different state-block schema. The bytes are the real Hello, with
    // one field changed.
    let mut raw = TcpStream::connect(address).expect("the listener is up");
    let mut hello = Vec::new();
    hello.extend_from_slice(&LOCAL_PROTOCOL_VERSION.to_be_bytes());
    hello.extend_from_slice(&(LOCAL_STATE_SCHEMA_VERSION + 1).to_be_bytes());
    hello.extend_from_slice(&[0x33_u8; 32]);
    write_raw(
        &mut raw,
        &encoded(FrameKind::Hello, served, 0, 0, 1, &hello),
    );

    let refusal = handle
        .join()
        .expect("no panic")
        .map(|_| ())
        .expect_err("the schemas differ");
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::IncompatibleStateSchemaVersion {
            local: LOCAL_STATE_SCHEMA_VERSION,
            peer: LOCAL_STATE_SCHEMA_VERSION + 1,
        }
    );
    // The refusal is the end of the connection, not a downgrade: nothing was transferred and the
    // error says the connection is what is invalidated.
    assert_eq!(
        refusal.invalidates(),
        tenta_transport::ResourceInvalidation::Connection
    );
}

#[test]
fn an_unknown_protocol_version_is_refused_not_downgraded() {
    let served = identity(SERVED.0, SERVED.1);
    let (address, handle) = serve_once(config(served, SECRET), 0x0000_0501);
    let mut raw = TcpStream::connect(address).expect("up");
    let mut hello = Vec::new();
    hello.extend_from_slice(&(LOCAL_PROTOCOL_VERSION + 5).to_be_bytes());
    hello.extend_from_slice(&LOCAL_STATE_SCHEMA_VERSION.to_be_bytes());
    hello.extend_from_slice(&[0x44_u8; 32]);
    write_raw(
        &mut raw,
        &encoded(FrameKind::Hello, served, 0, 0, 1, &hello),
    );
    assert_eq!(
        handle
            .join()
            .expect("no panic")
            .map(|_| ())
            .expect_err("from the future")
            .kind(),
        TransportErrorKind::UnsupportedProtocolVersion {
            local: LOCAL_PROTOCOL_VERSION,
            peer: LOCAL_PROTOCOL_VERSION + 5,
        }
    );
}

#[test]
fn control_plane_rejects_bulk_payload_on_the_wire() {
    let served = identity(SERVED.0, SERVED.1);
    let mut pair = connected(served, served, SECRET, SECRET).expect("authenticated");

    // A control frame carrying a data-plane-sized body. `encode_frame` will not build one, so the
    // header is sealed by hand and the bytes are pushed onto the socket — which is exactly what a
    // peer that does not use this crate would do.
    let bulk = vec![0x5a_u8; MAX_CONTROL_PAYLOAD_BYTES as usize + 1];
    let bytes = encoded(FrameKind::Control, served, 9, 0, 1, &bulk);
    write_raw(pair.client.stream_mut(), &bytes);

    let refusal = pair
        .server
        .receive_control()
        .expect_err("the control plane does not carry bulk");
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::ControlPayloadTooLarge {
            declared: MAX_CONTROL_PAYLOAD_BYTES + 1,
            limit: MAX_CONTROL_PAYLOAD_BYTES,
        }
    );
}

#[test]
fn a_corrupted_block_is_refused_and_nothing_partial_is_delivered() {
    let served = identity(SERVED.0, SERVED.1);
    let mut pair = connected(served, served, SECRET, SECRET).expect("authenticated");

    // Two frames of a three-frame transfer, the second with a payload that does not match its
    // checksum. The header is intact; only the body was tampered with in flight.
    let payload = vec![7_u8; 192];
    let idempotency = IdempotencyKey::derive(served, 4, &payload);
    let mut wire = Vec::new();
    for sequence in 0..3_u64 {
        let block = vec![7_u8; 64];
        let mut header = FrameHeader {
            protocol_version: LOCAL_PROTOCOL_VERSION,
            kind: FrameKind::Data,
            flags: data_flags(),
            epoch: 2,
            identity: served,
            transfer: 4,
            sequence,
            total_frames: 3,
            payload_length: 64,
            idempotency,
            payload_checksum: BlockChecksum::of(&block),
        };
        if sequence == 1 {
            // Claim the checksum of a different block.
            header.payload_checksum = BlockChecksum::of(&[9_u8; 64]);
        }
        wire.extend_from_slice(&header.encode().expect("seals"));
        wire.extend_from_slice(&block);
    }
    write_raw(pair.client.stream_mut(), &wire);

    let refusal = pair
        .server
        .receive_transfer()
        .expect_err("block 1 does not match its checksum");
    // The outer refusal is what the caller needs to act on — one of three frames arrived, so the
    // transfer is partial — and the block-level cause is kept underneath it rather than replaced.
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::PartialTransfer {
            expected: 3,
            received: 1
        }
    );
    let cause = std::error::Error::source(&refusal)
        .expect("the block-level refusal is kept")
        .downcast_ref::<tenta_transport::TransportError>()
        .expect("still a TransportError");
    assert_eq!(cause.kind(), TransportErrorKind::PayloadChecksumMismatch);
    assert_eq!(pair.server.exposed_payload_bytes(), 0);
}

#[test]
fn a_dropped_connection_mid_transfer_is_a_named_refusal() {
    let served = identity(SERVED.0, SERVED.1);
    let mut pair = connected(served, served, SECRET, SECRET).expect("authenticated");

    // Three frames announced, one sent, then the connection really goes away.
    let block = vec![3_u8; 64];
    let header = FrameHeader {
        protocol_version: LOCAL_PROTOCOL_VERSION,
        kind: FrameKind::Data,
        flags: data_flags(),
        epoch: 2,
        identity: served,
        transfer: 5,
        sequence: 0,
        total_frames: 3,
        payload_length: 64,
        idempotency: IdempotencyKey::derive(served, 5, &[3_u8; 192]),
        payload_checksum: BlockChecksum::of(&block),
    };
    let mut wire = header.encode().expect("seals").to_vec();
    wire.extend_from_slice(&block);
    write_raw(pair.client.stream_mut(), &wire);
    drop(pair.client);

    let refusal = pair
        .server
        .receive_transfer()
        .expect_err("one of three frames arrived");
    assert!(
        matches!(
            refusal.kind(),
            TransportErrorKind::PartialTransfer { .. } | TransportErrorKind::TruncatedFrame { .. }
        ),
        "unexpected refusal: {refusal:?}"
    );
    // The one frame that arrived is not handed over as if it were the transfer.
    assert_eq!(pair.server.exposed_payload_bytes(), 0);
}

/// Builds a whole frame's bytes with the header sealed but the limits *not* enforced, so a test can
/// put on the wire something the crate's own writer would refuse to produce.
fn encoded(
    kind: FrameKind,
    identity: tenta_transport::TransferIdentity,
    transfer: u64,
    sequence: u64,
    total_frames: u64,
    payload: &[u8],
) -> Vec<u8> {
    let header = FrameHeader {
        protocol_version: LOCAL_PROTOCOL_VERSION,
        kind,
        flags: if kind == FrameKind::Data {
            data_flags()
        } else {
            FrameFlags::NONE
        },
        epoch: 2,
        identity,
        transfer: transfer.max(1),
        sequence,
        total_frames,
        payload_length: u32::try_from(payload.len()).expect("test payloads fit"),
        idempotency: IdempotencyKey::derive(identity, transfer.max(1), payload),
        payload_checksum: BlockChecksum::of(payload),
    };
    let mut bytes = header.encode().expect("the header seals").to_vec();
    bytes.extend_from_slice(payload);
    assert_eq!(bytes.len(), frame::HEADER_BYTES + payload.len());
    bytes
}

// ---------------------------------------------------------------------------
// The handshake, after the 2026-08-24 verification
// ---------------------------------------------------------------------------

/// Reads one whole frame off a raw socket, the way a peer that does not use this crate would.
fn read_raw(stream: &mut TcpStream) -> (FrameHeader, Vec<u8>) {
    tenta_transport::portable::read_frame(stream).expect("a whole frame")
}

/// Writes a handshake greeting onto a raw socket under the given frame kind.
fn write_greeting(stream: &mut TcpStream, kind: FrameKind, id: TransferIdentity, body: &[u8]) {
    write_raw(stream, &encoded(kind, id, 0, 0, 1, body));
}

#[test]
fn a_reflected_server_proof_does_not_authenticate() {
    // The blocker of 2026-08-24. `answer` was one function over one key with no role in the
    // message, so the value the listener produced was **the same value** the caller had to
    // produce. An adversary holding no secret could take a proof the listener emitted and present
    // it as its own.
    //
    // Both listeners are seeded identically, so the challenge the responder picks is the same on
    // both connections and the transcript of the second is byte-for-byte the transcript of the
    // first. That is what makes the captured proof replayable at all — without it the replay would
    // fail for the boring reason that the nonces differ.
    const SEED: u64 = 0x0FEE_1DEA;
    let served = identity(SERVED.0, SERVED.1);
    let our_challenge = [0xc1_u8; 32];

    // Phase 1 — the capture. The portable path is plaintext, which the card declares, so every
    // byte below is a byte an on-path observer sees. It is produced by a real handshake against a
    // real listener rather than by calling the credential, so what is replayed in phase 2 is what
    // actually goes over the wire.
    let (address, handle) = serve_once(config(served, SECRET), SEED);
    let mut honest = TcpStream::connect(address).expect("the listener is up");
    let greeting = {
        let mut body = Vec::new();
        body.extend_from_slice(&LOCAL_PROTOCOL_VERSION.to_be_bytes());
        body.extend_from_slice(&LOCAL_STATE_SCHEMA_VERSION.to_be_bytes());
        body.extend_from_slice(&our_challenge);
        body
    };
    write_greeting(&mut honest, FrameKind::Hello, served, &greeting);
    let (hello_ack, hello_ack_body) = read_raw(&mut honest);
    assert_eq!(hello_ack.kind, FrameKind::HelloAck);
    // The listener's second message carries a greeting and **nothing else**. If it still carried a
    // proof, this body would be 32 bytes longer — and the listener would still be the signing
    // oracle this test exists to close.
    assert_eq!(
        hello_ack_body.len(),
        tenta_transport::auth::GREETING_BYTES,
        "the listener answered an unauthenticated caller with something longer than a greeting"
    );
    let their_greeting =
        tenta_transport::auth::HandshakeGreeting::decode(&hello_ack_body).expect("a greeting");

    let session = tenta_transport::auth::HandshakeTranscript {
        initiator_challenge: our_challenge,
        responder_challenge: their_greeting.challenge,
        negotiated: tenta_transport::auth::NegotiatedProtocol {
            protocol_version: their_greeting.protocol_version,
            state_schema_version: their_greeting.state_schema_version,
        },
        identity: served,
    };
    let credential = tenta_transport::auth::PeerCredential::new(SECRET.to_vec()).expect("nonempty");
    let our_proof = credential.answer(tenta_transport::auth::PeerRole::Initiator, &session);
    write_greeting(&mut honest, FrameKind::Ack, served, &our_proof);
    let (auth_ack, captured_proof) = read_raw(&mut honest);
    assert_eq!(auth_ack.kind, FrameKind::AuthAck);
    assert_eq!(captured_proof.len(), 32);
    handle
        .join()
        .expect("no panic")
        .expect("the honest client authenticated");

    // Phase 2 — the reflection. The adversary holds the captured 32 bytes and nothing else: no
    // secret, no credential. It opens its own connection and offers them as its own proof.
    let (address, handle) = serve_once(config(served, SECRET), SEED);
    let mut adversary = TcpStream::connect(address).expect("the listener is up");
    write_greeting(&mut adversary, FrameKind::Hello, served, &greeting);
    let (_, replayed_ack) = read_raw(&mut adversary);
    let replayed =
        tenta_transport::auth::HandshakeGreeting::decode(&replayed_ack).expect("a greeting");
    assert_eq!(
        replayed.challenge, their_greeting.challenge,
        "the two listeners disagree, so this run would not have tested the replay"
    );
    write_greeting(&mut adversary, FrameKind::Ack, served, &captured_proof);

    let refusal = handle
        .join()
        .expect("no panic")
        .map(|_| ())
        .expect_err("a responder's proof is not an initiator's");
    assert_eq!(refusal.kind(), TransportErrorKind::PeerUnauthenticated);
    // And the reflection really was the only thing wrong with it: the same transcript, signed in
    // the initiator's role, is accepted.
    assert_ne!(
        captured_proof.as_slice(),
        credential
            .answer(tenta_transport::auth::PeerRole::Initiator, &session)
            .as_slice()
    );
}

#[test]
fn a_handshake_frame_cannot_claim_a_data_plane_payload() {
    // A handshake frame is parsed before the peer has proved anything. Until 2026-08-24 it was
    // given the data-plane limit, so an anonymous caller could make the listener reserve a
    // megabyte per connection for a body that cannot exceed the greeting's length.
    let served = identity(SERVED.0, SERVED.1);
    let (address, handle) = serve_once(config(served, SECRET), 0x0BEE_F001);
    let mut raw = TcpStream::connect(address).expect("the listener is up");
    let header = FrameHeader {
        protocol_version: LOCAL_PROTOCOL_VERSION,
        kind: FrameKind::Hello,
        flags: FrameFlags::NONE,
        epoch: 0,
        identity: served,
        transfer: 1,
        sequence: 0,
        total_frames: 1,
        payload_length: u32::try_from(frame::MAX_FRAME_PAYLOAD_BYTES).expect("fits"),
        idempotency: IdempotencyKey::from_bytes([0x31; 32]),
        payload_checksum: BlockChecksum::of(&[]),
    };
    // Only the header goes out. If the listener were going to reserve the declared megabyte, it
    // would do it here, before reading a byte of body.
    write_raw(&mut raw, &header.encode().expect("the header seals"));

    let refusal = handle
        .join()
        .expect("no panic")
        .map(|_| ())
        .expect_err("a handshake frame does not carry a megabyte");
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::PayloadTooLarge {
            declared: frame::MAX_FRAME_PAYLOAD_BYTES,
            limit: frame::MAX_HANDSHAKE_PAYLOAD_BYTES,
        }
    );
    const { assert!(frame::MAX_HANDSHAKE_PAYLOAD_BYTES < frame::MAX_CONTROL_PAYLOAD_BYTES) };
}

#[test]
fn a_frame_from_a_negotiated_version_this_connection_did_not_agree_is_refused() {
    // `negotiate_protocol` guards the handshake, which is chapter 28's "negotiated per connection".
    // Until 2026-08-24 nothing compared the per-frame field with the result, so this frame was
    // assembled and delivered.
    let served = identity(SERVED.0, SERVED.1);
    let mut pair = connected(served, served, SECRET, SECRET).expect("authenticated");
    let payload = b"bytes under a version nobody negotiated".to_vec();
    let header = FrameHeader {
        protocol_version: LOCAL_PROTOCOL_VERSION + 7,
        kind: FrameKind::Data,
        flags: data_flags(),
        epoch: 2,
        identity: served,
        transfer: 6,
        sequence: 0,
        total_frames: 1,
        payload_length: u32::try_from(payload.len()).expect("fits"),
        idempotency: IdempotencyKey::derive(served, 6, &payload),
        payload_checksum: BlockChecksum::of(&payload),
    };
    let mut wire = header.encode().expect("the header seals").to_vec();
    wire.extend_from_slice(&payload);
    write_raw(pair.client.stream_mut(), &wire);

    let refusal = pair
        .server
        .receive_transfer()
        .expect_err("version 8 was never negotiated on this connection");
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::UnsupportedProtocolVersion {
            local: LOCAL_PROTOCOL_VERSION,
            peer: LOCAL_PROTOCOL_VERSION + 7,
        }
    );
    assert_eq!(pair.server.exposed_payload_bytes(), 0);
}

#[test]
fn a_lease_whose_own_token_is_fenced_is_refused_before_payload_visible() {
    // The fence used to be decided from `header.epoch` alone — a number the **sender** writes. A
    // superseded writer that stamped a live epoch was therefore admitted, and the receiver's own
    // authority, the token on its lease, was never read at all.
    let served = identity(SERVED.0, SERVED.1);
    let mut pair = connected(served, served, SECRET, SECRET).expect("authenticated");
    let mut gate = gate(served);
    gate.apply(
        &tenta_transport::plane::ControlMessage {
            epoch: ControlEpoch::from_raw(3),
            decision: tenta_transport::plane::ControlDecision::Fence {
                fenced_through: ControlEpoch::from_raw(2),
            },
            payload: tenta_transport::plane::ControlPayload::new(Vec::new()).expect("empty"),
        },
        LogicalTime::from_raw(1),
    )
    .expect("newer");

    // The lease was taken under epoch 2, which is now fenced. The frames declare epoch 5, which is
    // not — so the per-frame check passes and only the lease's own token refuses.
    let (table, lease) = leased(1_000);
    pair.client
        .send_transfer(
            &send(b"a write under a fenced lease".to_vec(), 1),
            FencingToken::new(ControlEpoch::from_raw(5), common::node(1)),
        )
        .expect("the bytes went out");

    let refusal = pair
        .server
        .receive_transfer_guarded(&ReceiveGuard {
            gate: &gate,
            registrations: &table,
            lease,
            now: LogicalTime::from_raw(1),
        })
        .expect_err("the lease's token is fenced");
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::FencedEpoch {
            fencing: 2,
            current: 2
        }
    );
    assert_eq!(pair.server.exposed_payload_bytes(), 0);
}

// ---------------------------------------------------------------------------
// `PointToPointTransport`, driven through the trait chapter 28.1 declares
// ---------------------------------------------------------------------------

/// Wraps a handshaken pair in the adapter the card's deliverable names first.
///
/// Until 2026-08-24 nothing in the workspace constructed a [`PortableTransport`] or a
/// [`ReceiveRequest`], so the trait's four methods and the inbox behind them had no caller and no
/// coverage. Everything below drives them.
fn transport_pair(limits: AssemblerLimits) -> (PortableTransport, PortableTransport) {
    let served = identity(SERVED.0, SERVED.1);
    let mut server_config = config(served, SECRET);
    server_config.limits = limits;
    let mut client_config = config(served, SECRET);
    client_config.limits = limits;

    let listener = PortableListener::bind(("127.0.0.1", 0), server_config.clone()).expect("bind");
    let address = listener.local_address().expect("an assigned port");
    let handle = std::thread::spawn(move || {
        let mut challenges = tenta_transport::auth::SeededChallenges::new(0x00A1_1CE0);
        listener.accept(&mut challenges)
    });
    let mut challenges = tenta_transport::auth::SeededChallenges::new(0x0000_B0B0);
    let client = PortableConnection::connect(address, &client_config, &mut challenges)
        .expect("the client authenticated");
    let server = handle
        .join()
        .expect("no panic")
        .expect("the server authenticated");
    (
        PortableTransport::new(client, &client_config).expect("a valid configuration"),
        PortableTransport::new(server, &server_config).expect("a valid configuration"),
    )
}

fn receive_request(limits: AssemblerLimits, deadline_ms: u64) -> ReceiveRequest {
    ReceiveRequest {
        expected: identity(SERVED.0, SERVED.1),
        limits,
        contract: contract(),
        deadline_ms,
        writer: common::node(1),
    }
}

#[test]
fn the_point_to_point_trait_moves_a_transfer_over_a_socket() {
    let limits = common::limits();
    let (client, server) = transport_pair(limits);

    // `capabilities` — declared, not inferred from the class.
    let capabilities = client.capabilities();
    assert_eq!(
        capabilities.access_class,
        tenta_transport::TransportAccessClass::Portable
    );
    assert!(!capabilities.zero_copy_registration);
    assert_eq!(
        capabilities.encryption_in_transit,
        tenta_transport::EncryptionInTransit::NotOffered
    );

    // `register` — the pin budget moves, and the record is whole.
    let registration = client
        .register(
            BufferRef::new(9, 8_192).expect("nonzero"),
            RemoteAccess {
                permissions: RemotePermissions::read_only(),
                offset: 0,
                length: 4_096,
            },
        )
        .expect("within budget");
    assert!(registration.is_whole());
    assert_eq!(client.registrations().pinned_bytes(), 4_096);

    // `send` and `receive` — 512 bytes at a 64-byte block size, so eight frames really cross.
    let payload: Vec<u8> = (0..512_u32).map(|index| (index % 251) as u8).collect();
    let sent = client
        .send(send(payload.clone(), 1))
        .expect("bytes went out");
    assert_eq!(sent.frames(), 8);

    assert_eq!(server.inbox_fill().occupancy, 0);
    let ticket = server
        .receive(receive_request(limits, 2_000))
        .expect("the bytes arrived");
    assert_eq!(ticket.bytes(), 512);
    // Counted by the reassembler as the frames arrived, not recomputed from a local block size the
    // handshake never carried.
    assert_eq!(ticket.frames(), 8);
    assert_eq!(ticket.identity(), identity(SERVED.0, SERVED.1));
    assert_eq!(ticket.idempotency(), sent.idempotency());
    // The epoch the frames declared, and the writer the receiver named. Neither is a literal.
    assert_eq!(ticket.fencing().epoch(), ControlEpoch::from_raw(2));
    assert_eq!(ticket.fencing().holder(), common::node(1));

    assert_eq!(server.inbox_fill().occupancy, 1);
    let received = server.take_received().expect("the payload is in the inbox");
    assert_eq!(received.bytes(), payload.as_slice());
    assert_eq!(server.inbox_fill().occupancy, 0);
    assert!(server.take_received().is_none());
}

#[test]
fn a_received_ticket_carries_the_senders_declared_semantics() {
    // The wire carried no semantics at all until 2026-08-24 and `receive` minted `Idempotent` for
    // every transfer, so `permit_retry` granted a retry on a transfer whose sender had declared
    // at-most-once. The declaration now travels on every frame of the transfer.
    let limits = common::limits();
    let (client, server) = transport_pair(limits);
    let served = identity(SERVED.0, SERVED.1);

    let once = OutboundSend::AtMostOnce(
        SendRequest::<tenta_transport::transfer::AtMostOnce>::new(
            ticket(served),
            contract(),
            11,
            b"an effect that must not happen twice".to_vec(),
            5_000,
        )
        .expect("a valid send"),
    );
    client.send(once).expect("bytes went out");

    let ticket = server
        .receive(receive_request(limits, 2_000))
        .expect("the bytes arrived");
    assert_eq!(
        ticket.semantics(),
        tenta_transport::SendSemanticsKind::AtMostOnce
    );
    assert_eq!(
        ticket
            .permit_retry()
            .expect_err("at-most-once is never retried")
            .kind(),
        TransportErrorKind::RetryNotIdempotent
    );

    // And the other declaration survives too, so the field is carrying the sender's answer rather
    // than a new constant.
    client
        .send(send(b"safe to repeat".to_vec(), 12))
        .expect("bytes went out");
    let ticket = server
        .receive(receive_request(limits, 2_000))
        .expect("arrived");
    assert_eq!(
        ticket.semantics(),
        tenta_transport::SendSemanticsKind::Idempotent
    );
    ticket.permit_retry().expect("idempotent may be retried");
}

#[test]
fn a_full_inbox_is_backpressure_and_does_not_destroy_the_payload() {
    // The blocker of 2026-08-24: the payload was pushed into the inbox **after** the reassembler
    // had recorded the transfer as delivered, and a full inbox dropped it. Every retransmission
    // then answered `Duplicate`, so the bytes were unreachable for ever — while the caller was
    // being told `QueueFull`, which is retryable.
    let limits = AssemblerLimits::new(1 << 16, 256, 64, 2, 64).expect("no zero anywhere");
    let (client, server) = transport_pair(limits);

    for transfer in 1..=3_u64 {
        client
            .send(send(format!("transfer {transfer}").into_bytes(), transfer))
            .expect("bytes went out");
    }

    for transfer in 1..=2_u64 {
        let ticket = server
            .receive(receive_request(limits, 2_000))
            .expect("the inbox has room");
        assert_eq!(ticket.transfer(), transfer);
    }
    assert_eq!(server.inbox_fill().occupancy, 2);
    assert_eq!(server.inbox_fill().capacity, 2);

    // The third receive is refused, and it is refused *before* the transfer is taken off the wire.
    let refusal = server
        .receive(receive_request(limits, 2_000))
        .expect_err("the inbox is full");
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::QueueFull {
            capacity: 2,
            occupancy: 2
        }
    );

    // Drain one slot and the third transfer arrives whole. This is the assertion the old code
    // cannot satisfy: it had already consumed and recorded that transfer, so there was nothing
    // left on the socket and nothing that a retransmission could deliver either.
    let first = server.take_received().expect("the first payload");
    assert_eq!(first.bytes(), b"transfer 1");
    let ticket = server
        .receive(receive_request(limits, 2_000))
        .expect("the third transfer is still on the wire");
    assert_eq!(ticket.transfer(), 3);
    let third = server.take_received().expect("the second payload");
    assert_eq!(third.bytes(), b"transfer 2");
    let third = server.take_received().expect("the third payload");
    assert_eq!(third.bytes(), b"transfer 3");
}

#[test]
fn a_receive_refuses_bounds_and_deadlines_it_was_not_built_with() {
    // `limits` and `deadline_ms` were accepted and read by nothing. Both now decide something.
    let limits = common::limits();
    let (_client, server) = transport_pair(limits);

    let other = AssemblerLimits::new(1 << 20, 4_096, 512, 8, 64).expect("no zero anywhere");
    assert_ne!(other, limits);
    assert_eq!(
        server
            .receive(receive_request(other, 2_000))
            .expect_err("those are not this connection's bounds")
            .kind(),
        TransportErrorKind::ReceiveLimitsMismatch
    );
    assert_eq!(
        server
            .receive(receive_request(limits, 0))
            .expect_err("a deadline of zero is a permanent hang")
            .kind(),
        TransportErrorKind::TransferTimeout { deadline_ms: 0 }
    );

    // Nothing is on the wire, so the receive can only time out — and it times out on the
    // *request's* deadline, well inside the connection's configured 1 500 ms.
    let started = std::time::Instant::now();
    let refusal = server
        .receive(receive_request(limits, 120))
        .expect_err("nothing arrived");
    let waited = started.elapsed();
    assert!(
        matches!(refusal.kind(), TransportErrorKind::TransferTimeout { .. }),
        "unexpected refusal: {refusal:?}"
    );
    assert!(
        waited < std::time::Duration::from_millis(900),
        "the request's 120 ms deadline was not the one applied: waited {waited:?}"
    );
    assert_eq!(server.exposed_payload_bytes(), 0);
}
