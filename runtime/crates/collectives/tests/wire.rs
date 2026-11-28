// =============================================================================
// File: wire.rs
// Description: Contributions that crossed a real socket, and the refusals that happen to real
//              bytes rather than to a struct somebody built by hand.
// =============================================================================

mod common;

use common::{
    COLLECTIVE_PEER_SECRET, config, connected, contract, dial, group, identity, serve_once, ticket,
    transport_limits,
};
use std::collections::BTreeMap;
use tenta_collectives::communicator::Communicator;
use tenta_collectives::error::{CollectiveErrorClass, CollectiveErrorKind};
use tenta_collectives::ops::{
    CollectiveBuffer, CollectiveKind, CollectiveOp, CollectiveShape, CollectiveTarget,
    ContributionSet, ElementKind, ReductionOperator,
};
use tenta_collectives::rank::RankId;
use tenta_collectives::runtime::{CollectiveRuntime, ReferenceCollectiveRuntime, TopologyPlan};
use tenta_collectives::wire::{
    CONTRIBUTION_HEADER_BYTES, CONTRIBUTION_VERSION, ContributionField, decode_contribution,
    encode_contribution,
};
use tenta_collectives::{CollectiveError, CollectiveResult};
use tenta_transport::plane::{
    ControlDecision, ControlEpoch, ControlMessage, ControlPayload, LogicalTime,
};
use tenta_transport::portable::PortableConnection;
use tenta_transport::transfer::{Idempotent, OutboundSend, SendRequest};

const ELEMENTS: u64 = 4;

/// Sends one rank's contribution as the payload of a real transfer on a real socket.
///
/// The envelope is this crate's; the framing, the checksums and the identity checks are the
/// transport's. Nothing here reimplements a byte mover.
fn send_contribution(
    connection: &mut PortableConnection,
    rank: RankId,
    values: &[f32],
    transfer: u64,
) {
    let bytes =
        encode_contribution(rank, &CollectiveBuffer::F32(values.to_vec())).expect("encodable");
    send_bytes(connection, bytes, transfer);
}

/// Sends arbitrary bytes as one transfer, so a test can put a hostile envelope on the wire.
fn send_bytes(connection: &mut PortableConnection, bytes: Vec<u8>, transfer: u64) {
    let route = ticket(identity(1, 1));
    let request: SendRequest<Idempotent> =
        SendRequest::new(route, contract(), transfer, bytes, 1_000).expect("well formed");
    connection
        .send_transfer(&OutboundSend::Idempotent(request), route.fencing())
        .expect("the socket accepted the frames");
}

/// Reads one transfer and decodes it as a contribution, checking it against the operation.
fn receive_contribution(
    connection: &mut PortableConnection,
    elements: u64,
) -> CollectiveResult<(RankId, CollectiveBuffer)> {
    let received = connection
        .receive_transfer()
        .map_err(CollectiveError::from)?;
    decode_contribution(received.bytes(), ElementKind::F32, elements)
}

fn local_values() -> Vec<Vec<f32>> {
    vec![
        vec![1.5, -2.25, 3.0, 16_777_216.0],
        vec![0.25, 4.0, -1.0, 1.0],
        vec![8.0, 0.5, 2.0, 1.0],
    ]
}

fn operation(communicator: &Communicator, set: ContributionSet) -> CollectiveOp {
    CollectiveOp::new(
        CollectiveTarget::new(
            communicator.id(),
            communicator.epoch(),
            communicator.identity(),
        ),
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        CollectiveShape::new(ELEMENTS, ElementKind::F32).expect("nonzero"),
        set,
    )
    .expect("well formed")
}

fn f32_outputs(ticket: &tenta_collectives::ops::CollectiveTicket) -> BTreeMap<u32, Vec<f32>> {
    ticket
        .outputs()
        .iter()
        .map(|(rank, buffer)| {
            (
                rank.get(),
                buffer.as_f32().expect("an f32 operation").to_vec(),
            )
        })
        .collect()
}

#[test]
fn contributions_that_crossed_a_socket_reduce_to_the_same_bits_as_a_local_run() {
    let (runtime, comm) = group(3, TopologyPlan::Flat);
    let values = local_values();

    // The local run, for comparison.
    let mut local = ContributionSet::new();
    for (index, buffer) in values.iter().enumerate() {
        local
            .insert(
                RankId::new(index as u32),
                CollectiveBuffer::F32(buffer.clone()),
            )
            .expect("one per rank");
    }
    let expected = f32_outputs(&runtime.execute(operation(&comm, local)).expect("live"));

    // The same three contributions, two of them arriving as bytes over loopback.
    let mut over_the_wire = ContributionSet::new();
    over_the_wire
        .insert(
            RankId::new(0),
            CollectiveBuffer::F32(values.first().expect("rank zero").clone()),
        )
        .expect("one per rank");
    let mut delivered = 0_u32;
    for rank in 1..3_u32 {
        let mut pair = connected(
            identity(1, 1),
            identity(1, 1),
            COLLECTIVE_PEER_SECRET,
            COLLECTIVE_PEER_SECRET,
        )
        .expect("handshake");
        let payload = values.get(rank as usize).expect("in range").clone();
        send_contribution(
            &mut pair.client,
            RankId::new(rank),
            &payload,
            u64::from(rank) + 1,
        );
        let (decoded_rank, buffer) =
            receive_contribution(&mut pair.server, ELEMENTS).expect("a whole envelope");
        assert_eq!(decoded_rank, RankId::new(rank));
        over_the_wire
            .insert(decoded_rank, buffer)
            .expect("one per rank");
        delivered += 1;
    }
    // If nothing actually crossed a socket, this test proves nothing.
    assert_eq!(delivered, 2, "no contribution crossed a socket");

    let observed = f32_outputs(
        &runtime
            .execute(operation(&comm, over_the_wire))
            .expect("live"),
    );
    for rank in 0..3_u32 {
        let left: Vec<u32> = expected
            .get(&rank)
            .expect("every rank")
            .iter()
            .map(|value| value.to_bits())
            .collect();
        let right: Vec<u32> = observed
            .get(&rank)
            .expect("every rank")
            .iter()
            .map(|value| value.to_bits())
            .collect();
        assert_eq!(left, right, "rank {rank} differed after a round trip");
    }
}

#[test]
fn a_contribution_that_never_arrives_is_a_refusal_not_a_smaller_sum() {
    let (runtime, comm) = group(3, TopologyPlan::Flat);
    let values = local_values();

    // Rank one sends; rank two does not. The bytes on the wire are real, and so is the silence.
    let mut set = ContributionSet::new();
    set.insert(
        RankId::new(0),
        CollectiveBuffer::F32(values.first().expect("rank zero").clone()),
    )
    .expect("one per rank");
    let mut pair = connected(
        identity(1, 1),
        identity(1, 1),
        COLLECTIVE_PEER_SECRET,
        COLLECTIVE_PEER_SECRET,
    )
    .expect("handshake");
    send_contribution(
        &mut pair.client,
        RankId::new(1),
        values.get(1).expect("rank one"),
        2,
    );
    let (rank, buffer) = receive_contribution(&mut pair.server, ELEMENTS).expect("arrived");
    set.insert(rank, buffer).expect("one per rank");

    let refusal = runtime
        .execute(operation(&comm, set))
        .expect_err("rank two brought nothing");
    assert_eq!(
        refusal.kind(),
        CollectiveErrorKind::MissingContribution { rank: 2 }
    );

    // And the reading side sees the silence as a timeout rather than as a completed transfer.
    let waited = pair.server.receive_transfer();
    assert!(waited.is_err(), "a transfer nobody sent completed");
}

#[test]
fn the_same_bytes_are_accepted_before_the_fence_and_refused_after_it() {
    // The pattern `TF-P02-025` set: an expired authority is tested *together* with the same bytes
    // accepted while it was live, so the refusal is shown to be a decision rather than a broken
    // socket.
    let runtime = ReferenceCollectiveRuntime::new(
        common::limits(),
        TopologyPlan::Flat,
        common::gate(identity(1, 1)),
    );
    let comm = runtime
        .create_communicator(&common::members(2))
        .expect("a group");
    let values = [vec![2.0_f32; 4], vec![3.0_f32; 4]];

    // One encoding, used twice. Identical bytes on both sides of the fence.
    let encoded = encode_contribution(
        RankId::new(1),
        &CollectiveBuffer::F32(values.get(1).expect("rank one").clone()),
    )
    .expect("encodable");

    let mut accepted = ContributionSet::new();
    accepted
        .insert(
            RankId::new(0),
            CollectiveBuffer::F32(values.first().expect("rank zero").clone()),
        )
        .expect("one per rank");
    let mut pair = connected(
        identity(1, 1),
        identity(1, 1),
        COLLECTIVE_PEER_SECRET,
        COLLECTIVE_PEER_SECRET,
    )
    .expect("handshake");
    send_bytes(&mut pair.client, encoded.clone(), 2);
    let received = pair.server.receive_transfer().expect("arrived");
    let (rank, buffer) = decode_contribution(received.bytes(), ElementKind::F32, ELEMENTS)
        .expect("a whole envelope");
    accepted.insert(rank, buffer).expect("one per rank");
    let before = runtime
        .execute(operation(&comm, accepted.clone()))
        .expect("nothing is fenced yet");
    assert_eq!(
        f32_outputs(&before).get(&0).expect("rank zero"),
        &vec![5.0_f32; 4]
    );

    // The control plane fences the epoch this communicator runs under.
    runtime
        .apply_control(
            &ControlMessage {
                epoch: ControlEpoch::from_raw(3),
                decision: ControlDecision::Fence {
                    fenced_through: comm.epoch(),
                },
                payload: ControlPayload::new(Vec::new()).expect("empty"),
            },
            LogicalTime::origin(),
        )
        .expect("a newer control decision");

    // The same bytes cross a second real socket and decode exactly as before — and the collective
    // still refuses, because what changed is the authority and not the payload.
    let mut fenced = ContributionSet::new();
    fenced
        .insert(
            RankId::new(0),
            CollectiveBuffer::F32(values.first().expect("rank zero").clone()),
        )
        .expect("one per rank");
    let mut second = connected(
        identity(1, 1),
        identity(1, 1),
        COLLECTIVE_PEER_SECRET,
        COLLECTIVE_PEER_SECRET,
    )
    .expect("handshake");
    send_bytes(&mut second.client, encoded, 2);
    let received = second.server.receive_transfer().expect("arrived");
    let (rank, buffer) = decode_contribution(received.bytes(), ElementKind::F32, ELEMENTS)
        .expect("a whole envelope");
    fenced.insert(rank, buffer).expect("one per rank");

    let refusal = runtime
        .execute(operation(&comm, fenced))
        .expect_err("the epoch has been fenced");
    // Rewritten 2026-08-24: this line asserted `CollectiveErrorKind::Transport`, the classification
    // the verifier found inverted. Fencing is chapter 30's `Cluster`, and a fenced writer is never
    // retried — bytes that crossed a real socket reach the same answer as the in-process path.
    assert_eq!(refusal.kind(), CollectiveErrorKind::FencedEpoch);
    assert_eq!(refusal.class(), CollectiveErrorClass::Cluster);
    assert_eq!(refusal.retryability(), tenta_transport::Retryability::Never);
    let cause = std::error::Error::source(&refusal).expect("the original is kept");
    assert!(
        format!("{cause:?}").contains("FencedEpoch"),
        "cause: {cause:?}"
    );
}

#[test]
fn a_hostile_element_count_on_the_wire_is_refused_before_the_body() {
    let mut pair = connected(
        identity(1, 1),
        identity(1, 1),
        COLLECTIVE_PEER_SECRET,
        COLLECTIVE_PEER_SECRET,
    )
    .expect("handshake");
    // A well-formed header claiming sixteen exabytes of elements, followed by four real ones.
    let mut hostile = encode_contribution(
        RankId::new(1),
        &CollectiveBuffer::F32(vec![1.0, 2.0, 3.0, 4.0]),
    )
    .expect("encodable");
    let offset = ContributionField::ElementCount.offset();
    hostile
        .get_mut(offset..offset + 8)
        .expect("in range")
        .copy_from_slice(&u64::MAX.to_be_bytes());
    send_bytes(&mut pair.client, hostile, 2);

    let received = pair.server.receive_transfer().expect("the frames arrived");
    let refusal = decode_contribution(received.bytes(), ElementKind::F32, ELEMENTS)
        .expect_err("sixteen exabytes are not four elements");
    assert_eq!(
        refusal.kind(),
        CollectiveErrorKind::ContributionCountMismatch {
            declared: u64::MAX,
            expected: ELEMENTS
        }
    );

    // The same socket, a well-formed envelope, and it is accepted — so the refusal above is a
    // decision about the declared count and not a connection that had already broken.
    send_contribution(&mut pair.client, RankId::new(1), &[1.0, 2.0, 3.0, 4.0], 3);
    let (rank, buffer) =
        receive_contribution(&mut pair.server, ELEMENTS).expect("a whole envelope");
    assert_eq!(rank, RankId::new(1));
    assert_eq!(buffer.len(), 4);
}

#[test]
fn a_truncated_and_a_misversioned_envelope_are_refused_on_the_wire() {
    let mut pair = connected(
        identity(1, 1),
        identity(1, 1),
        COLLECTIVE_PEER_SECRET,
        COLLECTIVE_PEER_SECRET,
    )
    .expect("handshake");
    let whole = encode_contribution(
        RankId::new(1),
        &CollectiveBuffer::F32(vec![1.0, 2.0, 3.0, 4.0]),
    )
    .expect("encodable");

    // Half a header.
    let short = whole
        .get(..CONTRIBUTION_HEADER_BYTES / 2)
        .expect("in range")
        .to_vec();
    send_bytes(&mut pair.client, short, 2);
    let received = pair.server.receive_transfer().expect("the frames arrived");
    let refusal = decode_contribution(received.bytes(), ElementKind::F32, ELEMENTS)
        .expect_err("half a header is not a header");
    assert_eq!(
        refusal.kind(),
        CollectiveErrorKind::TruncatedContribution {
            expected: CONTRIBUTION_HEADER_BYTES,
            available: CONTRIBUTION_HEADER_BYTES / 2
        }
    );

    // A version this build does not know.
    let mut future = whole.clone();
    let offset = ContributionField::Version.offset();
    future
        .get_mut(offset..offset + 2)
        .expect("in range")
        .copy_from_slice(&(CONTRIBUTION_VERSION + 1).to_be_bytes());
    send_bytes(&mut pair.client, future, 3);
    let received = pair.server.receive_transfer().expect("the frames arrived");
    assert_eq!(
        decode_contribution(received.bytes(), ElementKind::F32, ELEMENTS)
            .expect_err("a later version is not read by an earlier reader")
            .kind(),
        CollectiveErrorKind::UnknownContributionVersion {
            version: CONTRIBUTION_VERSION + 1
        }
    );

    // And the whole envelope, on the same socket, is accepted.
    send_bytes(&mut pair.client, whole, 4);
    let (rank, buffer) =
        receive_contribution(&mut pair.server, ELEMENTS).expect("a whole envelope");
    assert_eq!(rank, RankId::new(1));
    assert_eq!(buffer.len(), 4);
}

#[test]
fn a_peer_from_another_tenant_never_delivers_a_contribution() {
    // The transport refuses at the handshake, so no envelope of this crate's is ever decoded. The
    // check belongs to `TF-P02-025`; what is checked here is that a collective cannot be reached
    // around it.
    let outcome = connected(
        identity(1, 1),
        identity(2, 1),
        COLLECTIVE_PEER_SECRET,
        COLLECTIVE_PEER_SECRET,
    );
    let (client, server) = outcome.expect_err("the handshake did not complete");
    assert!(
        client.is_some() || server.is_some(),
        "neither end refused a cross-tenant peer"
    );

    // And the same two ends under one tenant do connect and do deliver, so the refusal above is
    // about the tenant.
    let mut pair = connected(
        identity(1, 1),
        identity(1, 1),
        COLLECTIVE_PEER_SECRET,
        COLLECTIVE_PEER_SECRET,
    )
    .expect("handshake");
    send_contribution(&mut pair.client, RankId::new(1), &[1.0, 2.0, 3.0, 4.0], 2);
    let (rank, _buffer) =
        receive_contribution(&mut pair.server, ELEMENTS).expect("a whole envelope");
    assert_eq!(rank, RankId::new(1));
}

#[test]
fn a_contribution_larger_than_one_frame_is_reassembled_before_it_is_decoded() {
    // The transport's block size in these tests is 64 bytes and the envelope is 16 + 4 * 4 = 32,
    // so this case needs a wider contribution to be worth anything. Sixty-four elements make a
    // 272-byte envelope: five frames.
    let elements = 64_u64;
    let values: Vec<f32> = (0..elements).map(|index| index as f32 + 0.5).collect();
    let mut pair = connected(
        identity(1, 1),
        identity(1, 1),
        COLLECTIVE_PEER_SECRET,
        COLLECTIVE_PEER_SECRET,
    )
    .expect("handshake");
    let bytes = encode_contribution(RankId::new(1), &CollectiveBuffer::F32(values.clone()))
        .expect("encodable");
    let frames = bytes.len().div_ceil(64);
    assert!(frames > 1, "this test sent one frame and proved nothing");
    assert!(
        u64::try_from(frames).expect("small") <= transport_limits().max_frames_per_transfer,
        "the transport would refuse this transfer for its frame count"
    );
    send_bytes(&mut pair.client, bytes, 2);
    let (rank, buffer) = receive_contribution(&mut pair.server, elements).expect("reassembled");
    assert_eq!(rank, RankId::new(1));
    assert_eq!(buffer, CollectiveBuffer::F32(values));
}

#[test]
fn a_second_connection_is_a_second_group_member_and_not_a_duplicate() {
    // Two clients, two ranks, one server-side assembly. The point is that the rank travels in the
    // envelope: a receiver that inferred rank from arrival order would pass a two-member test and
    // fail here, where the second sender arrives first.
    let (runtime, comm) = group(3, TopologyPlan::Flat);
    let values = local_values();
    let mut set = ContributionSet::new();
    set.insert(
        RankId::new(0),
        CollectiveBuffer::F32(values.first().expect("rank zero").clone()),
    )
    .expect("one per rank");

    for rank in [2_u32, 1_u32] {
        let (address, handle) = serve_once(
            config(identity(1, 1), COLLECTIVE_PEER_SECRET),
            0x00A1_1CE0 + u64::from(rank),
        );
        let mut client = dial(
            address,
            &config(identity(1, 1), COLLECTIVE_PEER_SECRET),
            0x0000_B0B0,
        )
        .expect("handshake");
        let mut server = handle.join().expect("no panic").expect("handshake");
        send_contribution(
            &mut client,
            RankId::new(rank),
            values.get(rank as usize).expect("in range"),
            u64::from(rank) + 1,
        );
        let (decoded, buffer) =
            receive_contribution(&mut server, ELEMENTS).expect("a whole envelope");
        assert_eq!(
            decoded,
            RankId::new(rank),
            "the rank came from the envelope"
        );
        set.insert(decoded, buffer).expect("one per rank");
    }

    let ticket = runtime.execute(operation(&comm, set)).expect("live");
    assert_eq!(ticket.participants(), 3);
    assert_eq!(ticket.combine_steps(), 2);
}
