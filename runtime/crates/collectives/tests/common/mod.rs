// =============================================================================
// File: mod.rs
// Description: Shared scaffolding for the socket tests: real listeners, real clients, real bytes.
// =============================================================================
//
// This file is scaffolding, and it is close kin to `tenta-transport`'s own `tests/common/mod.rs`.
// It is not shared with it, because a Rust integration-test helper cannot be imported across
// crates without a shared dev-dependency crate — which would be a new crate and is out of this
// card's scope. What has been done instead is that nothing here carries a name or a value that
// crate's copy also carries: the secret is a different literal under a different name, and the
// connected pair is `ConnectedPair`. The underlying duplication of the *scaffolding* is named in
// this card's evidence rather than hidden behind two names that happen not to collide.

use std::net::SocketAddr;
use std::thread::{self, JoinHandle};
use tenta_collectives::communicator::Communicator;
use tenta_collectives::limits::CollectiveLimits;
use tenta_collectives::rank::CollectiveEndpoint;
use tenta_collectives::runtime::{CollectiveRuntime, ReferenceCollectiveRuntime, TopologyPlan};
use tenta_core_types::{SecurityContextId, TenantId};
use tenta_transport::auth::{PeerCredential, SeededChallenges};
use tenta_transport::frame::TransferIdentity;
use tenta_transport::plane::{
    ControlDecision, ControlEpoch, ControlGate, ControlMessage, ControlPayload, DegradationPolicy,
    DistributedAdmission, LogicalTime, RouteTicket, TransportNodeId,
};
use tenta_transport::portable::{PortableConfig, PortableConnection, PortableListener};
use tenta_transport::registration::{MemoryVisibility, TransferContract, TransferOrdering};
use tenta_transport::transfer::AssemblerLimits;
use tenta_transport::{TransportError, TransportResult};

/// The shared secret the two ends of a *collectives* test connection authenticate with.
///
/// Deliberately not `tenta-transport`'s test secret, and deliberately not the same bytes: two test
/// fixtures that happen to agree are still two fixtures, and one literal under two names is the
/// duplicate this tree keeps paying for.
pub const COLLECTIVE_PEER_SECRET: &[u8] = b"collectives test peers share this and never send it";

#[must_use]
pub fn identity(tenant: u64, context: u64) -> TransferIdentity {
    TransferIdentity {
        tenant: TenantId::new(tenant).expect("nonzero"),
        security_context: SecurityContextId::new(context).expect("nonzero"),
    }
}

#[must_use]
pub fn node(raw: u64) -> TransportNodeId {
    TransportNodeId::new(raw).expect("nonzero")
}

#[must_use]
pub fn endpoint(raw: u64) -> CollectiveEndpoint {
    CollectiveEndpoint::new(node(raw), identity(1, 1))
}

#[must_use]
pub fn members(count: u64) -> Vec<CollectiveEndpoint> {
    (1..=count).map(endpoint).collect()
}

#[must_use]
pub fn limits() -> CollectiveLimits {
    CollectiveLimits::new(64, 4_096, 256, 4_096).expect("no zero, nothing past a ceiling")
}

#[must_use]
pub fn transport_limits() -> AssemblerLimits {
    // Small on purpose: a 64-byte block turns a four-element contribution into more than one frame,
    // so the envelope really is reassembled rather than arriving whole by luck.
    AssemblerLimits::new(1 << 16, 256, 64, 8, 64).expect("no zero anywhere")
}

#[must_use]
pub fn config(identity: TransferIdentity, secret: &[u8]) -> PortableConfig {
    PortableConfig {
        identity,
        credential: PeerCredential::new(secret.to_vec()).expect("nonempty"),
        limits: transport_limits(),
        block_bytes: 64,
        read_timeout_ms: 1_500,
        pin_budget_bytes: 1 << 20,
    }
}

#[must_use]
pub fn contract() -> TransferContract {
    TransferContract {
        ordering: TransferOrdering::Fenced,
        visibility: MemoryVisibility::AfterFence,
    }
}

/// A control gate with an owner and a route, so a ticket can be minted.
#[must_use]
pub fn gate(identity: TransferIdentity) -> ControlGate {
    let mut gate =
        ControlGate::new(node(1), 10_000, DegradationPolicy::Suspend).expect("ttl is not zero");
    gate.apply(
        &ControlMessage {
            epoch: ControlEpoch::from_raw(1),
            decision: ControlDecision::OwnerGrant { owner: node(1) },
            payload: ControlPayload::new(Vec::new()).expect("empty"),
        },
        LogicalTime::origin(),
    )
    .expect("newer");
    gate.apply(
        &ControlMessage {
            epoch: ControlEpoch::from_raw(2),
            decision: ControlDecision::RouteAssignment {
                identity,
                target: node(2),
            },
            payload: ControlPayload::new(Vec::new()).expect("empty"),
        },
        LogicalTime::origin(),
    )
    .expect("newer");
    gate
}

#[must_use]
pub fn ticket(identity: TransferIdentity) -> RouteTicket {
    match gate(identity)
        .admit(identity, LogicalTime::from_raw(1))
        .expect("routed")
    {
        DistributedAdmission::Admitted(ticket) => ticket,
        other => panic!("not admitted: {other:?}"),
    }
}

/// A collective runtime whose gate is the same shape the socket tests route through.
#[must_use]
pub fn collective_runtime(plan: TopologyPlan) -> ReferenceCollectiveRuntime {
    ReferenceCollectiveRuntime::new(limits(), plan, gate(identity(1, 1)))
}

/// A runtime and a communicator over `count` members.
#[must_use]
pub fn group(count: u64, plan: TopologyPlan) -> (ReferenceCollectiveRuntime, Communicator) {
    let runtime = collective_runtime(plan);
    let communicator = runtime
        .create_communicator(&members(count))
        .expect("a group of distinct nodes under one identity");
    (runtime, communicator)
}

/// Starts a listener on an ephemeral loopback port and accepts one connection in its own thread.
pub fn serve_once(
    server_config: PortableConfig,
    seed: u64,
) -> (SocketAddr, JoinHandle<TransportResult<PortableConnection>>) {
    let listener = PortableListener::bind(("127.0.0.1", 0), server_config).expect("bind");
    let address = listener.local_address().expect("an assigned port");
    let handle = thread::spawn(move || {
        let mut challenges = SeededChallenges::new(seed);
        listener.accept(&mut challenges)
    });
    (address, handle)
}

/// Connects a client and completes the handshake.
pub fn dial(
    address: SocketAddr,
    client_config: &PortableConfig,
    seed: u64,
) -> TransportResult<PortableConnection> {
    let mut challenges = SeededChallenges::new(seed);
    PortableConnection::connect(address, client_config, &mut challenges)
}

/// A pair of connected endpoints.
///
/// Named `ConnectedPair` because `Pair` is a word every test scaffold wants and `tenta-transport`
/// already has one.
#[derive(Debug)]
pub struct ConnectedPair {
    pub client: PortableConnection,
    pub server: PortableConnection,
}

/// Brings up a handshaken pair, or gives back both halves' refusals.
pub fn connected(
    server_identity: TransferIdentity,
    client_identity: TransferIdentity,
    server_secret: &[u8],
    client_secret: &[u8],
) -> Result<ConnectedPair, (Option<TransportError>, Option<TransportError>)> {
    let (address, handle) = serve_once(config(server_identity, server_secret), 0x00A1_1CE0);
    let client = dial(
        address,
        &config(client_identity, client_secret),
        0x0000_B0B0,
    );
    let server = handle.join().expect("the server thread did not panic");
    match (client, server) {
        (Ok(client), Ok(server)) => Ok(ConnectedPair { client, server }),
        (client, server) => Err((client.err(), server.err())),
    }
}
