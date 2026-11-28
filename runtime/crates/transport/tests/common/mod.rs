// =============================================================================
// File: mod.rs
// Description: Shared scaffolding for the socket tests: real listeners, real clients, real bytes.
// =============================================================================
//
// Included by three test binaries. Each uses a different subset, so an item unused by one of them
// is not dead — it is used by another crate that cannot see this one's usage.
#![allow(dead_code)]

use std::io::Write;
use std::net::{SocketAddr, TcpStream};
use std::thread::{self, JoinHandle};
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

pub const SECRET: &[u8] = b"the two ends share this and never send it";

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
pub fn limits() -> AssemblerLimits {
    // Small on purpose: a 64-byte block turns a 512-byte payload into eight frames, which is what
    // gives the relay something to drop, delay, duplicate and reorder.
    AssemblerLimits::new(1 << 16, 256, 64, 8, 64).expect("no zero anywhere")
}

#[must_use]
pub fn config(identity: TransferIdentity, secret: &[u8]) -> PortableConfig {
    PortableConfig {
        identity,
        credential: PeerCredential::new(secret.to_vec()).expect("nonempty"),
        limits: limits(),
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
#[derive(Debug)]
pub struct Pair {
    pub client: PortableConnection,
    pub server: PortableConnection,
}

/// Brings up a handshaken pair, or gives back both halves' refusals.
pub fn connected(
    server_identity: TransferIdentity,
    client_identity: TransferIdentity,
    server_secret: &[u8],
    client_secret: &[u8],
) -> Result<Pair, (Option<TransportError>, Option<TransportError>)> {
    let (address, handle) = serve_once(config(server_identity, server_secret), 0x00A1_1CE0);
    let client = dial(
        address,
        &config(client_identity, client_secret),
        0x0000_B0B0,
    );
    let server = handle.join().expect("the server thread did not panic");
    match (client, server) {
        (Ok(client), Ok(server)) => Ok(Pair { client, server }),
        (client, server) => Err((client.err(), server.err())),
    }
}

/// Writes raw bytes straight onto a connection's socket, bypassing every helper on the way out.
pub fn write_raw(stream: &mut TcpStream, bytes: &[u8]) {
    stream
        .write_all(bytes)
        .expect("the socket accepted the bytes");
    stream.flush().expect("flushed");
}
