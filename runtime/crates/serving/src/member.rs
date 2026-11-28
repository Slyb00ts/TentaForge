// =============================================================================
// File: member.rs
// Description: The host's side of a tensor-parallel group composed across plugin instances (ABI 25
//              group 27, ADR-0049 slice S24-13a): the member mesh over the transport's
//              authenticated connections, and the local relay the plugin's member connects to.
// Example: let relay = GroupRelay::start(&plan, &agreement)?; let member = relay.member()?;
// =============================================================================

//! **What crosses between processes, and who checks it.** A member's plugin speaks the exchange
//! link (`tenta_device::plugin::exchange_link`) to one local relay socket this host opens in a
//! private directory, and proves the one-time key the host put in its `join_tensor_group`. The relay
//! carries every frame to the member that runs its destination rank over the host's own
//! connection to that member — `tenta-transport`'s portable TCP connection, whose four-message
//! handshake proves the group's shared secret both ways before a byte of data is accepted (another
//! process on this machine, and by the same wire another machine). Each frame is checked three
//! times: by this relay against the ranks the sending side runs, by the far relay against the ranks
//! the connection's member runs, and by the receiving member against the regions it registered.
//! Nothing a remote host sends is written anywhere but into a region its receiving member
//! allocated, by that member.
//!
//! **Two connections a pair of members**, one for each direction: a portable connection reads and
//! writes through one handle, and a member writes while it reads. The member with the higher first
//! rank dials the other twice; each side sends its hello on both, and each connection then carries
//! frames one way only.
//!
//! **Failure.** Any refused frame, a connection that ends or a relay that cannot write shuts the
//! local relay's socket, which the member reads as its link breaking: it lowers every proxy signal
//! and breaks its meeting, so no queue or thread waits on a remote rank, and the word that was
//! running is fenced. A remote host that stops without closing its connection is ended by the
//! member's own timeouts (its meeting's and its queue's) — it never hangs.

use crate::osfs::{UnixListener, UnixStream};
use std::io;
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use tenta_device::plugin::exchange_link::{
    FRAME_HEADER_BYTES, LinkFrameHeader, LinkIdentity, hmac_sha256, random_bytes, read_frame,
    server_handshake, write_frame,
};
use tenta_device::plugin::repr::{TENSOR_MEMBER_RELAY_PATH_BYTES, TensorMemberRepr};
use tenta_transport::auth::{CHALLENGE_BYTES, ChallengeSource, PeerCredential};
use tenta_transport::frame::TransferIdentity;
use tenta_transport::plane::{
    ControlDecision, ControlEpoch, ControlGate, ControlMessage, ControlPayload, DegradationPolicy,
    DistributedAdmission, LogicalTime, RouteTicket, TransportNodeId,
};
use tenta_transport::portable::{PortableConfig, PortableConnection, PortableListener};
use tenta_transport::registration::{MemoryVisibility, TransferContract, TransferOrdering};
use tenta_transport::transfer::{AssemblerLimits, AtMostOnce, OutboundSend, SendRequest};
use zeroize::{Zeroize, Zeroizing};

/// The hello a member's host sends on each of its connections: magic, version, the group's ranks,
/// this member's first rank and ranks, the agreement digest both hosts must share, a fresh nonce,
/// and an HMAC of all of it under the group's secret and the sender's role.
const HELLO_MAGIC: &[u8; 8] = b"TFMEMBR2";
/// The bytes of a hello.
const HELLO_BYTES: usize = 8 + 12 + 32 + 32 + 32;
/// The bytes a frame's transfer adds to the frame: its sequence number before it, its MAC after.
const SEALED_BYTES: usize = 8 + 32;
/// **How long one connection's handshake and hello may take** (review M2): an accepted connection
/// that proves nothing within it is dropped, so an idle one cannot hold the mesh's join.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
/// **How long one write to a connection or to the member may block** (review H1): a far host that
/// stops reading fails the write and ends the link instead of holding it forever.
use tenta_device::plugin::exchange_link::LINK_WRITE_TIMEOUT as WRITE_TIMEOUT;
const HELLO_DOMAIN: &[u8] = b"tentaforge-member-hello/2";
const FRAMES_DOMAIN: &[u8] = b"tentaforge-member-frames/2";
/// **The statement every member's host makes before the relay carries a frame** (ADR-0049 slice
/// S24-13b): magic, whether this host fitted a pool and the positions it fitted on its own cards,
/// then the slot count it derived on its own cards (TF-P02-026: the members cut the least), then the
/// one byte budget `P` it fitted (zero: none), the host memory `--ram` leaves for a host key/value
/// store on its machine (zero: none) and its machine's identity (zero: unread), then its ranks'
/// cards — each its free bytes and its target — which every member's planner reads as the group's
/// machines.
const STATEMENT_MAGIC: &[u8; 8] = b"TFMEMST4";
/// The longest target name a statement carries.
const STATEMENT_TARGET_BYTES: usize = 64;
/// The bytes of a statement's fixed head: magic, the pool's flag and positions, the slot count, the
/// budget, the host store room, the machine, the card count.
const STATEMENT_HEAD_BYTES: usize = 8 + 1 + 8 + 4 + 8 + 8 + 8 + 1;
/// **The mark of a word the leading member states** (ADR-0049 slice S24-13b), before the word's own
/// bytes (`member_words::MirroredWord`): no frame begins with it (a frame begins with its header's
/// magic, `TFXF`).
const WORD_MAGIC: &[u8; 8] = b"TFWORD01";
/// The largest transfer one frame crosses in: the worker bridge's bound on an encoded payload
/// (ADR-0012), 64 MiB and a page, beyond any frame a member writes.
const MAX_TRANSFER_BYTES: u64 = (64 << 20) + 4096;
/// The transport's block: one mebibyte a frame of the connection.
const BLOCK_BYTES: u64 = 1 << 20;
/// How long a connection's read waits for the next transfer before it looks again: a member may
/// idle between words for as long as its host does.
const IDLE_READ: Duration = Duration::from_secs(600);

fn refused(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn transported(error: tenta_transport::error::TransportError) -> io::Error {
    io::Error::other(format!("{error:?}"))
}

/// **The group's shared secret** (review L2): its bytes zeroed when it drops, never printed.
#[derive(Clone)]
pub struct GroupSecret(Vec<u8>);

impl GroupSecret {
    /// The secret over `bytes`, which it now owns.
    #[must_use]
    pub const fn new(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    /// The secret's bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for GroupSecret {
    fn drop(&mut self) {
        self.0.as_mut_slice().zeroize();
    }
}

impl std::fmt::Debug for GroupSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<redacted>")
    }
}

/// **What a member's host is told on its command line** (ADR-0049 slice S24-13a). Its secret is
/// zeroed when the plan drops and never printed.
#[derive(Clone)]
pub struct MemberPlan {
    /// The group's ranks.
    pub ranks: u32,
    /// This member's first rank.
    pub first_rank: u32,
    /// How many ranks this member runs: its devices.
    pub local: u32,
    /// Where this member listens for the members of higher first rank, when there are any.
    pub listen: Option<SocketAddr>,
    /// Every member of lower first rank's address, which this member dials.
    pub dial: Vec<SocketAddr>,
    /// The group's shared secret, which every connection's handshake proves and every frame's MAC
    /// is keyed from.
    pub secret: GroupSecret,
    /// How long a member waits for another to join, at the mesh and at the seal.
    pub join_timeout: Duration,
}

impl std::fmt::Debug for MemberPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemberPlan")
            .field("ranks", &self.ranks)
            .field("first_rank", &self.first_rank)
            .field("local", &self.local)
            .field("listen", &self.listen)
            .field("dial", &self.dial)
            .field("secret", &"<redacted>")
            .field("join_timeout", &self.join_timeout)
            .finish()
    }
}

impl MemberPlan {
    /// The ranks this member runs.
    #[must_use]
    pub fn local_ranks(&self) -> std::ops::Range<u32> {
        self.first_rank..self.first_rank.saturating_add(self.local)
    }

    /// **Admits the plan**: a group of two to the span's ranks, this member's ranks inside it and
    /// not all of them, a secret of at least 32 bytes, an address for every member of lower first
    /// rank to dial, and a listening address when another member may dial it.
    ///
    /// # Errors
    ///
    /// The rule the plan breaks, by name.
    pub fn admit(&self) -> io::Result<()> {
        let max = tenta_device::plugin::repr::TENSOR_SPAN_MAX_RANKS as u32;
        if !(2..=max).contains(&self.ranks)
            || self.local == 0
            || self.local >= self.ranks
            || self.first_rank.saturating_add(self.local) > self.ranks
        {
            return Err(refused(format!(
                "a member of ranks {}..{} of a group of {}: a group across plugin instances is 2 \
                 to {max} ranks, each member running some and not all of them",
                self.first_rank,
                self.first_rank.saturating_add(self.local),
                self.ranks
            )));
        }
        if self.secret.bytes().len() < 32 {
            return Err(refused(
                "a group's shared secret is at least 32 bytes: every connection proves it",
            ));
        }
        if self.first_rank > 0 && self.dial.is_empty() {
            return Err(refused(
                "a member past rank zero dials the members before it: name their addresses",
            ));
        }
        if self.first_rank.saturating_add(self.local) < self.ranks && self.listen.is_none() {
            return Err(refused(
                "a member before the last listens for the members after it: name its address",
            ));
        }
        Ok(())
    }
}

/// **The digest every member of one run must share** (`tenta run --member`): the model's manifest
/// and the run's whole command line (`words`, without the program's name) but for the words that
/// differ between members by design — `--member` and `--devices`, with their values. Members of one
/// SPMD run issue the same words in the same order only when they run the same command over the
/// same prompt and settings; a member of another run is refused at the mesh, before a byte is
/// loaded.
#[must_use]
pub fn run_agreement(
    manifest: &[u8],
    words: impl IntoIterator<Item = std::ffi::OsString>,
) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(b"tentaforge-member-run/1");
    hash.update(manifest);
    let mut words = words.into_iter();
    while let Some(word) = words.next() {
        if word == "--member" || word == "--devices" {
            let _ = words.next();
            continue;
        }
        hash.update(word.as_encoded_bytes());
        hash.update([0]);
    }
    hash.finalize().into()
}

/// **A challenge source over the operating system's generator** (review L1): a 32-byte seed drawn
/// from `/dev/urandom` when it is made — or the mesh is refused — and every challenge an HMAC of the
/// seed and a counter, so no two challenges are equal and none is ever a constant (the transport's
/// `ChallengeSource` cannot fail, so the generator is read once, up front).
struct OsChallenges {
    seed: Zeroizing<[u8; 32]>,
    counter: u64,
}

impl OsChallenges {
    fn seeded() -> io::Result<Self> {
        Ok(Self {
            seed: Zeroizing::new(random_bytes()?),
            counter: 0,
        })
    }
}

impl ChallengeSource for OsChallenges {
    fn next_challenge(&mut self) -> [u8; CHALLENGE_BYTES] {
        self.counter = self.counter.wrapping_add(1);
        let word = hmac_sha256(
            &self.seed[..],
            &[
                b"tentaforge-member-challenge/1",
                &self.counter.to_le_bytes(),
            ],
        );
        let mut challenge = [0; CHALLENGE_BYTES];
        for (slot, byte) in challenge.iter_mut().zip(word.iter().cycle()) {
            *slot = *byte;
        }
        challenge
    }
}

/// The identity every connection of one group carries: derived from the agreement, so two groups
/// on one machine never accept each other's connections even under one secret.
fn group_identity(agreement: &[u8; 32]) -> io::Result<TransferIdentity> {
    let word = |at: usize| -> u64 {
        let mut bytes = [0; 8];
        for (slot, byte) in bytes.iter_mut().zip(agreement.iter().skip(at)) {
            *slot = *byte;
        }
        u64::from_le_bytes(bytes) | 1
    };
    Ok(TransferIdentity {
        tenant: tenta_core_types::TenantId::new(word(0))
            .map_err(|error| refused(format!("{error:?}")))?,
        security_context: tenta_core_types::SecurityContextId::new(word(8))
            .map_err(|error| refused(format!("{error:?}")))?,
    })
}

fn config(plan: &MemberPlan, identity: TransferIdentity) -> io::Result<PortableConfig> {
    let limits = AssemblerLimits::new(
        MAX_TRANSFER_BYTES,
        MAX_TRANSFER_BYTES.div_ceil(BLOCK_BYTES),
        64,
        4,
        1024,
    )
    .map_err(transported)?;
    Ok(PortableConfig {
        identity,
        credential: PeerCredential::new(plan.secret.bytes().to_vec()).map_err(transported)?,
        limits,
        block_bytes: BLOCK_BYTES,
        // the handshake's reads (review M2); every later read names its own deadline
        read_timeout_ms: u64::try_from(HANDSHAKE_TIMEOUT.as_millis()).unwrap_or(u64::MAX),
        pin_budget_bytes: MAX_TRANSFER_BYTES,
    })
}

/// **The ticket every transfer of one connection carries**: minted by a control gate this host
/// owns, routing the group's identity to the connection's member under epoch two.
fn ticket(identity: TransferIdentity, member: u64) -> io::Result<RouteTicket> {
    let node = TransportNodeId::new(member.saturating_add(1)).map_err(transported)?;
    let mut gate =
        ControlGate::new(node, u64::MAX / 4, DegradationPolicy::Suspend).map_err(transported)?;
    let now = LogicalTime::from_raw(1);
    let empty = || ControlPayload::new(Vec::new()).map_err(transported);
    gate.apply(
        &ControlMessage {
            epoch: ControlEpoch::from_raw(1),
            decision: ControlDecision::RouteAssignment {
                identity,
                target: node,
            },
            payload: empty()?,
        },
        now,
    )
    .map_err(transported)?;
    gate.apply(
        &ControlMessage {
            epoch: ControlEpoch::from_raw(2),
            decision: ControlDecision::OwnerGrant { owner: node },
            payload: empty()?,
        },
        now,
    )
    .map_err(transported)?;
    match gate.admit(identity, now).map_err(transported)? {
        DistributedAdmission::Admitted(ticket) => Ok(ticket),
        other => Err(refused(format!(
            "the member's route was not admitted: {other:?}"
        ))),
    }
}

/// **The sending half of one connection**: the connection, its ticket and the next transfer's
/// number.
struct Outbound {
    connection: PortableConnection,
    ticket: RouteTicket,
    next: u64,
    /// The key this direction's frames are sealed with, and the last sequence number sent.
    key: Zeroizing<[u8; 32]>,
    sequence: u64,
}

/// **The keys of one connection** (review M1): one a direction, an HMAC under the group's secret of
/// the frames' domain, the writer's nonce and the reader's — both fresh, both carried in hellos the
/// secret authenticates — so a frame sealed on one connection is no other connection's, and nobody
/// without the secret can seal one.
fn direction_key(secret: &[u8], writer: &[u8; 32], reader: &[u8; 32]) -> Zeroizing<[u8; 32]> {
    Zeroizing::new(hmac_sha256(secret, &[FRAMES_DOMAIN, writer, reader]))
}

/// **Seals one frame** (review M1): its sequence number, the frame, and an HMAC of both under the
/// direction's key.
fn seal(key: &[u8; 32], sequence: u64, frame: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(frame.len() + SEALED_BYTES);
    bytes.extend_from_slice(&sequence.to_le_bytes());
    bytes.extend_from_slice(frame);
    let mac = hmac_sha256(key, &[&bytes]);
    bytes.extend_from_slice(&mac);
    bytes
}

/// **Opens one sealed frame**: its MAC checked under the direction's key (in time that does not
/// depend on where it differs) and its sequence number held to `expected` — so a frame altered,
/// injected, replayed or reordered on the wire is refused and the link ends.
fn open<'a>(key: &[u8; 32], expected: u64, bytes: &'a [u8]) -> io::Result<&'a [u8]> {
    let body_end = bytes
        .len()
        .checked_sub(32)
        .filter(|end| *end >= 8)
        .ok_or_else(|| refused("a sealed frame shorter than its seal"))?;
    let (body, mac) = bytes.split_at(body_end);
    let wanted = hmac_sha256(key, &[body]);
    if mac
        .iter()
        .zip(wanted.iter())
        .fold(0_u8, |acc, (a, b)| acc | (a ^ b))
        != 0
    {
        return Err(refused(
            "a frame whose MAC does not check: altered or not of this connection",
        ));
    }
    let (sequence, frame) = body.split_at(8);
    let sequence = u64::from_le_bytes(sequence.try_into().map_err(|_| refused("a sequence"))?);
    if sequence != expected {
        return Err(refused(format!(
            "frame {sequence} where frame {expected} was due: replayed, dropped or reordered"
        )));
    }
    Ok(frame)
}

impl Outbound {
    fn send(&mut self, frame: Vec<u8>) -> io::Result<()> {
        self.sequence = self.sequence.wrapping_add(1);
        let bytes = seal(&self.key, self.sequence, &frame);
        let request = SendRequest::<AtMostOnce>::new(
            self.ticket,
            TransferContract {
                ordering: TransferOrdering::Fenced,
                visibility: MemoryVisibility::AfterCompletion,
            },
            self.next,
            bytes,
            u64::try_from(IDLE_READ.as_millis()).unwrap_or(u64::MAX),
        )
        .map_err(transported)?;
        self.next = self.next.wrapping_add(1).max(1);
        self.connection
            .send_transfer(&OutboundSend::AtMostOnce(request), self.ticket.fencing())
            .map_err(transported)?;
        Ok(())
    }
}

/// One remote member as the mesh found it: its ranks and its two connections — the one this host
/// writes shared by the relay's frames and, on the leading member, its stated words (ADR-0049
/// slice S24-13b).
struct Peer {
    ranks: std::ops::Range<u32>,
    outbound: Arc<Mutex<Outbound>>,
    inbound: PortableConnection,
    /// The key the inbound direction's frames are sealed with.
    inbound_key: Zeroizing<[u8; 32]>,
    /// The last sequence number read on the inbound direction (the host's own statements, before
    /// the relay carries frames).
    inbound_sequence: u64,
}

/// Which end of a connection a hello comes from: its MAC names it, so neither end's hello can be
/// presented as the other's.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Dialer = 1,
    Listener = 2,
}

impl Role {
    const fn other(self) -> Self {
        match self {
            Self::Dialer => Self::Listener,
            Self::Listener => Self::Dialer,
        }
    }
}

fn hello(plan: &MemberPlan, agreement: &[u8; 32], nonce: &[u8; 32], role: Role) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(HELLO_BYTES);
    bytes.extend_from_slice(HELLO_MAGIC);
    for word in [plan.ranks, plan.first_rank, plan.local] {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes.extend_from_slice(agreement);
    bytes.extend_from_slice(nonce);
    let mac = hmac_sha256(plan.secret.bytes(), &[HELLO_DOMAIN, &[role as u8], &bytes]);
    bytes.extend_from_slice(&mac);
    bytes
}

/// **A remote member's hello, held to this member's group**: its MAC under the group's secret and
/// the sender's `role`, the same ranks and agreement, and ranks of its own that this member does
/// not run. Answers its ranks and its nonce.
fn their_ranks(
    plan: &MemberPlan,
    agreement: &[u8; 32],
    bytes: &[u8],
    role: Role,
) -> io::Result<(std::ops::Range<u32>, [u8; 32])> {
    let word = |at: usize| -> io::Result<u32> {
        bytes
            .get(at..at + 4)
            .and_then(|field| field.try_into().ok())
            .map(u32::from_le_bytes)
            .ok_or_else(|| refused("a short member hello"))
    };
    if bytes.len() != HELLO_BYTES || bytes.get(..8) != Some(&HELLO_MAGIC[..]) {
        return Err(refused("a member hello this build does not read"));
    }
    let (body, mac) = bytes.split_at(HELLO_BYTES - 32);
    let wanted = hmac_sha256(plan.secret.bytes(), &[HELLO_DOMAIN, &[role as u8], body]);
    if mac
        .iter()
        .zip(wanted.iter())
        .fold(0_u8, |acc, (a, b)| acc | (a ^ b))
        != 0
    {
        return Err(refused(
            "a member hello the group's secret does not authenticate",
        ));
    }
    let nonce: [u8; 32] = body
        .get(52..84)
        .and_then(|nonce| nonce.try_into().ok())
        .ok_or_else(|| refused("a short member hello"))?;
    if word(8)? != plan.ranks || bytes.get(20..52) != Some(&agreement[..]) {
        return Err(refused(
            "a member of another group (another size, model or run) answered: refused",
        ));
    }
    let (first, local) = (word(12)?, word(16)?);
    let ranks = first..first.saturating_add(local);
    let mine = plan.local_ranks();
    if local == 0 || ranks.end > plan.ranks || (ranks.start < mine.end && mine.start < ranks.end) {
        return Err(refused(format!(
            "a member that runs ranks {ranks:?} beside this member's {mine:?}: ranks are run once"
        )));
    }
    Ok((ranks, nonce))
}

/// **What a greeting settles on one connection**: the other member's ranks, and this connection's
/// two keys — the one this end seals with and the one it opens with.
struct Greeted {
    ranks: std::ops::Range<u32>,
    sends: Zeroizing<[u8; 32]>,
    receives: Zeroizing<[u8; 32]>,
}

/// Exchanges hellos on one connection: this member's out, the other's in, held to the group.
fn greet(
    connection: &mut PortableConnection,
    ticket: RouteTicket,
    plan: &MemberPlan,
    agreement: &[u8; 32],
    role: Role,
) -> io::Result<Greeted> {
    let nonce = random_bytes()?;
    let request = SendRequest::<AtMostOnce>::new(
        ticket,
        TransferContract {
            ordering: TransferOrdering::Fenced,
            visibility: MemoryVisibility::AfterCompletion,
        },
        1,
        hello(plan, agreement, &nonce, role),
        u64::try_from(HANDSHAKE_TIMEOUT.as_millis()).unwrap_or(u64::MAX),
    )
    .map_err(transported)?;
    connection
        .send_transfer(&OutboundSend::AtMostOnce(request), ticket.fencing())
        .map_err(transported)?;
    // the other end's hello comes at once or not at all (review M2)
    let answer = connection
        .receive_transfer_within(u64::try_from(HANDSHAKE_TIMEOUT.as_millis()).unwrap_or(u64::MAX))
        .map_err(transported)?;
    let (ranks, theirs) = their_ranks(plan, agreement, answer.bytes(), role.other())?;
    // a write never blocks for good (review H1)
    connection
        .stream_mut()
        .set_write_timeout(Some(WRITE_TIMEOUT))?;
    Ok(Greeted {
        ranks,
        sends: direction_key(plan.secret.bytes(), &nonce, &theirs),
        receives: direction_key(plan.secret.bytes(), &theirs, &nonce),
    })
}

/// **Connects this member to every other** (the mesh): dials every member of lower first rank
/// twice and accepts two connections from every member of higher, each connection's handshake
/// proving the group's secret; the hellos name each connection's member, and each pair's two
/// connections are sorted into the one this member writes and the one it reads.
fn mesh(plan: &MemberPlan, agreement: &[u8; 32]) -> io::Result<Vec<Peer>> {
    let identity = group_identity(agreement)?;
    let config = config(plan, identity)?;
    let mut challenges = OsChallenges::seeded()?;
    let mut peers = Vec::new();
    // the members after this one dial it: two connections each, the first theirs to write
    let expected = plan
        .ranks
        .saturating_sub(plan.first_rank.saturating_add(plan.local));
    if let Some(listen) = plan.listen {
        let listener = PortableListener::bind(listen, config.clone()).map_err(transported)?;
        let bound = listener.local_address().map_err(transported)?;
        let deadline = Instant::now() + plan.join_timeout;
        // **The wait for the others is bounded**: an accept blocks, so a waker connects once the
        // deadline passes (and once the mesh is complete, to end its own wait); its connection
        // proves nothing and is refused like any other that cannot
        let done = Arc::new(AtomicBool::new(false));
        let waker = {
            let done = Arc::clone(&done);
            std::thread::spawn(move || {
                while Instant::now() < deadline && !done.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(100));
                }
                if !done.load(Ordering::Acquire) {
                    let _ = TcpStream::connect(bound);
                }
            })
        };
        let mut accepted: Vec<(Greeted, PortableConnection)> = Vec::new();
        let mut covered = 0_u32;
        let joined = (|| -> io::Result<()> {
            while covered < expected {
                if Instant::now() >= deadline {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!(
                            "the members after rank {} did not join within {} ms",
                            plan.first_rank,
                            plan.join_timeout.as_millis()
                        ),
                    ));
                }
                // a connection that cannot prove the group's secret, or that is of another group,
                // is dropped and the wait goes on: an anonymous caller cannot end a member's join
                let mut connection = match listener.accept(&mut challenges) {
                    Ok(connection) => connection,
                    Err(error) => {
                        if Instant::now() < deadline {
                            eprintln!("tenta member refused a connection: {error:?}");
                        }
                        continue;
                    }
                };
                let ticket = ticket(identity, u64::from(plan.first_rank))?;
                let greeted = match greet(&mut connection, ticket, plan, agreement, Role::Listener)
                {
                    Ok(greeted) => greeted,
                    Err(error) => {
                        eprintln!("tenta member refused a connection: {error}");
                        continue;
                    }
                };
                match accepted
                    .iter()
                    .position(|(held, _)| held.ranks == greeted.ranks)
                {
                    // the second of a pair's connections: the first is theirs to write, this ours
                    Some(at) => {
                        let (first, inbound) = accepted.remove(at);
                        let ranks = greeted.ranks.clone();
                        covered = covered.saturating_add(ranks.end - ranks.start);
                        peers.push(Peer {
                            ranks: ranks.clone(),
                            outbound: Arc::new(Mutex::new(Outbound {
                                connection,
                                ticket,
                                next: 2,
                                key: greeted.sends,
                                sequence: 0,
                            })),
                            inbound,
                            inbound_key: first.receives,
                            inbound_sequence: 0,
                        });
                    }
                    None => accepted.push((greeted, connection)),
                }
            }
            Ok(())
        })();
        done.store(true, Ordering::Release);
        let _ = waker.join();
        joined?;
    }
    // this member dials every member before it: the first connection is ours to write
    // **A member before this one may not be listening yet**: its host may still be reading its
    // model, so a refused connection is tried again until the join timeout
    let dial_deadline = Instant::now() + plan.join_timeout;
    let connect =
        |address: &SocketAddr, challenges: &mut OsChallenges| -> io::Result<PortableConnection> {
            loop {
                match PortableConnection::connect(address, &config, challenges) {
                    Ok(connection) => return Ok(connection),
                    // refused (still loading), or a handshake that timed out while the listener
                    // dropped another caller (review M2): tried again until the join timeout
                    Err(_) if Instant::now() < dial_deadline => {
                        std::thread::sleep(Duration::from_millis(250));
                    }
                    Err(error) => return Err(transported(error)),
                }
            }
        };
    for address in &plan.dial {
        let ticket = ticket(identity, u64::from(plan.first_rank))?;
        let greeted_connection = |challenges: &mut OsChallenges| -> io::Result<_> {
            loop {
                let mut connection = connect(address, challenges)?;
                match greet(&mut connection, ticket, plan, agreement, Role::Dialer) {
                    Ok(greeted) => return Ok((connection, greeted)),
                    Err(_) if Instant::now() < dial_deadline => {
                        std::thread::sleep(Duration::from_millis(250));
                    }
                    Err(error) => return Err(error),
                }
            }
        };
        let (first, ours) = greeted_connection(&mut challenges)?;
        let (second, again) = greeted_connection(&mut challenges)?;
        if again.ranks != ours.ranks {
            return Err(refused(format!(
                "{address} answered as two members ({:?} and {:?})",
                ours.ranks, again.ranks
            )));
        }
        let ranks = ours.ranks.clone();
        peers.push(Peer {
            ranks: ranks.clone(),
            outbound: Arc::new(Mutex::new(Outbound {
                connection: first,
                ticket,
                next: 2,
                key: ours.sends,
                sequence: 0,
            })),
            inbound: second,
            inbound_key: again.receives,
            inbound_sequence: 0,
        });
    }
    // every rank run once: this member's and every peer's, covering the group
    let mut covered = plan.local;
    for peer in &peers {
        covered = covered.saturating_add(peer.ranks.end - peer.ranks.start);
    }
    if covered != plan.ranks {
        return Err(refused(format!(
            "the members found run {covered} of the group's {} ranks",
            plan.ranks
        )));
    }
    Ok(peers)
}

/// **The leading member's sink of words** (ADR-0049 slice S24-13b): every connection its host
/// writes, each word one sealed transfer after [`WORD_MAGIC`].
pub struct MemberWords {
    outbound: Arc<Vec<Arc<Mutex<Outbound>>>>,
    member: Arc<Mutex<Option<UnixStream>>>,
    sockets: Arc<Mutex<Vec<TcpStream>>>,
    broken: Arc<AtomicBool>,
}

impl crate::member_words::WordSink for MemberWords {
    /// States `word` on every connection; **a statement that fails breaks the group** (review M1):
    /// some members may hold the word and others not, so every connection is shut and every later
    /// word refused.
    fn state(&self, word: &[u8]) -> io::Result<()> {
        if self.broken.load(Ordering::Acquire) {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "the group across processes is broken",
            ));
        }
        let mut bytes = Vec::with_capacity(WORD_MAGIC.len() + word.len());
        bytes.extend_from_slice(WORD_MAGIC);
        bytes.extend_from_slice(word);
        for peer in self.outbound.iter() {
            let sent = peer
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .send(bytes.clone());
            if let Err(error) = sent {
                self.break_group(&format!("a word could not be stated: {error}"));
                return Err(error);
            }
        }
        Ok(())
    }

    fn break_group(&self, cause: &str) {
        if !self.broken.swap(true, Ordering::AcqRel) {
            eprintln!("tenta member group broken: {cause}");
        }
        shut(&self.member, &self.sockets);
    }
}

/// **How many stated words a following host holds unread at most** (review L3): far beyond the one
/// or two a leader can be ahead (it states a word, then runs it with the followers), and a bound.
const WORD_QUEUE: usize = 1024;
/// **The bytes of stated words a following host holds unread at most** (review L3): a few prefix
/// words of the codec's largest.
const WORD_QUEUE_BYTES: usize = 256 << 20;

/// **The leader's words as a following host's connection to rank zero queues them**, bounded in
/// count and bytes: a leader past either bound ends the connection, never the follower's memory.
#[derive(Clone)]
struct WordQueue {
    sender: std::sync::mpsc::SyncSender<Vec<u8>>,
    queued: Arc<std::sync::atomic::AtomicUsize>,
}

impl WordQueue {
    fn push(&self, word: &[u8]) -> io::Result<()> {
        let held = self.queued.fetch_add(word.len(), Ordering::AcqRel);
        if held.saturating_add(word.len()) > WORD_QUEUE_BYTES {
            return Err(refused(format!(
                "the leader's unread words pass {WORD_QUEUE_BYTES} bytes"
            )));
        }
        match self.sender.try_send(word.to_vec()) {
            Ok(()) => Ok(()),
            Err(std::sync::mpsc::TrySendError::Full(_)) => Err(refused(format!(
                "the leader's unread words pass {WORD_QUEUE}"
            ))),
            // a host that no longer reads the words has ended its run: they go nowhere
            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => Ok(()),
        }
    }
}

/// **The leader's words, as a following host reads them** (ADR-0049 slice S24-13b): in the order
/// stated, until the leader's connection ends.
pub struct LeaderWords {
    receiver: std::sync::mpsc::Receiver<Vec<u8>>,
    queued: Arc<std::sync::atomic::AtomicUsize>,
}

impl LeaderWords {
    /// The next word within `timeout`, for a test.
    #[cfg(all(test, unix))]
    fn next_within(&self, timeout: Duration) -> Result<Vec<u8>, std::sync::mpsc::RecvTimeoutError> {
        let word = self.receiver.recv_timeout(timeout)?;
        self.queued.fetch_sub(word.len(), Ordering::AcqRel);
        Ok(word)
    }
}

impl Iterator for LeaderWords {
    type Item = Vec<u8>;

    fn next(&mut self) -> Option<Vec<u8>> {
        let word = self.receiver.recv().ok()?;
        self.queued.fetch_sub(word.len(), Ordering::AcqRel);
        Some(word)
    }
}

/// **What a member's host states to the others before the relay carries a frame** (ADR-0049 slice
/// S24-13b): the pool it fitted on its own cards, if it fitted one, and each of its ranks' cards —
/// its free bytes and its target — in rank order — and the slot count it derived on its own cards
/// (TF-P02-026, at least one).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemberStatement {
    pub fitted: Option<u64>,
    pub slots: u32,
    /// **The one byte budget this member fitted** (ABI 50, AMD's members of 2026-11-16): the least of its ranks' rooms, its
    /// card's free memory less the rank's fixed part, the group's exchange and its weights, in bytes; zero where the server
    /// cuts no one byte budget. The members cut the least, so every rank of the group holds one `P`.
    pub budget: u64,
    /// **The host memory `--ram` leaves on this member's machine for host key/value stores** (role 19), in bytes; zero for
    /// none. Members of one machine share it: each machine's least room is divided by the ranks its members run, and every
    /// rank takes the least share over the machines, so `--ram` is not counted twice and every rank's store is alike.
    pub host_room: u64,
    /// **This member's machine** ([`machine_identity`]): members stating the same nonzero value share one host's memory;
    /// zero (unread) is a machine of its own.
    pub machine: u64,
    pub cards: Vec<StatedCard>,
}

/// **The identity of the machine this host runs on**, as a member states it: the first eight bytes of SHA-256 over a
/// domain and the operating system's machine id (`/etc/machine-id`, else `/var/lib/dbus/machine-id`, else the host name),
/// so members on one machine state one value and the id itself never crosses; zero where none is read.
#[must_use]
pub fn machine_identity() -> u64 {
    use sha2::{Digest, Sha256};
    let read = [
        "/etc/machine-id",
        "/var/lib/dbus/machine-id",
        "/proc/sys/kernel/hostname",
    ]
    .iter()
    .find_map(|path| {
        std::fs::read_to_string(path)
            .ok()
            .map(|text| text.trim().to_owned())
            .filter(|text| !text.is_empty())
    });
    let Some(id) = read else {
        return 0;
    };
    let mut hash = Sha256::new();
    hash.update(b"tentaforge-member-machine/1");
    hash.update(id.as_bytes());
    let digest = hash.finalize();
    digest
        .first_chunk::<8>()
        .map_or(1, |word| u64::from_le_bytes(*word).max(1))
}

/// **The host store a rank takes** from every member's `(machine, room, ranks)`: each machine's least room over the ranks
/// its members run (an unread machine, zero, is each member's own), the least of those over the machines; zero when any
/// member has no room.
#[must_use]
pub fn host_store_a_rank(members: &[(u64, u64, u32)]) -> u64 {
    let mut machines: Vec<(Option<u64>, u64, u64)> = Vec::new();
    for (machine, room, ranks) in members {
        // an unread machine is a machine of its own, equal to no other
        let key = (*machine != 0).then_some(*machine);
        match machines
            .iter_mut()
            .find(|(seen, _, _)| key.is_some() && *seen == key)
        {
            Some((_, least, total)) => {
                *least = (*least).min(*room);
                *total += u64::from(*ranks);
            }
            None => machines.push((key, *room, u64::from(*ranks))),
        }
    }
    machines
        .iter()
        .map(|(_, room, ranks)| room / (*ranks).max(1))
        .min()
        .unwrap_or(0)
}

/// **One rank's card as its member stated it.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StatedCard {
    pub free: u64,
    pub target: String,
}

/// **What the members agreed on at the mesh** (ADR-0049 slice S24-13b): the pool every member cuts
/// (the least fitted, none when no member fitted one) and every rank's card, in rank order, as its
/// member stated it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupFacts {
    pub pool: Option<u64>,
    /// The one byte budget every member cuts: the least stated (none when no member fitted one).
    pub budget: Option<u64>,
    /// The host key/value store a rank takes: the least stated (zero when any member has none).
    pub host_store: u64,
    /// **The slot count every member cuts** (TF-P02-026): the least any member derived, so every
    /// rank of the group holds the same slots and the seal's agreement hash agrees.
    pub slots: u32,
    /// By rank: the member's first rank and the card it stated for the rank.
    pub cards: Vec<(u32, StatedCard)>,
}

impl MemberStatement {
    /// The statement as it crosses.
    ///
    /// # Errors
    ///
    /// A fitted pool of no positions, more cards than a group holds, or a target past its bound.
    fn encode(&self) -> io::Result<Vec<u8>> {
        if self.fitted == Some(0)
            || self.slots == 0
            || self.cards.len() > tenta_device::plugin::repr::TENSOR_SPAN_MAX_RANKS
        {
            return Err(refused(
                "a member statement of no pool or past a group's cards",
            ));
        }
        let mut bytes = Vec::with_capacity(STATEMENT_HEAD_BYTES + self.cards.len() * 16);
        bytes.extend_from_slice(STATEMENT_MAGIC);
        bytes.push(u8::from(self.fitted.is_some()));
        bytes.extend_from_slice(&self.fitted.unwrap_or(0).to_le_bytes());
        bytes.extend_from_slice(&self.slots.to_le_bytes());
        bytes.extend_from_slice(&self.budget.to_le_bytes());
        bytes.extend_from_slice(&self.host_room.to_le_bytes());
        bytes.extend_from_slice(&self.machine.to_le_bytes());
        bytes.push(u8::try_from(self.cards.len()).map_err(|_| refused("cards past a byte"))?);
        for card in &self.cards {
            let target = card.target.as_bytes();
            if target.len() > STATEMENT_TARGET_BYTES {
                return Err(refused("a card's target past its bound"));
            }
            bytes.extend_from_slice(&card.free.to_le_bytes());
            bytes.push(u8::try_from(target.len()).map_err(|_| refused("a target past a byte"))?);
            bytes.extend_from_slice(target);
        }
        Ok(bytes)
    }

    /// A statement read back, every field bounded and the whole read.
    fn decode(bytes: &[u8]) -> io::Result<Self> {
        let malformed = || refused("a member statement this build does not read");
        if bytes.len() < STATEMENT_HEAD_BYTES || bytes.get(..8) != Some(&STATEMENT_MAGIC[..]) {
            return Err(malformed());
        }
        let word = |at: usize| -> io::Result<u64> {
            bytes
                .get(at..at + 8)
                .and_then(|word| word.try_into().ok())
                .map(u64::from_le_bytes)
                .ok_or_else(malformed)
        };
        let positions = word(9)?;
        let fitted = match bytes.get(8) {
            Some(0) if positions == 0 => None,
            Some(1) if positions > 0 => Some(positions),
            _ => return Err(malformed()),
        };
        let slots = bytes
            .get(17..21)
            .and_then(|word| word.try_into().ok())
            .map(u32::from_le_bytes)
            .filter(|slots| *slots > 0)
            .ok_or_else(malformed)?;
        let budget = word(21)?;
        let host_room = word(29)?;
        let machine = word(37)?;
        let count = usize::from(*bytes.get(45).ok_or_else(malformed)?);
        if count > tenta_device::plugin::repr::TENSOR_SPAN_MAX_RANKS {
            return Err(malformed());
        }
        let mut at = STATEMENT_HEAD_BYTES;
        let mut cards = Vec::with_capacity(count);
        for _ in 0..count {
            let free = word(at)?;
            let length = usize::from(*bytes.get(at + 8).ok_or_else(malformed)?);
            if length > STATEMENT_TARGET_BYTES {
                return Err(malformed());
            }
            let target = bytes
                .get(at + 9..at + 9 + length)
                .and_then(|text| std::str::from_utf8(text).ok())
                .ok_or_else(malformed)?
                .to_owned();
            cards.push(StatedCard { free, target });
            at += 9 + length;
        }
        if at != bytes.len() {
            return Err(malformed());
        }
        Ok(Self {
            fitted,
            slots,
            budget,
            host_room,
            machine,
            cards,
        })
    }
}

/// **What the members agree on** (ADR-0049 slice S24-13b): this host's statement out on every
/// connection it writes, every other host's read from the connection it reads — sealed and in
/// sequence like every frame after them — the least positions fitted when every member fitted a
/// pool (none when none did), and every rank's card. A member that states other than one card a
/// rank it runs, where any member stated cards, is refused by name.
fn agree_on_statements(
    plan: &MemberPlan,
    peers: &mut [Peer],
    statement: &MemberStatement,
) -> io::Result<GroupFacts> {
    let ours = statement.encode()?;
    for peer in peers.iter_mut() {
        peer.outbound
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .send(ours.clone())?;
    }
    // **One deadline for the whole round** (review L5), not one a peer
    let deadline = Instant::now() + plan.join_timeout;
    let mut pool = statement.fitted;
    let mut slots = statement.slots;
    let mut budget = statement.budget;
    let mut rooms = vec![(statement.machine, statement.host_room, plan.local)];
    let mut stated: Vec<(u32, u32, Vec<StatedCard>)> =
        vec![(plan.first_rank, plan.local, statement.cards.clone())];
    for peer in peers.iter_mut() {
        let received = peer
            .inbound
            .receive_transfer_within(
                u64::try_from(
                    deadline
                        .saturating_duration_since(Instant::now())
                        .as_millis()
                        .max(1),
                )
                .unwrap_or(u64::MAX),
            )
            .map_err(transported)?;
        peer.inbound_sequence = peer.inbound_sequence.wrapping_add(1);
        let theirs = MemberStatement::decode(open(
            &peer.inbound_key,
            peer.inbound_sequence,
            received.bytes(),
        )?)?;
        slots = slots.min(theirs.slots);
        if (budget == 0) != (theirs.budget == 0) {
            return Err(refused(format!(
                "the member of ranks {:?} cut a one byte budget where this one did not, or the                  reverse: the members do not run one command",
                peer.ranks
            )));
        }
        budget = budget.min(theirs.budget);
        rooms.push((
            theirs.machine,
            theirs.host_room,
            peer.ranks.end - peer.ranks.start,
        ));
        pool = match (pool, theirs.fitted) {
            (Some(ours), Some(theirs)) => Some(ours.min(theirs)),
            (None, None) => None,
            _ => {
                return Err(refused(format!(
                    "the member of ranks {:?} fitted a pool where this one did not, or the \
                     reverse: the members do not run one command",
                    peer.ranks
                )));
            }
        };
        stated.push((
            peer.ranks.start,
            peer.ranks.end - peer.ranks.start,
            theirs.cards,
        ));
    }
    stated.sort_by_key(|(first, _, _)| *first);
    let mut cards = Vec::new();
    if stated.iter().any(|(_, _, cards)| !cards.is_empty()) {
        for (first, local, held) in stated {
            if held.len() != local as usize {
                return Err(refused(format!(
                    "the member of first rank {first} stated {} cards for its {local} ranks",
                    held.len()
                )));
            }
            cards.extend(held.into_iter().map(|card| (first, card)));
        }
    }
    Ok(GroupFacts {
        pool,
        budget: (budget > 0).then_some(budget),
        host_store: host_store_a_rank(&rooms),
        slots,
        cards,
    })
}

/// **The host's local relay for its member** (ABI 25): the socket the plugin's member connects to
/// in a private directory, its one-time key, and the threads that carry the member's frames over
/// the mesh's connections.
pub struct GroupRelay {
    plan: MemberPlan,
    /// Every connection this host writes, which the leading member states its words on (ADR-0049
    /// slice S24-13b).
    outbound: Arc<Vec<Arc<Mutex<Outbound>>>>,
    /// The words the leading member states, as a following member's connection to it reads them;
    /// taken once.
    words: Mutex<Option<LeaderWords>>,
    /// Set once this host broke the group (a word it could not state, a word a follower refused).
    broken: Arc<AtomicBool>,
    directory: PathBuf,
    path: PathBuf,
    key: Zeroizing<[u8; 32]>,
    stopped: Arc<AtomicBool>,
    member: Arc<Mutex<Option<UnixStream>>>,
    peers: Arc<Mutex<Vec<TcpStream>>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl std::fmt::Debug for GroupRelay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GroupRelay")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl GroupRelay {
    /// **Joins the mesh and opens the relay**: every other member connected and agreeing on
    /// `agreement` (the host's digest of the model and the run, which every member must share),
    /// then the relay's socket bound in a fresh directory only this user may enter, and its thread
    /// waiting for the member.
    ///
    /// # Errors
    ///
    /// A plan the rules refuse, a member that does not join in time or is of another group, or a
    /// socket that cannot be opened.
    pub fn start(plan: &MemberPlan, agreement: &[u8; 32]) -> io::Result<Self> {
        let statement = MemberStatement {
            slots: 1,
            ..MemberStatement::default()
        };
        Self::start_stating(plan, agreement, &statement).map(|(relay, _)| relay)
    }

    /// **[`Self::start`], and what every member stated** (ADR-0049 slice S24-13b): each member's
    /// host states the pool it fitted on its own cards (or that it fitted none) and its ranks'
    /// cards to every other over the mesh's sealed connections, before the relay carries a frame;
    /// every member takes the least pool — the one the smallest card of the whole group holds — so
    /// the members cut one pool, and every member's planner reads the same machines.
    ///
    /// # Errors
    ///
    /// As [`Self::start`]; a member that states nothing within the join timeout, a statement this
    /// build does not read, or one member fitting a pool where another did not: the members do not
    /// run one command.
    pub fn start_stating(
        plan: &MemberPlan,
        agreement: &[u8; 32],
        statement: &MemberStatement,
    ) -> io::Result<(Self, GroupFacts)> {
        plan.admit()?;
        let mut peers = mesh(plan, agreement)?;
        let facts = agree_on_statements(plan, &mut peers, statement)?;
        let outbound = Arc::new(
            peers
                .iter()
                .map(|peer| Arc::clone(&peer.outbound))
                .collect::<Vec<_>>(),
        );
        // the leader's words reach a following member through its connection to rank zero's
        let queued = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (stated, words) = std::sync::mpsc::sync_channel(WORD_QUEUE);
        let stated = (plan.first_rank != 0).then(|| WordQueue {
            sender: stated,
            queued: Arc::clone(&queued),
        });
        let words = LeaderWords {
            receiver: words,
            queued,
        };
        let suffix: String = random_bytes()?
            .iter()
            .take(8)
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let directory =
            std::env::temp_dir().join(format!("tenta-member-{}-{suffix}", std::process::id()));
        crate::osfs::create_private_dir(&directory, false)?;
        let path = directory.join("relay.sock");
        if path.as_os_str().len() >= TENSOR_MEMBER_RELAY_PATH_BYTES {
            let _ = std::fs::remove_dir(&directory);
            return Err(refused(format!(
                "the relay's socket path {} does not fit a member's {} bytes",
                path.display(),
                TENSOR_MEMBER_RELAY_PATH_BYTES
            )));
        }
        let listener = UnixListener::bind(&path)?;
        let key = random_bytes()?;
        let stopped = Arc::new(AtomicBool::new(false));
        let member = Arc::new(Mutex::new(None));
        // **Every connection, held for shutting from the start** (review M1): a word that cannot be
        // stated, a follower's refusal or the relay's end shuts them all, whether or not the
        // member has connected yet
        let mut held = Vec::with_capacity(2 * peers.len());
        for peer in &mut peers {
            held.push(
                peer.outbound
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .connection
                    .stream_mut()
                    .try_clone()?,
            );
            held.push(peer.inbound.stream_mut().try_clone()?);
        }
        let sockets = Arc::new(Mutex::new(held));
        let identity = LinkIdentity {
            ranks: plan.ranks,
            first_rank: plan.first_rank,
            local: plan.local,
        };
        let thread = {
            let (stopped, member, sockets) = (
                Arc::clone(&stopped),
                Arc::clone(&member),
                Arc::clone(&sockets),
            );
            std::thread::Builder::new()
                .name("tenta-member-relay".to_owned())
                .spawn(move || {
                    if let Err(error) = relay(
                        &listener,
                        (key, identity),
                        (peers, stated),
                        (&stopped, &member, &sockets),
                    ) && !stopped.load(Ordering::Acquire)
                    {
                        eprintln!("tenta member relay broken: {error}");
                    }
                    shut(&member, &sockets);
                })?
        };
        Ok((
            Self {
                plan: plan.clone(),
                outbound,
                words: Mutex::new(Some(words)),
                broken: Arc::new(AtomicBool::new(false)),
                directory,
                path,
                key: Zeroizing::new(key),
                stopped,
                member,
                peers: sockets,
                threads: vec![thread],
            },
            facts,
        ))
    }

    /// **Where the leading member states its words** (ADR-0049 slice S24-13b): every connection
    /// this host writes, each word sealed and in sequence like the relay's frames.
    ///
    /// # Errors
    ///
    /// Refused for a member that does not lead (the member of rank zero leads).
    pub fn word_sink(&self) -> io::Result<MemberWords> {
        if self.plan.first_rank != 0 {
            return Err(refused(
                "the member of rank zero leads a server across processes; this one follows",
            ));
        }
        Ok(MemberWords {
            outbound: Arc::clone(&self.outbound),
            member: Arc::clone(&self.member),
            sockets: Arc::clone(&self.peers),
            broken: Arc::clone(&self.broken),
        })
    }

    /// **Breaks the group from this host** (review M2): the member's link and every connection to
    /// the others shut, so every member's link ends and every model is fenced. What a following
    /// member's host does at the first word its executor refuses.
    pub fn break_group(&self, cause: &str) {
        if !self.broken.swap(true, Ordering::AcqRel) {
            eprintln!("tenta member group broken: {cause}");
        }
        shut(&self.member, &self.peers);
    }

    /// **The leading member's words, as they arrive** (ADR-0049 slice S24-13b), for a following
    /// member's host to run; the iteration ends when the leader's connection does.
    ///
    /// # Errors
    ///
    /// Refused for the leading member, or when the words were taken already.
    pub fn take_words(&self) -> io::Result<LeaderWords> {
        if self.plan.first_rank == 0 {
            return Err(refused("the leading member states words; it reads none"));
        }
        self.words
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .ok_or_else(|| refused("the leader's words were taken already"))
    }

    /// **The member a load joins with** (`join_tensor_group`): the group, this member's first rank,
    /// the relay's path and its one-time key.
    ///
    /// # Errors
    ///
    /// A path the representation cannot hold.
    pub fn member(&self) -> io::Result<TensorMemberRepr> {
        let path = self
            .path
            .to_str()
            .ok_or_else(|| refused("the relay's path is not UTF-8"))?;
        TensorMemberRepr::new(
            self.plan.ranks,
            self.plan.first_rank,
            u64::try_from(self.plan.join_timeout.as_millis())
                .unwrap_or(u64::MAX)
                .clamp(1, tenta_device::plugin::repr::TENSOR_MEMBER_MAX_JOIN_MS),
            *self.key,
            path,
        )
        .map_err(|refusal| refused(format!("{refusal:?}")))
    }
}

impl Drop for GroupRelay {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        shut(&self.member, &self.peers);
        // the relay's thread may still wait for its member: a connection of our own ends that
        if let Ok(stream) = UnixStream::connect(&self.path) {
            drop(stream);
        }
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
        let _ = std::fs::remove_file(&self.path);
        let _ = std::fs::remove_dir(&self.directory);
    }
}

/// Shuts the member's socket and every connection, so every thread reading one leaves.
fn shut(member: &Mutex<Option<UnixStream>>, sockets: &Mutex<Vec<TcpStream>>) {
    if let Some(stream) = member
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
    {
        let _ = stream.shutdown(std::net::Shutdown::Both);
    }
    for socket in sockets
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
    {
        let _ = socket.shutdown(std::net::Shutdown::Both);
    }
}

type Shared<'a> = (
    &'a AtomicBool,
    &'a Arc<Mutex<Option<UnixStream>>>,
    &'a Arc<Mutex<Vec<TcpStream>>>,
);

/// **The relay**: waits for its member, proves the key both ways and holds the member to the
/// ranks this host runs, then carries frames both ways until either side ends.
fn relay(
    listener: &UnixListener,
    (key, identity): ([u8; 32], LinkIdentity),
    (peers, words_to): (Vec<Peer>, Option<WordQueue>),
    (stopped, member, sockets): Shared<'_>,
) -> io::Result<()> {
    let (mut stream, _) = listener.accept()?;
    if stopped.load(Ordering::Acquire) {
        return Ok(());
    }
    stream.set_read_timeout(Some(Duration::from_secs(60)))?;
    let mut key = key;
    let stated = server_handshake(&mut stream, &key, random_bytes()?);
    // the one-time key has done its work (review L2)
    key.zeroize();
    let stated = stated?;
    if stated != identity {
        return Err(refused(format!(
            "the member stated {stated:?} and this host runs {identity:?}"
        )));
    }
    stream.set_read_timeout(None)?;
    // a member that stops reading fails the write, not the relay (review H1)
    stream.set_write_timeout(Some(WRITE_TIMEOUT))?;
    *member.lock().unwrap_or_else(PoisonError::into_inner) = Some(stream.try_clone()?);
    let writer = Arc::new(Mutex::new(stream.try_clone()?));
    let local = identity.first_rank..identity.first_rank.saturating_add(identity.local);
    let mut outbound = Vec::new();
    let mut inbound_threads = Vec::new();
    for peer in peers {
        let ranks = peer.ranks.clone();
        // only the leading member's (rank zero's) connection carries words (S24-13b)
        let words = words_to.clone().filter(|_| ranks.start == 0);
        let writer = Arc::clone(&writer);
        let local = local.clone();
        let mut inbound = peer.inbound;
        let inbound_key = peer.inbound_key;
        let inbound_sequence = peer.inbound_sequence;
        let (member, sockets) = (Arc::clone(member), Arc::clone(sockets));
        inbound_threads.push(
            std::thread::Builder::new()
                .name("tenta-member-inbound".to_owned())
                .spawn(move || {
                    match carry_in(
                        (&mut inbound, inbound_sequence),
                        &inbound_key,
                        (&ranks, &local),
                        (&writer, words.as_ref()),
                    ) {
                        // the far member's host closed its connection: the end of its run, or its
                        // departure — this member's link ends with it either way
                        Err(error) if error.kind() == io::ErrorKind::ConnectionAborted => {
                            println!("tenta member ranks {ranks:?} closed their connection");
                        }
                        Err(error) => {
                            eprintln!(
                                "tenta member relay inbound from ranks {ranks:?} ended: {error}"
                            );
                        }
                        Ok(()) => {}
                    }
                    shut(&member, &sockets);
                })?,
        );
        outbound.push((peer.ranks.clone(), peer.outbound));
    }
    let carried = carry_out(&mut stream, &local, &outbound);
    shut(member, sockets);
    for thread in inbound_threads {
        let _ = thread.join();
    }
    carried
}

/// **The member's frames out**: each checked against the ranks this host runs and the group, then
/// carried to the member that runs its destination as one transfer.
fn carry_out(
    member: &mut UnixStream,
    local: &std::ops::Range<u32>,
    outbound: &[(std::ops::Range<u32>, Arc<Mutex<Outbound>>)],
) -> io::Result<()> {
    let mut payload = Vec::new();
    loop {
        let header = match read_frame(member, &mut payload) {
            Ok(header) => header,
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(error) => return Err(error),
        };
        if !local.contains(&header.source) || local.contains(&header.destination) {
            return Err(refused(format!(
                "the member wrote a frame from rank {} to rank {}, and runs ranks {local:?}",
                header.source, header.destination
            )));
        }
        let mut bytes = Vec::with_capacity(FRAME_HEADER_BYTES + payload.len());
        bytes.extend_from_slice(&header.encode());
        bytes.extend_from_slice(&payload);
        // the ranks are read outside the connection's lock (review L2): a word being stated holds it
        let (_, to) = outbound
            .iter()
            .find(|(ranks, _)| ranks.contains(&header.destination))
            .ok_or_else(|| refused(format!("no member runs rank {}", header.destination)))?;
        to.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .send(bytes)?;
    }
}

/// **A remote member's frames in**: each transfer's header checked — from a rank that member runs,
/// to a rank this host runs — then written to the member.
fn carry_in(
    (connection, read): (&mut PortableConnection, u64),
    key: &[u8; 32],
    (ranks, local): (&std::ops::Range<u32>, &std::ops::Range<u32>),
    (writer, words): (&Mutex<UnixStream>, Option<&WordQueue>),
) -> io::Result<()> {
    // the sequence of the last transfer the host itself read on this connection
    let mut expected = read;
    loop {
        let received = match connection
            .receive_transfer_within(u64::try_from(IDLE_READ.as_millis()).unwrap_or(u64::MAX))
        {
            Ok(received) => received,
            // **An idle connection is not a broken one**: a read that found no frame at all within
            // its deadline (the transport names a part-read transfer otherwise) waits again — a
            // member may idle between words for as long as its host does, and a remote host that
            // stopped is ended by the member's own meeting and queue timeouts
            Err(error)
                if matches!(
                    error.kind(),
                    tenta_transport::error::TransportErrorKind::TransferTimeout { .. }
                ) =>
            {
                continue;
            }
            Err(error)
                if matches!(
                    error.kind(),
                    tenta_transport::error::TransportErrorKind::TruncatedFrame { available: 0, .. }
                        | tenta_transport::error::TransportErrorKind::ConnectionLost
                ) =>
            {
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    format!("{error:?}"),
                ));
            }
            Err(error) => return Err(transported(error)),
        };
        expected = expected.wrapping_add(1);
        let bytes = open(key, expected, received.bytes())?;
        // **A word of the leading member's** (ADR-0049 slice S24-13b): for this host to run, never
        // for its member; a word on any other member's connection is refused
        if let Some(word) = bytes.strip_prefix(WORD_MAGIC) {
            let words = words.ok_or_else(|| {
                refused(format!(
                    "a stated word from ranks {ranks:?}, which do not lead this group"
                ))
            })?;
            words.push(word)?;
            continue;
        }
        let (head, payload) = bytes
            .split_at_checked(FRAME_HEADER_BYTES)
            .ok_or_else(|| refused("a transfer shorter than a frame's header"))?;
        let head: &[u8; FRAME_HEADER_BYTES] =
            head.try_into().map_err(|_| refused("a frame's header"))?;
        let header = LinkFrameHeader::decode(head)?;
        if payload.len() != header.payload_bytes()
            || !ranks.contains(&header.source)
            || !local.contains(&header.destination)
        {
            return Err(refused(format!(
                "a frame from rank {} to rank {} over the connection of ranks {ranks:?}",
                header.source, header.destination
            )));
        }
        let mut member = writer.lock().unwrap_or_else(PoisonError::into_inner);
        write_frame(&mut *member, &header, payload)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(first: u32) -> MemberPlan {
        MemberPlan {
            ranks: 2,
            first_rank: first,
            local: 1,
            listen: (first == 0).then(|| "127.0.0.1:0".parse().expect("an address")),
            dial: if first == 0 {
                Vec::new()
            } else {
                vec!["127.0.0.1:9".parse().expect("an address")]
            },
            secret: GroupSecret::new(vec![7; 32]),
            join_timeout: Duration::from_secs(5),
        }
    }

    #[test]
    fn a_plan_is_held_to_its_rules() {
        plan(0).admit().expect("rank zero of a pair");
        plan(1).admit().expect("rank one of a pair");
        let short = MemberPlan {
            secret: GroupSecret::new(vec![7; 31]),
            ..plan(0)
        };
        assert!(short.admit().is_err());
        let all = MemberPlan {
            local: 2,
            ..plan(0)
        };
        assert!(all.admit().is_err());
        let deaf = MemberPlan {
            listen: None,
            ..plan(0)
        };
        assert!(deaf.admit().is_err());
        let lost = MemberPlan {
            dial: Vec::new(),
            ..plan(1)
        };
        assert!(lost.admit().is_err());
    }

    #[test]
    fn a_hello_names_its_member_and_refuses_another_group() {
        let agreement = [3; 32];
        let ours = plan(0);
        let nonce = [6; 32];
        let theirs = hello(&plan(1), &agreement, &nonce, Role::Dialer);
        assert_eq!(
            their_ranks(&ours, &agreement, &theirs, Role::Dialer).expect("ranks"),
            (1..2, nonce)
        );
        // another agreement, another size, our own ranks again
        assert!(their_ranks(&ours, &[4; 32], &theirs, Role::Dialer).is_err());
        let wide = MemberPlan {
            ranks: 3,
            ..plan(1)
        };
        let wide = hello(&wide, &agreement, &nonce, Role::Dialer);
        assert!(their_ranks(&ours, &agreement, &wide, Role::Dialer).is_err());
        let mine = hello(&plan(0), &agreement, &nonce, Role::Dialer);
        assert!(their_ranks(&ours, &agreement, &mine, Role::Dialer).is_err());
        assert!(their_ranks(&ours, &agreement, &theirs[..20], Role::Dialer).is_err());
        // **the hello is authenticated** (review M1): presented as the other end's, altered in any
        // byte, or written under another secret, it is refused
        assert!(their_ranks(&ours, &agreement, &theirs, Role::Listener).is_err());
        for at in [8, 30, 60, HELLO_BYTES - 1] {
            let mut bent = theirs.clone();
            bent[at] ^= 1;
            assert!(
                their_ranks(&ours, &agreement, &bent, Role::Dialer).is_err(),
                "{at}"
            );
        }
        let stranger = MemberPlan {
            secret: GroupSecret::new(vec![9; 32]),
            ..plan(1)
        };
        let forged = hello(&stranger, &agreement, &nonce, Role::Dialer);
        assert!(their_ranks(&ours, &agreement, &forged, Role::Dialer).is_err());
    }

    /// **A frame is sealed to its connection, its direction and its place** (review M1): opened in
    /// order it is the frame; altered, replayed, reordered, or opened with the other direction's or
    /// another connection's key it is refused.
    #[test]
    fn a_sealed_frame_is_refused_altered_replayed_or_reordered() {
        let secret = [7_u8; 32];
        let (dialer, listener) = ([1_u8; 32], [2_u8; 32]);
        let sends = direction_key(&secret, &dialer, &listener);
        let other_way = direction_key(&secret, &listener, &dialer);
        let first = seal(&sends, 1, b"frame one");
        let second = seal(&sends, 2, b"frame two");
        assert_eq!(open(&sends, 1, &first).expect("in order"), b"frame one");
        assert_eq!(open(&sends, 2, &second).expect("in order"), b"frame two");
        // replayed, reordered
        assert!(open(&sends, 3, &second).is_err());
        assert!(open(&sends, 1, &second).is_err());
        // altered anywhere: sequence, frame, MAC
        for at in [0, 9, first.len() - 1] {
            let mut bent = first.clone();
            bent[at] ^= 0x10;
            assert!(open(&sends, 1, &bent).is_err(), "{at}");
        }
        // the other direction's key, another connection's, a truncated seal
        assert!(open(&other_way, 1, &first).is_err());
        let elsewhere = direction_key(&secret, &[3; 32], &listener);
        assert!(open(&elsewhere, 1, &first).is_err());
        assert!(open(&sends, 1, &first[..20]).is_err());
    }

    /// **Challenges never repeat and never fall back to a constant** (review L1).
    #[test]
    fn challenges_are_fresh_every_time() {
        let mut challenges = OsChallenges::seeded().expect("the generator");
        let drawn: Vec<_> = (0..200).map(|_| challenges.next_challenge()).collect();
        let mut unique = drawn.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), drawn.len());
        assert!(!drawn.contains(&[0x5a; CHALLENGE_BYTES]));
    }

    /// **The secret is never printed** (review L2).
    #[test]
    fn a_plan_prints_no_secret() {
        let printed = format!("{:?}", plan(0));
        assert!(
            printed.contains("<redacted>") && !printed.contains("[7, 7"),
            "{printed}"
        );
    }

    /// **An idle connection does not hold the mesh's join** (review M2): a caller that connects and
    /// says nothing is dropped after the handshake's timeout, and a member that dials meanwhile
    /// joins.
    #[test]
    #[cfg(unix)]
    fn an_idle_connection_does_not_stop_a_member_joining() {
        let address = free_addresses(1)[0];
        let agreement = [9; 32];
        let first = MemberPlan {
            listen: Some(address),
            join_timeout: Duration::from_secs(60),
            ..plan(0)
        };
        let second = MemberPlan {
            dial: vec![address],
            join_timeout: Duration::from_secs(60),
            ..plan(1)
        };
        let started = std::thread::spawn(move || GroupRelay::start(&first, &agreement));
        std::thread::sleep(Duration::from_millis(300));
        // the idle caller, held open for the whole test
        let idle = TcpStream::connect(address).expect("an idle caller");
        let began = Instant::now();
        let joined = GroupRelay::start(&second, &agreement).expect("the member joins");
        let listening = started
            .join()
            .expect("the listener's thread")
            .expect("it joins");
        assert!(
            began.elapsed() < Duration::from_secs(30),
            "joined in {:?}",
            began.elapsed()
        );
        drop((idle, joined, listening));
    }

    /// **Two members' relays over loopback carry a member's frame to the other, whole**, after
    /// both handshakes — the mesh's (the group's secret) and each member's own link (its one-time
    /// key) — and a member that leaves ends the other's link instead of leaving it waiting. Real
    /// sockets: TCP on loopback and the relays' Unix sockets.
    #[test]
    #[cfg(unix)]
    fn a_frame_crosses_two_relays_over_loopback_and_a_departure_ends_the_link() {
        use tenta_device::plugin::exchange_link::{
            LinkFrameHeader, REGION_SLOT_EVEN, client_handshake, read_frame, write_frame,
        };
        let address = free_addresses(1)[0];
        let agreement = [9; 32];
        let first = MemberPlan {
            listen: Some(address),
            ..plan(0)
        };
        let second = MemberPlan {
            dial: vec![address],
            ..plan(1)
        };
        let started = std::thread::spawn(move || GroupRelay::start(&first, &agreement));
        std::thread::sleep(Duration::from_millis(200));
        let relay_one = GroupRelay::start(&second, &agreement).expect("the second member");
        let relay_zero = started
            .join()
            .expect("the first member's thread")
            .expect("the first");
        let connect = |relay: &GroupRelay| {
            let member = relay.member().expect("a member");
            let mut stream =
                UnixStream::connect(member.relay_path().expect("a path")).expect("the relay");
            client_handshake(
                &mut stream,
                &member.link_key,
                LinkIdentity {
                    ranks: 2,
                    first_rank: member.first_rank,
                    local: 1,
                },
                [5; 32],
            )
            .expect("the key proved");
            stream
        };
        let mut zero = connect(&relay_zero);
        let mut one = connect(&relay_one);
        let header =
            LinkFrameHeader::data(0, 1, 3, REGION_SLOT_EVEN, 64, (4, 16, 2)).expect("a data frame");
        write_frame(&mut zero, &header, &[1, 2, 3, 4, 5, 6, 7, 8]).expect("written");
        let mut payload = Vec::new();
        assert_eq!(read_frame(&mut one, &mut payload).expect("carried"), header);
        assert_eq!(payload, [1, 2, 3, 4, 5, 6, 7, 8]);
        // a frame the member may not write — from a rank it does not run — ends its own link
        let forged =
            LinkFrameHeader::data(0, 1, 3, REGION_SLOT_EVEN, 0, (4, 0, 1)).expect("a frame");
        write_frame(&mut one, &forged, &[0; 4]).expect("written");
        assert!(
            read_frame(&mut one, &mut payload).is_err(),
            "the relay ended the link"
        );
        // and the other member's link ends with it: no member waits on a departed one
        assert!(
            read_frame(&mut zero, &mut payload).is_err(),
            "the far link ended too"
        );
        drop((relay_zero, relay_one));
    }

    /// **A member that cannot prove the group's secret is refused before any frame crosses.**
    #[test]
    fn a_member_of_another_secret_is_refused_at_the_mesh() {
        let address = free_addresses(1)[0];
        let agreement = [9; 32];
        let first = MemberPlan {
            listen: Some(address),
            join_timeout: Duration::from_secs(2),
            ..plan(0)
        };
        let second = MemberPlan {
            dial: vec![address],
            secret: GroupSecret::new(vec![8; 32]),
            join_timeout: Duration::from_secs(2),
            ..plan(1)
        };
        let started = std::thread::spawn(move || GroupRelay::start(&first, &agreement));
        std::thread::sleep(Duration::from_millis(200));
        assert!(
            GroupRelay::start(&second, &agreement).is_err(),
            "the dialer is refused"
        );
        assert!(
            started.join().expect("the listener's thread").is_err(),
            "the listener admits nobody"
        );
    }

    /// **Two members of one run agree; a run of another prompt does not**, whatever cards and
    /// member each names.
    #[test]
    fn members_of_one_run_share_an_agreement() {
        let words = |list: &[&str]| -> Vec<std::ffi::OsString> {
            list.iter().map(std::ffi::OsString::from).collect()
        };
        let zero = run_agreement(
            b"manifest",
            words(&[
                "run",
                "--member",
                "0/2,listen=a",
                "--devices",
                "0",
                "--text",
                "hi",
            ]),
        );
        let one = run_agreement(
            b"manifest",
            words(&[
                "run",
                "--devices",
                "1",
                "--member",
                "1/2,dial=a",
                "--text",
                "hi",
            ]),
        );
        assert_eq!(zero, one);
        let other = run_agreement(b"manifest", words(&["run", "--text", "bye"]));
        assert_ne!(zero, other);
        assert_ne!(
            zero,
            run_agreement(b"another", words(&["run", "--text", "hi"]))
        );
    }

    /// Three free loopback addresses, for members that listen.
    /// **Free loopback addresses, outside the kernel's ephemeral range** (review L8): a port the
    /// kernel handed out for `:0` and that was then let go is the next one it hands to an outgoing
    /// connection — another test's dial — so the listener that binds it later can find it taken.
    /// These are taken from a range no outgoing connection uses, a different window a call and a
    /// process, each held free when chosen.
    fn free_addresses(count: usize) -> Vec<SocketAddr> {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let base = 20_000 + (std::process::id() % 97) * 120;
        let mut addresses = Vec::with_capacity(count);
        while addresses.len() < count {
            let step = NEXT.fetch_add(1, Ordering::Relaxed);
            let port = u16::try_from(base + step % 120).expect("a port");
            let address: SocketAddr = ([127, 0, 0, 1], port).into();
            if std::net::TcpListener::bind(address).is_ok() {
                addresses.push(address);
            }
            assert!(step < 100_000, "no free port");
        }
        addresses
    }

    /// The plan of member `first` of a group of `ranks` members of one rank each, every member
    /// before the last listening at its own address.
    #[cfg(unix)]
    fn plan_of(first: u32, ranks: u32, addresses: &[SocketAddr]) -> MemberPlan {
        MemberPlan {
            ranks,
            first_rank: first,
            local: 1,
            listen: (first + 1 < ranks).then(|| addresses[first as usize]),
            dial: addresses[..first as usize].to_vec(),
            secret: GroupSecret::new(vec![7; 32]),
            join_timeout: Duration::from_secs(20),
        }
    }

    /// The member's end of a relay: its link connected and its key proved.
    #[cfg(unix)]
    fn member_of(relay: &GroupRelay, ranks: u32) -> UnixStream {
        use tenta_device::plugin::exchange_link::client_handshake;
        let member = relay.member().expect("a member");
        let mut stream =
            UnixStream::connect(member.relay_path().expect("a path")).expect("the relay");
        client_handshake(
            &mut stream,
            &member.link_key,
            LinkIdentity {
                ranks,
                first_rank: member.first_rank,
                local: 1,
            },
            [5; 32],
        )
        .expect("the key proved");
        stream
    }

    /// **A group of three members meshes, agrees on one pool and carries frames between every
    /// pair** (ADR-0049 slice S24-13b; real loopback TCP and Unix sockets, no card): each member's
    /// host fits another pool on its own cards and all three cut the least; a frame from the last
    /// member reaches each of the others, and one from the first reaches the last through the
    /// middle member's mesh, never through it.
    #[test]
    #[cfg(unix)]
    fn three_members_agree_on_one_pool_and_carry_frames_between_every_pair() {
        use tenta_device::plugin::exchange_link::{LinkFrameHeader, REGION_SLOT_ODD};
        let addresses = free_addresses(2);
        let agreement = [4; 32];
        let fitted = [9_000_u64, 7_500, 8_250];
        let slots = [12_u32, 9, 40];
        let handles: Vec<_> = (0..3_u32)
            .map(|first| {
                let plan = plan_of(first, 3, &addresses);
                std::thread::spawn(move || {
                    GroupRelay::start_stating(
                        &plan,
                        &agreement,
                        &MemberStatement {
                            fitted: Some(fitted[first as usize]),
                            slots: slots[first as usize],
                            budget: 0,
                            host_room: 0,
                            machine: 0,
                            cards: vec![StatedCard {
                                free: 1000 + u64::from(first),
                                target: format!("gfx120{first}"),
                            }],
                        },
                    )
                })
            })
            .collect();
        let relays: Vec<(GroupRelay, GroupFacts)> = handles
            .into_iter()
            .map(|handle| handle.join().expect("a member's thread").expect("it joins"))
            .collect();
        for (_, facts) in &relays {
            assert_eq!(facts.pool, Some(7_500), "the least pool of the three");
            assert_eq!(
                facts.slots, 9,
                "the least slot count of the three (TF-P02-026)"
            );
            // every member reads every rank's card, in rank order
            let stated: Vec<(u32, u64, &str)> = facts
                .cards
                .iter()
                .map(|(first, card)| (*first, card.free, card.target.as_str()))
                .collect();
            assert_eq!(
                stated,
                [
                    (0, 1000, "gfx1200"),
                    (1, 1001, "gfx1201"),
                    (2, 1002, "gfx1202")
                ]
            );
        }
        let mut members: Vec<UnixStream> = relays
            .iter()
            .map(|(relay, _)| member_of(relay, 3))
            .collect();
        let mut payload = Vec::new();
        for (source, destination) in [(2_u32, 0_u32), (2, 1), (0, 2), (1, 0)] {
            let header =
                LinkFrameHeader::data(source, destination, 1, REGION_SLOT_ODD, 8, (4, 0, 1))
                    .expect("a data frame");
            let bytes = [source as u8, destination as u8, 7, 9];
            write_frame(&mut members[source as usize], &header, &bytes).expect("written");
            assert_eq!(
                read_frame(&mut members[destination as usize], &mut payload).expect("carried"),
                header
            );
            assert_eq!(payload, bytes);
        }
        drop(members);
        drop(relays);
    }

    /// **The leading member's words reach every follower's host, in order, beside the frames**
    /// (ADR-0049 slice S24-13b; real loopback sockets): words stated by rank zero's host arrive at
    /// the other members' hosts in the order stated, a frame between the members still crosses
    /// after them (the connection's seal and sequence carry both), a follower has no sink and the
    /// leader no words, and the words end when the leader's relay does.
    ///
    /// **Mutation caught:** words delivered to the member's plugin as frames, a follower allowed
    /// to state, or the words' channel outliving the leader.
    #[test]
    #[cfg(unix)]
    fn the_leaders_words_reach_every_follower_in_order() {
        use crate::member_words::WordSink;
        use tenta_device::plugin::exchange_link::{LinkFrameHeader, REGION_SLOT_EVEN};
        let addresses = free_addresses(2);
        let agreement = [6; 32];
        let handles: Vec<_> = (0..3_u32)
            .map(|first| {
                let plan = plan_of(first, 3, &addresses);
                std::thread::spawn(move || GroupRelay::start(&plan, &agreement))
            })
            .collect();
        let relays: Vec<GroupRelay> = handles
            .into_iter()
            .map(|handle| handle.join().expect("a thread").expect("it joins"))
            .collect();
        assert!(relays[1].word_sink().is_err(), "a follower states nothing");
        assert!(relays[0].take_words().is_err(), "the leader reads no words");
        let followers: Vec<_> = relays[1..]
            .iter()
            .map(|relay| relay.take_words().expect("the words"))
            .collect();
        assert!(relays[1].take_words().is_err(), "taken once");
        let mut members: Vec<UnixStream> = relays.iter().map(|relay| member_of(relay, 3)).collect();
        let sink = relays[0].word_sink().expect("the leader's sink");
        for word in [&b"first"[..], b"second", b""] {
            sink.state(word).expect("stated");
        }
        for words in &followers {
            for expected in [&b"first"[..], b"second", b""] {
                assert_eq!(
                    words.next_within(Duration::from_secs(5)).expect("a word"),
                    expected
                );
            }
        }
        let header =
            LinkFrameHeader::data(0, 2, 1, REGION_SLOT_EVEN, 0, (4, 0, 1)).expect("a frame");
        write_frame(&mut members[0], &header, &[1, 2, 3, 4]).expect("written");
        let mut payload = Vec::new();
        assert_eq!(
            read_frame(&mut members[2], &mut payload).expect("carried"),
            header
        );
        drop(members);
        let mut relays = relays.into_iter();
        drop(relays.next());
        for words in &followers {
            // the leader's words end with its relay
            loop {
                match words.next_within(Duration::from_secs(10)) {
                    Ok(_) => continue,
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        panic!("the words outlived the leader")
                    }
                }
            }
        }
        drop(relays);
    }

    /// **A word from a member that does not lead is refused, and ends the link it came on**
    /// (review L6): the follower of ranks 2 reads a word on its connection from rank 1, refuses it,
    /// and its member's link ends; the leader alone closing ends a follower's words.
    ///
    /// **Mutation caught:** a word accepted from any member's connection.
    #[test]
    #[cfg(unix)]
    fn a_word_from_a_member_that_does_not_lead_is_refused() {
        use crate::member_words::WordSink;
        let addresses = free_addresses(2);
        let agreement = [8; 32];
        let handles: Vec<_> = (0..3_u32)
            .map(|first| {
                let plan = plan_of(first, 3, &addresses);
                std::thread::spawn(move || GroupRelay::start(&plan, &agreement))
            })
            .collect();
        let relays: Vec<GroupRelay> = handles
            .into_iter()
            .map(|handle| handle.join().expect("a thread").expect("it joins"))
            .collect();
        let mut members: Vec<UnixStream> = relays.iter().map(|relay| member_of(relay, 3)).collect();
        // a sink over rank 1's own connections: what a member that does not lead could send
        let forged = MemberWords {
            outbound: Arc::clone(&relays[1].outbound),
            member: Arc::clone(&relays[1].member),
            sockets: Arc::clone(&relays[1].peers),
            broken: Arc::new(AtomicBool::new(false)),
        };
        forged.state(b"not the leader's").expect("written");
        let mut payload = Vec::new();
        assert!(
            read_frame(&mut members[2], &mut payload).is_err(),
            "the follower's link ended"
        );
        let words = relays[2].take_words().expect("the words");
        assert_eq!(
            words.next_within(Duration::from_secs(10)),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected),
            "the forged word reached nobody"
        );
        drop(members);
        drop(relays);
    }

    /// **A word that cannot be stated breaks the group** (review M1): once the follower is gone, a
    /// statement fails, the sink is broken for good — every later word refused at once, the drop
    /// of a parked prefix too — and the leader's own member link is shut.
    ///
    /// **Mutation caught:** a failed statement that leaves the other connections open, or a sink
    /// that states again after one failed.
    #[test]
    #[cfg(unix)]
    fn a_failed_statement_breaks_the_group() {
        use crate::member_words::WordSink;
        let addresses = free_addresses(1);
        let agreement = [10; 32];
        let first = plan_of(0, 2, &addresses);
        let second = plan_of(1, 2, &addresses);
        let listening = std::thread::spawn(move || GroupRelay::start(&first, &agreement));
        std::thread::sleep(Duration::from_millis(200));
        let follower = GroupRelay::start(&second, &agreement).expect("the follower");
        let leader = listening.join().expect("a thread").expect("the leader");
        let mut ours = member_of(&leader, 2);
        let _theirs = member_of(&follower, 2);
        let sink = leader.word_sink().expect("the leader's sink");
        sink.state(b"one").expect("stated");
        drop(follower);
        let failed = (0..200).find_map(|_| {
            std::thread::sleep(Duration::from_millis(10));
            sink.state(&[0; 4096]).err()
        });
        assert!(failed.is_some(), "a statement to a departed member fails");
        assert!(sink.state(b"after").is_err(), "nothing is stated after it");
        let mut payload = Vec::new();
        assert!(
            read_frame(&mut ours, &mut payload).is_err(),
            "the leader's own link shut"
        );
        drop(leader);
    }

    /// **A member's one byte budget and host store share cross whole** (AMD's members under one budget, 2026-11-16), at their
    /// offsets after the slot count, and a statement cut short of them is refused.
    ///
    /// **Mutation.** Leave either word out of the encoding, or read it at another offset: this fails.
    #[test]
    fn a_members_budget_and_host_store_cross_whole() {
        let statement = MemberStatement {
            fitted: Some(4096),
            slots: 128,
            budget: 1_450_000_000,
            host_room: 19_262_292_582,
            machine: 0x0123_4567_89ab_cdef,
            cards: vec![StatedCard {
                free: 30 << 30,
                target: "gfx1201".to_owned(),
            }],
        };
        let bytes = statement.encode().expect("encoded");
        assert_eq!(bytes[21..29], 1_450_000_000_u64.to_le_bytes());
        assert_eq!(bytes[29..37], 19_262_292_582_u64.to_le_bytes());
        assert_eq!(bytes[37..45], 0x0123_4567_89ab_cdef_u64.to_le_bytes());
        assert_eq!(MemberStatement::decode(&bytes).expect("decoded"), statement);
        assert!(MemberStatement::decode(&bytes[..STATEMENT_HEAD_BYTES - 1]).is_err());
    }

    /// **Members of one machine share its `--ram` room** (AMD, 2026-11-16: two members on one machine each stated the whole
    /// room, 93 GB claimed against 66 GB): a machine's least room is divided by every rank its members run, a member of an
    /// unread machine is a machine of its own, and every rank takes the least share over the machines.
    ///
    /// **Mutation.** Divide by each member's own ranks, or let two unread machines share: this fails.
    #[test]
    fn members_of_one_machine_share_its_room() {
        const GIB: u64 = 1 << 30;
        // two members of one rank each on one machine: 46 GiB between two ranks
        assert_eq!(
            host_store_a_rank(&[(9, 46 * GIB, 1), (9, 46 * GIB, 1)]),
            23 * GIB
        );
        // on two machines each keeps its own
        assert_eq!(
            host_store_a_rank(&[(9, 46 * GIB, 1), (8, 46 * GIB, 1)]),
            46 * GIB
        );
        // unread machines never share, and the least room of a machine is its room
        assert_eq!(
            host_store_a_rank(&[(0, 40 * GIB, 1), (0, 40 * GIB, 1)]),
            40 * GIB
        );
        assert_eq!(
            host_store_a_rank(&[(9, 40 * GIB, 2), (9, 46 * GIB, 2)]),
            10 * GIB
        );
        // a member with no room leaves every rank none
        assert_eq!(host_store_a_rank(&[(9, 0, 1), (8, 46 * GIB, 1)]), 0);
        assert_eq!(host_store_a_rank(&[]), 0);
    }

    /// **A statement is read whole, and members that do not fit a pool alike are refused**;
    /// members that fit none agree on none (ADR-0049 slice S24-13b).
    #[test]
    #[cfg(unix)]
    fn a_statement_is_read_whole_and_members_must_agree_on_fitting() {
        let statement = MemberStatement {
            fitted: Some(42),
            slots: 17,
            budget: 1 << 30,
            host_room: 3 << 30,
            machine: 7,
            cards: vec![
                StatedCard {
                    free: 7,
                    target: "gfx1201".to_owned(),
                },
                StatedCard {
                    free: 9,
                    target: String::new(),
                },
            ],
        };
        let bytes = statement.encode().expect("encoded");
        assert_eq!(MemberStatement::decode(&bytes).expect("decoded"), statement);
        let none = MemberStatement {
            slots: 1,
            ..MemberStatement::default()
        };
        // a statement of no slots is not written, nor read
        assert!(MemberStatement::default().encode().is_err());
        let mut no_slots = bytes.clone();
        no_slots[17..21].copy_from_slice(&0_u32.to_le_bytes());
        assert!(MemberStatement::decode(&no_slots).is_err());
        assert_eq!(
            MemberStatement::decode(&none.encode().expect("encoded")).expect("decoded"),
            none
        );
        // a flag that disagrees with its positions, a short or a long statement, a target past
        // its bound
        let mut bent = bytes.clone();
        bent[8] = 0;
        assert!(MemberStatement::decode(&bent).is_err());
        assert!(MemberStatement::decode(&bytes[..bytes.len() - 1]).is_err());
        let mut long = bytes.clone();
        long.push(0);
        assert!(MemberStatement::decode(&long).is_err());
        let wide = MemberStatement {
            budget: 0,
            host_room: 0,
            machine: 0,
            fitted: None,
            slots: 1,
            cards: vec![StatedCard {
                free: 1,
                target: "x".repeat(STATEMENT_TARGET_BYTES + 1),
            }],
        };
        assert!(wide.encode().is_err());
        let fitting = |fitted| MemberStatement {
            budget: 0,
            host_room: 0,
            machine: 0,
            fitted,
            slots: 1,
            cards: Vec::new(),
        };
        let addresses = free_addresses(1);
        let agreement = [5; 32];
        let first = plan_of(0, 2, &addresses);
        let second = plan_of(1, 2, &addresses);
        let listening = std::thread::spawn(move || {
            GroupRelay::start_stating(&first, &agreement, &fitting(Some(10)))
        });
        std::thread::sleep(Duration::from_millis(200));
        let dialing = GroupRelay::start_stating(&second, &agreement, &fitting(None));
        assert!(dialing.is_err(), "the dialer fitted none");
        assert!(
            listening.join().expect("the thread").is_err(),
            "the listener fitted one"
        );
        let addresses = free_addresses(1);
        let first = plan_of(0, 2, &addresses);
        let second = plan_of(1, 2, &addresses);
        let listening = std::thread::spawn(move || {
            GroupRelay::start_stating(&first, &agreement, &fitting(None))
        });
        std::thread::sleep(Duration::from_millis(200));
        let (_, facts) =
            GroupRelay::start_stating(&second, &agreement, &fitting(None)).expect("none");
        assert_eq!(facts.pool, None);
        assert!(facts.cards.is_empty());
        let (_, facts) = listening.join().expect("the thread").expect("none");
        assert_eq!(facts.pool, None);
    }
}
