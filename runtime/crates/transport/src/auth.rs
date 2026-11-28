// =============================================================================
// File: auth.rs
// Description: Version negotiation per connection, and the challenge-response that decides whether
//              a peer is allowed to say anything at all.
// Example: let proof = credential.answer(&challenge);
// =============================================================================

use crate::error::{TransportError, TransportErrorKind, TransportResult};
use crate::frame::TransferIdentity;
use crate::layout::wire_layout;
use sha2::{Digest, Sha256};

/// The transport protocol version this build speaks.
pub const LOCAL_PROTOCOL_VERSION: u16 = 1;

/// The oldest protocol version this build still accepts from a peer.
///
/// Equal to [`LOCAL_PROTOCOL_VERSION`] today, and that is a statement, not an omission: there is no
/// older version in existence, so there is nothing to be compatible with. When there is one, this
/// is where it is declared and `negotiate` already reads it.
pub const MIN_ACCEPTED_PROTOCOL_VERSION: u16 = 1;

/// The version of the state-block schema this build produces and consumes.
pub const LOCAL_STATE_SCHEMA_VERSION: u32 = 1;

/// The length of a handshake challenge, in bytes.
pub const CHALLENGE_BYTES: usize = 32;

/// What the two ends agreed on for this connection.
///
/// Both halves are per connection, as chapter 28 requires for rolling upgrade: two peers of the
/// cluster may have negotiated differently with each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NegotiatedProtocol {
    pub protocol_version: u16,
    pub state_schema_version: u32,
}

/// Negotiates a connection's protocol version, or refuses.
///
/// An unknown version is an error. There is no "speak the lower one and hope", because the lower
/// one may not be a version at all.
pub fn negotiate_protocol(peer_version: u16) -> TransportResult<u16> {
    if peer_version > LOCAL_PROTOCOL_VERSION || peer_version < MIN_ACCEPTED_PROTOCOL_VERSION {
        return Err(TransportError::new(
            TransportErrorKind::UnsupportedProtocolVersion {
                local: LOCAL_PROTOCOL_VERSION,
                peer: peer_version,
            },
        ));
    }
    Ok(peer_version)
}

/// Decides whether the two ends may transfer state to one another.
///
/// Chapter 28: a node whose state-block schema version does not match does not take part in mutual
/// state transfer — the router treats it as a separate pool. It does **not** transfer as much as
/// fits, and there is no per-block fallback, because a partially transferred state is a state
/// nobody can name a version for.
pub fn negotiate_state_schema(peer_schema: u32) -> TransportResult<u32> {
    if peer_schema != LOCAL_STATE_SCHEMA_VERSION {
        return Err(TransportError::new(
            TransportErrorKind::IncompatibleStateSchemaVersion {
                local: LOCAL_STATE_SCHEMA_VERSION,
                peer: peer_schema,
            },
        ));
    }
    Ok(peer_schema)
}

/// HMAC-SHA256, RFC 2104.
///
/// Written out rather than pulled in, because the workspace has exactly two external crates and
/// `sha2` is one of them. The construction is not invented: it is the standard one, and
/// `hmac_matches_rfc_4231_vectors` checks it against the published test vectors rather than against
/// this implementation's own output.
#[must_use]
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    // SHA-256's compression block, which is what RFC 2104 pads the key to. Named
    // `HMAC_BLOCK_BYTES` and not `BLOCK_BYTES`: this tree already spells a quantisation block
    // size under names of that shape — `Q8_0_BLOCK_BYTES` and `Q4_K_BLOCK_BYTES` among them — and
    // a second meaning under the bare name is how a reader ends up believing the wrong number.
    // (Corrected 2026-08-24: the earlier wording claimed four bare `BLOCK_BYTES` constants, two of
    // which are in fact the qualified names above.)
    const HMAC_BLOCK_BYTES: usize = 64;

    // RFC 2104 step 1: a key longer than the block is replaced by its own digest; a shorter one is
    // padded with zeros.
    let mut block = [0_u8; HMAC_BLOCK_BYTES];
    if key.len() > HMAC_BLOCK_BYTES {
        let digest: [u8; 32] = Sha256::digest(key).into();
        // 32 <= 64, so the copy is in range; written as a bounded loop rather than a slice index so
        // the crate keeps its `indexing_slicing` denial.
        for (slot, byte) in block.iter_mut().zip(digest.iter()) {
            *slot = *byte;
        }
    } else {
        for (slot, byte) in block.iter_mut().zip(key.iter()) {
            *slot = *byte;
        }
    }

    let mut inner_pad = [0x36_u8; HMAC_BLOCK_BYTES];
    let mut outer_pad = [0x5c_u8; HMAC_BLOCK_BYTES];
    for (slot, byte) in inner_pad.iter_mut().zip(block.iter()) {
        *slot ^= *byte;
    }
    for (slot, byte) in outer_pad.iter_mut().zip(block.iter()) {
        *slot ^= *byte;
    }

    let mut inner = Sha256::new();
    inner.update(inner_pad);
    inner.update(message);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(outer_pad);
    outer.update(inner_digest);
    outer.finalize().into()
}

/// Compares two digests without an early return.
///
/// A byte-by-byte comparison that stops at the first difference tells an attacker how many bytes it
/// got right. This one always reads both fully.
#[must_use]
pub fn constant_time_eq(left: &[u8; 32], right: &[u8; 32]) -> bool {
    let mut difference = 0_u8;
    for (a, b) in left.iter().zip(right.iter()) {
        difference |= a ^ b;
    }
    difference == 0
}

/// The length of a handshake proof, in bytes: one HMAC-SHA256 output.
pub const PROOF_BYTES: usize = 32;

wire_layout! {
    /// One field of a handshake greeting body — the payload of a `Hello` or a `HelloAck`.
    ///
    /// Until 2026-08-24 this body was four hand-written offsets (`0`, `2`, `6`,
    /// `6 + CHALLENGE_BYTES`) and three hand-written widths spread over four functions, two of
    /// which parse bytes from a peer that has **not yet authenticated**. It is now the same
    /// mechanism the frame header uses, from the same macro, with the same compile-time tiling
    /// proof.
    pub enum GreetingField;
    /// Every greeting field, in wire order.
    pub const GREETING_FIELDS;
    /// The greeting body's length, as the sum of the table. Not a literal.
    pub const GREETING_BYTES;
    fields {
        ProtocolVersion => 2, "protocol-version",
        StateSchemaVersion => 4, "state-schema-version",
        Challenge => 32, "challenge",
    }
}

/// The largest handshake body this build will ever accept.
///
/// The greeting is the longer of the two shapes, so this is its length. It exists because a
/// handshake frame is parsed **before** the peer has proved anything: giving those frames the
/// data-plane limit let an unauthenticated caller make the listener reserve a megabyte per
/// connection, for a body that can never be longer than this.
pub const HANDSHAKE_BODY_BYTES: usize = if GREETING_BYTES > PROOF_BYTES {
    GREETING_BYTES
} else {
    PROOF_BYTES
};

/// What one end says at the start of a connection: the versions it speaks, and its challenge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandshakeGreeting {
    pub protocol_version: u16,
    pub state_schema_version: u32,
    pub challenge: [u8; CHALLENGE_BYTES],
}

impl HandshakeGreeting {
    /// Serialises the greeting. Every field goes through the table.
    #[must_use]
    pub fn encode(&self) -> [u8; GREETING_BYTES] {
        let mut body = [0_u8; GREETING_BYTES];
        put_field(
            &mut body,
            GreetingField::ProtocolVersion,
            &self.protocol_version.to_be_bytes(),
        );
        put_field(
            &mut body,
            GreetingField::StateSchemaVersion,
            &self.state_schema_version.to_be_bytes(),
        );
        put_field(&mut body, GreetingField::Challenge, &self.challenge);
        body
    }

    /// Reads a greeting out of bytes that came off a socket.
    ///
    /// The length is checked first and exactly: a greeting is a fixed-size body, so anything else
    /// is a refusal rather than a prefix somebody guessed the meaning of.
    pub fn decode(body: &[u8]) -> TransportResult<Self> {
        if body.len() != GREETING_BYTES {
            return Err(TransportError::new(TransportErrorKind::TruncatedFrame {
                expected: GREETING_BYTES,
                available: body.len(),
            }));
        }
        let mut protocol_version = [0_u8; 2];
        protocol_version.copy_from_slice(take_field(body, GreetingField::ProtocolVersion)?);
        let mut state_schema_version = [0_u8; 4];
        state_schema_version.copy_from_slice(take_field(body, GreetingField::StateSchemaVersion)?);
        let mut challenge = [0_u8; CHALLENGE_BYTES];
        challenge.copy_from_slice(take_field(body, GreetingField::Challenge)?);
        Ok(Self {
            protocol_version: u16::from_be_bytes(protocol_version),
            state_schema_version: u32::from_be_bytes(state_schema_version),
            challenge,
        })
    }
}

/// Reads a proof body. A body that is not exactly one digest long is refused, never padded and
/// never truncated to fit.
pub fn decode_proof(body: &[u8]) -> TransportResult<[u8; PROOF_BYTES]> {
    if body.len() != PROOF_BYTES {
        return Err(TransportError::new(TransportErrorKind::TruncatedFrame {
            expected: PROOF_BYTES,
            available: body.len(),
        }));
    }
    let mut proof = [0_u8; PROOF_BYTES];
    proof.copy_from_slice(body);
    Ok(proof)
}

/// Writes one greeting field at its table offset. The slice is `GREETING_BYTES` long and the field
/// is one of the table's, so the window is in range by construction; the `zip` keeps that true
/// without an index.
fn put_field(body: &mut [u8; GREETING_BYTES], field: GreetingField, bytes: &[u8]) {
    let start = field.offset();
    for (slot, byte) in body.iter_mut().skip(start).take(field.width()).zip(bytes) {
        *slot = *byte;
    }
}

fn take_field(body: &[u8], field: GreetingField) -> TransportResult<&[u8]> {
    let start = field.offset();
    let end = start
        .checked_add(field.width())
        .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
    body.get(start..end).ok_or_else(|| {
        TransportError::new(TransportErrorKind::TruncatedFrame {
            expected: end,
            available: body.len(),
        })
    })
}

/// Which end of the handshake a proof was produced by.
///
/// **This is the fix for the 2026-08-24 reflection finding.** Before it, `answer` and `verify` were
/// one function over one key with no role in the message, so a proof produced by the listener was
/// a valid proof for the dialer and the listener was a signing oracle for any 32 bytes handed to
/// it. The role is now the first thing the MAC covers, so a response produced for one direction
/// cannot be presented as the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerRole {
    /// The end that dialled and sent the `Hello`.
    Initiator,
    /// The end that was dialled and answered the `HelloAck`.
    Responder,
}

impl PeerRole {
    /// The domain-separation tag this role's proofs are computed under. Every other digest in this
    /// crate is domain-separated; this is the one place where an adversary is on the other end.
    #[must_use]
    pub const fn tag(self) -> &'static [u8] {
        match self {
            Self::Initiator => b"tenta-transport-peer-initiator-v1\0",
            Self::Responder => b"tenta-transport-peer-responder-v1\0",
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Initiator => "initiator",
            Self::Responder => "responder",
        }
    }
}

/// Everything a handshake proof is bound to.
///
/// Both challenges, not one: a proof over only the verifier's challenge can be obtained from an
/// honest peer and presented elsewhere. The negotiated versions are here so a proof taken under one
/// negotiation cannot be replayed onto another, and the identity is here so a proof for one
/// tenant/security context is not a proof for a different one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandshakeTranscript {
    pub initiator_challenge: [u8; CHALLENGE_BYTES],
    pub responder_challenge: [u8; CHALLENGE_BYTES],
    pub negotiated: NegotiatedProtocol,
    pub identity: TransferIdentity,
}

impl HandshakeTranscript {
    /// The bytes a proof is computed over, after the role tag.
    fn message(&self) -> Vec<u8> {
        let mut message = Vec::with_capacity(CHALLENGE_BYTES * 2 + 2 + 4 + 8 + 8);
        message.extend_from_slice(&self.initiator_challenge);
        message.extend_from_slice(&self.responder_challenge);
        message.extend_from_slice(&self.negotiated.protocol_version.to_be_bytes());
        message.extend_from_slice(&self.negotiated.state_schema_version.to_be_bytes());
        message.extend_from_slice(&self.identity.tenant.get().to_be_bytes());
        message.extend_from_slice(&self.identity.security_context.get().to_be_bytes());
        message
    }
}

/// A shared secret one end holds. It is never written to a log, never put in a telemetry label and
/// never carried on the wire — only an answer to a challenge is.
#[derive(Clone)]
pub struct PeerCredential {
    secret: Vec<u8>,
}

impl PeerCredential {
    /// Builds a credential. An empty secret is refused: it would authenticate everybody.
    pub fn new(secret: Vec<u8>) -> TransportResult<Self> {
        if secret.is_empty() {
            return Err(TransportError::new(TransportErrorKind::PeerUnauthenticated));
        }
        Ok(Self { secret })
    }

    /// This end's proof, as the given role, over the whole handshake transcript.
    ///
    /// The role tag is the first thing hashed, so the initiator's proof and the responder's proof
    /// over one and the same transcript are different values. Reflecting either back as the other
    /// does not verify, which is the property `a_reflected_proof_does_not_authenticate` drives.
    #[must_use]
    pub fn answer(&self, role: PeerRole, transcript: &HandshakeTranscript) -> [u8; PROOF_BYTES] {
        let mut message = Vec::new();
        message.extend_from_slice(role.tag());
        message.extend_from_slice(&transcript.message());
        hmac_sha256(&self.secret, &message)
    }

    /// Checks the proof a peer offered **as the role that peer plays**. Wrong, absent, reflected
    /// and replayed all give the same refusal.
    pub fn verify(
        &self,
        role: PeerRole,
        transcript: &HandshakeTranscript,
        offered: &[u8; PROOF_BYTES],
    ) -> TransportResult<()> {
        if constant_time_eq(&self.answer(role, transcript), offered) {
            Ok(())
        } else {
            Err(TransportError::new(TransportErrorKind::PeerUnauthenticated))
        }
    }
}

impl std::fmt::Debug for PeerCredential {
    /// The secret does not appear. `ARCH-SECURITY`: no secrets in logs or telemetry labels, and a
    /// derived `Debug` is the commonest way one gets into both.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PeerCredential")
            .field("secret", &"<redacted>")
            .finish()
    }
}

/// A deterministic, seeded source of challenge bytes.
///
/// It is not a cryptographic generator and does not claim to be — it is what the tests use so a
/// failure can be replayed from its seed. A deployment supplies its own source through
/// [`ChallengeSource`].
#[derive(Debug)]
pub struct SeededChallenges {
    state: u64,
}

/// Where a connection's challenge comes from.
pub trait ChallengeSource {
    fn next_challenge(&mut self) -> [u8; CHALLENGE_BYTES];
}

impl SeededChallenges {
    /// Seeds the generator. Zero is replaced, because xorshift is fixed at zero — the one input for
    /// which it would emit the same challenge for ever.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: crate::rng::nonzero_seed(seed),
        }
    }

    /// xorshift64*, advanced once. The algorithm lives in [`crate::layout`]'s neighbour
    /// [`crate::rng`] so the fault relay and this generator are not two copies of it.
    fn next_u64(&mut self) -> u64 {
        crate::rng::xorshift64star(&mut self.state)
    }
}

impl ChallengeSource for SeededChallenges {
    fn next_challenge(&mut self) -> [u8; CHALLENGE_BYTES] {
        let mut challenge = [0_u8; CHALLENGE_BYTES];
        for chunk in challenge.chunks_mut(8) {
            let word = self.next_u64().to_be_bytes();
            for (slot, byte) in chunk.iter_mut().zip(word.iter()) {
                *slot = *byte;
            }
        }
        challenge
    }
}
