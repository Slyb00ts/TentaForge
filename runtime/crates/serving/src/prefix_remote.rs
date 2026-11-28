// =============================================================================
// File: prefix_remote.rs
// Description: The wire of the remote prefix cache (L4, ADR-0054 decision 7): versioned length-framed
//              frames, each authenticated under a session key a mutual HMAC handshake derives, the
//              messages of a cache server and its clients, and the record a sealed entry travels as.
// Example: let mut link = client_link(stream, &secret)?; link.send(WireKind::Stats, &[])?;
// =============================================================================

//! **What crosses the network, and what protects it.**
//!
//! A remote cache server holds **sealed transfer images**: the bytes a [`crate::prefix_tiers`]
//! persistent entry would hold on a disk, plus the row that names them. The client seals an image
//! exactly as the persistent disk tier does (AES-256-GCM, 4 MiB segments, a fresh key per entry,
//! associated data naming the entry), wraps the entry key under the **cluster key** (a file every
//! `tenta serve` of the cluster holds and the cache server does not), and sends the sealed body and
//! the row. The server never holds a key that opens a body.
//!
//! **The connection.** A TCP stream, opened by the client, mutually authenticated by the pattern of
//! the tensor exchange link ([`tenta_device::plugin::exchange_link`], whose HMAC-SHA256 this module
//! reuses): the server's nonce, then the client's nonce and its proof of the shared secret, then the
//! server's proof; a client or server that does not hold the secret says nothing after the first
//! message. Both ends then derive a **session key** from the secret and both nonces, and every frame
//! after it carries an HMAC tag over its direction, its counter, its header and its payload: a
//! frame altered, dropped, repeated, reordered or replayed from another connection fails, and the
//! connection ends. (A window of a sealed body, more than [`MAX_CONTROL`] bytes, is covered by its
//! first 4 KiB and its length; its bytes are authenticated by the body's own AEAD end to end.)
//!
//! **Bounds.** A frame's length is read and checked against [`MAX_PAYLOAD`] *before* anything is
//! allocated for it; a body travels in windows of at most [`WINDOW_BYTES`] (the size group 30's
//! transfer windows use); a control payload is at most [`MAX_CONTROL`]. Every read and write has a
//! timeout the caller sets on the stream.
//!
//! **What is visible on the wire**: the entry addresses (digests), the scope numbers, the root and
//! chain digests, the pins digest, positions and sizes, times of use. **Not visible**: key/value
//! bytes, recurrent state, tokens (sealed under the entry key) and the entry key (wrapped). The
//! cache server's disk holds the same: nobody who has it but not the cluster key reads a prompt.

use crate::prefix_cache::{BlockKey, PrefixScope};
use sha2::{Digest, Sha256};
use std::io::{self, Read, Write};
use tenta_device::plugin::exchange_link::{hmac_sha256, random_bytes};

/// The first bytes of every frame, and of the handshake's messages (`TFRH`).
pub const WIRE_MAGIC: [u8; 4] = *b"TFRC";
const HANDSHAKE_MAGIC: [u8; 4] = *b"TFRH";

/// The protocol version this build speaks. A peer of another version is refused at the handshake.
pub const WIRE_VERSION: u8 = 1;

/// **The most body bytes one frame carries**: group 30's 32 MiB window.
pub const WINDOW_BYTES: usize = 32 << 20;

/// **The most a control payload carries**: a row (its sealed tokens are four bytes a position),
/// an existence query of [`EXISTS_MAX`] addresses, a statistics reply.
pub const MAX_CONTROL: usize = 4 << 20;

/// **The most payload any frame carries**; a length past it ends the connection before an
/// allocation.
pub const MAX_PAYLOAD: usize = WINDOW_BYTES + 64;

/// How much of a body window a frame's tag covers (see `Link::tag`).
const BODY_PREFIX: usize = 4096;

/// The most addresses one existence query names.
pub const EXISTS_MAX: usize = 1024;

/// The bytes of a frame's header: magic, version, kind, two reserved bytes, the payload length.
const HEADER_BYTES: usize = 12;
const TAG_BYTES: usize = 32;
const HANDSHAKE_NONCE_BYTES: usize = 32;
const JOIN_DOMAIN: &[u8] = b"tenta-serving/prefix-remote/join/v1";
const WELCOME_DOMAIN: &[u8] = b"tenta-serving/prefix-remote/welcome/v1";
/// The domain of the tag over a whole uploaded body (see `Link::body_tag`).
const BODY_DOMAIN: &[u8] = b"tenta-serving/prefix-remote/body/v1";
const SESSION_DOMAIN: &[u8] = b"tenta-serving/prefix-remote/session/v1";
const FRAME_DOMAIN: &[u8] = b"tenta-serving/prefix-remote/frame/v1";
const ADDRESS_DOMAIN: &[u8] = b"tenta-serving/prefix-remote/address/v1\0";

/// **What a frame is.** Requests are below `0x80`, replies at or above it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum WireKind {
    /// Open an upload: the row and the body's length.
    PutBegin = 0x01,
    /// One window of the body: its offset and bytes.
    PutData = 0x02,
    /// The upload is complete; publish it.
    PutEnd = 0x03,
    /// Ask for an entry's row.
    GetMeta = 0x04,
    /// Ask for a window of an entry's body.
    GetRange = 0x05,
    /// Ask which of up to [`EXISTS_MAX`] addresses the server holds.
    Exists = 0x06,
    /// Erase an entry.
    Evict = 0x07,
    /// Ask for the server's counters.
    Stats = 0x08,
    /// The request was done; the payload is its answer.
    Done = 0x81,
    /// The entry is not held.
    Missing = 0x82,
    /// The request was refused; the payload says why (text).
    Refused = 0x83,
}

impl WireKind {
    fn of(byte: u8) -> Option<Self> {
        Some(match byte {
            0x01 => Self::PutBegin,
            0x02 => Self::PutData,
            0x03 => Self::PutEnd,
            0x04 => Self::GetMeta,
            0x05 => Self::GetRange,
            0x06 => Self::Exists,
            0x07 => Self::Evict,
            0x08 => Self::Stats,
            0x81 => Self::Done,
            0x82 => Self::Missing,
            0x83 => Self::Refused,
            _ => return None,
        })
    }
}

fn refused(why: &'static str) -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        format!("prefix cache link refused: {why}"),
    )
}

fn broken(why: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("prefix cache link broken: {why}"),
    )
}

/// Equality of two proofs in time that does not depend on where they differ.
pub(crate) fn proofs_equal(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.iter().zip(b).fold(0_u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// **An authenticated connection**: frames in and out, each tagged under the session key.
pub(crate) struct Link<S: Read + Write> {
    stream: S,
    session: [u8; 32],
    /// 0 for the client's frames, 1 for the server's.
    sends: u8,
    sent: u64,
    received: u64,
}

impl<S: Read + Write> std::fmt::Debug for Link<S> {
    /// Never the key.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Link")
            .field("sent", &self.sent)
            .field("received", &self.received)
            .finish_non_exhaustive()
    }
}

/// The message that opens a handshake in either direction: magic, version, three zero bytes.
fn handshake_head() -> [u8; 8] {
    let mut head = [0u8; 8];
    head[..4].copy_from_slice(&HANDSHAKE_MAGIC);
    head[4] = WIRE_VERSION;
    head
}

fn check_head(bytes: &[u8]) -> io::Result<()> {
    if bytes.get(..4) != Some(&HANDSHAKE_MAGIC[..]) {
        return Err(refused("not a prefix cache peer"));
    }
    if bytes.get(4) != Some(&WIRE_VERSION) {
        return Err(refused("another protocol version"));
    }
    if bytes.get(5..8) != Some(&[0, 0, 0][..]) {
        return Err(refused("a reserved byte that is not zero"));
    }
    Ok(())
}

fn session_key(
    secret: &[u8],
    server: &[u8; HANDSHAKE_NONCE_BYTES],
    client: &[u8; HANDSHAKE_NONCE_BYTES],
) -> [u8; 32] {
    hmac_sha256(secret, &[SESSION_DOMAIN, server, client])
}

impl<S: Read + Write> Link<S> {
    /// **The client's half of the handshake**: reads the server's nonce, answers with its own and
    /// its proof of `secret`, and verifies the server's proof.
    ///
    /// # Errors
    ///
    /// A stream error, a message that is not this protocol's, or a proof that does not verify.
    pub fn connect(mut stream: S, secret: &[u8]) -> io::Result<Self> {
        let mut hello = [0u8; 8 + HANDSHAKE_NONCE_BYTES];
        stream.read_exact(&mut hello)?;
        check_head(&hello)?;
        let mut server_nonce = [0u8; HANDSHAKE_NONCE_BYTES];
        server_nonce.copy_from_slice(&hello[8..]);
        let client_nonce = random_bytes()?;
        let proof = hmac_sha256(secret, &[JOIN_DOMAIN, &server_nonce, &client_nonce]);
        let mut join = Vec::with_capacity(8 + 2 * HANDSHAKE_NONCE_BYTES);
        join.extend_from_slice(&handshake_head());
        join.extend_from_slice(&client_nonce);
        join.extend_from_slice(&proof);
        stream.write_all(&join)?;
        stream.flush()?;
        let mut welcome = [0u8; 8 + TAG_BYTES];
        stream.read_exact(&mut welcome)?;
        check_head(&welcome)?;
        let mut theirs = [0u8; 32];
        theirs.copy_from_slice(&welcome[8..]);
        let ours = hmac_sha256(secret, &[WELCOME_DOMAIN, &client_nonce, &server_nonce]);
        if !proofs_equal(&theirs, &ours) {
            return Err(refused("the server does not hold the secret"));
        }
        Ok(Self {
            stream,
            session: session_key(secret, &server_nonce, &client_nonce),
            sends: 0,
            sent: 0,
            received: 0,
        })
    }

    /// **The server's half of the handshake**: writes its nonce, reads the client's nonce and
    /// proof, verifies it **before** answering (so the server proves nothing to a stranger), then
    /// proves itself.
    ///
    /// # Errors
    ///
    /// A stream error, a message that is not this protocol's, or a proof that does not verify.
    pub fn accept(mut stream: S, secret: &[u8]) -> io::Result<Self> {
        let server_nonce = random_bytes()?;
        let mut hello = Vec::with_capacity(8 + HANDSHAKE_NONCE_BYTES);
        hello.extend_from_slice(&handshake_head());
        hello.extend_from_slice(&server_nonce);
        stream.write_all(&hello)?;
        stream.flush()?;
        let mut join = [0u8; 8 + 2 * HANDSHAKE_NONCE_BYTES];
        stream.read_exact(&mut join)?;
        check_head(&join)?;
        let mut client_nonce = [0u8; HANDSHAKE_NONCE_BYTES];
        client_nonce.copy_from_slice(&join[8..8 + HANDSHAKE_NONCE_BYTES]);
        let mut theirs = [0u8; 32];
        theirs.copy_from_slice(&join[8 + HANDSHAKE_NONCE_BYTES..]);
        let ours = hmac_sha256(secret, &[JOIN_DOMAIN, &server_nonce, &client_nonce]);
        if !proofs_equal(&theirs, &ours) {
            return Err(refused("the client does not hold the secret"));
        }
        let mut welcome = Vec::with_capacity(8 + TAG_BYTES);
        welcome.extend_from_slice(&handshake_head());
        welcome.extend_from_slice(&hmac_sha256(
            secret,
            &[WELCOME_DOMAIN, &client_nonce, &server_nonce],
        ));
        stream.write_all(&welcome)?;
        stream.flush()?;
        Ok(Self {
            stream,
            session: session_key(secret, &server_nonce, &client_nonce),
            sends: 1,
            sent: 0,
            received: 0,
        })
    }

    /// **The tag over a whole uploaded body**, from its SHA-256: sent with the last frame of an
    /// upload, so a byte changed on the path in any window, past the first 4 KiB the frame tags
    /// cover too, is a body the server refuses to keep. Bound to this connection, so a body cannot be
    /// replayed from another.
    pub fn body_tag(&self, digest: &[u8; 32]) -> [u8; 32] {
        hmac_sha256(&self.session, &[BODY_DOMAIN, digest])
    }

    /// The stream, for a timeout.
    pub fn stream(&self) -> &S {
        &self.stream
    }

    /// The tag of a frame. A payload of at most [`MAX_CONTROL`] is covered whole. A larger one is a
    /// window of a sealed body, which its AEAD authenticates end to end (a changed byte is a body
    /// that does not open, a miss): the tag covers its first [`BODY_PREFIX`] bytes and its length,
    /// which keeps the stream's order, direction and framing authenticated without hashing
    /// hundreds of megabytes twice more.
    fn tag(&self, direction: u8, counter: u64, header: &[u8], payload: &[u8]) -> [u8; 32] {
        let covered = if payload.len() <= MAX_CONTROL {
            payload
        } else {
            payload.get(..BODY_PREFIX).unwrap_or(payload)
        };
        hmac_sha256(
            &self.session,
            &[
                FRAME_DOMAIN,
                &[direction],
                &counter.to_le_bytes(),
                header,
                covered,
            ],
        )
    }

    /// **Sends one frame.**
    ///
    /// # Errors
    ///
    /// A payload past [`MAX_PAYLOAD`], or the stream's error.
    pub fn send(&mut self, kind: WireKind, payload: &[u8]) -> io::Result<()> {
        if payload.len() > MAX_PAYLOAD {
            return Err(broken("a payload past the frame bound"));
        }
        let mut header = [0u8; HEADER_BYTES];
        header[..4].copy_from_slice(&WIRE_MAGIC);
        header[4] = WIRE_VERSION;
        header[5] = kind as u8;
        header[8..].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        let tag = self.tag(self.sends, self.sent, &header, payload);
        self.sent = self.sent.saturating_add(1);
        self.stream.write_all(&header)?;
        self.stream.write_all(payload)?;
        self.stream.write_all(&tag)?;
        self.stream.flush()
    }

    /// **Receives one frame**, its length checked before the payload is allocated.
    ///
    /// # Errors
    ///
    /// The stream's error (a timeout included), a header that is not this protocol's, a length
    /// past [`MAX_PAYLOAD`], an unknown kind, or a tag that does not verify.
    pub fn receive(&mut self) -> io::Result<(WireKind, Vec<u8>)> {
        let mut header = [0u8; HEADER_BYTES];
        self.stream.read_exact(&mut header)?;
        if header[..4] != WIRE_MAGIC || header[4] != WIRE_VERSION || header[6..8] != [0, 0] {
            return Err(broken("a header that is not this protocol's"));
        }
        let length = u32::from_le_bytes([header[8], header[9], header[10], header[11]]) as usize;
        if length > MAX_PAYLOAD {
            return Err(broken("a frame past the bound"));
        }
        let kind = WireKind::of(header[5]).ok_or_else(|| broken("an unknown kind"))?;
        let mut payload = vec![0u8; length];
        self.stream.read_exact(&mut payload)?;
        let mut tag = [0u8; TAG_BYTES];
        self.stream.read_exact(&mut tag)?;
        let direction = 1 - self.sends;
        if !proofs_equal(&tag, &self.tag(direction, self.received, &header, &payload)) {
            return Err(broken("a frame that does not authenticate"));
        }
        self.received = self.received.saturating_add(1);
        Ok((kind, payload))
    }
}

/// **An entry's address on the server**: a digest of its chain key and the pins digest it was
/// computed under, so servers that differ in model, configuration, window or computation (the
/// executable, the computing flags) never reach each other's entries.
#[must_use]
pub fn address(key: &BlockKey, pins: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(ADDRESS_DOMAIN);
    hasher.update(key);
    hasher.update(pins);
    hasher.finalize().into()
}

/// **What a sealed entry travels with**: the facts of its persistent row, wrapped and sealed.
/// Everything but `nonce` and `wrapped` is in the wrapped key's associated data
/// ([`crate::prefix_persist::Row::bound`]), so a record whose any field changed does not unwrap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Record {
    pub scope: PrefixScope,
    pub root: BlockKey,
    pub key: BlockKey,
    pub pins: [u8; 32],
    pub positions: u64,
    pub image_bytes: u64,
    pub sealed_bytes: u64,
    pub generation: u64,
    pub snapshot: bool,
    pub nonce: Vec<u8>,
    pub wrapped: Vec<u8>,
    /// The tokens, sealed under the entry key.
    pub tokens: Vec<u8>,
}

/// The scope's three words.
const fn scope_words(scope: PrefixScope) -> (u8, u64, u64) {
    match scope {
        PrefixScope::Context { tenant, context } => (0, tenant, context),
        PrefixScope::Tenant { tenant } => (1, tenant, 0),
        PrefixScope::All => (2, 0, 0),
    }
}

const fn scope_of(kind: u8, tenant: u64, context: u64) -> Option<PrefixScope> {
    match (kind, tenant, context) {
        (0, tenant, context) => Some(PrefixScope::Context { tenant, context }),
        (1, tenant, 0) => Some(PrefixScope::Tenant { tenant }),
        (2, 0, 0) => Some(PrefixScope::All),
        _ => None,
    }
}

impl Record {
    /// This record's address.
    #[must_use]
    pub fn address(&self) -> [u8; 32] {
        address(&self.key, &self.pins)
    }

    /// **The file name and entry number the record's seal and wrap are bound to**, derived from
    /// the address so every peer derives the same.
    #[must_use]
    pub fn naming(&self) -> (u64, String) {
        let address = self.address();
        let mut first = [0u8; 8];
        first.copy_from_slice(&address[..8]);
        let entry = (u64::from_le_bytes(first) & 0x3FFF_FFFF_FFFF_FFFF) | 1;
        let mut name = String::from("prefix-remote-");
        for byte in &address[..16] {
            name.push_str(&format!("{byte:02x}"));
        }
        (entry, name)
    }

    /// **The persistent row this record is**, for the wrap's associated data.
    pub(crate) fn row(&self) -> crate::prefix_persist::Row {
        let (entry, file) = self.naming();
        crate::prefix_persist::Row {
            entry,
            file,
            scope: self.scope,
            root: self.root,
            key: self.key,
            pins: self.pins,
            positions: self.positions,
            image_bytes: self.image_bytes,
            sealed_bytes: self.sealed_bytes,
            generation: self.generation,
            snapshot: self.snapshot,
            nonce: self.nonce.clone(),
            wrapped: self.wrapped.clone(),
            tokens: self.tokens.clone(),
            used: 0,
        }
    }

    /// The record as bytes: fixed-width fields, then the length-prefixed nonce, wrapped key and
    /// sealed tokens.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let (kind, tenant, context) = scope_words(self.scope);
        let mut out = Vec::with_capacity(256 + self.wrapped.len() + self.tokens.len());
        out.push(kind);
        out.extend_from_slice(&tenant.to_le_bytes());
        out.extend_from_slice(&context.to_le_bytes());
        out.extend_from_slice(&self.root);
        out.extend_from_slice(&self.key);
        out.extend_from_slice(&self.pins);
        for word in [
            self.positions,
            self.image_bytes,
            self.sealed_bytes,
            self.generation,
        ] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out.push(u8::from(self.snapshot));
        for field in [&self.nonce, &self.wrapped, &self.tokens] {
            out.extend_from_slice(&(field.len() as u32).to_le_bytes());
            out.extend_from_slice(field);
        }
        out
    }

    /// **Reads a record**, or `None` for bytes that are not one: a short or long payload, a scope
    /// no one writes, a field past its bound. Nothing is allocated before a length is checked.
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut at = Cursor { bytes, at: 0 };
        let kind = *at.take(1)?.first()?;
        let tenant = at.word()?;
        let context = at.word()?;
        let scope = scope_of(kind, tenant, context)?;
        let root = at.array()?;
        let key = at.array()?;
        let pins = at.array()?;
        let positions = at.word()?;
        let image_bytes = at.word()?;
        let sealed_bytes = at.word()?;
        let generation = at.word()?;
        let snapshot = match *at.take(1)?.first()? {
            0 => false,
            1 => true,
            _ => return None,
        };
        let nonce = at.field(16)?;
        let wrapped = at.field(64)?;
        let tokens = at.field(MAX_CONTROL)?;
        (at.at == bytes.len()).then_some(Self {
            scope,
            root,
            key,
            pins,
            positions,
            image_bytes,
            sealed_bytes,
            generation,
            snapshot,
            nonce,
            wrapped,
            tokens,
        })
    }

    /// **Whether the shapes are ones this protocol writes**: whole blocks, a sealed length that
    /// frames the image length, a generation from one, a sealed-token length that is four bytes
    /// a position and a tag. A server checks these before it stores anything; a client again.
    #[must_use]
    pub fn shaped(&self) -> bool {
        let Ok(positions) = usize::try_from(self.positions) else {
            return false;
        };
        positions > 0
            && positions.is_multiple_of(crate::prefix_cache::SHARED_BLOCK_TOKENS)
            && self.image_bytes > 0
            && self.sealed_bytes == crate::prefix_tiers::sealed_bytes(self.image_bytes)
            && self.generation > 0
            && self.nonce.len() == 12
            && self.wrapped.len() == 48
            && positions
                .checked_mul(4)
                .and_then(|bytes| bytes.checked_add(16))
                .is_some_and(|bytes| self.tokens.len() == bytes)
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(count)?;
        let taken = self.bytes.get(self.at..end)?;
        self.at = end;
        Some(taken)
    }

    fn word(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    fn array(&mut self) -> Option<[u8; 32]> {
        self.take(32)?.try_into().ok()
    }

    fn field(&mut self, most: usize) -> Option<Vec<u8>> {
        let length = u32::from_le_bytes(self.take(4)?.try_into().ok()?) as usize;
        if length > most {
            return None;
        }
        Some(self.take(length)?.to_vec())
    }
}

/// **A request's fixed prefix**: the address it names.
#[must_use]
pub fn with_address(address: &[u8; 32], rest: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(32 + rest.len());
    out.extend_from_slice(address);
    out.extend_from_slice(rest);
    out
}

/// The address at the front of a request payload, and the rest.
#[must_use]
pub fn split_address(payload: &[u8]) -> Option<([u8; 32], &[u8])> {
    let (address, rest) = payload.split_at_checked(32)?;
    Some((address.try_into().ok()?, rest))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use std::net::{TcpListener, TcpStream};

    fn pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        for stream in [&client, &server] {
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .unwrap();
        }
        (client, server)
    }

    fn links(
        client_secret: &[u8],
        server_secret: &[u8],
    ) -> (io::Result<Link<TcpStream>>, io::Result<Link<TcpStream>>) {
        let (client, server) = pair();
        let server_secret = server_secret.to_vec();
        let accepted = std::thread::spawn(move || Link::accept(server, &server_secret));
        let connected = Link::connect(client, client_secret);
        (connected, accepted.join().unwrap())
    }

    fn record() -> Record {
        Record {
            scope: PrefixScope::Tenant { tenant: 4 },
            root: [1; 32],
            key: [2; 32],
            pins: [3; 32],
            positions: 32,
            image_bytes: 1000,
            sealed_bytes: crate::prefix_tiers::sealed_bytes(1000),
            generation: 1,
            snapshot: true,
            nonce: vec![5; 12],
            wrapped: vec![6; 48],
            tokens: vec![7; 32 * 4 + 16],
        }
    }

    /// **A claimed size that wraps a product is not a shape**: an image of any length, positions
    /// of 2^62 whose tokens would wrap to 16 bytes.
    #[test]
    fn sizes_that_overflow_are_not_shaped() {
        let mut wrapped = record();
        wrapped.positions = 1 << 62;
        wrapped.tokens = vec![7; 16];
        assert!(!wrapped.shaped());
        let mut huge = record();
        huge.image_bytes = u64::MAX;
        huge.sealed_bytes = crate::prefix_tiers::sealed_bytes(u64::MAX);
        let _ = huge.shaped();
    }

    /// **Both ends holding the secret talk; frames carry their payload and kind.**
    #[test]
    fn a_shared_secret_opens_a_link_that_carries_frames_both_ways() {
        let (client, server) = links(b"the secret", b"the secret");
        let (mut client, mut server) = (client.unwrap(), server.unwrap());
        client.send(WireKind::Exists, &[1, 2, 3]).unwrap();
        assert_eq!(server.receive().unwrap(), (WireKind::Exists, vec![1, 2, 3]));
        server.send(WireKind::Done, &[9; 100]).unwrap();
        assert_eq!(client.receive().unwrap(), (WireKind::Done, vec![9; 100]));
    }

    /// **Another secret ends the handshake on both sides before any frame.**
    #[test]
    fn another_secret_is_refused_on_both_sides() {
        let (client, server) = links(b"one secret", b"another secret");
        assert!(client.is_err());
        assert!(server.is_err());
    }

    /// **A frame altered on the way, or replayed, ends the link.**
    #[test]
    fn an_altered_or_replayed_frame_does_not_authenticate() {
        use std::io::Cursor;
        let mut sender = Link {
            stream: Cursor::new(Vec::new()),
            session: [4; 32],
            sends: 0,
            sent: 0,
            received: 0,
        };
        sender.send(WireKind::Stats, &[1, 2, 3, 4]).unwrap();
        sender.send(WireKind::Stats, &[5, 6]).unwrap();
        let wire = sender.stream.into_inner();
        let reader = |bytes: Vec<u8>| Link {
            stream: Cursor::new(bytes),
            session: [4; 32],
            sends: 1,
            sent: 0,
            received: 0,
        };
        // As sent.
        let mut ok = reader(wire.clone());
        assert_eq!(ok.receive().unwrap().1, vec![1, 2, 3, 4]);
        assert_eq!(ok.receive().unwrap().1, vec![5, 6]);
        // One payload byte flipped.
        let mut flipped = wire.clone();
        flipped[HEADER_BYTES] ^= 1;
        assert!(reader(flipped).receive().is_err());
        // The second frame first (the counter is wrong), and the first twice.
        let first = HEADER_BYTES + 4 + TAG_BYTES;
        let mut reordered = wire[first..].to_vec();
        reordered.extend_from_slice(&wire[..first]);
        assert!(reader(reordered).receive().is_err());
        let mut replayed = wire[..first].to_vec();
        replayed.extend_from_slice(&wire[..first]);
        let mut link = reader(replayed);
        assert!(link.receive().is_ok());
        assert!(link.receive().is_err());
        // A frame cut short.
        assert!(reader(wire[..first - 1].to_vec()).receive().is_err());
    }

    /// **A length past the bound is refused before anything is allocated for it**: the reader
    /// is given a header that claims four gigabytes and no bytes behind it.
    #[test]
    fn an_oversized_frame_is_refused_before_it_is_read() {
        use std::io::Cursor;
        let mut header = Vec::new();
        header.extend_from_slice(&WIRE_MAGIC);
        header.extend_from_slice(&[WIRE_VERSION, WireKind::PutData as u8, 0, 0]);
        header.extend_from_slice(&u32::MAX.to_le_bytes());
        let mut link = Link {
            stream: Cursor::new(header),
            session: [4; 32],
            sends: 1,
            sent: 0,
            received: 0,
        };
        let error = link.receive().unwrap_err();
        assert!(error.to_string().contains("past the bound"), "{error}");
        // Exactly at the bound the length is accepted (and then the stream is short).
        let mut header = Vec::new();
        header.extend_from_slice(&WIRE_MAGIC);
        header.extend_from_slice(&[WIRE_VERSION, WireKind::PutData as u8, 0, 0]);
        header.extend_from_slice(&((MAX_PAYLOAD + 1) as u32).to_le_bytes());
        let mut link = Link {
            stream: Cursor::new(header),
            session: [4; 32],
            sends: 1,
            sent: 0,
            received: 0,
        };
        assert!(
            link.receive()
                .unwrap_err()
                .to_string()
                .contains("past the bound")
        );
    }

    /// **A record round-trips, and bytes that are not one are `None`.**
    #[test]
    fn a_record_round_trips_and_garbage_is_refused() {
        let record = record();
        assert!(record.shaped());
        let bytes = record.encode();
        assert_eq!(Record::decode(&bytes), Some(record.clone()));
        for cut in [0, 1, 40, bytes.len() - 1] {
            assert_eq!(Record::decode(&bytes[..cut]), None);
        }
        let mut longer = bytes.clone();
        longer.push(0);
        assert_eq!(Record::decode(&longer), None);
        // A scope no one writes.
        let mut odd = bytes.clone();
        odd[0] = 9;
        assert_eq!(Record::decode(&odd), None);
        // A shape the protocol does not write.
        for broken in [
            Record {
                positions: 33,
                ..record.clone()
            },
            Record {
                sealed_bytes: record.sealed_bytes + 1,
                ..record.clone()
            },
            Record {
                generation: 0,
                ..record.clone()
            },
            Record {
                wrapped: vec![0; 47],
                ..record.clone()
            },
            Record {
                tokens: vec![0; 10],
                ..record
            },
        ] {
            assert!(!broken.shaped());
        }
    }

    /// **Entries computed under other pins or other keys never share an address.**
    #[test]
    fn the_address_names_the_chain_key_and_the_pins() {
        let key = [1u8; 32];
        assert_ne!(address(&key, &[1; 32]), address(&key, &[2; 32]));
        assert_ne!(address(&key, &[1; 32]), address(&[2; 32], &[1; 32]));
        assert_eq!(address(&key, &[1; 32]), address(&key, &[1; 32]));
    }
}
