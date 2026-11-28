// =============================================================================
// File: exchange_link.rs
// Description: The exchange link of ABI 25 (group 27): the byte protocol a member of a tensor
//              group composed across plugin instances speaks with its host's local relay — the
//              handshake that proves the one-time key, and the frames partials, signals, meetings
//              and releases cross in. One codec, read by the plugin side and the relay side alike.
// Example: let identity = server_handshake(&mut stream, &key, nonce)?;
// =============================================================================

//! **Who speaks it.** A member (the plugin, in process or in a worker) connects to the Unix socket
//! its `join_tensor_group` named (`TensorMemberRepr::relay_path`) and runs the client half of
//! [`client_handshake`]; the host's relay runs [`server_handshake`]. After it, both read and write
//! [`LinkFrameHeader`]s, each followed by its payload. The relay moves a frame to the member that runs
//! its destination rank over the host's own authenticated connection (another process, and by the
//! same wire another machine) and writes it, re-checked, to that member's link. Nothing here moves
//! a byte into device memory: the member writes a [`LinkFrameKind::Data`] frame's payload into a region
//! it registered itself, bounds-checked by its own geometry (ADR-0049 slice S24-13).
//!
//! **The handshake** is mutual and the order is the security property, as the transport's
//! (`tenta-transport` `PortableConnection`): the relay's nonce out, the member's identity, nonce and
//! proof back, the relay's proof last — the relay signs nothing until the member has proved the
//! key, so the socket is not a signing oracle. Each proof is an HMAC-SHA256 under the key over its
//! own domain, both nonces and the member's identity, so neither can be presented as the other.
//!
//! **What a frame says** is checked before anything is allocated for it: the magic, the version,
//! a kind this version defines, the reserved word, and a payload length bounded by
//! [`FRAME_MAX_PAYLOAD`] and equal to `run · runs` for data. Ranks and regions are the receiver's
//! to check against its group.

use sha2::{Digest, Sha256};
use std::io::{self, Read, Write};

/// The link protocol version this build speaks; another is refused.
pub const LINK_VERSION: u16 = 1;
/// The first four bytes of every handshake message.
const HANDSHAKE_MAGIC: [u8; 4] = *b"TFXL";
/// The first four bytes of every frame.
const FRAME_MAGIC: [u8; 4] = *b"TFXF";
/// The bytes of a nonce and of a proof.
pub const NONCE_BYTES: usize = 32;
/// The bytes of the relay's opening message: magic, version, reserved, nonce.
pub const HELLO_BYTES: usize = 8 + NONCE_BYTES;
/// The bytes of the member's answer: magic, version, reserved, ranks, first rank, local ranks,
/// reserved, nonce, proof.
pub const JOIN_BYTES: usize = 24 + 2 * NONCE_BYTES;
/// The bytes of the relay's welcome: magic, version, reserved, proof.
pub const WELCOME_BYTES: usize = 8 + NONCE_BYTES;
/// The bytes of a frame's header.
pub const FRAME_HEADER_BYTES: usize = 64;
/// **The largest payload one frame carries**: 64 MiB, the worker bridge's own bound on an encoded
/// payload (ADR-0012). A larger transfer is cut into several data frames, the last of which lowers
/// the signal.
pub const FRAME_MAX_PAYLOAD: usize = 64 << 20;
/// **How long one write on either half of an exchange link may block** (the S24-13a review's H1): a
/// relay or a far host that stops reading fails the write and ends the link, rather than holding a
/// writer — and with it a release — forever. Far beyond any frame's time on a working link.
pub const LINK_WRITE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// A data frame that lowers no signal: every frame of a cut transfer but its last.
pub const NO_SIGNAL: u32 = u32::MAX;

/// The receive slot of even cuts, of the frame's source.
pub const REGION_SLOT_EVEN: u32 = 0;
/// The receive slot of odd cuts, of the frame's source.
pub const REGION_SLOT_ODD: u32 = 1;
/// The receiver's buffer of whole logits rows (a split head's).
pub const REGION_LOGITS: u32 = 2;

const JOIN_DOMAIN: &[u8] = b"tentaforge-exchange-link/1 join";
const WELCOME_DOMAIN: &[u8] = b"tentaforge-exchange-link/1 welcome";

/// **What a frame is.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum LinkFrameKind {
    /// Bytes for a region of the destination's, from the source's runs, then (unless the signal is
    /// [`NO_SIGNAL`]) the source's handoff signal lowered on the destination's proxy of it.
    Data = 1,
    /// The source rank reached its meeting of generation `offset`, its pass `word` beside it.
    Meet = 2,
    /// The source rank failed: the destination lowers every proxy of the source's signals and
    /// breaks its meeting, so no queue or thread waits on it.
    Release = 3,
    /// A timed ping of `payload` bytes; the destination's reader answers [`Self::Pong`] at once.
    Ping = 4,
    /// The answer to a [`Self::Ping`], carrying its payload back.
    Pong = 5,
    /// The source's geometry digest, in `word` and the payload, which every member compares with
    /// its own at the seal: the same model, group, slots, signals, pool and composition.
    Agree = 6,
    /// The source closes its link in order.
    Bye = 7,
}

impl LinkFrameKind {
    /// The kind a tag names, `None` for one this version does not define.
    #[must_use]
    pub const fn of(tag: u16) -> Option<Self> {
        Some(match tag {
            1 => Self::Data,
            2 => Self::Meet,
            3 => Self::Release,
            4 => Self::Ping,
            5 => Self::Pong,
            6 => Self::Agree,
            7 => Self::Bye,
            _ => return None,
        })
    }
}

/// **One frame's header**, as it crosses: 64 bytes, little-endian.
///
/// ```text
/// offset  width  field
/// 0       4      magic "TFXF"
/// 4       2      version (LINK_VERSION)
/// 6       2      kind (LinkFrameKind)
/// 8       4      source rank
/// 12      4      destination rank
/// 16      4      signal (Data: index in the source's bank, or NO_SIGNAL)
/// 20      4      region (Data: REGION_*)
/// 24      8      offset (Data: the first run's byte in the region; Meet: generation; Ping/Pong:
///                sequence)
/// 32      4      run (Data: bytes a run)
/// 36      4      stride (Data: bytes from one run's start to the next's)
/// 40      4      runs (Data: how many runs)
/// 44      4      payload length (Data: run · runs)
/// 48      8      word (Meet: the pass word; Agree: the digest's first eight bytes)
/// 56      8      reserved (zero)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkFrameHeader {
    pub kind: LinkFrameKind,
    pub source: u32,
    pub destination: u32,
    pub signal: u32,
    pub region: u32,
    pub offset: u64,
    pub run: u32,
    pub stride: u32,
    pub runs: u32,
    pub payload: u32,
    pub word: u64,
}

fn malformed(why: &'static str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("exchange link frame refused: {why}"),
    )
}

impl LinkFrameHeader {
    /// **A frame of `kind` from `source` to `destination`** carrying nothing; the caller sets the
    /// fields its kind reads.
    #[must_use]
    pub const fn of(kind: LinkFrameKind, source: u32, destination: u32) -> Self {
        Self {
            kind,
            source,
            destination,
            signal: NO_SIGNAL,
            region: 0,
            offset: 0,
            run: 0,
            stride: 0,
            runs: 0,
            payload: 0,
            word: 0,
        }
    }

    /// **A data frame** of `runs` runs of `run` bytes, `stride` apart from `offset` on, into
    /// `region`, lowering `signal` once written ([`NO_SIGNAL`] for none). Refused when the payload
    /// would pass [`FRAME_MAX_PAYLOAD`] or a run would overlap the next.
    ///
    /// # Errors
    ///
    /// The bound or the overlap, by name.
    #[allow(clippy::too_many_arguments)]
    pub fn data(
        source: u32,
        destination: u32,
        signal: u32,
        region: u32,
        offset: u64,
        (run, stride, runs): (u32, u32, u32),
    ) -> io::Result<Self> {
        let header = Self {
            kind: LinkFrameKind::Data,
            source,
            destination,
            signal,
            region,
            offset,
            run,
            stride,
            runs,
            payload: run
                .checked_mul(runs)
                .ok_or_else(|| malformed("a payload past a word"))?,
            word: 0,
        };
        header.check()?;
        Ok(header)
    }

    /// The bytes that follow the header.
    #[must_use]
    pub const fn payload_bytes(&self) -> usize {
        self.payload as usize
    }

    /// **The header's own rules**: a payload within the bound; a data frame's payload `run · runs`
    /// with runs that do not overlap (a stride of at least a run between two runs) and a region the
    /// version defines; every other kind's data fields zero but a ping's or pong's payload.
    fn check(&self) -> io::Result<()> {
        if self.payload_bytes() > FRAME_MAX_PAYLOAD {
            return Err(malformed("a payload past the frame's bound"));
        }
        match self.kind {
            LinkFrameKind::Data => {
                if u64::from(self.run) * u64::from(self.runs) != u64::from(self.payload) {
                    return Err(malformed("a data frame whose payload is not its runs"));
                }
                if self.runs > 1 && self.stride < self.run {
                    return Err(malformed("a data frame whose runs overlap"));
                }
                if self.region > REGION_LOGITS {
                    return Err(malformed("a region this version does not define"));
                }
                if self
                    .offset
                    .checked_add(
                        u64::from(self.stride) * u64::from(self.runs.saturating_sub(1))
                            + u64::from(self.run),
                    )
                    .is_none()
                {
                    return Err(malformed("a data frame that ends past a word"));
                }
            }
            LinkFrameKind::Ping | LinkFrameKind::Pong => {
                if self.region != 0 || self.run != 0 || self.stride != 0 || self.runs != 0 {
                    return Err(malformed("a ping with a data frame's fields"));
                }
            }
            LinkFrameKind::Meet
            | LinkFrameKind::Release
            | LinkFrameKind::Agree
            | LinkFrameKind::Bye => {
                if self.region != 0
                    || self.run != 0
                    || self.stride != 0
                    || self.runs != 0
                    || (self.payload != 0 && self.kind != LinkFrameKind::Agree)
                {
                    return Err(malformed("a control frame with a data frame's fields"));
                }
            }
        }
        Ok(())
    }

    /// The header as it crosses.
    #[must_use]
    pub fn encode(&self) -> [u8; FRAME_HEADER_BYTES] {
        let mut bytes = [0; FRAME_HEADER_BYTES];
        let mut at = 0;
        let mut put = |field: &[u8]| {
            if let Some(slot) = bytes.get_mut(at..at + field.len()) {
                slot.copy_from_slice(field);
            }
            at += field.len();
        };
        put(&FRAME_MAGIC);
        put(&LINK_VERSION.to_le_bytes());
        put(&(self.kind as u16).to_le_bytes());
        put(&self.source.to_le_bytes());
        put(&self.destination.to_le_bytes());
        put(&self.signal.to_le_bytes());
        put(&self.region.to_le_bytes());
        put(&self.offset.to_le_bytes());
        put(&self.run.to_le_bytes());
        put(&self.stride.to_le_bytes());
        put(&self.runs.to_le_bytes());
        put(&self.payload.to_le_bytes());
        put(&self.word.to_le_bytes());
        put(&0_u64.to_le_bytes());
        bytes
    }

    /// **A header off the wire**, every rule checked before its payload is read.
    ///
    /// # Errors
    ///
    /// `InvalidData`, by name, for a magic, version, kind, reserved word or length the protocol
    /// refuses.
    pub fn decode(bytes: &[u8; FRAME_HEADER_BYTES]) -> io::Result<Self> {
        let mut at = 0_usize;
        let mut take = |width: usize| -> io::Result<&[u8]> {
            let field = bytes
                .get(at..at + width)
                .ok_or_else(|| malformed("a short header"))?;
            at += width;
            Ok(field)
        };
        let u16_at = |field: &[u8]| -> io::Result<u16> {
            Ok(u16::from_le_bytes(
                field.try_into().map_err(|_| malformed("a field"))?,
            ))
        };
        let u32_at = |field: &[u8]| -> io::Result<u32> {
            Ok(u32::from_le_bytes(
                field.try_into().map_err(|_| malformed("a field"))?,
            ))
        };
        let u64_at = |field: &[u8]| -> io::Result<u64> {
            Ok(u64::from_le_bytes(
                field.try_into().map_err(|_| malformed("a field"))?,
            ))
        };
        if take(4)? != FRAME_MAGIC {
            return Err(malformed("not an exchange link frame"));
        }
        if u16_at(take(2)?)? != LINK_VERSION {
            return Err(malformed("another link version"));
        }
        let kind =
            LinkFrameKind::of(u16_at(take(2)?)?).ok_or_else(|| malformed("an unknown kind"))?;
        let header = Self {
            kind,
            source: u32_at(take(4)?)?,
            destination: u32_at(take(4)?)?,
            signal: u32_at(take(4)?)?,
            region: u32_at(take(4)?)?,
            offset: u64_at(take(8)?)?,
            run: u32_at(take(4)?)?,
            stride: u32_at(take(4)?)?,
            runs: u32_at(take(4)?)?,
            payload: u32_at(take(4)?)?,
            word: u64_at(take(8)?)?,
        };
        if u64_at(take(8)?)? != 0 {
            return Err(malformed("a reserved word that is not zero"));
        }
        header.check()?;
        Ok(header)
    }
}

/// **Writes one frame**: its header, then its payload, which must be the header's length.
///
/// # Errors
///
/// A payload of another length, or the stream's own error.
pub fn write_frame<W: Write>(
    writer: &mut W,
    header: &LinkFrameHeader,
    payload: &[u8],
) -> io::Result<()> {
    if payload.len() != header.payload_bytes() {
        return Err(malformed("a payload of another length than its header"));
    }
    writer.write_all(&header.encode())?;
    writer.write_all(payload)
}

/// **Reads one frame**: its header, checked, then its payload into `payload` (grown to the
/// header's length, which the check bounded before anything was reserved).
///
/// # Errors
///
/// The header's refusal, an end of stream (`UnexpectedEof`) or the stream's own error.
pub fn read_frame<R: Read>(reader: &mut R, payload: &mut Vec<u8>) -> io::Result<LinkFrameHeader> {
    let mut bytes = [0; FRAME_HEADER_BYTES];
    reader.read_exact(&mut bytes)?;
    let header = LinkFrameHeader::decode(&bytes)?;
    payload.clear();
    payload.resize(header.payload_bytes(), 0);
    reader.read_exact(payload)?;
    Ok(header)
}

/// **Who a member is, as its handshake states it**: the group's ranks, its first rank and how many
/// ranks it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkIdentity {
    pub ranks: u32,
    pub first_rank: u32,
    pub local: u32,
}

impl LinkIdentity {
    fn bytes(self) -> [u8; 12] {
        let [a, b, c, d] = self.ranks.to_le_bytes();
        let [e, f, g, h] = self.first_rank.to_le_bytes();
        let [i, j, k, l] = self.local.to_le_bytes();
        [a, b, c, d, e, f, g, h, i, j, k, l]
    }
}

/// **HMAC-SHA256** of the concatenated `parts` under `key` (RFC 2104).
#[must_use]
pub fn hmac_sha256(key: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    const BLOCK: usize = 64;
    let mut block = [0_u8; BLOCK];
    if key.len() > BLOCK {
        let digest: [u8; 32] = Sha256::digest(key).into();
        for (slot, byte) in block.iter_mut().zip(digest) {
            *slot = byte;
        }
    } else {
        for (slot, byte) in block.iter_mut().zip(key) {
            *slot = *byte;
        }
    }
    let mut inner = Sha256::new();
    inner.update(block.map(|byte| byte ^ 0x36));
    for part in parts {
        inner.update(part);
    }
    let inner: [u8; 32] = inner.finalize().into();
    let mut outer = Sha256::new();
    outer.update(block.map(|byte| byte ^ 0x5c));
    outer.update(inner);
    outer.finalize().into()
}

/// Equality of two proofs in time that does not depend on where they differ.
fn proofs_equal(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.iter().zip(b).fold(0_u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// **Thirty-two bytes from the operating system's generator** (`/dev/urandom`): a handshake's
/// nonce, or a link's one-time key.
///
/// # Errors
///
/// The generator's own failure.
pub fn random_bytes() -> io::Result<[u8; 32]> {
    let mut bytes = [0; 32];
    fill_random(&mut bytes)?;
    Ok(bytes)
}

/// **Fills `buffer` from the operating system's generator**: `/dev/urandom` on Unix,
/// `BCryptGenRandom` on Windows.
///
/// # Errors
///
/// The generator's own failure.
pub fn fill_random(buffer: &mut [u8]) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::fs::File::open("/dev/urandom")?.read_exact(buffer)
    }
    #[cfg(windows)]
    {
        super::ffi::os_random_fill(buffer).map_err(|status| {
            io::Error::other(format!(
                "the system random generator failed: NTSTATUS {status:#x}"
            ))
        })
    }
}

fn join_proof(
    key: &[u8],
    relay_nonce: &[u8; NONCE_BYTES],
    member_nonce: &[u8; NONCE_BYTES],
    identity: LinkIdentity,
) -> [u8; 32] {
    hmac_sha256(
        key,
        &[JOIN_DOMAIN, relay_nonce, member_nonce, &identity.bytes()],
    )
}

fn welcome_proof(
    key: &[u8],
    relay_nonce: &[u8; NONCE_BYTES],
    member_nonce: &[u8; NONCE_BYTES],
    identity: LinkIdentity,
) -> [u8; 32] {
    hmac_sha256(
        key,
        &[WELCOME_DOMAIN, member_nonce, relay_nonce, &identity.bytes()],
    )
}

fn refused(why: &'static str) -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        format!("exchange link handshake refused: {why}"),
    )
}

fn handshake_header(bytes: &[u8]) -> io::Result<()> {
    if bytes.get(0..4) != Some(&HANDSHAKE_MAGIC[..]) {
        return Err(refused("not an exchange link"));
    }
    if bytes.get(4..6) != Some(&LINK_VERSION.to_le_bytes()[..]) {
        return Err(refused("another link version"));
    }
    if bytes.get(6..8) != Some(&[0, 0][..]) {
        return Err(refused("a reserved word that is not zero"));
    }
    Ok(())
}

fn nonce_at(bytes: &[u8], at: usize) -> io::Result<[u8; NONCE_BYTES]> {
    bytes
        .get(at..at + NONCE_BYTES)
        .and_then(|field| field.try_into().ok())
        .ok_or_else(|| refused("a short message"))
}

/// **The member's half of the handshake**: reads the relay's nonce, answers with `identity`, its
/// own `nonce` and its proof of `key`, and verifies the relay's proof — so a relay that does not
/// hold the key is refused before a frame is written.
///
/// # Errors
///
/// `PermissionDenied` for a relay whose proof or message is refused, or the stream's error.
pub fn client_handshake<S: Read + Write>(
    stream: &mut S,
    key: &[u8],
    identity: LinkIdentity,
    nonce: [u8; NONCE_BYTES],
) -> io::Result<()> {
    let mut hello = [0; HELLO_BYTES];
    stream.read_exact(&mut hello)?;
    handshake_header(&hello)?;
    let relay_nonce = nonce_at(&hello, 8)?;
    let mut join = Vec::with_capacity(JOIN_BYTES);
    join.extend_from_slice(&HANDSHAKE_MAGIC);
    join.extend_from_slice(&LINK_VERSION.to_le_bytes());
    join.extend_from_slice(&[0, 0]);
    join.extend_from_slice(&identity.bytes());
    join.extend_from_slice(&[0; 4]);
    join.extend_from_slice(&nonce);
    join.extend_from_slice(&join_proof(key, &relay_nonce, &nonce, identity));
    stream.write_all(&join)?;
    stream.flush()?;
    let mut welcome = [0; WELCOME_BYTES];
    stream.read_exact(&mut welcome)?;
    handshake_header(&welcome)?;
    let proof = nonce_at(&welcome, 8)?;
    if !proofs_equal(&proof, &welcome_proof(key, &relay_nonce, &nonce, identity)) {
        return Err(refused("the relay does not hold the link's key"));
    }
    Ok(())
}

/// **The relay's half of the handshake**: writes its `nonce`, reads the member's identity, nonce and
/// proof, verifies the proof under `key` **before** it signs anything, then welcomes the member with
/// its own proof. Answers the identity the member stated, which the relay holds to the group it
/// serves.
///
/// # Errors
///
/// `PermissionDenied` for a member whose proof or message is refused, or the stream's error.
pub fn server_handshake<S: Read + Write>(
    stream: &mut S,
    key: &[u8],
    nonce: [u8; NONCE_BYTES],
) -> io::Result<LinkIdentity> {
    let mut hello = Vec::with_capacity(HELLO_BYTES);
    hello.extend_from_slice(&HANDSHAKE_MAGIC);
    hello.extend_from_slice(&LINK_VERSION.to_le_bytes());
    hello.extend_from_slice(&[0, 0]);
    hello.extend_from_slice(&nonce);
    stream.write_all(&hello)?;
    stream.flush()?;
    let mut join = [0; JOIN_BYTES];
    stream.read_exact(&mut join)?;
    handshake_header(&join)?;
    let word = |at: usize| -> io::Result<u32> {
        join.get(at..at + 4)
            .and_then(|field| field.try_into().ok())
            .map(u32::from_le_bytes)
            .ok_or_else(|| refused("a short message"))
    };
    let identity = LinkIdentity {
        ranks: word(8)?,
        first_rank: word(12)?,
        local: word(16)?,
    };
    if word(20)? != 0 {
        return Err(refused("a reserved word that is not zero"));
    }
    let member_nonce = nonce_at(&join, 24)?;
    let proof = nonce_at(&join, 24 + NONCE_BYTES)?;
    if !proofs_equal(&proof, &join_proof(key, &nonce, &member_nonce, identity)) {
        return Err(refused("the member does not hold the link's key"));
    }
    let mut welcome = Vec::with_capacity(WELCOME_BYTES);
    welcome.extend_from_slice(&HANDSHAKE_MAGIC);
    welcome.extend_from_slice(&LINK_VERSION.to_le_bytes());
    welcome.extend_from_slice(&[0, 0]);
    welcome.extend_from_slice(&welcome_proof(key, &nonce, &member_nonce, identity));
    stream.write_all(&welcome)?;
    stream.flush()?;
    Ok(identity)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::net::UnixStream;

    /// RFC 4231 test case 2: the published HMAC-SHA256 of "what do ya want for nothing?".
    #[test]
    fn the_hmac_is_rfc_4231s() {
        let mac = hmac_sha256(b"Jefe", &[b"what do ya want ", b"for nothing?"]);
        let expected = "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843";
        let hex: String = mac.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(hex, expected);
    }

    #[test]
    fn a_header_crosses_whole_and_every_rule_refuses() {
        let header = LinkFrameHeader::data(0, 1, 7, REGION_SLOT_ODD, 4096, (128, 640, 3))
            .expect("a data frame");
        let bytes = header.encode();
        assert_eq!(LinkFrameHeader::decode(&bytes).expect("decoded"), header);
        // every byte of the magic, the version and the reserved word refuses
        for at in (0..6).chain(56..64) {
            let mut bent = bytes;
            bent[at] ^= 0x40;
            assert!(LinkFrameHeader::decode(&bent).is_err(), "byte {at}");
        }
        // an unknown kind, an overlapping run, a payload that is not the runs, a region past the
        // version's, a payload past the bound
        let mut kind = bytes;
        kind[6] = 9;
        assert!(LinkFrameHeader::decode(&kind).is_err());
        assert!(LinkFrameHeader::data(0, 1, 7, REGION_SLOT_EVEN, 0, (128, 64, 2)).is_err());
        let mut payload = bytes;
        payload[44] ^= 1;
        assert!(LinkFrameHeader::decode(&payload).is_err());
        assert!(LinkFrameHeader::data(0, 1, 7, 3, 0, (16, 16, 1)).is_err());
        let past = u32::try_from(FRAME_MAX_PAYLOAD + 1).expect("a word");
        assert!(LinkFrameHeader::data(0, 1, 7, REGION_LOGITS, 0, (past, 0, 1)).is_err());
        // a control frame carrying a data frame's fields
        let mut meet = LinkFrameHeader::of(LinkFrameKind::Meet, 1, 0);
        meet.runs = 1;
        assert!(LinkFrameHeader::decode(&meet.encode()).is_err());
        let ping = LinkFrameHeader {
            payload: 64,
            ..LinkFrameHeader::of(LinkFrameKind::Ping, 0, 1)
        };
        assert_eq!(
            LinkFrameHeader::decode(&ping.encode()).expect("a ping"),
            ping
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_frame_and_its_payload_cross_a_stream() {
        let (mut a, mut b) = UnixStream::pair().expect("a pair");
        let header =
            LinkFrameHeader::data(1, 0, 3, REGION_LOGITS, 8, (4, 8, 2)).expect("a data frame");
        write_frame(&mut a, &header, &[1, 2, 3, 4, 5, 6, 7, 8]).expect("written");
        // a payload of another length is refused before a byte is written
        assert!(write_frame(&mut a, &header, &[1]).is_err());
        let mut payload = Vec::new();
        let read = read_frame(&mut b, &mut payload).expect("read");
        assert_eq!(read, header);
        assert_eq!(payload, [1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[cfg(unix)]
    fn handshake(
        member_key: &'static [u8],
        relay_key: &'static [u8],
    ) -> (io::Result<()>, io::Result<LinkIdentity>) {
        let (mut member, mut relay) = UnixStream::pair().expect("a pair");
        let identity = LinkIdentity {
            ranks: 2,
            first_rank: 1,
            local: 1,
        };
        let server = std::thread::spawn(move || server_handshake(&mut relay, relay_key, [7; 32]));
        let client = client_handshake(&mut member, member_key, identity, [9; 32]);
        drop(member);
        (client, server.join().expect("the relay's thread"))
    }

    #[cfg(unix)]
    #[test]
    fn the_handshake_proves_the_key_both_ways() {
        let (client, server) = handshake(
            b"0123456789abcdef0123456789abcdef",
            b"0123456789abcdef0123456789abcdef",
        );
        client.expect("the member is welcomed");
        assert_eq!(
            server.expect("the relay admits"),
            LinkIdentity {
                ranks: 2,
                first_rank: 1,
                local: 1
            }
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_member_without_the_key_is_refused_before_the_relay_signs() {
        let (client, server) = handshake(
            b"wrong-key-wrong-key-wrong-key-xx",
            b"0123456789abcdef0123456789abcdef",
        );
        let refusal = server.expect_err("the relay refuses");
        assert_eq!(refusal.kind(), io::ErrorKind::PermissionDenied);
        // the relay wrote no welcome: the member reads the end of the stream, not a proof
        assert!(client.is_err());
    }
}
