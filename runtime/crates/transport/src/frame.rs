// =============================================================================
// File: frame.rs
// Description: The wire frame. One field table that both the writer and the reader walk, so the
//              two halves of the layout cannot drift apart, and a reader that trusts no field.
// Example: let header = FrameHeader::decode(&bytes)?;
// =============================================================================

use crate::error::{TransportError, TransportErrorKind, TransportResult};
use crate::layout::wire_layout;
use sha2::{Digest, Sha256};
use tenta_core_types::{SecurityContextId, TenantId};

/// The four bytes every frame of this protocol starts with.
pub const FRAME_MAGIC: [u8; 4] = *b"TFTP";

/// The largest payload a data-plane frame may declare.
///
/// It is checked against the *declared* length before a single byte is reserved, which is the whole
/// point of having it: a hostile `u32::MAX` costs one comparison.
pub const MAX_FRAME_PAYLOAD_BYTES: u64 = 1 << 20;

/// The largest payload a **handshake** frame may declare.
///
/// Its own limit, and much smaller than either of its neighbours, because a handshake frame is
/// read from a peer that has not authenticated yet. Until 2026-08-24 `Hello`, `HelloAck` and `Ack`
/// were given [`MAX_FRAME_PAYLOAD_BYTES`], so an anonymous caller could make the listener reserve a
/// megabyte per connection for a body that cannot exceed [`crate::auth::HANDSHAKE_BODY_BYTES`].
pub const MAX_HANDSHAKE_PAYLOAD_BYTES: u64 = crate::auth::HANDSHAKE_BODY_BYTES as u64;

/// The largest payload a **control-plane** message may carry.
///
/// Chapter 28: the control plane does not move large tensors. This is that sentence as a number,
/// and [`crate::plane::ControlPayload`] is that number as a type nobody can construct past.
pub const MAX_CONTROL_PAYLOAD_BYTES: u64 = 4 * 1024;

wire_layout! {
    /// One field of the frame header.
    ///
    /// The enum, [`FRAME_FIELDS`], [`FrameField::width`] and [`FrameField::as_str`] are one list.
    /// The writer and the reader both go through [`FrameField::offset`]; neither of them contains
    /// a literal offset.
    ///
    /// Before 2026-08-22 the enum, `FRAME_FIELDS`, the array's length `15` and the test's list of
    /// variants were four hand-written lists that agreed only because somebody kept them agreeing;
    /// the critic panel of that day added a sixteenth variant to the enum, left it out of the
    /// table, and watched the test stay green while `FrameField::offset`'s refusal became
    /// reachable. All of them now expand from the list below.
    pub enum FrameField;
    /// Every header field, in wire order. Changing the list changes both halves of the layout at
    /// once, which is the only way this tree has found to stop them diverging.
    pub const FRAME_FIELDS;
    /// The header length, as the sum of the table. Not a literal.
    pub const HEADER_BYTES;
    fields {
        Magic => 4, "magic",
        ProtocolVersion => 2, "protocol-version",
        Kind => 2, "kind",
        Flags => 2, "flags",
        Reserved => 2, "reserved",
        Epoch => 8, "epoch",
        Tenant => 8, "tenant",
        SecurityContext => 8, "security-context",
        Transfer => 8, "transfer",
        Sequence => 8, "sequence",
        TotalFrames => 8, "total-frames",
        PayloadLength => 4, "payload-length",
        IdempotencyKey => 32, "idempotency-key",
        PayloadChecksum => 32, "payload-checksum",
        HeaderChecksum => 32, "header-checksum",
    }
}

/// Where the header checksum covers up to: everything before itself.
pub const HEADER_CHECKSUM_OFFSET: usize = FrameField::HeaderChecksum.offset();

/// What a frame is for.
///
/// The wire code is the discriminant and [`FrameKind::from_code`] is the only reader. An unknown
/// code is a refusal — never the nearest known kind, and never a default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameKind {
    /// The opening frame of a connection: what versions this end speaks, and its challenge.
    Hello,
    /// The answer: the negotiated versions and this end's challenge. It carries **no proof** —
    /// the responder does not sign anything until the initiator has proved itself.
    HelloAck,
    /// A control-plane decision. Bounded payload, by [`MAX_CONTROL_PAYLOAD_BYTES`].
    Control,
    /// One block of a data-plane transfer.
    Data,
    /// The initiator's proof, sent third.
    Ack,
    /// The responder's proof, sent fourth and last, and only after [`FrameKind::Ack`] verified.
    AuthAck,
}

impl FrameKind {
    pub const ALL: [Self; 6] = [
        Self::Hello,
        Self::HelloAck,
        Self::Control,
        Self::Data,
        Self::Ack,
        Self::AuthAck,
    ];

    #[must_use]
    pub const fn code(self) -> u16 {
        match self {
            Self::Hello => 1,
            Self::HelloAck => 2,
            Self::Control => 3,
            Self::Data => 4,
            Self::Ack => 5,
            Self::AuthAck => 6,
        }
    }

    /// Reads a kind out of untrusted bytes. The names are not spelled a second time: reading walks
    /// `ALL` and compares against `code`, so a code cannot be changed for writing and left for
    /// reading.
    pub fn from_code(code: u16) -> TransportResult<Self> {
        match Self::ALL.iter().copied().find(|kind| kind.code() == code) {
            Some(kind) => Ok(kind),
            None => Err(TransportError::new(TransportErrorKind::UnknownFrameKind {
                code,
            })),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hello => "hello",
            Self::HelloAck => "hello-ack",
            Self::Control => "control",
            Self::Data => "data",
            Self::Ack => "ack",
            Self::AuthAck => "auth-ack",
        }
    }

    /// Whether this kind belongs to the handshake, and therefore is read before the peer has
    /// authenticated. One list, used by both the payload limit and the connection's version check.
    #[must_use]
    pub const fn is_handshake(self) -> bool {
        matches!(
            self,
            Self::Hello | Self::HelloAck | Self::Ack | Self::AuthAck
        )
    }
}

/// Who a transfer belongs to. Carried on every single frame, never inferred from the connection
/// alone, so a frame that arrives on a reused connection still has to name its own owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransferIdentity {
    pub tenant: TenantId,
    pub security_context: SecurityContextId,
}

/// The idempotency key of a transfer: the value duplicate delivery is collapsed on.
///
/// Chapter 30 requires one per request and per transfer. It is a digest over what the transfer
/// *is*, so the sender cannot produce two different keys for one logical transfer by accident.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IdempotencyKey([u8; 32]);

impl IdempotencyKey {
    /// Derives the key from the transfer's identity, its number and its full payload.
    #[must_use]
    pub fn derive(identity: TransferIdentity, transfer: u64, payload: &[u8]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(b"tenta-transport-idempotency-key-v1\0");
        hasher.update(identity.tenant.get().to_be_bytes());
        hasher.update(identity.security_context.get().to_be_bytes());
        hasher.update(transfer.to_be_bytes());
        hasher.update((payload.len() as u64).to_be_bytes());
        hasher.update(payload);
        Self(hasher.finalize().into())
    }

    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// The SHA-256 of a block. Chapter 30: every block carries a checksum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockChecksum([u8; 32]);

impl BlockChecksum {
    #[must_use]
    pub fn of(payload: &[u8]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(b"tenta-transport-block-v1\0");
        hasher.update((payload.len() as u64).to_be_bytes());
        hasher.update(payload);
        Self(hasher.finalize().into())
    }

    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// The frame's flag word.
///
/// Two bits of it carry the sender's retry semantics; every other bit must be zero. Before
/// 2026-08-24 the whole word was decoded, stored and never looked at, and the receive path invented
/// [`crate::transfer::SendSemanticsKind::Idempotent`] for every transfer that arrived — so
/// `permit_retry` said yes to everything, including a transfer the sender had declared
/// at-most-once. The declaration now travels with the frames that carry the transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameFlags(u16);

impl FrameFlags {
    /// The bits that carry the semantics.
    const SEMANTICS_MASK: u16 = 0x0003;
    /// Not a semantics: the value a sender that declared nothing leaves behind. It is refused, not
    /// resolved to a default, because the default that permits retries is exactly the wrong guess.
    const SEMANTICS_UNSPECIFIED: u16 = 0;
    const SEMANTICS_IDEMPOTENT: u16 = 1;
    const SEMANTICS_AT_MOST_ONCE: u16 = 2;

    /// No flags at all. The value every non-data frame carries.
    pub const NONE: Self = Self(0);

    /// The flags a data frame of a transfer with these semantics carries.
    #[must_use]
    pub const fn for_semantics(semantics: crate::transfer::SendSemanticsKind) -> Self {
        Self(match semantics {
            crate::transfer::SendSemanticsKind::Idempotent => Self::SEMANTICS_IDEMPOTENT,
            crate::transfer::SendSemanticsKind::AtMostOnce => Self::SEMANTICS_AT_MOST_ONCE,
        })
    }

    /// The raw word, for the encoder and for a test that needs to put a hostile value on the wire.
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Builds a flag word from a raw value without interpreting it. Only the decoder and tests use
    /// this; every other caller names what it means.
    #[must_use]
    pub const fn from_bits(raw: u16) -> Self {
        Self(raw)
    }

    /// The semantics this frame declares, or a refusal.
    ///
    /// An unspecified or unknown code is an error. Chapter 30 permits a retry only inside known
    /// semantics, and a receiver that guessed would be granting the permission the sender withheld.
    pub fn semantics(self) -> TransportResult<crate::transfer::SendSemanticsKind> {
        match self.0 & Self::SEMANTICS_MASK {
            Self::SEMANTICS_IDEMPOTENT => Ok(crate::transfer::SendSemanticsKind::Idempotent),
            Self::SEMANTICS_AT_MOST_ONCE => Ok(crate::transfer::SendSemanticsKind::AtMostOnce),
            _ => Err(TransportError::new(
                TransportErrorKind::UndeclaredSendSemantics { flags: self.0 },
            )),
        }
    }

    /// Checks a flag word read off the wire against the kind of frame that carried it.
    ///
    /// A data frame must declare its semantics and nothing else; every other kind must leave the
    /// word zero. The neighbouring `Reserved` field has been enforced since the first commit, and
    /// this closes the one field beside it that was not.
    fn decode(raw: u16, kind: FrameKind) -> TransportResult<Self> {
        let flags = Self(raw);
        if raw & !Self::SEMANTICS_MASK != 0 {
            return Err(TransportError::new(
                TransportErrorKind::ReservedFieldNotZero,
            ));
        }
        match kind {
            FrameKind::Data => {
                flags.semantics()?;
            }
            FrameKind::Control
            | FrameKind::Hello
            | FrameKind::HelloAck
            | FrameKind::Ack
            | FrameKind::AuthAck => {
                if raw & Self::SEMANTICS_MASK != Self::SEMANTICS_UNSPECIFIED {
                    return Err(TransportError::new(
                        TransportErrorKind::ReservedFieldNotZero,
                    ));
                }
            }
        }
        Ok(flags)
    }
}

/// A decoded frame header. Every field has already been range-checked; nothing here is raw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub protocol_version: u16,
    pub kind: FrameKind,
    pub flags: FrameFlags,
    pub epoch: u64,
    pub identity: TransferIdentity,
    pub transfer: u64,
    pub sequence: u64,
    pub total_frames: u64,
    pub payload_length: u32,
    pub idempotency: IdempotencyKey,
    pub payload_checksum: BlockChecksum,
}

/// Writes `bytes` into `buffer` at `field`'s offset, refusing rather than panicking if the buffer
/// is too small. The width is asserted against the table, so a field written at the wrong width is
/// a refusal and not a silent overlap of its neighbour.
fn put(buffer: &mut [u8], field: FrameField, bytes: &[u8]) -> TransportResult<()> {
    if bytes.len() != field.width() {
        return Err(TransportError::new(
            TransportErrorKind::HeaderArithmeticOverflow,
        ));
    }
    let start = field.offset();
    let end = start
        .checked_add(field.width())
        .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
    let slot = buffer
        .get_mut(start..end)
        .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
    slot.copy_from_slice(bytes);
    Ok(())
}

/// Reads `field`'s bytes out of `buffer`. Every read goes through here, so no reader anywhere in
/// this crate holds an offset of its own.
fn take(buffer: &[u8], field: FrameField) -> TransportResult<&[u8]> {
    let start = field.offset();
    let end = start
        .checked_add(field.width())
        .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
    buffer.get(start..end).ok_or_else(|| {
        TransportError::new(TransportErrorKind::TruncatedFrame {
            expected: end,
            available: buffer.len(),
        })
    })
}

fn take_u16(buffer: &[u8], field: FrameField) -> TransportResult<u16> {
    let bytes = take(buffer, field)?;
    let mut array = [0_u8; 2];
    array.copy_from_slice(bytes);
    Ok(u16::from_be_bytes(array))
}

fn take_u32(buffer: &[u8], field: FrameField) -> TransportResult<u32> {
    let bytes = take(buffer, field)?;
    let mut array = [0_u8; 4];
    array.copy_from_slice(bytes);
    Ok(u32::from_be_bytes(array))
}

fn take_u64(buffer: &[u8], field: FrameField) -> TransportResult<u64> {
    let bytes = take(buffer, field)?;
    let mut array = [0_u8; 8];
    array.copy_from_slice(bytes);
    Ok(u64::from_be_bytes(array))
}

fn take_32(buffer: &[u8], field: FrameField) -> TransportResult<[u8; 32]> {
    let bytes = take(buffer, field)?;
    let mut array = [0_u8; 32];
    array.copy_from_slice(bytes);
    Ok(array)
}

/// The digest that seals a header. Covers every byte before the checksum field itself.
fn header_checksum(header: &[u8]) -> TransportResult<[u8; 32]> {
    let covered = header.get(..HEADER_CHECKSUM_OFFSET).ok_or_else(|| {
        TransportError::new(TransportErrorKind::TruncatedFrame {
            expected: HEADER_CHECKSUM_OFFSET,
            available: header.len(),
        })
    })?;
    let mut hasher = Sha256::new();
    hasher.update(b"tenta-transport-header-v1\0");
    hasher.update(covered);
    Ok(hasher.finalize().into())
}

impl FrameHeader {
    /// Serialises the header. Every field goes through the table.
    pub fn encode(&self) -> TransportResult<[u8; HEADER_BYTES]> {
        let mut buffer = [0_u8; HEADER_BYTES];
        put(&mut buffer, FrameField::Magic, &FRAME_MAGIC)?;
        put(
            &mut buffer,
            FrameField::ProtocolVersion,
            &self.protocol_version.to_be_bytes(),
        )?;
        put(
            &mut buffer,
            FrameField::Kind,
            &self.kind.code().to_be_bytes(),
        )?;
        put(
            &mut buffer,
            FrameField::Flags,
            &self.flags.bits().to_be_bytes(),
        )?;
        put(&mut buffer, FrameField::Reserved, &0_u16.to_be_bytes())?;
        put(&mut buffer, FrameField::Epoch, &self.epoch.to_be_bytes())?;
        put(
            &mut buffer,
            FrameField::Tenant,
            &self.identity.tenant.get().to_be_bytes(),
        )?;
        put(
            &mut buffer,
            FrameField::SecurityContext,
            &self.identity.security_context.get().to_be_bytes(),
        )?;
        put(
            &mut buffer,
            FrameField::Transfer,
            &self.transfer.to_be_bytes(),
        )?;
        put(
            &mut buffer,
            FrameField::Sequence,
            &self.sequence.to_be_bytes(),
        )?;
        put(
            &mut buffer,
            FrameField::TotalFrames,
            &self.total_frames.to_be_bytes(),
        )?;
        put(
            &mut buffer,
            FrameField::PayloadLength,
            &self.payload_length.to_be_bytes(),
        )?;
        put(
            &mut buffer,
            FrameField::IdempotencyKey,
            self.idempotency.as_bytes(),
        )?;
        put(
            &mut buffer,
            FrameField::PayloadChecksum,
            self.payload_checksum.as_bytes(),
        )?;
        let checksum = header_checksum(&buffer)?;
        put(&mut buffer, FrameField::HeaderChecksum, &checksum)?;
        Ok(buffer)
    }

    /// Reads a header out of bytes that came off a socket.
    ///
    /// Order matters and is deliberate: length, then magic, then the seal, then the fields. Nothing
    /// past the seal is interpreted until the seal covers it, and the payload length is compared
    /// against [`MAX_FRAME_PAYLOAD_BYTES`] here, before the caller has any reason to reserve
    /// anything.
    pub fn decode(buffer: &[u8]) -> TransportResult<Self> {
        if buffer.len() < HEADER_BYTES {
            return Err(TransportError::new(TransportErrorKind::TruncatedFrame {
                expected: HEADER_BYTES,
                available: buffer.len(),
            }));
        }
        if take(buffer, FrameField::Magic)? != FRAME_MAGIC.as_slice() {
            return Err(TransportError::new(TransportErrorKind::BadMagic));
        }
        let declared_seal = take_32(buffer, FrameField::HeaderChecksum)?;
        if header_checksum(buffer)? != declared_seal {
            return Err(TransportError::new(
                TransportErrorKind::HeaderChecksumMismatch,
            ));
        }
        if take_u16(buffer, FrameField::Reserved)? != 0 {
            return Err(TransportError::new(
                TransportErrorKind::ReservedFieldNotZero,
            ));
        }

        let protocol_version = take_u16(buffer, FrameField::ProtocolVersion)?;
        let kind = FrameKind::from_code(take_u16(buffer, FrameField::Kind)?)?;
        let flags = FrameFlags::decode(take_u16(buffer, FrameField::Flags)?, kind)?;
        let epoch = take_u64(buffer, FrameField::Epoch)?;

        // Zero is the vacant slot. A header read out of a buffer nobody wrote decodes as all-zero,
        // and admitting that would let untouched memory answer as a live tenant.
        let tenant = TenantId::new(take_u64(buffer, FrameField::Tenant)?).map_err(|error| {
            TransportError::new(TransportErrorKind::ZeroIdentityField {
                field: FrameField::Tenant.as_str(),
            })
            .with_cause(error)
        })?;
        let security_context =
            SecurityContextId::new(take_u64(buffer, FrameField::SecurityContext)?).map_err(
                |error| {
                    TransportError::new(TransportErrorKind::ZeroIdentityField {
                        field: FrameField::SecurityContext.as_str(),
                    })
                    .with_cause(error)
                },
            )?;

        let transfer = take_u64(buffer, FrameField::Transfer)?;
        let sequence = take_u64(buffer, FrameField::Sequence)?;
        let total_frames = take_u64(buffer, FrameField::TotalFrames)?;
        let payload_length = take_u32(buffer, FrameField::PayloadLength)?;

        let limit = payload_limit(kind);
        if u64::from(payload_length) > limit {
            let declared = u64::from(payload_length);
            return Err(TransportError::new(if kind == FrameKind::Control {
                TransportErrorKind::ControlPayloadTooLarge { declared, limit }
            } else {
                TransportErrorKind::PayloadTooLarge { declared, limit }
            }));
        }

        // A sequence at or beyond the declared total is a frame that cannot belong to the transfer
        // it names. Checked here so no reassembler has to.
        if total_frames == 0 || sequence >= total_frames {
            return Err(TransportError::new(
                TransportErrorKind::FrameSequenceOutOfRange {
                    sequence,
                    total: total_frames,
                },
            ));
        }
        // The whole transfer's size, computed with checked arithmetic. A count and a length that
        // multiply past `u64` is exactly the field pair an attacker sets.
        total_frames
            .checked_mul(MAX_FRAME_PAYLOAD_BYTES)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;

        Ok(Self {
            protocol_version,
            kind,
            flags,
            epoch,
            identity: TransferIdentity {
                tenant,
                security_context,
            },
            transfer,
            sequence,
            total_frames,
            payload_length,
            idempotency: IdempotencyKey::from_bytes(take_32(buffer, FrameField::IdempotencyKey)?),
            payload_checksum: BlockChecksum::from_bytes(take_32(
                buffer,
                FrameField::PayloadChecksum,
            )?),
        })
    }

    /// Checks that the payload that followed is the payload the header described.
    ///
    /// Both halves: the length the header declared, and the checksum of the bytes. A length that
    /// agrees and a checksum that does not is a corrupted block; the reverse is a truncated one.
    pub fn verify_payload(&self, payload: &[u8]) -> TransportResult<()> {
        let received = payload.len() as u64;
        if received != u64::from(self.payload_length) {
            return Err(TransportError::new(
                TransportErrorKind::PayloadLengthMismatch {
                    declared: u64::from(self.payload_length),
                    received,
                },
            ));
        }
        if BlockChecksum::of(payload) != self.payload_checksum {
            return Err(TransportError::new(
                TransportErrorKind::PayloadChecksumMismatch,
            ));
        }
        Ok(())
    }
}

/// The largest payload each kind of frame may carry. One function, so the decoder and the encoder
/// cannot disagree about it.
#[must_use]
pub const fn payload_limit(kind: FrameKind) -> u64 {
    match kind {
        FrameKind::Control => MAX_CONTROL_PAYLOAD_BYTES,
        FrameKind::Hello | FrameKind::HelloAck | FrameKind::Ack | FrameKind::AuthAck => {
            MAX_HANDSHAKE_PAYLOAD_BYTES
        }
        FrameKind::Data => MAX_FRAME_PAYLOAD_BYTES,
    }
}

/// Serialises a whole frame: header then payload.
pub fn encode_frame(header: &FrameHeader, payload: &[u8]) -> TransportResult<Vec<u8>> {
    let limit = payload_limit(header.kind);
    let length = payload.len() as u64;
    if length > limit {
        return Err(TransportError::new(if header.kind == FrameKind::Control {
            TransportErrorKind::ControlPayloadTooLarge {
                declared: length,
                limit,
            }
        } else {
            TransportErrorKind::PayloadTooLarge {
                declared: length,
                limit,
            }
        }));
    }
    let sealed = FrameHeader {
        payload_length: u32::try_from(length)
            .map_err(|_| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?,
        payload_checksum: BlockChecksum::of(payload),
        ..*header
    };
    let encoded = sealed.encode()?;
    let total = HEADER_BYTES
        .checked_add(payload.len())
        .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
    let mut frame = Vec::with_capacity(total);
    frame.extend_from_slice(&encoded);
    frame.extend_from_slice(payload);
    Ok(frame)
}
