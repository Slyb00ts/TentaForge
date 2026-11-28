// =============================================================================
// File: portable.rs
// Description: The one implemented path: TCP through the standard system API. Real sockets, real
//              handshake, real framing, and a reader that trusts nothing it read.
// Example: let mut client = PortableConnection::connect(addr, config)?;
// =============================================================================

use crate::access::{
    EncryptionInTransit, PointToPointTransport, ReceiveRequest, TransportAccessClass,
    TransportCapabilities,
};
use crate::auth::{
    ChallengeSource, HandshakeGreeting, HandshakeTranscript, LOCAL_PROTOCOL_VERSION,
    LOCAL_STATE_SCHEMA_VERSION, NegotiatedProtocol, PeerCredential, PeerRole, SeededChallenges,
    decode_proof, negotiate_protocol, negotiate_state_schema,
};
use crate::error::{TransportError, TransportErrorKind, TransportResult};
use crate::frame::{
    BlockChecksum, FrameFlags, FrameHeader, FrameKind, HEADER_BYTES, IdempotencyKey,
    MAX_FRAME_PAYLOAD_BYTES, TransferIdentity, encode_frame,
};
use crate::plane::{ControlMessage, FencingToken};
use crate::queue::{BoundedQueue, QueueFill};
use crate::registration::{BufferRef, Registration, RegistrationTable, RemoteAccess};
use crate::transfer::{
    AcceptOutcome, AssemblerLimits, OutboundSend, ReceivedPayload, TransferAssembler,
    TransportTransferTicket, check_block_bytes, split_payload,
};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

/// What an endpoint of the portable transport needs to know about itself.
#[derive(Clone, Debug)]
pub struct PortableConfig {
    /// The one identity this endpoint carries on this connection. Every frame is checked against
    /// it; nothing is inferred from the socket.
    pub identity: TransferIdentity,
    pub credential: PeerCredential,
    pub limits: AssemblerLimits,
    /// How many payload bytes go in one frame. Bounded by [`MAX_FRAME_PAYLOAD_BYTES`].
    pub block_bytes: u64,
    pub read_timeout_ms: u64,
    pub pin_budget_bytes: u64,
}

impl PortableConfig {
    /// Checks the configuration. A zero timeout would make a stalled peer a permanent hang, which
    /// is the failure mode a transport exists to convert into a refusal.
    pub fn validate(&self) -> TransportResult<()> {
        check_block_bytes(self.block_bytes)?;
        if self.read_timeout_ms == 0 {
            return Err(TransportError::new(TransportErrorKind::TransferTimeout {
                deadline_ms: 0,
            }));
        }
        Ok(())
    }
}

/// Reads exactly `buffer.len()` bytes, or refuses.
///
/// A short read is never a complete frame. `read_exact`'s `UnexpectedEof` becomes
/// `TruncatedFrame` with both numbers, and a timeout becomes `TransferTimeout` — two different
/// answers, because the caller's recovery differs.
fn read_exact(stream: &mut TcpStream, buffer: &mut [u8]) -> TransportResult<()> {
    let wanted = buffer.len();
    let mut filled = 0_usize;
    while filled < wanted {
        let Some(slot) = buffer.get_mut(filled..) else {
            return Err(TransportError::new(
                TransportErrorKind::HeaderArithmeticOverflow,
            ));
        };
        match stream.read(slot) {
            Ok(0) => {
                return Err(TransportError::new(TransportErrorKind::TruncatedFrame {
                    expected: wanted,
                    available: filled,
                }));
            }
            Ok(read) => {
                filled = filled.checked_add(read).ok_or_else(|| {
                    TransportError::new(TransportErrorKind::HeaderArithmeticOverflow)
                })?;
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) =>
            {
                return Err(TransportError::new(TransportErrorKind::TransferTimeout {
                    deadline_ms: 0,
                })
                .with_cause(error));
            }
            Err(error) => return Err(TransportError::from(error)),
        }
    }
    Ok(())
}

/// Reads one whole frame off the wire.
///
/// The order is the security property. The header is read at its fixed size, decoded — which is
/// where the magic, the seal, the reserved field, the identities and the **declared payload
/// length** are all checked — and only then is a buffer of that already-bounded length created.
/// Nothing sized by an unvalidated wire field is ever allocated.
pub fn read_frame(stream: &mut TcpStream) -> TransportResult<(FrameHeader, Vec<u8>)> {
    let mut header_bytes = [0_u8; HEADER_BYTES];
    read_exact(stream, &mut header_bytes)?;
    let header = FrameHeader::decode(&header_bytes)?;
    let length = usize::try_from(header.payload_length)
        .map_err(|_| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
    // Belt and braces: `decode` has already refused anything past the limit, and this asserts the
    // property at the one place an allocation is about to happen.
    if u64::from(header.payload_length) > MAX_FRAME_PAYLOAD_BYTES {
        return Err(TransportError::new(TransportErrorKind::PayloadTooLarge {
            declared: u64::from(header.payload_length),
            limit: MAX_FRAME_PAYLOAD_BYTES,
        }));
    }
    let mut payload = vec![0_u8; length];
    read_exact(stream, &mut payload)?;
    header.verify_payload(&payload)?;
    Ok((header, payload))
}

fn write_frame(
    stream: &mut TcpStream,
    header: &FrameHeader,
    payload: &[u8],
) -> TransportResult<()> {
    let frame = encode_frame(header, payload)?;
    stream.write_all(&frame)?;
    stream.flush()?;
    Ok(())
}

fn handshake_header(
    kind: FrameKind,
    identity: TransferIdentity,
    payload: &[u8],
) -> TransportResult<FrameHeader> {
    Ok(FrameHeader {
        protocol_version: LOCAL_PROTOCOL_VERSION,
        kind,
        flags: FrameFlags::NONE,
        epoch: 0,
        identity,
        transfer: 1,
        sequence: 0,
        total_frames: 1,
        payload_length: u32::try_from(payload.len())
            .map_err(|_| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?,
        idempotency: IdempotencyKey::derive(identity, 1, payload),
        payload_checksum: BlockChecksum::of(payload),
    })
}

/// One established connection.
#[derive(Debug)]
pub struct PortableConnection {
    stream: TcpStream,
    negotiated: NegotiatedProtocol,
    identity: TransferIdentity,
    block_bytes: u64,
    /// The read timeout this connection was configured with. Every read path sets it before it
    /// reads, so a receive taken under a caller's shorter deadline cannot leave that deadline
    /// behind on the socket for the next one.
    read_timeout_ms: u64,
    assembler: TransferAssembler,
    /// The reassembly bounds this connection was built with. A receive asking for different ones is
    /// refused: the bounds size what a hostile sender can make this endpoint hold, so they are not
    /// a per-call preference.
    limits: AssemblerLimits,
}

impl PortableConnection {
    /// Connects and runs the initiator's half of the handshake.
    ///
    /// Four messages, mutual, and the order is the security property: our challenge out, their
    /// challenge back **with no proof on it**, our proof out, their proof back. The end that was
    /// dialled signs nothing until the end that dialled has proved itself, so a listener is not a
    /// signing oracle for anonymous callers. Each proof carries its author's role, so neither can
    /// be presented as the other's. A peer that cannot answer never gets to send a data frame — the
    /// connection is dropped before this function returns.
    pub fn connect<A: ToSocketAddrs>(
        address: A,
        config: &PortableConfig,
        challenges: &mut dyn ChallengeSource,
    ) -> TransportResult<Self> {
        config.validate()?;
        let mut stream = TcpStream::connect(address)?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(Duration::from_millis(config.read_timeout_ms)))?;

        let our_challenge = challenges.next_challenge();
        let hello = HandshakeGreeting {
            protocol_version: LOCAL_PROTOCOL_VERSION,
            state_schema_version: LOCAL_STATE_SCHEMA_VERSION,
            challenge: our_challenge,
        }
        .encode();
        write_frame(
            &mut stream,
            &handshake_header(FrameKind::Hello, config.identity, &hello)?,
            &hello,
        )?;

        let (header, payload) = read_frame(&mut stream)?;
        if header.kind != FrameKind::HelloAck {
            return Err(TransportError::new(TransportErrorKind::HandshakeIncomplete));
        }
        let greeting = HandshakeGreeting::decode(&payload)?;
        let negotiated = NegotiatedProtocol {
            protocol_version: negotiate_protocol(greeting.protocol_version)?,
            state_schema_version: negotiate_state_schema(greeting.state_schema_version)?,
        };
        // The same pair of checks the listener makes, in the same order, so neither end is trusting
        // the other to have made them.
        if header.identity.tenant != config.identity.tenant {
            return Err(TransportError::new(TransportErrorKind::TenantMismatch));
        }
        if header.identity.security_context != config.identity.security_context {
            return Err(TransportError::new(
                TransportErrorKind::SecurityContextMismatch,
            ));
        }

        let transcript = HandshakeTranscript {
            initiator_challenge: our_challenge,
            responder_challenge: greeting.challenge,
            negotiated,
            identity: config.identity,
        };
        // The initiator proves **first**. That order is the fix for the 2026-08-24 finding: while
        // the listener signed a caller's bytes before the caller had shown anything, it was a
        // signing oracle any anonymous connection could query. It now answers only a peer whose own
        // proof has already verified.
        let our_proof = config.credential.answer(PeerRole::Initiator, &transcript);
        write_frame(
            &mut stream,
            &handshake_header(FrameKind::Ack, config.identity, &our_proof)?,
            &our_proof,
        )?;

        let (auth_header, auth_payload) = read_frame(&mut stream)?;
        if auth_header.kind != FrameKind::AuthAck {
            return Err(TransportError::new(TransportErrorKind::HandshakeIncomplete));
        }
        config.credential.verify(
            PeerRole::Responder,
            &transcript,
            &decode_proof(&auth_payload)?,
        )?;

        Ok(Self {
            stream,
            negotiated,
            identity: config.identity,
            block_bytes: config.block_bytes,
            read_timeout_ms: config.read_timeout_ms,
            assembler: TransferAssembler::new(config.identity, config.limits),
            limits: config.limits,
        })
    }

    #[must_use]
    pub const fn negotiated(&self) -> NegotiatedProtocol {
        self.negotiated
    }

    #[must_use]
    pub const fn exposed_payload_bytes(&self) -> u64 {
        self.assembler.exposed_payload_bytes()
    }

    #[must_use]
    pub const fn deliveries(&self) -> u64 {
        self.assembler.deliveries()
    }

    pub fn peer_address(&self) -> TransportResult<SocketAddr> {
        Ok(self.stream.peer_addr()?)
    }

    /// Writes a control-plane message. The body is a [`crate::plane::ControlPayload`], which cannot
    /// be over the control-plane limit, and the frame kind makes the decoder apply the smaller
    /// limit again on the way in.
    pub fn send_control(&mut self, message: &ControlMessage) -> TransportResult<()> {
        let payload = message.payload.as_bytes();
        let header = FrameHeader {
            protocol_version: self.negotiated.protocol_version,
            kind: FrameKind::Control,
            flags: FrameFlags::NONE,
            epoch: message.epoch.get(),
            identity: self.identity,
            transfer: 1,
            sequence: 0,
            total_frames: 1,
            payload_length: u32::try_from(payload.len())
                .map_err(|_| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?,
            idempotency: IdempotencyKey::derive(self.identity, 1, payload),
            payload_checksum: BlockChecksum::of(payload),
        };
        write_frame(&mut self.stream, &header, payload)
    }

    /// Sends one transfer, split into blocks, each with its own checksum, all carrying the
    /// transfer's idempotency key.
    pub fn send_transfer(
        &mut self,
        send: &OutboundSend,
        fencing: FencingToken,
    ) -> TransportResult<TransportTransferTicket> {
        let payload = send.payload();
        let blocks = split_payload(payload, self.block_bytes)?;
        let total_frames = blocks.len() as u64;
        for (index, block) in blocks.iter().enumerate() {
            let header = FrameHeader {
                protocol_version: self.negotiated.protocol_version,
                kind: FrameKind::Data,
                flags: FrameFlags::for_semantics(send.semantics()),
                epoch: fencing.epoch().get(),
                identity: send.ticket().identity(),
                transfer: send.transfer(),
                sequence: index as u64,
                total_frames,
                payload_length: u32::try_from(block.len()).map_err(|_| {
                    TransportError::new(TransportErrorKind::HeaderArithmeticOverflow)
                })?,
                idempotency: send.idempotency(),
                payload_checksum: BlockChecksum::of(block),
            };
            write_frame(&mut self.stream, &header, block)?;
        }
        Ok(TransportTransferTicket {
            transfer: send.transfer(),
            identity: send.ticket().identity(),
            idempotency: send.idempotency(),
            semantics: send.semantics(),
            contract: send.contract(),
            fencing,
            frames: total_frames,
            bytes: payload.len() as u64,
        })
    }

    /// Reads one frame and checks it belongs to this connection's negotiated protocol.
    ///
    /// [`crate::auth::negotiate_protocol`] guards the handshake, which is chapter 28's "negotiated
    /// per connection". Until 2026-08-24 nothing compared the per-frame `protocol_version` with the
    /// result, so a frame declaring version `0xFFFF` was assembled and delivered while the
    /// `Reserved` field beside it was enforced.
    fn read_negotiated_frame(&mut self) -> TransportResult<(FrameHeader, Vec<u8>)> {
        let (header, payload) = read_frame(&mut self.stream)?;
        if header.protocol_version != self.negotiated.protocol_version {
            return Err(TransportError::new(
                TransportErrorKind::UnsupportedProtocolVersion {
                    local: self.negotiated.protocol_version,
                    peer: header.protocol_version,
                },
            ));
        }
        Ok((header, payload))
    }

    /// Puts the connection's configured read timeout back on the socket.
    ///
    /// Called at the start of every read path rather than restored at the end of one, so there is
    /// no path on which a failure to restore it could cost a payload that had already arrived.
    fn arm_read_timeout(&mut self, timeout_ms: u64) -> TransportResult<()> {
        if timeout_ms == 0 {
            return Err(TransportError::new(TransportErrorKind::TransferTimeout {
                deadline_ms: 0,
            }));
        }
        self.stream
            .set_read_timeout(Some(Duration::from_millis(timeout_ms)))?;
        Ok(())
    }

    /// Reads until one transfer completes, or refuses, under a caller's own deadline.
    ///
    /// The deadline is the per-read timeout for this call only. `receive_transfer` re-arms the
    /// connection's configured timeout, so a short deadline here does not leak into the next one.
    pub fn receive_transfer_within(
        &mut self,
        deadline_ms: u64,
    ) -> TransportResult<ReceivedPayload> {
        self.arm_read_timeout(deadline_ms)?;
        self.receive_loop()
    }

    /// Reads until one transfer completes, or refuses.
    ///
    /// A duplicate is collapsed and reading continues. A drop shows up as a read timeout, and the
    /// part that arrived is abandoned rather than returned — `PartialTransfer` means the caller
    /// received nothing.
    pub fn receive_transfer(&mut self) -> TransportResult<ReceivedPayload> {
        self.arm_read_timeout(self.read_timeout_ms)?;
        self.receive_loop()
    }

    fn receive_loop(&mut self) -> TransportResult<ReceivedPayload> {
        loop {
            let (header, payload) = match self.read_negotiated_frame() {
                Ok(frame) => frame,
                Err(error) => {
                    let pending = self.assembler.abandon_all();
                    return Err(match pending.into_iter().next() {
                        Some((_, partial)) => partial.with_cause(error),
                        None => error,
                    });
                }
            };
            match header.kind {
                FrameKind::Data => match self.assembler.accept(&header, &payload)? {
                    AcceptOutcome::Complete(received) => return Ok(*received),
                    AcceptOutcome::NeedMore { .. } | AcceptOutcome::Duplicate { .. } => {}
                },
                // A control frame on a data read is not a data frame with a different meaning; it
                // is the wrong plane and the caller asked for a transfer.
                FrameKind::Control
                | FrameKind::Hello
                | FrameKind::HelloAck
                | FrameKind::Ack
                | FrameKind::AuthAck => {
                    return Err(TransportError::new(TransportErrorKind::UnknownFrameKind {
                        code: header.kind.code(),
                    }));
                }
            }
        }
    }

    /// Reads one transfer with the lease and the fence checked first.
    ///
    /// The order is the fail-closed contract, and it is the order of the checks in the body:
    ///
    /// 1. the lease is live at `now`, **and** the fencing token the lease itself carries is not
    ///    fenced — both checked **before a single byte is read**;
    /// 2. the frame's epoch is not fenced — checked after the header decodes and before the
    ///    assembler is given anything;
    /// 3. the tenant and the security context match — inside the assembler, before the block is
    ///    stored.
    ///
    /// Every one of the four returns without a [`ReceivedPayload`] ever being constructed, and
    /// [`Self::exposed_payload_bytes`] is the counter that says so.
    pub fn receive_transfer_guarded(
        &mut self,
        guard: &ReceiveGuard<'_>,
    ) -> TransportResult<ReceivedPayload> {
        let lease = guard.registrations.check_lease(guard.lease, guard.now)?;
        // The lease's own fencing token, checked against this receiver's gate. The per-frame check
        // below reads a number the **sender** chose; this one reads the authority the receiver was
        // given, which is the half chapter 30 actually rests on. Before 2026-08-24 only the
        // sender's number was consulted, so a writer decided for itself whether it was fenced.
        guard.gate.check_not_fenced(lease.fencing())?;
        self.arm_read_timeout(self.read_timeout_ms)?;
        loop {
            let (header, payload) = self.read_negotiated_frame()?;
            if header.kind != FrameKind::Data {
                return Err(TransportError::new(TransportErrorKind::UnknownFrameKind {
                    code: header.kind.code(),
                }));
            }
            guard.gate.check_not_fenced(FencingToken::new(
                crate::plane::ControlEpoch::from_raw(header.epoch),
                guard.gate.local_node(),
            ))?;
            match self.assembler.accept(&header, &payload)? {
                AcceptOutcome::Complete(received) => return Ok(*received),
                AcceptOutcome::NeedMore { .. } | AcceptOutcome::Duplicate { .. } => {}
            }
        }
    }

    /// Reads one control-plane message's raw body.
    pub fn receive_control(&mut self) -> TransportResult<(u64, Vec<u8>)> {
        self.arm_read_timeout(self.read_timeout_ms)?;
        let (header, payload) = self.read_negotiated_frame()?;
        if header.kind != FrameKind::Control {
            return Err(TransportError::new(TransportErrorKind::UnknownFrameKind {
                code: header.kind.code(),
            }));
        }
        Ok((header.epoch, payload))
    }

    /// Un-records a delivery, so a retransmission of that transfer is delivered rather than
    /// collapsed as a duplicate.
    ///
    /// The one caller is the path that failed to hand a completed payload on: a delivery this
    /// endpoint could not pass to its consumer has not been delivered, and leaving the dedup record
    /// behind would make the bytes unreachable for ever.
    pub fn forget_delivered(&mut self, idempotency: IdempotencyKey) -> bool {
        self.assembler.forget_delivered(idempotency)
    }

    /// The raw stream, for a test that needs to put hostile bytes on the wire by hand.
    pub fn stream_mut(&mut self) -> &mut TcpStream {
        &mut self.stream
    }
}

/// A listening endpoint.
#[derive(Debug)]
pub struct PortableListener {
    listener: TcpListener,
    config: PortableConfig,
}

impl PortableListener {
    pub fn bind<A: ToSocketAddrs>(address: A, config: PortableConfig) -> TransportResult<Self> {
        config.validate()?;
        let listener = TcpListener::bind(address)?;
        Ok(Self { listener, config })
    }

    pub fn local_address(&self) -> TransportResult<SocketAddr> {
        Ok(self.listener.local_addr()?)
    }

    /// Accepts one connection and runs the responder's half of the handshake.
    ///
    /// Everything is refused here rather than later: an unknown protocol version, an incompatible
    /// state schema, an identity this endpoint does not carry, and a peer whose proof does not
    /// check. The connection is dropped on the way out of the error, so an unauthenticated peer
    /// never reaches the assembler.
    ///
    /// **This end signs last.** The caller's proof is verified before this endpoint's credential is
    /// used for anything, so an anonymous connection cannot obtain a value computed under the
    /// shared secret. Until 2026-08-24 the reverse was true: the listener answered the caller's
    /// challenge in the second message, which made it an unconditional signing oracle.
    pub fn accept(
        &self,
        challenges: &mut dyn ChallengeSource,
    ) -> TransportResult<PortableConnection> {
        let (mut stream, _) = self.listener.accept()?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(Duration::from_millis(self.config.read_timeout_ms)))?;

        let (header, payload) = read_frame(&mut stream)?;
        if header.kind != FrameKind::Hello {
            return Err(TransportError::new(TransportErrorKind::HandshakeIncomplete));
        }
        let greeting = HandshakeGreeting::decode(&payload)?;
        let negotiated = NegotiatedProtocol {
            protocol_version: negotiate_protocol(greeting.protocol_version)?,
            state_schema_version: negotiate_state_schema(greeting.state_schema_version)?,
        };
        if header.identity.tenant != self.config.identity.tenant {
            return Err(TransportError::new(TransportErrorKind::TenantMismatch));
        }
        if header.identity.security_context != self.config.identity.security_context {
            return Err(TransportError::new(
                TransportErrorKind::SecurityContextMismatch,
            ));
        }

        let our_challenge = challenges.next_challenge();
        let ack = HandshakeGreeting {
            protocol_version: negotiated.protocol_version,
            state_schema_version: negotiated.state_schema_version,
            challenge: our_challenge,
        }
        .encode();
        write_frame(
            &mut stream,
            &handshake_header(FrameKind::HelloAck, self.config.identity, &ack)?,
            &ack,
        )?;

        let transcript = HandshakeTranscript {
            initiator_challenge: greeting.challenge,
            responder_challenge: our_challenge,
            negotiated,
            identity: self.config.identity,
        };
        let (proof_header, proof_payload) = read_frame(&mut stream)?;
        if proof_header.kind != FrameKind::Ack {
            return Err(TransportError::new(TransportErrorKind::HandshakeIncomplete));
        }
        self.config.credential.verify(
            PeerRole::Initiator,
            &transcript,
            &decode_proof(&proof_payload)?,
        )?;

        // Only now does this end put its own key over anything. Everything above was read from a
        // caller that had proved nothing, and nothing above produced a value derived from the
        // secret.
        let our_proof = self
            .config
            .credential
            .answer(PeerRole::Responder, &transcript);
        write_frame(
            &mut stream,
            &handshake_header(FrameKind::AuthAck, self.config.identity, &our_proof)?,
            &our_proof,
        )?;

        Ok(PortableConnection {
            stream,
            negotiated,
            identity: self.config.identity,
            block_bytes: self.config.block_bytes,
            read_timeout_ms: self.config.read_timeout_ms,
            assembler: TransferAssembler::new(self.config.identity, self.config.limits),
            limits: self.config.limits,
        })
    }
}

/// The portable adapter as chapter 28.1's trait.
///
/// It owns one established connection, the registration table and a **bounded** inbox. `receive`
/// returns the ticket the architecture's signature names and puts the payload in the inbox, which
/// [`PortableTransport::take_received`] drains — a trait method returning a ticket cannot hand a
/// payload back, and inventing a second unbounded channel to do it would be the queue chapter 32
/// forbids.
#[derive(Debug)]
pub struct PortableTransport {
    registrations: RegistrationTable,
    capabilities: TransportCapabilities,
    identity: TransferIdentity,
    connection: Mutex<PortableConnection>,
    inbox: Mutex<BoundedQueue<ReceivedPayload>>,
}

impl PortableTransport {
    /// Wraps an established connection.
    pub fn new(connection: PortableConnection, config: &PortableConfig) -> TransportResult<Self> {
        config.validate()?;
        Ok(Self {
            registrations: RegistrationTable::new(config.pin_budget_bytes),
            capabilities: TransportCapabilities {
                access_class: TransportAccessClass::Portable,
                max_payload_bytes: config.limits.max_transfer_bytes,
                max_block_bytes: config.block_bytes,
                scatter_gather: true,
                remote_atomics: false,
                // TCP through the system API stages through the kernel socket buffer. There is no
                // registered-memory path here, and declaring one would be the single claim a
                // consumer of `capabilities()` would act on wrongly.
                zero_copy_registration: false,
                encryption_in_transit: EncryptionInTransit::NotOffered,
                max_concurrent_transfers: config.limits.max_concurrent_transfers,
                completion_queue_depth: config.limits.max_concurrent_transfers,
            },
            identity: config.identity,
            connection: Mutex::new(connection),
            inbox: Mutex::new(BoundedQueue::new(config.limits.max_concurrent_transfers)?),
        })
    }

    #[must_use]
    pub const fn registrations(&self) -> &RegistrationTable {
        &self.registrations
    }

    /// Takes one delivered payload out of the inbox.
    pub fn take_received(&self) -> Option<ReceivedPayload> {
        self.inbox
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
    }

    /// How full the inbox is. The value chapter 32 says has to reach the caller.
    #[must_use]
    pub fn inbox_fill(&self) -> QueueFill {
        self.inbox
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .fill()
    }

    /// How many payload bytes have ever been exposed on this connection.
    #[must_use]
    pub fn exposed_payload_bytes(&self) -> u64 {
        self.connection
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .exposed_payload_bytes()
    }
}

impl PointToPointTransport for PortableTransport {
    fn register(
        &self,
        memory: BufferRef,
        access: RemoteAccess,
    ) -> TransportResult<Arc<Registration>> {
        self.registrations.register(memory, access)
    }

    /// Sends over the established connection, under the fencing token the control plane put on the
    /// route ticket. There is no path here that produces a ticket without bytes having gone out.
    fn send(&self, request: OutboundSend) -> TransportResult<TransportTransferTicket> {
        if request.ticket().identity() != self.identity {
            return Err(TransportError::new(TransportErrorKind::TenantMismatch));
        }
        let fencing = request.ticket().fencing();
        self.connection
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .send_transfer(&request, fencing)
    }

    /// Receives one transfer.
    ///
    /// Every field of the [`ReceiveRequest`] is read, and each of them can refuse:
    ///
    /// - `expected` must be this endpoint's identity;
    /// - `limits` must be the bounds this connection was established with — they size what a
    ///   hostile sender can make the receiver hold, so they are not a per-call preference;
    /// - `deadline_ms` is armed on the socket for this call;
    /// - `writer` names the node whose epoch the returned ticket's fencing token belongs to.
    ///
    /// `contract` is carried onto the ticket and **not** enforced: the portable path has no fence
    /// operation and no completion-visibility mechanism, which the card records under what it did
    /// not do.
    ///
    /// The payload goes into the bounded inbox, and the room for it is checked **before** a
    /// transfer is taken off the wire. A full inbox is backpressure the caller gets before it costs
    /// anything, rather than after the transfer has been consumed and recorded as delivered.
    fn receive(&self, request: ReceiveRequest) -> TransportResult<TransportTransferTicket> {
        if request.expected != self.identity {
            return Err(TransportError::new(TransportErrorKind::TenantMismatch));
        }
        let mut connection = self
            .connection
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if request.limits != connection.limits {
            return Err(TransportError::new(
                TransportErrorKind::ReceiveLimitsMismatch,
            ));
        }
        // Backpressure before the transfer is consumed. `receive` is the only producer for this
        // inbox and it holds the connection lock for the whole of the read and the push, so the
        // room checked here is still there when the push happens.
        {
            let fill = self
                .inbox
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .fill();
            if fill.occupancy >= fill.capacity {
                return Err(TransportError::new(TransportErrorKind::QueueFull {
                    capacity: fill.capacity,
                    occupancy: fill.occupancy,
                }));
            }
        }

        let received = connection.receive_transfer_within(request.deadline_ms)?;
        let transfer = received.transfer();
        let idempotency = received.idempotency();
        let bytes = received.bytes().len() as u64;
        // How many frames actually carried it: counted by the reassembler as they arrived, not
        // recomputed from a block size the handshake never negotiated.
        let frames = received.frames();
        // The epoch the frames declared and the node the caller holds responsible for them. Until
        // 2026-08-24 both halves were literals — epoch 0 and node 1 — while the epoch the frames
        // carried was thrown away.
        let fencing = FencingToken::new(
            crate::plane::ControlEpoch::from_raw(received.epoch()),
            request.writer,
        );
        // The semantics the sender declared on every frame of this transfer, not a constant minted
        // here. `permit_retry` on the returned ticket now answers the sender's declaration.
        let semantics = received.semantics();
        if let Err((undelivered, error)) = self
            .inbox
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(received)
        {
            // Unreachable: the room was checked above under the same connection lock, and this is
            // the only producer. It is written out anyway because the alternative is the defect
            // this replaced — a payload dropped after the reassembler had already recorded it as
            // delivered, so every retransmission answered `Duplicate` and the bytes were gone.
            // Un-recording the delivery makes a retransmission deliverable again.
            connection.forget_delivered(undelivered.idempotency());
            return Err(error);
        }
        Ok(TransportTransferTicket {
            transfer,
            identity: request.expected,
            idempotency,
            semantics,
            contract: request.contract,
            fencing,
            frames,
            bytes,
        })
    }

    fn capabilities(&self) -> TransportCapabilities {
        self.capabilities
    }
}

/// What a guarded receive checks before it accepts anything.
///
/// Bundled into one value rather than four parameters so a caller cannot construct a receive that
/// checks three of them.
#[derive(Debug)]
pub struct ReceiveGuard<'a> {
    pub gate: &'a crate::plane::ControlGate,
    pub registrations: &'a RegistrationTable,
    pub lease: crate::registration::RegistrationLeaseId,
    pub now: crate::plane::LogicalTime,
}

/// A challenge source for a caller that does not want to hold one.
#[must_use]
pub fn challenges_from_seed(seed: u64) -> SeededChallenges {
    SeededChallenges::new(seed)
}
