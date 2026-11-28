// =============================================================================
// File: transfer.rs
// Description: What a transfer is, who is allowed to retry one, and the reassembler that will hand
//              a caller a payload only after every check has already passed.
// Example: let outcome = assembler.accept(&header, &payload)?;
// =============================================================================

use crate::error::{TransportError, TransportErrorKind, TransportResult};
use crate::frame::{
    BlockChecksum, FrameHeader, IdempotencyKey, MAX_FRAME_PAYLOAD_BYTES, TransferIdentity,
};
use crate::plane::{FencingToken, RouteTicket};
use crate::registration::TransferContract;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::marker::PhantomData;

mod sealed {
    /// Seals [`super::SendSemantics`], so `Idempotent` and `AtMostOnce` are the only two.
    ///
    /// Named `SealedSendSemantics` rather than `Sealed`: `tenta_telemetry::record`'s `Sealed` seals
    /// a different trait for a different reason, and one name for two sealings tells a reader the
    /// two are related when they are not.
    pub trait SealedSendSemantics {}
}

/// Whether repeating an operation is safe.
///
/// This is a *type-level* declaration, not a boolean field. `SendRequest<Idempotent>` and
/// `SendRequest<AtMostOnce>` are different types, and the retry entry point exists only on the
/// first. A caller cannot flip a flag to make a retry legal.
pub trait SendSemantics: sealed::SealedSendSemantics {
    /// The value the erased form carries once the type has been given up.
    const KIND: SendSemanticsKind;
}

/// Repeating this transfer has the same effect as performing it once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Idempotent;

/// Repeating this transfer may have an effect twice. It is never retried.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtMostOnce;

impl sealed::SealedSendSemantics for Idempotent {}
impl sealed::SealedSendSemantics for AtMostOnce {}

impl SendSemantics for Idempotent {
    const KIND: SendSemanticsKind = SendSemanticsKind::Idempotent;
}

impl SendSemantics for AtMostOnce {
    const KIND: SendSemanticsKind = SendSemanticsKind::AtMostOnce;
}

/// The semantics as a value, for the places a type parameter cannot travel — a completion record, a
/// ticket that outlived its request, a report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SendSemanticsKind {
    Idempotent,
    AtMostOnce,
}

impl SendSemanticsKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idempotent => "idempotent",
            Self::AtMostOnce => "at-most-once",
        }
    }
}

/// One outbound transfer.
///
/// The payload, the route the control plane decided, the ordering and visibility contract, the
/// deadline, and the idempotency key — which is *derived*, not supplied, so two spellings of one
/// logical transfer cannot get two keys.
///
/// A retry of an at-most-once send does not compile:
///
/// ```compile_fail
/// # use tenta_transport::transfer::{AtMostOnce, SendRequest};
/// fn retry(request: &SendRequest<AtMostOnce>) {
///     let _ = request.retry_attempt();
/// }
/// ```
#[derive(Clone, Debug)]
pub struct SendRequest<S: SendSemantics> {
    ticket: RouteTicket,
    contract: TransferContract,
    transfer: u64,
    payload: Vec<u8>,
    idempotency: IdempotencyKey,
    deadline_ms: u64,
    attempt: u32,
    semantics: PhantomData<S>,
}

impl<S: SendSemantics> SendRequest<S> {
    /// Builds the request. The payload is bounded here, before anything is framed.
    pub fn new(
        ticket: RouteTicket,
        contract: TransferContract,
        transfer: u64,
        payload: Vec<u8>,
        deadline_ms: u64,
    ) -> TransportResult<Self> {
        if transfer == 0 {
            return Err(TransportError::new(TransportErrorKind::ZeroIdentityField {
                field: "transfer",
            }));
        }
        if deadline_ms == 0 {
            return Err(TransportError::new(TransportErrorKind::TransferTimeout {
                deadline_ms: 0,
            }));
        }
        let idempotency = IdempotencyKey::derive(ticket.identity(), transfer, &payload);
        Ok(Self {
            ticket,
            contract,
            transfer,
            payload,
            idempotency,
            deadline_ms,
            attempt: 1,
            semantics: PhantomData,
        })
    }

    #[must_use]
    pub const fn ticket(&self) -> &RouteTicket {
        &self.ticket
    }

    #[must_use]
    pub const fn contract(&self) -> TransferContract {
        self.contract
    }

    #[must_use]
    pub const fn transfer(&self) -> u64 {
        self.transfer
    }

    #[must_use]
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    #[must_use]
    pub const fn idempotency(&self) -> IdempotencyKey {
        self.idempotency
    }

    #[must_use]
    pub const fn deadline_ms(&self) -> u64 {
        self.deadline_ms
    }

    #[must_use]
    pub const fn attempt(&self) -> u32 {
        self.attempt
    }

    #[must_use]
    pub const fn semantics(&self) -> SendSemanticsKind {
        S::KIND
    }

    /// How many frames this transfer occupies at the given block size.
    pub fn frame_count(&self, block_bytes: u64) -> TransportResult<u64> {
        frame_count_for(self.payload.len() as u64, block_bytes)
    }
}

impl SendRequest<Idempotent> {
    /// The next attempt at the same logical transfer.
    ///
    /// **Only exists on the idempotent request.** The same key, the same payload, a higher attempt
    /// number: the receiver's dedup collapses it, which is what makes the repetition safe.
    pub fn retry_attempt(&self) -> TransportResult<Self> {
        let attempt = self
            .attempt
            .checked_add(1)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
        Ok(Self {
            ticket: self.ticket,
            contract: self.contract,
            transfer: self.transfer,
            payload: self.payload.clone(),
            idempotency: self.idempotency,
            deadline_ms: self.deadline_ms,
            attempt,
            semantics: PhantomData,
        })
    }
}

/// A send whose semantics has been given up to cross a `dyn` boundary.
///
/// The distinction survives as data. [`PointToPointTransport::send`] takes one of these so the
/// trait stays object safe, and the retry path still refuses the at-most-once arm.
#[derive(Clone, Debug)]
pub enum OutboundSend {
    Idempotent(SendRequest<Idempotent>),
    AtMostOnce(SendRequest<AtMostOnce>),
}

impl OutboundSend {
    #[must_use]
    pub const fn semantics(&self) -> SendSemanticsKind {
        match self {
            Self::Idempotent(_) => SendSemanticsKind::Idempotent,
            Self::AtMostOnce(_) => SendSemanticsKind::AtMostOnce,
        }
    }

    #[must_use]
    pub const fn ticket(&self) -> &RouteTicket {
        match self {
            Self::Idempotent(request) => request.ticket(),
            Self::AtMostOnce(request) => request.ticket(),
        }
    }

    #[must_use]
    pub fn payload(&self) -> &[u8] {
        match self {
            Self::Idempotent(request) => request.payload(),
            Self::AtMostOnce(request) => request.payload(),
        }
    }

    #[must_use]
    pub const fn transfer(&self) -> u64 {
        match self {
            Self::Idempotent(request) => request.transfer(),
            Self::AtMostOnce(request) => request.transfer(),
        }
    }

    #[must_use]
    pub const fn idempotency(&self) -> IdempotencyKey {
        match self {
            Self::Idempotent(request) => request.idempotency(),
            Self::AtMostOnce(request) => request.idempotency(),
        }
    }

    #[must_use]
    pub const fn contract(&self) -> TransferContract {
        match self {
            Self::Idempotent(request) => request.contract(),
            Self::AtMostOnce(request) => request.contract(),
        }
    }

    #[must_use]
    pub const fn deadline_ms(&self) -> u64 {
        match self {
            Self::Idempotent(request) => request.deadline_ms(),
            Self::AtMostOnce(request) => request.deadline_ms(),
        }
    }
}

/// What the caller is waiting on.
///
/// Named `TransportTransferTicket` rather than `TransferTicket`, which
/// `tenta_memory::lease::TransferTicket` already holds for a memory-tier copy. Two different things
/// do not share a name, so the network one carries the layer in its.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransportTransferTicket {
    pub(crate) transfer: u64,
    pub(crate) identity: TransferIdentity,
    pub(crate) idempotency: IdempotencyKey,
    pub(crate) semantics: SendSemanticsKind,
    pub(crate) contract: TransferContract,
    pub(crate) fencing: FencingToken,
    pub(crate) frames: u64,
    pub(crate) bytes: u64,
}

impl TransportTransferTicket {
    #[must_use]
    pub const fn transfer(&self) -> u64 {
        self.transfer
    }

    #[must_use]
    pub const fn identity(&self) -> TransferIdentity {
        self.identity
    }

    #[must_use]
    pub const fn idempotency(&self) -> IdempotencyKey {
        self.idempotency
    }

    #[must_use]
    pub const fn semantics(&self) -> SendSemanticsKind {
        self.semantics
    }

    #[must_use]
    pub const fn contract(&self) -> TransferContract {
        self.contract
    }

    #[must_use]
    pub const fn fencing(&self) -> FencingToken {
        self.fencing
    }

    #[must_use]
    pub const fn frames(&self) -> u64 {
        self.frames
    }

    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Whether this transfer may be reissued.
    ///
    /// The type system already refused the illegal call at the `SendRequest` level. This is the
    /// same refusal for a ticket that has outlived its request — the value that crossed a queue, a
    /// journal or a process boundary and no longer carries its type parameter.
    pub fn permit_retry(&self) -> TransportResult<()> {
        match self.semantics {
            SendSemanticsKind::Idempotent => Ok(()),
            SendSemanticsKind::AtMostOnce => {
                Err(TransportError::new(TransportErrorKind::RetryNotIdempotent))
            }
        }
    }
}

/// Checks a block size against the frame limit. Zero and anything past the frame limit are
/// refusals: both would make `frame_count_for` answer something the framer cannot honour.
pub fn check_block_bytes(block_bytes: u64) -> TransportResult<u64> {
    if block_bytes == 0 || block_bytes > MAX_FRAME_PAYLOAD_BYTES {
        return Err(TransportError::new(TransportErrorKind::PayloadTooLarge {
            declared: block_bytes,
            limit: MAX_FRAME_PAYLOAD_BYTES,
        }));
    }
    Ok(block_bytes)
}

/// How many frames a payload of `bytes` occupies. Checked arithmetic, and at least one frame so an
/// empty payload is still a transfer that can be acknowledged.
pub fn frame_count_for(bytes: u64, block_bytes: u64) -> TransportResult<u64> {
    let per_frame = check_block_bytes(block_bytes)?;
    if bytes == 0 {
        return Ok(1);
    }
    let with_slack = bytes
        .checked_add(per_frame - 1)
        .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
    Ok(with_slack / per_frame)
}

/// The bounds a receiver puts on what it will hold for an unfinished transfer.
///
/// Every one of these is a number a hostile sender would otherwise choose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AssemblerLimits {
    /// The largest whole transfer that will ever be assembled.
    pub max_transfer_bytes: u64,
    /// How far ahead of the lowest missing frame a frame may arrive before the transfer is refused.
    /// Growing this on demand would be the unbounded queue again.
    pub reorder_window: usize,
    /// The most frames one transfer may declare. A sender that declares a billion frames is
    /// refused on the first one, not after a billion allocations.
    pub max_frames_per_transfer: u64,
    /// How many transfers may be part-assembled at once.
    pub max_concurrent_transfers: usize,
    /// How many completed transfers are remembered for duplicate suppression. Bounded, so the
    /// dedup table is not itself a way to exhaust the receiver.
    pub dedup_window: usize,
}

impl AssemblerLimits {
    /// A set of bounds with no zero in it. Every field is checked, because a zero window would make
    /// every frame a refusal and a zero dedup table would make every duplicate a delivery.
    pub fn new(
        max_transfer_bytes: u64,
        max_frames_per_transfer: u64,
        reorder_window: usize,
        max_concurrent_transfers: usize,
        dedup_window: usize,
    ) -> TransportResult<Self> {
        if max_transfer_bytes == 0 || max_frames_per_transfer == 0 {
            return Err(TransportError::new(TransportErrorKind::PayloadTooLarge {
                declared: 0,
                limit: max_transfer_bytes,
            }));
        }
        if reorder_window == 0 {
            return Err(TransportError::new(
                TransportErrorKind::ReorderWindowExceeded { window: 0, gap: 0 },
            ));
        }
        if max_concurrent_transfers == 0 || dedup_window == 0 {
            return Err(TransportError::new(TransportErrorKind::QueueFull {
                capacity: 0,
                occupancy: 0,
            }));
        }
        Ok(Self {
            max_transfer_bytes,
            max_frames_per_transfer,
            reorder_window,
            max_concurrent_transfers,
            dedup_window,
        })
    }
}

/// A payload that has passed every check.
///
/// **This type is the fail-closed boundary.** There is no public constructor and no way to obtain
/// the bytes except by holding one, so every refusal in [`TransferAssembler::accept`] happens on a
/// path where this value was never created. `TransferAssembler::exposed_payload_bytes` counts the
/// bytes that have ever been put inside one, and the fail-closed tests assert it does not move.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReceivedPayload {
    identity: TransferIdentity,
    transfer: u64,
    idempotency: IdempotencyKey,
    /// The control epoch every frame of this transfer declared. Carried out of the reassembler
    /// because the alternative — inventing one at the boundary — is what the receive path did.
    epoch: u64,
    /// The retry semantics every frame of this transfer declared.
    semantics: SendSemanticsKind,
    /// How many frames actually carried it, counted as they arrived.
    frames: u64,
    bytes: Vec<u8>,
}

impl ReceivedPayload {
    #[must_use]
    pub const fn identity(&self) -> TransferIdentity {
        self.identity
    }

    #[must_use]
    pub const fn transfer(&self) -> u64 {
        self.transfer
    }

    #[must_use]
    pub const fn idempotency(&self) -> IdempotencyKey {
        self.idempotency
    }

    /// The control epoch the frames of this transfer declared. Every frame of one transfer has to
    /// agree on it, or the transfer is refused.
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The retry semantics the **sender** declared for this transfer.
    #[must_use]
    pub const fn semantics(&self) -> SendSemanticsKind {
        self.semantics
    }

    /// How many frames carried it. Counted, not recomputed from a block size.
    #[must_use]
    pub const fn frames(&self) -> u64 {
        self.frames
    }

    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// What accepting one frame did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AcceptOutcome {
    /// The transfer is not complete yet.
    NeedMore { received: u64, total: u64 },
    /// This frame belongs to a transfer that was already delivered. It is dropped, and the caller
    /// is told so rather than being handed a second copy.
    Duplicate { idempotency: IdempotencyKey },
    /// The transfer is complete and verified.
    Complete(Box<ReceivedPayload>),
}

#[derive(Debug)]
struct PartialAssembly {
    identity: TransferIdentity,
    idempotency: IdempotencyKey,
    epoch: u64,
    semantics: SendSemanticsKind,
    total_frames: u64,
    frames: BTreeMap<u64, Vec<u8>>,
    bytes: u64,
}

/// Reassembles frames into transfers.
///
/// It is the receiving half of the contract the failure-injection tests exercise: frames may be
/// dropped, delayed, duplicated and reordered on the way in, and what comes out is either the exact
/// payload or a named refusal. Never a prefix, never a merge, never a second copy.
#[derive(Debug)]
pub struct TransferAssembler {
    expected: TransferIdentity,
    limits: AssemblerLimits,
    in_progress: BTreeMap<u64, PartialAssembly>,
    delivered_set: BTreeSet<IdempotencyKey>,
    delivered_order: VecDeque<IdempotencyKey>,
    exposed_payload_bytes: u64,
    deliveries: u64,
}

impl TransferAssembler {
    #[must_use]
    pub fn new(expected: TransferIdentity, limits: AssemblerLimits) -> Self {
        Self {
            expected,
            limits,
            in_progress: BTreeMap::new(),
            delivered_set: BTreeSet::new(),
            delivered_order: VecDeque::new(),
            exposed_payload_bytes: 0,
            deliveries: 0,
        }
    }

    /// How many payload bytes have ever been placed inside a [`ReceivedPayload`].
    ///
    /// The fail-closed proof reads this. It is incremented in exactly one place — where the payload
    /// is constructed — so "the caller saw no byte" is a number, not an argument.
    #[must_use]
    pub const fn exposed_payload_bytes(&self) -> u64 {
        self.exposed_payload_bytes
    }

    #[must_use]
    pub const fn deliveries(&self) -> u64 {
        self.deliveries
    }

    #[must_use]
    pub fn in_progress_count(&self) -> usize {
        self.in_progress.len()
    }

    /// Accepts one frame, or refuses it.
    ///
    /// The order of the checks is the contract. Identity first, then the block's own integrity,
    /// then the bounds, and only when the last frame lands and the whole payload verifies is a
    /// [`ReceivedPayload`] built. Nothing before that point can hand the caller a byte.
    pub fn accept(
        &mut self,
        header: &FrameHeader,
        payload: &[u8],
    ) -> TransportResult<AcceptOutcome> {
        // 1. Whose is it? Refused before the payload is looked at at all.
        if header.identity.tenant != self.expected.tenant {
            return Err(TransportError::new(TransportErrorKind::TenantMismatch));
        }
        if header.identity.security_context != self.expected.security_context {
            return Err(TransportError::new(
                TransportErrorKind::SecurityContextMismatch,
            ));
        }

        // 2. Is the block what its header says it is, and does it declare semantics this build
        //    knows? An undeclared retry permission is a refusal, never the permissive default.
        header.verify_payload(payload)?;
        let semantics = header.flags.semantics()?;

        // 3. Has this transfer already been delivered? At-least-once delivery means a duplicate is
        //    normal traffic, not an error — it is collapsed, and the caller is told.
        if self.delivered_set.contains(&header.idempotency) {
            return Ok(AcceptOutcome::Duplicate {
                idempotency: header.idempotency,
            });
        }

        // 4. Bounds, all of them, before anything is stored. The frame count is bounded first,
        //    because it is what the reassembly table is sized from.
        if header.total_frames > self.limits.max_frames_per_transfer {
            return Err(TransportError::new(
                TransportErrorKind::FrameSequenceOutOfRange {
                    sequence: header.sequence,
                    total: header.total_frames,
                },
            ));
        }
        // The product is computed with checked arithmetic even though the count is now bounded:
        // the bound is a policy number and this is the arithmetic property.
        header
            .total_frames
            .checked_mul(MAX_FRAME_PAYLOAD_BYTES)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
        if !self.in_progress.contains_key(&header.transfer)
            && self.in_progress.len() >= self.limits.max_concurrent_transfers
        {
            return Err(TransportError::new(TransportErrorKind::QueueFull {
                capacity: self.limits.max_concurrent_transfers,
                occupancy: self.in_progress.len(),
            }));
        }

        let limits = self.limits;
        let expected = self.expected;
        let assembly = self
            .in_progress
            .entry(header.transfer)
            .or_insert_with(|| PartialAssembly {
                identity: expected,
                idempotency: header.idempotency,
                epoch: header.epoch,
                semantics,
                total_frames: header.total_frames,
                frames: BTreeMap::new(),
                bytes: 0,
            });

        // A second frame of the same transfer that disagrees about the transfer's shape, key,
        // epoch or semantics is not a late frame; it is a different transfer wearing the same
        // number. The epoch and the semantics are in this test because they leave the reassembler
        // on the delivered payload, so "every frame agreed" is what makes them reportable at all.
        if assembly.total_frames != header.total_frames
            || assembly.idempotency != header.idempotency
            || assembly.epoch != header.epoch
            || assembly.semantics != semantics
        {
            return Err(TransportError::new(TransportErrorKind::PartialTransfer {
                expected: assembly.total_frames,
                received: header.total_frames,
            }));
        }

        // 5. How far out of order is it? Measured from the lowest frame still missing.
        let lowest_missing = (0..assembly.total_frames)
            .find(|sequence| !assembly.frames.contains_key(sequence))
            .unwrap_or(assembly.total_frames);
        let gap = header.sequence.saturating_sub(lowest_missing);
        if gap >= limits.reorder_window as u64 {
            return Err(TransportError::new(
                TransportErrorKind::ReorderWindowExceeded {
                    window: limits.reorder_window,
                    gap,
                },
            ));
        }

        // A duplicate of a frame already held: dropped, not appended.
        if assembly.frames.contains_key(&header.sequence) {
            return Ok(AcceptOutcome::NeedMore {
                received: assembly.frames.len() as u64,
                total: assembly.total_frames,
            });
        }

        assembly.bytes = assembly
            .bytes
            .checked_add(payload.len() as u64)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
        if assembly.bytes > limits.max_transfer_bytes {
            return Err(TransportError::new(TransportErrorKind::PayloadTooLarge {
                declared: assembly.bytes,
                limit: limits.max_transfer_bytes,
            }));
        }
        assembly.frames.insert(header.sequence, payload.to_vec());

        if (assembly.frames.len() as u64) < assembly.total_frames {
            return Ok(AcceptOutcome::NeedMore {
                received: assembly.frames.len() as u64,
                total: assembly.total_frames,
            });
        }

        // 6. Complete. Join in sequence order — the `BTreeMap` is what restores an order the
        //    network destroyed — and check the whole payload against the key the sender derived.
        let Some(assembly) = self.in_progress.remove(&header.transfer) else {
            return Err(TransportError::new(TransportErrorKind::PartialTransfer {
                expected: header.total_frames,
                received: 0,
            }));
        };
        let frames = assembly.frames.len() as u64;
        let mut bytes = Vec::with_capacity(assembly.bytes as usize);
        for (_, frame) in assembly.frames {
            bytes.extend_from_slice(&frame);
        }
        let recomputed = IdempotencyKey::derive(assembly.identity, header.transfer, &bytes);
        if recomputed != assembly.idempotency {
            return Err(TransportError::new(
                TransportErrorKind::PayloadChecksumMismatch,
            ));
        }

        self.remember_delivered(assembly.idempotency);
        self.exposed_payload_bytes = self
            .exposed_payload_bytes
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
        self.deliveries = self.deliveries.saturating_add(1);
        Ok(AcceptOutcome::Complete(Box::new(ReceivedPayload {
            identity: assembly.identity,
            transfer: header.transfer,
            idempotency: assembly.idempotency,
            epoch: assembly.epoch,
            semantics: assembly.semantics,
            frames,
            bytes,
        })))
    }

    /// Abandons a transfer that never completed and says how much of it arrived.
    ///
    /// The part that arrived is dropped, not returned. A caller that receives
    /// `PartialTransfer` has received nothing, which is the only answer that keeps
    /// "delivered" meaning what it says.
    pub fn abandon(&mut self, transfer: u64) -> TransportResult<()> {
        match self.in_progress.remove(&transfer) {
            Some(assembly) => Err(TransportError::new(TransportErrorKind::PartialTransfer {
                expected: assembly.total_frames,
                received: assembly.frames.len() as u64,
            })),
            None => Ok(()),
        }
    }

    /// Abandons every unfinished transfer, for a deadline that has passed.
    pub fn abandon_all(&mut self) -> Vec<(u64, TransportError)> {
        let transfers: Vec<u64> = self.in_progress.keys().copied().collect();
        let mut abandoned = Vec::new();
        for transfer in transfers {
            if let Err(error) = self.abandon(transfer) {
                abandoned.push((transfer, error));
            }
        }
        abandoned
    }

    /// Un-records a delivery.
    ///
    /// A completed payload that the caller could not hand on has not been delivered, and leaving
    /// its key in the dedup set would make every retransmission of it answer `Duplicate` for ever
    /// — the bytes would be unreachable. Returns whether the key was there.
    pub fn forget_delivered(&mut self, key: IdempotencyKey) -> bool {
        let removed = self.delivered_set.remove(&key);
        if removed {
            self.delivered_order.retain(|held| *held != key);
        }
        removed
    }

    fn remember_delivered(&mut self, key: IdempotencyKey) {
        if self.delivered_set.insert(key) {
            self.delivered_order.push_back(key);
        }
        while self.delivered_order.len() > self.limits.dedup_window {
            if let Some(oldest) = self.delivered_order.pop_front() {
                self.delivered_set.remove(&oldest);
            }
        }
    }
}

/// Splits a payload into the blocks that will carry it.
pub fn split_payload(payload: &[u8], block_bytes: u64) -> TransportResult<Vec<&[u8]>> {
    let per_frame = check_block_bytes(block_bytes)?;
    if payload.is_empty() {
        return Ok(vec![payload]);
    }
    let chunk = usize::try_from(per_frame)
        .map_err(|_| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
    Ok(payload.chunks(chunk).collect())
}

/// The checksum of one block, for a caller building frames by hand.
#[must_use]
pub fn block_checksum(block: &[u8]) -> BlockChecksum {
    BlockChecksum::of(block)
}
