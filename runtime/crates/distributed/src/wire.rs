// =============================================================================
// File: wire.rs
// Description: The bytes a handoff delta actually is, and the decoder that trusts none of them.
// Example: let delta = decode_delta(&bytes)?;
// =============================================================================

//! Step 6 of chapter 29 puts the final delta on the network, and everything in it is data somebody
//! else chose. So this module is written the way `tenta-transport`'s frame decoder is written:
//!
//! - every length and count is checked **before** anything is reserved, against a declared bound,
//!   so a hostile `u64::MAX` costs one comparison rather than an allocation;
//! - every arithmetic on an offset is checked;
//! - every identity goes through its own constructor, which refuses zero;
//! - an unknown tag, an unknown wire version and a trailing byte are refusals, never defaults;
//! - there is no `unwrap` on anything that came off the wire.
//!
//! The encoding is length-prefixed and typed, so two different sequences of values cannot produce
//! one byte string. It is a *codec* — it decodes — and is therefore not another canonical hashing
//! writer: the hashes a delta carries are taken by
//! [`tenta_request_runtime::canonical::CanonicalWriter`], the one this crate borrows, and are
//! re-derived by the receiver from the decoded values rather than trusted.

use crate::body::{HandoffImportBody, HandoffImportBodyDraft, MAX_BODY_REFERENCES};
use crate::claims::ImmutableHandoffClaims;
use crate::error::{HandoffError, HandoffErrorKind, HandoffResult};
use crate::head::CanonicalSourceHead;
use crate::identity::HandoffEpoch;
use crate::outbox::{MAX_PENDING_OUTBOX_RECORDS, PendingOutboxRecordRef, PendingUnackedOutbox};
use crate::versions::{
    MAX_STATE_SET_ENTRIES, STATE_KIND_CUSTOM_TAG, STATE_KIND_NAMED_TAG,
    StateRepresentationActivationEntry, StateRepresentationActivationSet, StateVersionSet,
    StateVersionSetEntry, read_state_kind,
};
use tenta_core_types::{
    ContentAddress, ContentHash, MemorySpaceId, RequestId, SchemaId, SecurityContextId,
    StateVersion, StepCommitAnchor, StepCommitId, StepDurabilityClass, StepId, TenantId,
    WriterEpoch,
};
use tenta_executor::identity::BackendIncarnationId;
use tenta_memory::RepresentationGeneration;
use tenta_request_runtime::{
    CanonicalResumeDescriptor, CommittedSafePoint, OutputAckCursor, OutputSequence,
    RecoveryRecordKind, StateRecoveryRecord, StatefulWorkloadKind, StepPositionAdvance,
};
use tenta_security::{PolicyVersion, SubjectId};
use tenta_state::{
    NumericalLineageRoot, SecurityScopeId, StateErrorContractId, StateId, StateKind,
    StateNumericalFingerprint,
};
use tenta_transport::plane::ControlEpoch;

/// The wire version this build writes and the only one it reads.
pub const HANDOFF_WIRE_VERSION: u32 = 1;

/// The longest text this decoder will read: a schema-domain name, a subject or a state-kind name.
pub const MAX_WIRE_TEXT_BYTES: u64 = 256;

/// The tags. One byte each, and an unknown one is a refusal.
mod tag {
    pub const U32: u8 = 0x11;
    pub const U64: u8 = 0x12;
    pub const TEXT: u8 = 0x13;
    pub const HASH: u8 = 0x14;
    pub const LIST: u8 = 0x15;
    pub const NONE: u8 = 0x16;
    pub const SOME: u8 = 0x17;
}

/// The writer half. Nothing here can fail: it only appends.
#[derive(Debug, Default)]
pub struct WireEncoder {
    bytes: Vec<u8>,
}

impl WireEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn u32(&mut self, value: u32) {
        self.bytes.push(tag::U32);
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    pub fn u64(&mut self, value: u64) {
        self.bytes.push(tag::U64);
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    pub fn text(&mut self, value: &str) {
        self.bytes.push(tag::TEXT);
        self.bytes
            .extend_from_slice(&(value.len() as u64).to_be_bytes());
        self.bytes.extend_from_slice(value.as_bytes());
    }

    pub fn hash(&mut self, value: &ContentHash) {
        self.bytes.push(tag::HASH);
        let name = value.domain().name();
        self.bytes
            .extend_from_slice(&(name.len() as u64).to_be_bytes());
        self.bytes.extend_from_slice(name.as_bytes());
        self.bytes
            .extend_from_slice(&value.domain().version().to_be_bytes());
        self.bytes.extend_from_slice(value.digest());
    }

    pub fn list(&mut self, count: usize) {
        self.bytes.push(tag::LIST);
        self.bytes.extend_from_slice(&(count as u64).to_be_bytes());
    }

    pub fn option_hash(&mut self, value: Option<&ContentHash>) {
        match value {
            None => self.bytes.push(tag::NONE),
            Some(hash) => {
                self.bytes.push(tag::SOME);
                self.hash(hash);
            }
        }
    }

    pub fn option_u64(&mut self, value: Option<u64>) {
        match value {
            None => self.bytes.push(tag::NONE),
            Some(raw) => {
                self.bytes.push(tag::SOME);
                self.u64(raw);
            }
        }
    }

    #[must_use]
    pub fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

/// The reader half. Every method validates before it takes.
#[derive(Debug)]
pub struct WireDecoder<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> WireDecoder<'a> {
    #[must_use]
    pub const fn over(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn take(&mut self, count: usize) -> HandoffResult<&'a [u8]> {
        let end = self
            .offset
            .checked_add(count)
            .ok_or_else(|| HandoffError::new(HandoffErrorKind::WireArithmeticOverflow))?;
        if end > self.bytes.len() {
            return Err(HandoffError::new(HandoffErrorKind::WireTruncated {
                needed: count,
                available: self.bytes.len().saturating_sub(self.offset),
            }));
        }
        let slice = self.bytes.get(self.offset..end).ok_or_else(|| {
            HandoffError::new(HandoffErrorKind::WireTruncated {
                needed: count,
                available: self.bytes.len().saturating_sub(self.offset),
            })
        })?;
        self.offset = end;
        Ok(slice)
    }

    fn expect(&mut self, expected: u8) -> HandoffResult<()> {
        let byte = *self.take(1)?.first().ok_or_else(|| {
            HandoffError::new(HandoffErrorKind::WireTruncated {
                needed: 1,
                available: 0,
            })
        })?;
        if byte != expected {
            return Err(HandoffError::new(HandoffErrorKind::WireUnknownTag {
                tag: byte,
            }));
        }
        Ok(())
    }

    fn raw_u64(&mut self) -> HandoffResult<u64> {
        let bytes = self.take(8)?;
        let mut array = [0_u8; 8];
        array.copy_from_slice(bytes);
        Ok(u64::from_be_bytes(array))
    }

    fn raw_u32(&mut self) -> HandoffResult<u32> {
        let bytes = self.take(4)?;
        let mut array = [0_u8; 4];
        array.copy_from_slice(bytes);
        Ok(u32::from_be_bytes(array))
    }

    pub fn u32(&mut self) -> HandoffResult<u32> {
        self.expect(tag::U32)?;
        self.raw_u32()
    }

    pub fn u64(&mut self) -> HandoffResult<u64> {
        self.expect(tag::U64)?;
        self.raw_u64()
    }

    pub fn text(&mut self) -> HandoffResult<String> {
        self.expect(tag::TEXT)?;
        let length = self.raw_u64()?;
        if length > MAX_WIRE_TEXT_BYTES {
            return Err(HandoffError::new(HandoffErrorKind::WireCountTooLarge {
                count: length,
                limit: MAX_WIRE_TEXT_BYTES,
            }));
        }
        let count = usize::try_from(length)
            .map_err(|_| HandoffError::new(HandoffErrorKind::WireArithmeticOverflow))?;
        let bytes = self.take(count)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|_| HandoffError::new(HandoffErrorKind::WireMalformedText))
    }

    pub fn hash(&mut self) -> HandoffResult<ContentHash> {
        self.expect(tag::HASH)?;
        let length = self.raw_u64()?;
        if length > MAX_WIRE_TEXT_BYTES {
            return Err(HandoffError::new(HandoffErrorKind::WireCountTooLarge {
                count: length,
                limit: MAX_WIRE_TEXT_BYTES,
            }));
        }
        let count = usize::try_from(length)
            .map_err(|_| HandoffError::new(HandoffErrorKind::WireArithmeticOverflow))?;
        let name_bytes = self.take(count)?.to_vec();
        let name = String::from_utf8(name_bytes)
            .map_err(|_| HandoffError::new(HandoffErrorKind::WireMalformedText))?;
        let version = self.raw_u32()?;
        let digest_bytes = self.take(32)?;
        let mut digest = [0_u8; 32];
        digest.copy_from_slice(digest_bytes);
        let schema = SchemaId::new(&name, version)?;
        Ok(ContentHash::new(schema, digest))
    }

    /// A declared count, checked against its bound **before** the caller reserves anything.
    pub fn list(&mut self, limit: u64) -> HandoffResult<usize> {
        self.expect(tag::LIST)?;
        let count = self.raw_u64()?;
        if count > limit {
            return Err(HandoffError::new(HandoffErrorKind::WireCountTooLarge {
                count,
                limit,
            }));
        }
        usize::try_from(count)
            .map_err(|_| HandoffError::new(HandoffErrorKind::WireArithmeticOverflow))
    }

    fn option(&mut self) -> HandoffResult<bool> {
        let byte = *self.take(1)?.first().ok_or_else(|| {
            HandoffError::new(HandoffErrorKind::WireTruncated {
                needed: 1,
                available: 0,
            })
        })?;
        match byte {
            tag::NONE => Ok(false),
            tag::SOME => Ok(true),
            other => Err(HandoffError::new(HandoffErrorKind::WireUnknownTag {
                tag: other,
            })),
        }
    }

    pub fn option_hash(&mut self) -> HandoffResult<Option<ContentHash>> {
        if self.option()? {
            Ok(Some(self.hash()?))
        } else {
            Ok(None)
        }
    }

    pub fn option_u64(&mut self) -> HandoffResult<Option<u64>> {
        if self.option()? {
            Ok(Some(self.u64()?))
        } else {
            Ok(None)
        }
    }

    /// Refuses a byte string that has more in it than the message declared.
    pub fn finish(self) -> HandoffResult<()> {
        let remaining = self.bytes.len().saturating_sub(self.offset);
        if remaining != 0 {
            return Err(HandoffError::new(HandoffErrorKind::WireTrailingBytes {
                remaining,
            }));
        }
        Ok(())
    }
}

/// Everything step 6 puts on the wire for exactly one reported [`StateVersionSet`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffDelta {
    pub request: RequestId,
    pub tenant: TenantId,
    pub security_context: SecurityContextId,
    pub handoff_epoch: HandoffEpoch,
    pub claims: ImmutableHandoffClaims,
    pub source_head: CanonicalSourceHead,
    pub safe_point: CommittedSafePoint,
    pub imported_resume_descriptor: ContentAddress<CanonicalResumeDescriptor>,
    pub state_versions: StateVersionSet,
    pub activations: StateRepresentationActivationSet,
    pub pending_outbox: PendingUnackedOutbox,
    pub state_representation_manifests: Vec<ContentHash>,
    pub state_numerical_fingerprint: StateNumericalFingerprint,
    pub durability: StepDurabilityClass,
    pub target_backend_incarnation: BackendIncarnationId,
}

/// Encodes a delta for the wire.
#[must_use]
pub fn encode_delta(delta: &HandoffDelta) -> Vec<u8> {
    let mut out = WireEncoder::new();
    out.u32(HANDOFF_WIRE_VERSION);
    out.u64(delta.request.get());
    out.u64(delta.tenant.get());
    out.u64(delta.security_context.get());
    out.u64(delta.handoff_epoch.get());
    encode_claims(&mut out, &delta.claims);
    encode_source_head(&mut out, &delta.source_head);
    encode_safe_point(&mut out, &delta.safe_point);
    out.hash(delta.imported_resume_descriptor.hash());
    encode_version_set(&mut out, &delta.state_versions);
    encode_activation_set(&mut out, &delta.activations);
    encode_pending_outbox(&mut out, &delta.pending_outbox);
    out.list(delta.state_representation_manifests.len());
    for manifest in &delta.state_representation_manifests {
        out.hash(manifest);
    }
    out.hash(delta.state_numerical_fingerprint.hash());
    out.u32(delta.durability.code());
    out.u64(delta.target_backend_incarnation.get());
    out.finish()
}

/// Decodes a delta, validating every field before it is used.
///
/// The scope set is not on the wire: the claims carry the *hash* of the scopes, which is what the
/// two admissions bind and what the operation store compares. A decoder that rebuilt a scope set
/// from bytes would be a decoder that could grant one.
pub fn decode_delta(bytes: &[u8]) -> HandoffResult<HandoffDelta> {
    let mut reader = WireDecoder::over(bytes);
    let version = reader.u32()?;
    if version != HANDOFF_WIRE_VERSION {
        return Err(HandoffError::new(HandoffErrorKind::WireUnknownVersion {
            version,
        }));
    }
    let request = RequestId::new(reader.u64()?)?;
    let tenant = TenantId::new(reader.u64()?)?;
    let security_context = SecurityContextId::new(reader.u64()?)?;
    let handoff_epoch = HandoffEpoch::at(ControlEpoch::from_raw(reader.u64()?));
    let claims = decode_claims(&mut reader)?;
    let source_head = decode_source_head(&mut reader)?;
    let safe_point = decode_safe_point(&mut reader)?;
    let imported_resume_descriptor = ContentAddress::in_domain(reader.hash()?)?;
    let state_versions = decode_version_set(&mut reader)?;
    let activations = decode_activation_set(&mut reader)?;
    let pending_outbox = decode_pending_outbox(&mut reader)?;
    let manifest_count = reader.list(MAX_BODY_REFERENCES)?;
    let mut state_representation_manifests = Vec::with_capacity(manifest_count);
    for _ in 0..manifest_count {
        state_representation_manifests.push(reader.hash()?);
    }
    let state_numerical_fingerprint = StateNumericalFingerprint::from_hash(reader.hash()?);
    let durability_code = reader.u32()?;
    let durability = StepDurabilityClass::from_code(durability_code).ok_or_else(|| {
        HandoffError::new(HandoffErrorKind::WireUnknownVersion {
            version: durability_code,
        })
    })?;
    let target_backend_incarnation = BackendIncarnationId::new(reader.u64()?)?;
    reader.finish()?;
    Ok(HandoffDelta {
        request,
        tenant,
        security_context,
        handoff_epoch,
        claims,
        source_head,
        safe_point,
        imported_resume_descriptor,
        state_versions,
        activations,
        pending_outbox,
        state_representation_manifests,
        state_numerical_fingerprint,
        durability,
        target_backend_incarnation,
    })
}

fn encode_claims(out: &mut WireEncoder, claims: &ImmutableHandoffClaims) {
    out.u64(claims.request().get());
    out.u64(claims.tenant().get());
    out.u64(claims.security_context().get());
    out.text(claims.subject().as_str());
    out.u64(claims.security_scope().get());
    out.hash(claims.scopes_hash());
    out.u64(claims.policy_version().get());
}

/// Rebuilds claims from the wire.
///
/// The scope **hash** is carried through verbatim through
/// [`ImmutableHandoffClaims::from_wire`]; no scope set is reconstructed and nothing is re-sealed
/// here. That is deliberate — this decoder must not be able to mint a scope, so it never sees one.
/// What binds the digest is the pair of admissions: both carry it into the
/// [`tenta_security::OperationIntent`], and the operation store compares it there. A caller holding
/// a local scope set re-seals with [`ImmutableHandoffClaims::seal`] and compares.
fn decode_claims(reader: &mut WireDecoder<'_>) -> HandoffResult<ImmutableHandoffClaims> {
    let request = RequestId::new(reader.u64()?)?;
    let tenant = TenantId::new(reader.u64()?)?;
    let security_context = SecurityContextId::new(reader.u64()?)?;
    let subject = SubjectId::new(&reader.text()?)?;
    let security_scope = SecurityScopeId::new(reader.u64()?)?;
    let scopes_hash = reader.hash()?;
    let policy_version = PolicyVersion::new(reader.u64()?);
    Ok(ImmutableHandoffClaims::from_wire(
        request,
        tenant,
        security_context,
        subject,
        security_scope,
        scopes_hash,
        policy_version,
    ))
}

fn encode_source_head(out: &mut WireEncoder, head: &CanonicalSourceHead) {
    out.u64(head.request().get());
    encode_anchor(out, head.anchor());
    out.hash(head.commit_hash());
    out.hash(head.safe_point_hash());
    out.hash(head.resume_descriptor().hash());
    out.hash(head.state_publications_hash());
    out.option_hash(head.outbox_head_hash());
    out.hash(head.canonical_hash());
}

fn decode_source_head(reader: &mut WireDecoder<'_>) -> HandoffResult<CanonicalSourceHead> {
    let request = RequestId::new(reader.u64()?)?;
    let anchor = decode_anchor(reader)?;
    let commit_hash = reader.hash()?;
    let safe_point_hash = reader.hash()?;
    let resume_descriptor = ContentAddress::in_domain(reader.hash()?)?;
    let state_publications_hash = reader.hash()?;
    let outbox_head_hash = reader.option_hash()?;
    let claimed = reader.hash()?;
    let head = CanonicalSourceHead::seal(
        request,
        anchor,
        commit_hash,
        safe_point_hash,
        resume_descriptor,
        state_publications_hash,
        outbox_head_hash,
    )?;
    if head.canonical_hash() != &claimed {
        return Err(HandoffError::new(HandoffErrorKind::SourceHeadHashMismatch));
    }
    Ok(head)
}

fn encode_safe_point(out: &mut WireEncoder, point: &CommittedSafePoint) {
    out.u64(point.request().get());
    out.u64(point.step().get());
    out.u32(point.workload().code());
    out.list(point.logical_state_versions().len());
    for (state, version) in point.logical_state_versions() {
        out.u64(state.get());
        out.u64(version.get());
    }
    out.list(point.numerical_lineages().len());
    for (state, lineage) in point.numerical_lineages() {
        out.u64(state.get());
        out.hash(lineage.hash());
    }
    out.hash(point.state_fingerprint().hash());
    out.u32(point.position_advance().code());
    out.hash(point.resume_descriptor().hash());
}

fn decode_safe_point(reader: &mut WireDecoder<'_>) -> HandoffResult<CommittedSafePoint> {
    let request = RequestId::new(reader.u64()?)?;
    let step = StepId::new(reader.u64()?)?;
    let workload_code = reader.u32()?;
    let workload = StatefulWorkloadKind::from_code(workload_code).ok_or_else(|| {
        HandoffError::new(HandoffErrorKind::WireUnknownVersion {
            version: workload_code,
        })
    })?;
    let version_count = reader.list(MAX_STATE_SET_ENTRIES)?;
    let mut logical = Vec::with_capacity(version_count);
    for _ in 0..version_count {
        let state = StateId::new(reader.u64()?)?;
        logical.push((state, StateVersion::from_raw(reader.u64()?)));
    }
    let lineage_count = reader.list(MAX_STATE_SET_ENTRIES)?;
    let mut lineages = Vec::with_capacity(lineage_count);
    for _ in 0..lineage_count {
        let state = StateId::new(reader.u64()?)?;
        lineages.push((state, NumericalLineageRoot::from_hash(reader.hash()?)));
    }
    let fingerprint = StateNumericalFingerprint::from_hash(reader.hash()?);
    let advance_code = reader.u32()?;
    let advance = StepPositionAdvance::from_code(advance_code).ok_or_else(|| {
        HandoffError::new(HandoffErrorKind::WireUnknownVersion {
            version: advance_code,
        })
    })?;
    let descriptor = ContentAddress::in_domain(reader.hash()?)?;
    Ok(CommittedSafePoint::new(
        request,
        step,
        workload,
        logical,
        lineages,
        fingerprint,
        advance,
        descriptor,
    )?)
}

fn encode_version_set(out: &mut WireEncoder, set: &StateVersionSet) {
    out.list(set.entries().len());
    for entry in set.entries() {
        out.u64(entry.state().get());
        out.u64(entry.version().get());
        out.u64(entry.writer_epoch().get());
        out.hash(entry.state_hash());
        out.hash(entry.numerical_lineage_root().hash());
        out.u64(entry.error_contract().get());
        out.hash(entry.encoding_map_root());
    }
    out.hash(set.canonical_hash());
}

fn decode_version_set(reader: &mut WireDecoder<'_>) -> HandoffResult<StateVersionSet> {
    let count = reader.list(MAX_STATE_SET_ENTRIES)?;
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        let state = StateId::new(reader.u64()?)?;
        let version = StateVersion::from_raw(reader.u64()?);
        let writer_epoch = WriterEpoch::from_raw(reader.u64()?);
        let state_hash = reader.hash()?;
        let lineage = NumericalLineageRoot::from_hash(reader.hash()?);
        let error_contract = StateErrorContractId::new(reader.u64()?)?;
        let encoding_map_root = reader.hash()?;
        entries.push(StateVersionSetEntry::new(
            state,
            version,
            writer_epoch,
            state_hash,
            lineage,
            error_contract,
            encoding_map_root,
        ));
    }
    let claimed = reader.hash()?;
    StateVersionSet::from_wire(entries, claimed)
}

fn encode_activation_set(out: &mut WireEncoder, set: &StateRepresentationActivationSet) {
    out.list(set.entries().len());
    for entry in set.entries() {
        out.u64(entry.state().get());
        out.u64(entry.placement().get());
        match entry.state_kind() {
            StateKind::Custom(id) => {
                out.text(STATE_KIND_CUSTOM_TAG);
                out.u64(id.get());
                out.text(StateKind::Custom(id).as_str());
            }
            other => {
                out.text(STATE_KIND_NAMED_TAG);
                out.u64(0);
                out.text(other.as_str());
            }
        }
        out.u64(entry.representation_generation().get());
        out.hash(entry.block_replica_set_root());
        out.hash(entry.representation_manifest_hash());
    }
    out.hash(set.canonical_root());
}

fn decode_activation_set(
    reader: &mut WireDecoder<'_>,
) -> HandoffResult<StateRepresentationActivationSet> {
    let count = reader.list(MAX_STATE_SET_ENTRIES)?;
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        let state = StateId::new(reader.u64()?)?;
        let placement = MemorySpaceId::new(reader.u64()?)?;
        let tag = reader.text()?;
        let custom = reader.u64()?;
        let name = reader.text()?;
        let kind = read_state_kind(&tag, &name, custom)?;
        let generation = RepresentationGeneration::from_raw(reader.u64()?);
        let replica_root = reader.hash()?;
        let manifest_hash = reader.hash()?;
        entries.push(StateRepresentationActivationEntry::new(
            state,
            placement,
            kind,
            generation,
            replica_root,
            manifest_hash,
        ));
    }
    let claimed = reader.hash()?;
    StateRepresentationActivationSet::from_wire(entries, claimed)
}

fn encode_pending_outbox(out: &mut WireEncoder, outbox: &PendingUnackedOutbox) {
    out.option_u64(outbox.acknowledged().sequence().map(OutputSequence::get));
    out.list(outbox.records().len());
    for reference in outbox.records() {
        out.u64(reference.first_sequence().get());
        out.u64(reference.last_sequence().get());
        out.hash(reference.record().hash());
        out.hash(reference.checksum());
    }
    out.hash(outbox.payload_set_hash());
}

fn decode_pending_outbox(reader: &mut WireDecoder<'_>) -> HandoffResult<PendingUnackedOutbox> {
    let acknowledged = match reader.option_u64()? {
        None => OutputAckCursor::BeforeFirst,
        Some(raw) => OutputAckCursor::AcknowledgedThrough(OutputSequence::new(raw)?),
    };
    let count = reader.list(MAX_PENDING_OUTBOX_RECORDS)?;
    let mut records = Vec::with_capacity(count);
    for _ in 0..count {
        let first = OutputSequence::new(reader.u64()?)?;
        let last = OutputSequence::new(reader.u64()?)?;
        let address = ContentAddress::in_domain(reader.hash()?)?;
        let checksum = reader.hash()?;
        records.push(PendingOutboxRecordRef::from_wire(
            first, last, address, checksum,
        ));
    }
    let claimed = reader.hash()?;
    let sealed = PendingUnackedOutbox::seal(acknowledged, records)?;
    if sealed.payload_set_hash() != &claimed {
        return Err(HandoffError::new(
            HandoffErrorKind::PendingOutboxPayloadSetMismatch,
        ));
    }
    Ok(sealed)
}

// ---------------------------------------------------------------------------
// The records the durable media hold.
//
// The same codec, because the same rule applies: a record read back off a medium after a crash is
// no more trusted than one that arrived from a peer. Both go through the bounded decoder.
// ---------------------------------------------------------------------------

use crate::body::HandoffDurabilityProof;
use crate::body::QuorumCertificate;
use crate::head::ImportedStepHead;
use crate::identity::{
    DurabilityDomainId, DurableStoreId, HandoffDurabilityProofId, HandoffImportCommitId,
};
use crate::ownership::DistributedOwnerRecord;
use tenta_transport::plane::TransportNodeId;

/// The imported head, together with the facts about it a reopened store has to know.
///
/// Chapter 29 makes the installation of the head the commit point, and `TF-P02-016` was punished
/// for the opposite shape: a durable index carrying facts about the head, written **before** the
/// commit point and never after it, so a reopened store read a head whose accounting was missing.
/// The three members below are exactly that accounting — the token identity the import spent and
/// the payload names the install adopted — and they are installed atomically with the head rather
/// than kept in a map that dies with the process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedHeadRecord {
    /// The head itself.
    pub head: ImportedStepHead,
    /// The `StateImport` token identity this import spent, so a retry can read its intent without
    /// having been the process that wrote it.
    pub admission: u64,
    /// The payloads this install adopted. A reopened store rebuilds its committed reference counts
    /// from these, which is what stops the collector freeing a live owner's bytes.
    pub committed_payloads: Vec<ContentHash>,
}

/// Encodes an imported head record for the medium.
pub fn encode_imported_head_record(record: &ImportedHeadRecord) -> Vec<u8> {
    let mut out = encode_imported_head_fields(&record.head);
    let mut tail = WireEncoder::new();
    tail.u64(record.admission);
    tail.list(record.committed_payloads.len());
    for payload in &record.committed_payloads {
        tail.hash(payload);
    }
    out.extend_from_slice(&tail.finish());
    out
}

/// Decodes an imported head record off the medium, validating every field.
pub fn decode_imported_head_record(bytes: &[u8]) -> HandoffResult<ImportedHeadRecord> {
    let mut reader = WireDecoder::over(bytes);
    let head = decode_imported_head_fields(&mut reader)?;
    let admission = reader.u64()?;
    let count = reader.list(MAX_COMMITTED_PAYLOADS)?;
    let mut committed_payloads = Vec::with_capacity(count);
    for _ in 0..count {
        committed_payloads.push(reader.hash()?);
    }
    reader.finish()?;
    Ok(ImportedHeadRecord {
        head,
        admission,
        committed_payloads,
    })
}

/// The largest committed payload list a head record may declare.
///
/// The transitive payload set of one body plus the body blob itself. Its own name and its own
/// value: [`MAX_BODY_REFERENCES`] bounds one *kind* of reference inside a body, and this bounds the
/// whole adopted set, which is larger by construction.
pub const MAX_COMMITTED_PAYLOADS: u64 = 65_536;

fn encode_imported_head_fields(head: &ImportedStepHead) -> Vec<u8> {
    let mut out = WireEncoder::new();
    out.u32(HANDOFF_WIRE_VERSION);
    out.u64(head.import_commit().get());
    out.hash(head.source_head().hash());
    encode_anchor(&mut out, head.anchor());
    encode_safe_point(&mut out, head.safe_point());
    out.hash(head.resume_descriptor().hash());
    encode_version_set(&mut out, head.state_versions());
    encode_activation_set(&mut out, head.target_representation_activations());
    out.hash(head.pending_outbox().hash());
    out.hash(head.body_hash());
    out.u64(head.durability_proof().get());
    out.finish()
}

fn decode_imported_head_fields(reader: &mut WireDecoder<'_>) -> HandoffResult<ImportedStepHead> {
    let version = reader.u32()?;
    if version != HANDOFF_WIRE_VERSION {
        return Err(HandoffError::new(HandoffErrorKind::WireUnknownVersion {
            version,
        }));
    }
    let import_commit = HandoffImportCommitId::new(reader.u64()?)?;
    let source_head = ContentAddress::in_domain(reader.hash()?)?;
    let anchor = decode_anchor(reader)?;
    let safe_point = decode_safe_point(reader)?;
    let resume_descriptor = ContentAddress::in_domain(reader.hash()?)?;
    let state_versions = decode_version_set(reader)?;
    let activations = decode_activation_set(reader)?;
    let pending_outbox = ContentAddress::in_domain(reader.hash()?)?;
    let body_hash = reader.hash()?;
    let durability_proof = HandoffDurabilityProofId::new(reader.u64()?)?;
    Ok(ImportedStepHead::new(
        import_commit,
        source_head,
        anchor,
        safe_point,
        resume_descriptor,
        state_versions,
        activations,
        pending_outbox,
        body_hash,
        durability_proof,
    ))
}

/// A durability proof together with the payload set it attests.
///
/// A proof carries only the **root** of its payload set, and the collector needs the members: the
/// rule it enforces is "no single blob may be removed from a payload set an active proof attests",
/// which cannot be answered from a root. Keeping the members in the proof's own durable record is
/// what lets a reopened store answer it — and the members are bound to the proof, because
/// [`decode_proof_record`] re-derives the root from them and refuses a set that is not the one the
/// proof attests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DurabilityProofRecord {
    pub proof: HandoffDurabilityProof,
    pub payload_set: Vec<ContentHash>,
}

/// Encodes a durability proof and its payload set for the medium.
pub fn encode_proof_record(record: &DurabilityProofRecord) -> Vec<u8> {
    let mut out = encode_proof_fields(&record.proof);
    let mut tail = WireEncoder::new();
    tail.list(record.payload_set.len());
    for member in &record.payload_set {
        tail.hash(member);
    }
    out.extend_from_slice(&tail.finish());
    out
}

/// Decodes a durability proof record off the medium.
///
/// The payload set root is **re-derived from the members** and compared against the one the proof
/// carries. A record whose members are not the set the proof attests is refused rather than
/// believed, so a tampered member list cannot widen what the collector thinks is protected — nor
/// narrow it.
pub fn decode_proof_record(bytes: &[u8]) -> HandoffResult<DurabilityProofRecord> {
    let mut reader = WireDecoder::over(bytes);
    let proof = decode_proof_fields(&mut reader)?;
    let count = reader.list(MAX_COMMITTED_PAYLOADS)?;
    let mut payload_set = Vec::with_capacity(count);
    for _ in 0..count {
        payload_set.push(reader.hash()?);
    }
    reader.finish()?;
    let root = crate::body::merkle_set_root("handoff-payload-set", &payload_set)?;
    if &root != proof.payload_set_hash() {
        return Err(HandoffError::new(HandoffErrorKind::ProofPayloadSetMismatch));
    }
    Ok(DurabilityProofRecord { proof, payload_set })
}

fn encode_proof_fields(proof: &HandoffDurabilityProof) -> Vec<u8> {
    let mut out = WireEncoder::new();
    out.u32(HANDOFF_WIRE_VERSION);
    out.u64(proof.id().get());
    out.hash(proof.body_hash());
    out.u32(proof.durability().code());
    out.u64(proof.store().get());
    out.u64(proof.durability_domain().get());
    out.hash(proof.payload_set_hash());
    match proof.quorum() {
        None => out.option_u64(None),
        Some(quorum) => {
            out.option_u64(Some(quorum.acknowledged()));
            out.u64(quorum.required());
            out.hash(quorum.members_root());
        }
    }
    out.finish()
}

/// Decodes the proof's own fields. The payload set follows, in [`decode_proof_record`].
fn decode_proof_fields(reader: &mut WireDecoder<'_>) -> HandoffResult<HandoffDurabilityProof> {
    let version = reader.u32()?;
    if version != HANDOFF_WIRE_VERSION {
        return Err(HandoffError::new(HandoffErrorKind::WireUnknownVersion {
            version,
        }));
    }
    let id = HandoffDurabilityProofId::new(reader.u64()?)?;
    let body_hash = reader.hash()?;
    let durability_code = reader.u32()?;
    let durability = StepDurabilityClass::from_code(durability_code).ok_or_else(|| {
        HandoffError::new(HandoffErrorKind::WireUnknownVersion {
            version: durability_code,
        })
    })?;
    let store = DurableStoreId::new(reader.u64()?)?;
    let durability_domain = DurabilityDomainId::new(reader.u64()?)?;
    let payload_set_hash = reader.hash()?;
    let quorum = match reader.option_u64()? {
        None => None,
        Some(acknowledged) => {
            let required = reader.u64()?;
            let members_root = reader.hash()?;
            Some(QuorumCertificate::reached(
                acknowledged,
                required,
                members_root,
            )?)
        }
    };
    HandoffDurabilityProof::restored(
        id,
        body_hash,
        durability,
        store,
        durability_domain,
        payload_set_hash,
        quorum,
    )
}

/// Encodes an owner record for the medium.
pub fn encode_owner_record(record: &DistributedOwnerRecord) -> HandoffResult<Vec<u8>> {
    let mut out = WireEncoder::new();
    out.u32(HANDOFF_WIRE_VERSION);
    out.u64(record.request().get());
    out.u64(record.tenant().get());
    out.u64(record.security_context().get());
    out.hash(record.security_claims().hash());
    out.u64(record.owner().get());
    out.u64(record.handoff_epoch().get());
    encode_version_set(&mut out, record.state_versions());
    encode_activation_set(&mut out, record.target_representation_activations());
    out.hash(record.state_numerical_fingerprint().hash());
    out.u64(record.import_commit().get());
    out.hash(record.import_body_hash());
    out.u64(record.durability_proof().get());
    out.u64(record.target_backend_incarnation().get());
    out.hash(&record.canonical_hash()?);
    Ok(out.finish())
}

/// Decodes an owner record off the medium, refusing one whose own canonical hash does not check.
pub fn decode_owner_record(bytes: &[u8]) -> HandoffResult<DistributedOwnerRecord> {
    let mut reader = WireDecoder::over(bytes);
    let version = reader.u32()?;
    if version != HANDOFF_WIRE_VERSION {
        return Err(HandoffError::new(HandoffErrorKind::WireUnknownVersion {
            version,
        }));
    }
    let request = RequestId::new(reader.u64()?)?;
    let tenant = TenantId::new(reader.u64()?)?;
    let security_context = SecurityContextId::new(reader.u64()?)?;
    let security_claims = ContentAddress::in_domain(reader.hash()?)?;
    let owner = TransportNodeId::new(reader.u64()?)?;
    let handoff_epoch = HandoffEpoch::at(ControlEpoch::from_raw(reader.u64()?));
    let state_versions = decode_version_set(&mut reader)?;
    let activations = decode_activation_set(&mut reader)?;
    let fingerprint = StateNumericalFingerprint::from_hash(reader.hash()?);
    let import_commit = HandoffImportCommitId::new(reader.u64()?)?;
    let import_body_hash = reader.hash()?;
    let durability_proof = HandoffDurabilityProofId::new(reader.u64()?)?;
    let target_backend_incarnation = BackendIncarnationId::new(reader.u64()?)?;
    let claimed = reader.hash()?;
    reader.finish()?;
    let record = DistributedOwnerRecord::new(
        request,
        tenant,
        security_context,
        security_claims,
        owner,
        handoff_epoch,
        state_versions,
        activations,
        fingerprint,
        import_commit,
        import_body_hash,
        durability_proof,
        target_backend_incarnation,
    );
    if record.canonical_hash()? != claimed {
        // Not a difference in the import body hash: the whole record failed its own canonical
        // hash, which is a corrupt record and is reported as one.
        return Err(HandoffError::new(HandoffErrorKind::RecordCorrupt {
            name: crate::ownership::owner_record_name(request),
        }));
    }
    Ok(record)
}

/// Encodes an import body for the medium.
///
/// The blob a target writes under the body's content address is the body's **own** bytes. It used
/// to be whatever buffer the caller handed in, under a name derived from a different object, with
/// nothing between the two and nothing reading it back — so a reopened store held a name whose
/// bytes were not the thing the name addresses. The argument is gone; the encoding happens here.
pub fn encode_body(body: &HandoffImportBody) -> Vec<u8> {
    let mut out = WireEncoder::new();
    out.u32(HANDOFF_WIRE_VERSION);
    out.u64(body.request().get());
    out.u64(body.tenant().get());
    out.u64(body.security_context().get());
    out.hash(body.security_claims().hash());
    out.u64(body.handoff_epoch().get());
    out.hash(body.source_head().hash());
    encode_safe_point(&mut out, body.imported_safe_point());
    out.hash(body.imported_resume_descriptor().hash());
    encode_version_set(&mut out, body.imported_state_versions());
    out.list(body.state_representation_manifests().len());
    for manifest in body.state_representation_manifests() {
        out.hash(manifest);
    }
    encode_activation_set(&mut out, body.target_representation_activations());
    out.hash(body.state_numerical_fingerprint().hash());
    out.u32(body.durability().code());
    out.list(body.recovery_payloads().len());
    for record in body.recovery_payloads() {
        encode_recovery_record(&mut out, record);
    }
    out.hash(body.pending_outbox().hash());
    out.u64(body.target_backend_incarnation().get());
    out.finish()
}

/// Decodes an import body off the medium, re-sealing it so the derived roots are this build's.
///
/// The caller compares the decoded body's own address against the name it read the bytes under;
/// [`crate::import::HandoffImportStore::read_body`] is that caller and refuses a mismatch.
pub fn decode_body(bytes: &[u8]) -> HandoffResult<HandoffImportBody> {
    let mut reader = WireDecoder::over(bytes);
    let version = reader.u32()?;
    if version != HANDOFF_WIRE_VERSION {
        return Err(HandoffError::new(HandoffErrorKind::WireUnknownVersion {
            version,
        }));
    }
    let request = RequestId::new(reader.u64()?)?;
    let tenant = TenantId::new(reader.u64()?)?;
    let security_context = SecurityContextId::new(reader.u64()?)?;
    let security_claims = ContentAddress::in_domain(reader.hash()?)?;
    let handoff_epoch = HandoffEpoch::at(ControlEpoch::from_raw(reader.u64()?));
    let source_head = ContentAddress::in_domain(reader.hash()?)?;
    let imported_safe_point = decode_safe_point(&mut reader)?;
    let imported_resume_descriptor = ContentAddress::in_domain(reader.hash()?)?;
    let imported_state_versions = decode_version_set(&mut reader)?;
    let manifest_count = reader.list(MAX_BODY_REFERENCES)?;
    let mut state_representation_manifests = Vec::with_capacity(manifest_count);
    for _ in 0..manifest_count {
        state_representation_manifests.push(reader.hash()?);
    }
    let target_representation_activations = decode_activation_set(&mut reader)?;
    let state_numerical_fingerprint = StateNumericalFingerprint::from_hash(reader.hash()?);
    let durability_code = reader.u32()?;
    let durability = StepDurabilityClass::from_code(durability_code).ok_or_else(|| {
        HandoffError::new(HandoffErrorKind::WireUnknownVersion {
            version: durability_code,
        })
    })?;
    let recovery_count = reader.list(MAX_BODY_REFERENCES)?;
    let mut recovery_payloads = Vec::with_capacity(recovery_count);
    for _ in 0..recovery_count {
        recovery_payloads.push(decode_recovery_record(&mut reader)?);
    }
    let pending_outbox = ContentAddress::in_domain(reader.hash()?)?;
    let target_backend_incarnation = BackendIncarnationId::new(reader.u64()?)?;
    reader.finish()?;
    HandoffImportBody::seal(HandoffImportBodyDraft {
        request,
        tenant,
        security_context,
        security_claims,
        handoff_epoch,
        source_head,
        imported_safe_point,
        imported_resume_descriptor,
        imported_state_versions,
        state_representation_manifests,
        target_representation_activations,
        state_numerical_fingerprint,
        durability,
        recovery_payloads,
        pending_outbox,
        target_backend_incarnation,
    })
}

fn encode_recovery_record(out: &mut WireEncoder, record: &StateRecoveryRecord) {
    match record {
        StateRecoveryRecord::DurableCheckpoint {
            state,
            checkpoint,
            manifest,
        } => {
            out.u32(RecoveryRecordKind::DurableCheckpoint.code());
            out.u64(state.get());
            out.hash(checkpoint);
            out.hash(manifest);
        }
        StateRecoveryRecord::DurableDelta {
            state,
            delta,
            base,
            result,
        } => {
            out.u32(RecoveryRecordKind::DurableDelta.code());
            out.u64(state.get());
            out.hash(delta);
            out.hash(base);
            out.hash(result);
        }
        StateRecoveryRecord::DeterministicReplay { state, descriptor } => {
            out.u32(RecoveryRecordKind::DeterministicReplay.code());
            out.u64(state.get());
            out.hash(descriptor.hash());
        }
        // `StateRecoveryRecord` is another crate's and is `non_exhaustive`. A record this build
        // cannot name is a record it must not persist under a hash that claims to cover it.
        _ => out.u32(u32::MAX),
    }
}

fn decode_recovery_record(reader: &mut WireDecoder<'_>) -> HandoffResult<StateRecoveryRecord> {
    let code = reader.u32()?;
    let kind = RecoveryRecordKind::from_code(code)
        .ok_or_else(|| HandoffError::new(HandoffErrorKind::UnknownRecoveryRecordKind))?;
    let state = StateId::new(reader.u64()?)?;
    match kind {
        RecoveryRecordKind::DurableCheckpoint => Ok(StateRecoveryRecord::DurableCheckpoint {
            state,
            checkpoint: reader.hash()?,
            manifest: reader.hash()?,
        }),
        RecoveryRecordKind::DurableDelta => Ok(StateRecoveryRecord::DurableDelta {
            state,
            delta: reader.hash()?,
            base: reader.hash()?,
            result: reader.hash()?,
        }),
        RecoveryRecordKind::DeterministicReplay => Ok(StateRecoveryRecord::DeterministicReplay {
            state,
            descriptor: ContentAddress::in_domain(reader.hash()?)?,
        }),
        // `RecoveryRecordKind` is another crate's and is `non_exhaustive`. A kind this build cannot
        // name is a refusal, never a default.
        _ => Err(HandoffError::new(
            HandoffErrorKind::UnknownRecoveryRecordKind,
        )),
    }
}

fn encode_anchor(out: &mut WireEncoder, anchor: &StepCommitAnchor) {
    match anchor {
        StepCommitAnchor::Genesis {
            request,
            genesis_hash,
        } => {
            out.text("genesis");
            out.u64(request.get());
            out.hash(genesis_hash);
        }
        StepCommitAnchor::Previous {
            commit,
            commit_hash,
        } => {
            out.text("previous");
            out.u64(commit.get());
            out.hash(commit_hash);
        }
    }
}

fn decode_anchor(reader: &mut WireDecoder<'_>) -> HandoffResult<StepCommitAnchor> {
    let variant = reader.text()?;
    match variant.as_str() {
        "genesis" => Ok(StepCommitAnchor::Genesis {
            request: RequestId::new(reader.u64()?)?,
            genesis_hash: reader.hash()?,
        }),
        "previous" => Ok(StepCommitAnchor::Previous {
            commit: StepCommitId::new(reader.u64()?)?,
            commit_hash: reader.hash()?,
        }),
        _ => Err(HandoffError::new(HandoffErrorKind::WireMalformedText)),
    }
}
