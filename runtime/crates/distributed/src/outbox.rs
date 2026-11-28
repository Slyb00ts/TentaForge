// =============================================================================
// File: outbox.rs
// Description: Everything the client has not acknowledged, as one canonical contiguous range.
// Example: let pending = PendingUnackedOutbox::seal(cursor, refs)?;
// =============================================================================

//! Chapter 29: the pending outbox is the **full** range from the first unacknowledged sequence to
//! the end of the committed outbox. Every one of those words is a refusal here.
//!
//! - **Full.** For an empty range both ends are `None` and there are no records. Otherwise
//!   `first_unacked` is exactly the sequence after the [`OutputAckCursor`] — not "at least", not
//!   "wherever the first record happens to start".
//! - **Contiguous and without duplicates.** A gap and an overlap are both refused, naming the
//!   sequence, because a client deduplicating on `(RequestId, OutputSequence)` cannot repair either.
//! - **Content-addressed.** Every record carries an address, its range and its checksum, and
//!   `payload_set_hash` covers exactly those blob references — the outbox subset of the proof's
//!   wider payload set, which is what chapter 29 says it attests and no more.
//!
//! Retransmission after the loss of the source is [`PendingUnackedOutbox::retransmission`]: the
//! same records, from `first_unacked`, under the same sequences and the same checksums. Nothing
//! here re-numbers anything, because the logical content of a sequence is immutable after commit.

use crate::canonical::domain;
use crate::error::{HandoffError, HandoffErrorKind, HandoffResult};
use tenta_core_types::{AddressedBody, ContentAddress, ContentHash};
use tenta_request_runtime::address::{ContentAddressed, address_of};
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_request_runtime::{
    OutputAckCursor, OutputSequence, StepOutboxRecord, StepOutputFragment,
};

/// The largest pending outbox this build will read from an untrusted peer.
///
/// A separate limit from [`crate::versions::MAX_STATE_SET_ENTRIES`], with the same value today;
/// see that constant's note.
pub const MAX_PENDING_OUTBOX_RECORDS: u64 = 4_096;

/// One committed outbox record, wrapped so it can be content-addressed.
///
/// `StepOutboxRecord` is `tenta-request-runtime`'s and `AddressedBody` is `tenta-core-types`'. Both
/// are foreign here, so the orphan rule forbids implementing one for the other in this crate. The
/// wrapper is the smallest thing that gives the record an address domain, and it holds the record
/// itself rather than a copy of its fields — there is no second definition of what an outbox record
/// is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffOutboxRecord {
    record: StepOutboxRecord,
    /// Computed once, at construction, over every fragment.
    ///
    /// Keeping it here is what lets [`ContentAddressed::write_canonical`] be infallible without a
    /// wildcard arm that writes *something* for a fragment kind this build does not know. The
    /// refusal happens in [`HandoffOutboxRecord::of`], before such a record exists.
    checksum: ContentHash,
}

impl HandoffOutboxRecord {
    /// Wraps a committed record, refusing a fragment kind this build cannot encode.
    pub fn of(record: StepOutboxRecord) -> HandoffResult<Self> {
        let checksum = Self::checksum_of(&record)?;
        Ok(Self { record, checksum })
    }

    #[must_use]
    pub const fn record(&self) -> &StepOutboxRecord {
        &self.record
    }

    #[must_use]
    pub fn into_record(self) -> StepOutboxRecord {
        self.record
    }

    /// The address of this record, computed from it.
    pub fn address(&self) -> HandoffResult<ContentAddress<Self>> {
        Ok(address_of(self)?)
    }

    /// The checksum a reference to this record carries.
    ///
    /// A separate domain from the address on purpose: the address says which body this is, the
    /// checksum is what a receiver recomputes over the bytes it was handed. Two names for one
    /// digest would let a mismatch in one be read as agreement in the other.
    #[must_use]
    pub const fn checksum(&self) -> &ContentHash {
        &self.checksum
    }

    /// Writes the record, refusing a fragment kind this build does not know.
    ///
    /// `StepOutputFragment` is `non_exhaustive` and belongs to another crate, so a wildcard arm is
    /// unavoidable — and it is a refusal, never a fragment silently written as something else.
    fn checksum_of(record: &StepOutboxRecord) -> HandoffResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("handoff-outbox-record");
        writer.u64(record.request().get());
        writer.u64(record.first_sequence().get());
        writer.list(record.fragments().len());
        for fragment in record.fragments() {
            match fragment {
                StepOutputFragment::TokenText(text) => {
                    writer.text("token-text");
                    writer.text(text.text());
                }
                StepOutputFragment::Artifact(artifact) => {
                    writer.text("artifact");
                    writer.text(artifact.kind());
                    writer.u32(artifact.version());
                    writer.digest(artifact.content());
                }
                _ => {
                    return Err(HandoffError::new(
                        HandoffErrorKind::UnknownOutboxFragmentKind,
                    ));
                }
            }
        }
        Ok(writer.hash(domain("handoff-outbox-record-checksum", 1)?)?)
    }
}

impl AddressedBody for HandoffOutboxRecord {
    const DOMAIN: &'static str = "handoff-outbox-record";
    const DOMAIN_VERSION: u32 = 1;
}

impl ContentAddressed for HandoffOutboxRecord {
    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text("handoff-outbox-record-address");
        writer.u64(self.record.request().get());
        writer.u64(self.record.first_sequence().get());
        writer.digest(&self.checksum);
    }
}

/// One reference into the pending range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingOutboxRecordRef {
    first_sequence: OutputSequence,
    last_sequence: OutputSequence,
    record: ContentAddress<HandoffOutboxRecord>,
    checksum: ContentHash,
}

impl PendingOutboxRecordRef {
    /// Builds a reference **from the record**, so the range and the checksum are the record's own
    /// rather than a caller's claim about it.
    pub fn of(record: &HandoffOutboxRecord) -> HandoffResult<Self> {
        let inner = record.record();
        if inner.fragments().is_empty() {
            return Err(HandoffError::new(
                HandoffErrorKind::PendingOutboxRecordEmpty,
            ));
        }
        let checksum = record.checksum().clone();
        Ok(Self {
            first_sequence: inner.first_sequence(),
            last_sequence: inner.last_sequence()?,
            record: record.address()?,
            checksum,
        })
    }

    /// Rebuilds a reference from the wire.
    ///
    /// Nothing is trusted by keeping it: [`PendingUnackedOutbox::seal`] re-checks the contiguity
    /// and the ends, and [`Self::check_payload`] re-checks the checksum and the address against the
    /// bytes when they arrive.
    #[must_use]
    pub const fn from_wire(
        first_sequence: OutputSequence,
        last_sequence: OutputSequence,
        record: ContentAddress<HandoffOutboxRecord>,
        checksum: ContentHash,
    ) -> Self {
        Self {
            first_sequence,
            last_sequence,
            record,
            checksum,
        }
    }

    #[must_use]
    pub const fn first_sequence(&self) -> OutputSequence {
        self.first_sequence
    }

    #[must_use]
    pub const fn last_sequence(&self) -> OutputSequence {
        self.last_sequence
    }

    #[must_use]
    pub const fn record(&self) -> &ContentAddress<HandoffOutboxRecord> {
        &self.record
    }

    #[must_use]
    pub const fn checksum(&self) -> &ContentHash {
        &self.checksum
    }

    /// Whether these bytes are the record this reference names, by checksum **and** by address.
    pub fn check_payload(&self, record: &HandoffOutboxRecord) -> HandoffResult<()> {
        if record.checksum() != &self.checksum {
            return Err(HandoffError::new(
                HandoffErrorKind::PendingOutboxChecksumMismatch {
                    sequence: self.first_sequence.get(),
                },
            ));
        }
        if record.address()? != self.record {
            return Err(HandoffError::new(
                HandoffErrorKind::PendingOutboxChecksumMismatch {
                    sequence: self.first_sequence.get(),
                },
            ));
        }
        Ok(())
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.u64(self.first_sequence.get());
        writer.u64(self.last_sequence.get());
        writer.digest(self.record.hash());
        writer.digest(&self.checksum);
    }
}

/// The canonical, content-addressed full range of unacknowledged output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingUnackedOutbox {
    /// The cursor, normalised to the sequence it covers through.
    ///
    /// `OutputAckCursor` is `non_exhaustive` in another crate, and a canonical encoder with a
    /// wildcard arm would have to write *something* for a variant it does not know — a default
    /// where a refusal belongs. `OutputAckCursor::sequence` is total inside its own crate, so the
    /// cursor is kept as what it covers and rebuilt on the way out. There is no third value to
    /// encode.
    acknowledged_through: Option<OutputSequence>,
    first_unacked: Option<OutputSequence>,
    last_sequence: Option<OutputSequence>,
    records: Vec<PendingOutboxRecordRef>,
    payload_set_hash: ContentHash,
}

impl PendingUnackedOutbox {
    /// Seals a pending range, enforcing every rule chapter 29 states about one.
    pub fn seal(
        acknowledged: OutputAckCursor,
        records: Vec<PendingOutboxRecordRef>,
    ) -> HandoffResult<Self> {
        if records.len() as u64 > MAX_PENDING_OUTBOX_RECORDS {
            return Err(HandoffError::new(HandoffErrorKind::PendingOutboxTooLarge {
                count: records.len() as u64,
                limit: MAX_PENDING_OUTBOX_RECORDS,
            }));
        }
        let acknowledged_through = acknowledged.sequence();
        let (first_unacked, last_sequence) = if records.is_empty() {
            (None, None)
        } else {
            let expected_first = match acknowledged_through {
                None => OutputSequence::new(1)?,
                Some(cursor) => cursor.successor()?,
            };
            let mut previous: Option<OutputSequence> = None;
            for reference in &records {
                if reference.last_sequence < reference.first_sequence {
                    return Err(HandoffError::new(
                        HandoffErrorKind::PendingOutboxEndsDisagree,
                    ));
                }
                let wanted = match previous {
                    None => expected_first,
                    Some(last) => last.successor()?,
                };
                if reference.first_sequence.get() < wanted.get() {
                    return Err(HandoffError::new(
                        HandoffErrorKind::PendingOutboxDuplicateRange {
                            sequence: reference.first_sequence.get(),
                        },
                    ));
                }
                if reference.first_sequence != wanted {
                    if previous.is_none() {
                        return Err(HandoffError::new(
                            HandoffErrorKind::PendingOutboxFirstUnackedNotCursorSuccessor {
                                expected: wanted.get(),
                                found: reference.first_sequence.get(),
                            },
                        ));
                    }
                    return Err(HandoffError::new(HandoffErrorKind::PendingOutboxGap {
                        expected: wanted.get(),
                        found: reference.first_sequence.get(),
                    }));
                }
                previous = Some(reference.last_sequence);
            }
            (Some(expected_first), previous)
        };
        let payload_set_hash = Self::payload_set_hash_of(&records)?;
        Ok(Self {
            acknowledged_through,
            first_unacked,
            last_sequence,
            records,
            payload_set_hash,
        })
    }

    /// The canonical Merkle-set hash of exactly the outbox blob references.
    ///
    /// Chapter 29 is precise that this attests **only** the outbox subset. The proof's own
    /// `payload_set_hash` covers the wider transitive set, and the two are different digests in
    /// different domains so one cannot be presented as the other.
    fn payload_set_hash_of(records: &[PendingOutboxRecordRef]) -> HandoffResult<ContentHash> {
        let mut leaves: Vec<&ContentHash> = records
            .iter()
            .map(PendingOutboxRecordRef::record_hash)
            .collect();
        leaves.sort();
        let mut writer = CanonicalWriter::new();
        writer.text("handoff-outbox-payload-set");
        writer.list(leaves.len());
        for leaf in leaves {
            writer.digest(leaf);
        }
        Ok(writer.hash(domain("handoff-outbox-payload-set", 1)?)?)
    }

    /// The cursor this range starts after.
    #[must_use]
    pub const fn acknowledged(&self) -> OutputAckCursor {
        match self.acknowledged_through {
            None => OutputAckCursor::BeforeFirst,
            Some(sequence) => OutputAckCursor::AcknowledgedThrough(sequence),
        }
    }

    #[must_use]
    pub const fn first_unacked(&self) -> Option<OutputSequence> {
        self.first_unacked
    }

    #[must_use]
    pub const fn last_sequence(&self) -> Option<OutputSequence> {
        self.last_sequence
    }

    #[must_use]
    pub fn records(&self) -> &[PendingOutboxRecordRef] {
        &self.records
    }

    #[must_use]
    pub const fn payload_set_hash(&self) -> &ContentHash {
        &self.payload_set_hash
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Recomputes the payload set hash and refuses a disagreement.
    pub fn check_payload_set(&self) -> HandoffResult<()> {
        if Self::payload_set_hash_of(&self.records)? != self.payload_set_hash {
            return Err(HandoffError::new(
                HandoffErrorKind::PendingOutboxPayloadSetMismatch,
            ));
        }
        Ok(())
    }

    /// What the new owner retransmits after the loss of the source: the whole pending range, from
    /// `first_unacked`, unchanged.
    ///
    /// It answers the references rather than copies of the records, so nothing here can produce a
    /// different logical content under a sequence that was already committed.
    #[must_use]
    pub fn retransmission(&self) -> &[PendingOutboxRecordRef] {
        &self.records
    }

    /// The sequence retransmission starts at, or a refusal when the cursor cannot be established.
    ///
    /// Chapter 30: an ambiguous cursor ends the request with an error rather than a promise of
    /// exactly-once delivery. A non-empty range with no first unacknowledged sequence is exactly
    /// that ambiguity.
    pub fn resume_from(&self) -> HandoffResult<Option<OutputSequence>> {
        match (self.first_unacked, self.records.is_empty()) {
            (Some(first), false) => Ok(Some(first)),
            (None, true) => Ok(None),
            (None, false) | (Some(_), true) => {
                Err(HandoffError::new(HandoffErrorKind::AmbiguousAckCursor))
            }
        }
    }

    /// Whether this sequence is inside the pending range.
    ///
    /// Half of the deduplication key chapter 21.2 names; the request half belongs to whoever holds
    /// the range, and [`crate::retransmit::OutboxRetransmitter`] is where the pair is compared.
    #[must_use]
    pub fn covers(&self, sequence: OutputSequence) -> bool {
        self.records.iter().any(|reference| {
            reference.first_sequence.get() <= sequence.get()
                && sequence.get() <= reference.last_sequence.get()
        })
    }

    pub fn address(&self) -> HandoffResult<ContentAddress<Self>> {
        Ok(address_of(self)?)
    }
}

impl PendingOutboxRecordRef {
    const fn record_hash(&self) -> &ContentHash {
        self.record.hash()
    }
}

impl AddressedBody for PendingUnackedOutbox {
    const DOMAIN: &'static str = "pending-unacked-outbox";
    const DOMAIN_VERSION: u32 = 1;
}

impl ContentAddressed for PendingUnackedOutbox {
    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text("pending-unacked-outbox");
        match self.acknowledged_through {
            Some(sequence) => {
                writer.text("ack-through");
                writer.u64(sequence.get());
            }
            None => writer.text("ack-before-first"),
        }
        match self.first_unacked {
            Some(sequence) => {
                writer.text("first-unacked");
                writer.u64(sequence.get());
            }
            None => writer.text("no-first-unacked"),
        }
        match self.last_sequence {
            Some(sequence) => {
                writer.text("last-sequence");
                writer.u64(sequence.get());
            }
            None => writer.text("no-last-sequence"),
        }
        writer.list(self.records.len());
        for reference in &self.records {
            reference.write_canonical(writer);
        }
        writer.digest(&self.payload_set_hash);
    }
}
