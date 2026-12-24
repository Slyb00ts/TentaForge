// =============================================================================
// File: journal.rs
// Description: The medium of the submission journal: one record per write, and the replay that
//              rebuilds the journal from bytes alone.
// Example: let journal = SubmissionJournal::recover(FileBlockStore::open(&root)?)?;
// =============================================================================

//! Chapter 22 calls the `Resolving` record *durable*, and until this module the word was the only
//! durable thing about it: [`crate::submission::SubmissionJournal`] was three maps in one process,
//! and every claim its tests made was a claim about the **order** of its writes rather than about a
//! process that died.
//!
//! ## What was reused rather than invented
//!
//! Two things, and neither is a second encoding of a rule this tree already has.
//!
//! The **medium** is `tenta-state`'s [`BlockStore`] — the same I/O boundary
//! [`crate::store::WalStepCommitStore`] writes through, so `fsync`, the atomic install of a name
//! and the barrier ordering are the ones the persistent tier already proved. One record is one
//! `publish` followed by one `barrier`: a name that appears whole or does not appear.
//!
//! The **encoding** is [`crate::canonical::CanonicalWriter`] and its mirror
//! [`crate::canonical::CanonicalReader`], which is why the reader moved next to the writer in
//! `TF-P02-045`'s round rather than being copied here. Every state machine table a record carries —
//! [`IntentState`], [`AllocationState`], [`LeaseReleaseEvidence`] — is written through the `code()`
//! it already has, so a variant added to one of those enums is a compile error in its own module
//! and never a silently mis-decoded record here.
//!
//! ## Why replay drives the same transitions
//!
//! [`JournalRecord`] describes an *effect*, and the journal applies it through exactly one function
//! whether the effect arrives from a caller or from the medium. There is no second copy of the
//! state machine for recovery to disagree with: `open` appends `Opened` and then applies it, and a
//! replay of the same record applies the same thing.
//!
//! ## The position is in the checksum
//!
//! A record is named by its position and the position is inside the digest that seals it, so a
//! record copied to another name does not decode there. Replay stops at the first position the
//! medium does not hold: what comes back is the longest uninterrupted run, which is exactly what
//! a crash leaves behind when every record is one atomic install.
//!
//! ## Where the journal begins
//!
//! Settled attempts are let go ([`crate::submission::SubmissionJournal::collect_settled`]), always the oldest first, so
//! what the medium holds stays one run of records. [`HEAD_NAME`] says where it begins, and it is written before a record is
//! removed: a crash in between leaves records that no replay reads.

use crate::canonical::{CanonicalReader, CanonicalWriter, schema};
use crate::consumption::ConsumedAdmission;
use crate::error::{StepCommitRefusal, StepCommitResult, VariantSubject};
use crate::publication::StatePublicationContract;
use crate::submission::{
    AllocationKey, AttemptKey, IntentState, LeaseReleaseEvidence, StatePrecondition,
};
use crate::verify::SubmissionIntent;
use std::fmt;
use tenta_core_types::{
    BindingGeneration, ContentHash, PlanEpoch, RequestId, SecureTimestamp, SecurityContextId,
    StateVersion, StepId, TenantId, WriterEpoch,
};
use tenta_executor::identity::SubmissionIntentId;
use tenta_security::AuthorizedOperationKind;
use tenta_state::encoding::StateErrorContractId;
use tenta_state::identity::StateId;

/// The version of the record format on the medium.
///
/// A medium written by another version is refused rather than read part-way: there is no backward
/// compatibility layer here, for the same reason `WAL_SCHEMA_VERSION` has none.
pub const JOURNAL_SCHEMA_VERSION: u32 = 1;

/// The name one record lives under.
///
/// Zero-padded so the lexical order of the names is the order of the positions, which is what makes
/// a directory listing of the medium readable as the journal.
#[must_use]
pub fn record_name(position: u64) -> String {
    // `format!("submission-{position:020}")`, spelled without the formatter (TF-P02-123: one name
    // a journal write, eight writes a decode step). A `u64` has at most twenty digits, so the
    // zero-padded field is always exactly twenty wide.
    let mut digits = [b'0'; 20];
    let mut rest = position;
    for slot in digits.iter_mut().rev() {
        *slot = b'0' + (rest % 10) as u8;
        rest /= 10;
        if rest == 0 {
            break;
        }
    }
    let mut name = String::with_capacity(31);
    name.push_str("submission-");
    name.extend(digits.iter().map(|digit| char::from(*digit)));
    name
}

/// The name of the journal's head: the position of the first record the medium holds.
pub const HEAD_NAME: &str = "submission-head";

/// The digest that seals a head.
fn head_seal(first: u64) -> StepCommitResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text("submission-journal-head");
    writer.u32(JOURNAL_SCHEMA_VERSION);
    writer.u64(first);
    writer.hash(schema("submission-journal-head", 1)?)
}

/// The bytes of a head that names `first`.
pub fn encode_head(first: u64) -> StepCommitResult<Vec<u8>> {
    let mut writer = CanonicalWriter::new();
    writer.u32(JOURNAL_SCHEMA_VERSION);
    writer.u64(first);
    writer.digest(&head_seal(first)?);
    Ok(writer.into_bytes())
}

/// Reads a head back, refusing another version and bytes that its digest does not seal.
pub fn decode_head(bytes: &[u8]) -> StepCommitResult<u64> {
    let mut reader = CanonicalReader::new(bytes);
    let version = reader.u32()?;
    if version != JOURNAL_SCHEMA_VERSION {
        return Err(StepCommitRefusal::UnknownVariant {
            subject: VariantSubject::RecordKind,
            code: version,
        });
    }
    let first = reader.u64()?;
    if reader.digest()? != head_seal(first)? {
        return Err(StepCommitRefusal::ChecksumMismatch);
    }
    Ok(first)
}

/// What a record says happened.
///
/// One variant per effect the journal can apply, and the ordinal is what the medium carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum JournalRecordKind {
    /// An attempt was journalled as `Resolving`, with its admission already consumed.
    Opened,
    /// An allocation key went on file before the allocator was called.
    AllocationRecorded,
    /// The allocator answered and its lease identifier went on file.
    AllocationAllocated,
    /// The snapshot and the transition to `Prepared`, as one record.
    Prepared,
    /// An attempt moved along the state table.
    Advanced,
    /// An attempt's allocations began being taken back, with the proof that authorised it.
    ReleaseBegun,
    /// One allocation's lease is gone, with the evidence that says so.
    Tombstoned,
    /// Every entry has a tombstone and the complete set is bound by one hash.
    ReleaseFinished,
}

impl JournalRecordKind {
    pub const ALL: &'static [Self] = &[
        Self::Opened,
        Self::AllocationRecorded,
        Self::AllocationAllocated,
        Self::Prepared,
        Self::Advanced,
        Self::ReleaseBegun,
        Self::Tombstoned,
        Self::ReleaseFinished,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Opened => "opened",
            Self::AllocationRecorded => "allocation recorded",
            Self::AllocationAllocated => "allocation allocated",
            Self::Prepared => "prepared",
            Self::Advanced => "advanced",
            Self::ReleaseBegun => "release begun",
            Self::Tombstoned => "tombstoned",
            Self::ReleaseFinished => "release finished",
        }
    }

    /// This kind's position in [`Self::ALL`], and the only thing binding that hand-written array to
    /// the enum. The exhaustive match forces a new variant to be given an ordinal, and the
    /// round-trip test forces the array to hold it.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Opened => 0,
            Self::AllocationRecorded => 1,
            Self::AllocationAllocated => 2,
            Self::Prepared => 3,
            Self::Advanced => 4,
            Self::ReleaseBegun => 5,
            Self::Tombstoned => 6,
            Self::ReleaseFinished => 7,
        }
    }

    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }
}

impl fmt::Display for JournalRecordKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Everything the `Opened` record carries.
///
/// Boxed inside [`JournalRecord`]: it is by far the widest variant, and the other seven are a
/// handful of words each. Every one of these fields is on the medium because a replay that had to
/// go and ask somebody else for them would be answering from a source the crash may have taken.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenedRecord {
    pub id: u64,
    pub key: AttemptKey,
    pub intent: SubmissionIntent,
    pub preconditions: Vec<StatePrecondition>,
    pub admission: ConsumedAdmission,
}

/// One effect, in the form the medium holds it and the form the journal applies it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JournalRecord {
    Opened(Box<OpenedRecord>),
    AllocationRecorded {
        key: AllocationKey,
    },
    AllocationAllocated {
        intent: u64,
        ordinal: u32,
        lease: u64,
    },
    Prepared {
        intent: u64,
        snapshot: ContentHash,
        pins: Vec<(u64, u64)>,
    },
    Advanced {
        intent: u64,
        state: IntentState,
    },
    ReleaseBegun {
        intent: u64,
        /// The attempt hash and store position of the no-dispatch proof, when one authorised this.
        ///
        /// `None` is the other door: [`crate::submission::SubmissionJournal::release_pins`] takes
        /// evidence per allocation rather than a proof for the attempt, and a record that invented
        /// a proof for it would make an audit read a release as proved when it was not.
        proof: Option<(ContentHash, u64)>,
    },
    Tombstoned {
        intent: u64,
        ordinal: u32,
        evidence: LeaseReleaseEvidence,
    },
    ReleaseFinished {
        intent: u64,
        tombstones: ContentHash,
    },
}

impl JournalRecord {
    /// The attempt that the record is about.
    #[must_use]
    pub fn intent(&self) -> u64 {
        match self {
            Self::Opened(opened) => opened.id,
            Self::AllocationRecorded { key } => key.intent().get(),
            Self::AllocationAllocated { intent, .. }
            | Self::Prepared { intent, .. }
            | Self::Advanced { intent, .. }
            | Self::ReleaseBegun { intent, .. }
            | Self::Tombstoned { intent, .. }
            | Self::ReleaseFinished { intent, .. } => *intent,
        }
    }

    #[must_use]
    pub const fn kind(&self) -> JournalRecordKind {
        match self {
            Self::Opened(_) => JournalRecordKind::Opened,
            Self::AllocationRecorded { .. } => JournalRecordKind::AllocationRecorded,
            Self::AllocationAllocated { .. } => JournalRecordKind::AllocationAllocated,
            Self::Prepared { .. } => JournalRecordKind::Prepared,
            Self::Advanced { .. } => JournalRecordKind::Advanced,
            Self::ReleaseBegun { .. } => JournalRecordKind::ReleaseBegun,
            Self::Tombstoned { .. } => JournalRecordKind::Tombstoned,
            Self::ReleaseFinished { .. } => JournalRecordKind::ReleaseFinished,
        }
    }
}

/// The bytes one record occupies on the medium.
///
/// The position is written **and** sealed: the digest covers the schema version, the position and
/// the body, so a record installed under another name is refused when replay reads it there.
pub fn encode_record(position: u64, record: &JournalRecord) -> StepCommitResult<Vec<u8>> {
    let body = {
        let mut writer = CanonicalWriter::new();
        write_body(&mut writer, record)?;
        writer.into_bytes()
    };
    // The checksum covers the body's canonical bytes; they are streamed into the hasher after the
    // header rather than copied into a second buffer, which is the same digest (TF-P02-123).
    let checksum = {
        let mut writer = CanonicalWriter::new();
        writer.text("submission-journal-record");
        writer.u32(JOURNAL_SCHEMA_VERSION);
        writer.u64(position);
        writer.bytes_header(body.len());
        writer.hash_followed_by(schema("submission-journal-record", 1)?, &body)?
    };
    // Tag and word (5 + 9), the body's tag, length and bytes (9 + body), the digest's tag, name
    // length, name, version and 32 bytes: reserved once, so the record is written without growing.
    let name = checksum.domain().name().len();
    let mut writer = CanonicalWriter::with_capacity(5 + 9 + 9 + body.len() + 9 + name + 4 + 32);
    writer.u32(JOURNAL_SCHEMA_VERSION);
    writer.u64(position);
    writer.bytes(&body);
    writer.digest(&checksum);
    Ok(writer.into_bytes())
}

/// Reads one record back, refusing anything the writer did not write at this position.
pub fn decode_record(bytes: &[u8], position: u64) -> StepCommitResult<JournalRecord> {
    let mut reader = CanonicalReader::new(bytes);
    let version = reader.u32()?;
    if version != JOURNAL_SCHEMA_VERSION {
        return Err(StepCommitRefusal::UnknownVariant {
            subject: VariantSubject::RecordKind,
            code: version,
        });
    }
    let recorded = reader.u64()?;
    if recorded != position {
        return Err(StepCommitRefusal::ChecksumMismatch);
    }
    let body = reader.bytes()?;
    let stored = reader.digest()?;
    let expected = {
        let mut writer = CanonicalWriter::new();
        writer.text("submission-journal-record");
        writer.u32(version);
        writer.u64(position);
        writer.bytes(&body);
        writer.hash(schema("submission-journal-record", 1)?)?
    };
    if stored != expected {
        return Err(StepCommitRefusal::ChecksumMismatch);
    }
    read_body(&mut CanonicalReader::new(&body))
}

fn write_body(writer: &mut CanonicalWriter, record: &JournalRecord) -> StepCommitResult<()> {
    writer.u32(record.kind().code());
    match record {
        JournalRecord::Opened(opened) => {
            writer.u64(opened.id);
            write_attempt_key(writer, &opened.key);
            write_intent(writer, &opened.intent);
            writer.list(opened.preconditions.len());
            for precondition in &opened.preconditions {
                write_precondition(writer, precondition);
            }
            write_admission(writer, &opened.admission);
        }
        JournalRecord::AllocationRecorded { key } => write_allocation_key(writer, key),
        JournalRecord::AllocationAllocated {
            intent,
            ordinal,
            lease,
        } => {
            writer.u64(*intent);
            writer.u32(*ordinal);
            writer.u64(*lease);
        }
        JournalRecord::Prepared {
            intent,
            snapshot,
            pins,
        } => {
            writer.u64(*intent);
            writer.digest(snapshot);
            writer.list(pins.len());
            for (state, lease) in pins {
                writer.u64(*state);
                writer.u64(*lease);
            }
        }
        JournalRecord::Advanced { intent, state } => {
            writer.u64(*intent);
            writer.u32(state.code());
        }
        JournalRecord::ReleaseBegun { intent, proof } => {
            writer.u64(*intent);
            match proof {
                Some((attempt, position)) => {
                    writer.text("proved");
                    writer.digest(attempt);
                    writer.u64(*position);
                }
                None => writer.text("unproved"),
            }
        }
        JournalRecord::Tombstoned {
            intent,
            ordinal,
            evidence,
        } => {
            writer.u64(*intent);
            writer.u32(*ordinal);
            writer.u32(evidence.code());
        }
        JournalRecord::ReleaseFinished { intent, tombstones } => {
            writer.u64(*intent);
            writer.digest(tombstones);
        }
    }
    Ok(())
}

fn read_body(reader: &mut CanonicalReader<'_>) -> StepCommitResult<JournalRecord> {
    let code = reader.u32()?;
    let kind = JournalRecordKind::from_code(code).ok_or(StepCommitRefusal::UnknownVariant {
        subject: VariantSubject::RecordKind,
        code,
    })?;
    match kind {
        JournalRecordKind::Opened => {
            let id = reader.u64()?;
            let key = read_attempt_key(reader)?;
            let intent = read_intent(reader)?;
            let count = reader.list()?;
            let mut preconditions = Vec::with_capacity(count);
            for _ in 0..count {
                preconditions.push(read_precondition(reader)?);
            }
            let admission = read_admission(reader)?;
            Ok(JournalRecord::Opened(Box::new(OpenedRecord {
                id,
                key,
                intent,
                preconditions,
                admission,
            })))
        }
        JournalRecordKind::AllocationRecorded => Ok(JournalRecord::AllocationRecorded {
            key: read_allocation_key(reader)?,
        }),
        JournalRecordKind::AllocationAllocated => Ok(JournalRecord::AllocationAllocated {
            intent: reader.u64()?,
            ordinal: reader.u32()?,
            lease: reader.u64()?,
        }),
        JournalRecordKind::Prepared => {
            let intent = reader.u64()?;
            let snapshot = reader.digest()?;
            let count = reader.list()?;
            let mut pins = Vec::with_capacity(count);
            for _ in 0..count {
                pins.push((reader.u64()?, reader.u64()?));
            }
            Ok(JournalRecord::Prepared {
                intent,
                snapshot,
                pins,
            })
        }
        JournalRecordKind::Advanced => {
            let intent = reader.u64()?;
            let code = reader.u32()?;
            let state = IntentState::from_code(code).ok_or(StepCommitRefusal::UnknownVariant {
                subject: VariantSubject::RecordKind,
                code,
            })?;
            Ok(JournalRecord::Advanced { intent, state })
        }
        JournalRecordKind::ReleaseBegun => {
            let intent = reader.u64()?;
            let proof = match reader.text()?.as_str() {
                "proved" => Some((reader.digest()?, reader.u64()?)),
                "unproved" => None,
                other => {
                    return Err(StepCommitRefusal::UnknownVariant {
                        subject: VariantSubject::RecordKind,
                        code: other.len() as u32,
                    });
                }
            };
            Ok(JournalRecord::ReleaseBegun { intent, proof })
        }
        JournalRecordKind::Tombstoned => {
            let intent = reader.u64()?;
            let ordinal = reader.u32()?;
            let code = reader.u32()?;
            let evidence =
                LeaseReleaseEvidence::from_code(code).ok_or(StepCommitRefusal::UnknownVariant {
                    subject: VariantSubject::RecordKind,
                    code,
                })?;
            Ok(JournalRecord::Tombstoned {
                intent,
                ordinal,
                evidence,
            })
        }
        JournalRecordKind::ReleaseFinished => Ok(JournalRecord::ReleaseFinished {
            intent: reader.u64()?,
            tombstones: reader.digest()?,
        }),
    }
}

fn write_attempt_key(writer: &mut CanonicalWriter, key: &AttemptKey) {
    writer.u64(key.request().get());
    writer.u64(key.step().get());
    writer.u64(key.tenant().get());
    writer.u64(key.context().get());
    writer.u64(key.plan_epoch().get());
    writer.u64(key.binding_generation().get());
    writer.digest(key.payload_hash());
    writer.digest(key.claims_root());
    writer.digest(key.canonical_hash());
}

/// Reads a key back and **re-seals** it.
///
/// The sealed hash is written down as well, and the two are compared: a record whose fields no
/// longer produce the identity it claims is refused rather than reconstructed into an attempt with
/// somebody else's name.
fn read_attempt_key(reader: &mut CanonicalReader<'_>) -> StepCommitResult<AttemptKey> {
    let key = AttemptKey::seal(
        RequestId::new(reader.u64()?)?,
        StepId::new(reader.u64()?)?,
        TenantId::new(reader.u64()?)?,
        SecurityContextId::new(reader.u64()?)?,
        PlanEpoch::from_raw(reader.u64()?),
        BindingGeneration::from_raw(reader.u64()?),
        reader.digest()?,
        reader.digest()?,
    )?;
    if key.canonical_hash() != &reader.digest()? {
        return Err(StepCommitRefusal::ChecksumMismatch);
    }
    Ok(key)
}

fn write_intent(writer: &mut CanonicalWriter, intent: &SubmissionIntent) {
    writer.u64(intent.request().get());
    writer.u64(intent.step().get());
    writer.u64(intent.plan_epoch().get());
    let contracts = intent.expected_state_publications();
    writer.list(contracts.len());
    for contract in contracts {
        writer.u64(contract.state().get());
        writer.u64(contract.expected_version().get());
        writer.u64(contract.writer_epoch().get());
        writer.u64(contract.error_contract().get());
    }
    writer.digest(intent.canonical_hash());
}

fn read_intent(reader: &mut CanonicalReader<'_>) -> StepCommitResult<SubmissionIntent> {
    let request = RequestId::new(reader.u64()?)?;
    let step = StepId::new(reader.u64()?)?;
    let plan_epoch = PlanEpoch::from_raw(reader.u64()?);
    let count = reader.list()?;
    let mut contracts = Vec::with_capacity(count);
    for _ in 0..count {
        contracts.push(StatePublicationContract::new(
            StateId::new(reader.u64()?)?,
            StateVersion::from_raw(reader.u64()?),
            WriterEpoch::from_raw(reader.u64()?),
            StateErrorContractId::new(reader.u64()?)?,
        ));
    }
    let intent = SubmissionIntent::record(request, step, plan_epoch, contracts)?;
    if intent.canonical_hash() != &reader.digest()? {
        return Err(StepCommitRefusal::ChecksumMismatch);
    }
    Ok(intent)
}

fn write_precondition(writer: &mut CanonicalWriter, precondition: &StatePrecondition) {
    precondition.write_record(writer);
}

fn read_precondition(reader: &mut CanonicalReader<'_>) -> StepCommitResult<StatePrecondition> {
    StatePrecondition::read_record(reader)
}

fn write_allocation_key(writer: &mut CanonicalWriter, key: &AllocationKey) {
    writer.u64(key.intent().get());
    writer.u32(key.ordinal());
    writer.digest(key.requirement());
    writer.digest(key.canonical_hash());
}

fn read_allocation_key(reader: &mut CanonicalReader<'_>) -> StepCommitResult<AllocationKey> {
    let key = AllocationKey::seal(
        SubmissionIntentId::new(reader.u64()?).map_err(|_| StepCommitRefusal::ZeroIdentity {
            subject: "submission intent",
        })?,
        reader.u32()?,
        reader.digest()?,
    )?;
    if key.canonical_hash() != &reader.digest()? {
        return Err(StepCommitRefusal::ChecksumMismatch);
    }
    Ok(key)
}

fn write_admission(writer: &mut CanonicalWriter, admission: &ConsumedAdmission) {
    writer.digest(admission.authority_domain_id().as_content_hash());
    writer.u64(admission.work());
    writer.u32(admission.operation().code());
    writer.digest(admission.payload_hash());
    writer.u64(admission.expires_at().seconds());
    writer.u64(admission.authorization_log_index().get());
}

fn read_admission(reader: &mut CanonicalReader<'_>) -> StepCommitResult<ConsumedAdmission> {
    let authority_domain_id =
        tenta_core_types::AuthorityDomainId::new(reader.digest()?).map_err(|_| {
            StepCommitRefusal::ZeroIdentity {
                subject: "authority domain",
            }
        })?;
    let work = reader.u64()?;
    if work == 0 {
        return Err(StepCommitRefusal::ZeroIdentity {
            subject: "admission",
        });
    }
    let code = reader.u32()?;
    let operation =
        AuthorizedOperationKind::from_code(code).ok_or(StepCommitRefusal::UnknownVariant {
            subject: VariantSubject::RecordKind,
            code,
        })?;
    let payload_hash = reader.digest()?;
    let expires_at = SecureTimestamp::from_seconds(reader.u64()?);
    let authorization_log_index = tenta_security::AuthorizationLogIndex::from_raw(reader.u64()?);
    if authorization_log_index.get() == 0 {
        return Err(StepCommitRefusal::ZeroIdentity {
            subject: "authorization log index",
        });
    }
    Ok(ConsumedAdmission::from_record(
        authority_domain_id,
        work,
        operation,
        payload_hash,
        expires_at,
        authorization_log_index,
    ))
}
