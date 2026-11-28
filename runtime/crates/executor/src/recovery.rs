// =============================================================================
// File: recovery.rs
// Description: The optional attempt-recovery contract of chapter 15: what a backend may declare
//              per operation kind, what an attempt is, and what a status is allowed to be.
// Example: capabilities.decide_retry(&BackendOperationKind::StateAppend)?
// =============================================================================

use crate::abi::{
    BACKEND_OPERATION_KINDS, BackendOperationKindTag, RECOVERY_FUNCTIONS, RecoveryFunction,
    RecoveryLevelEntry, ReplaySafety,
};
use crate::canonical::{CanonicalWriter, schema};
use crate::error::{DurationField, ExecutorRefusal, ExecutorResult, VariantSubject};
use crate::event::BackendError;
use crate::identity::{
    AttemptInFlightLeaseId, AttemptRecoveryDomainId, BackendIncarnationId, BackendOperationKindId,
    OperationAttemptId,
};
use crate::operation::BackendOperation;
use crate::ticket::ExecutionTicket;
use crate::time::{
    DurableRecoveryDeadline, RecoveryDomainCertificate, RecoveryDomainSequence, SecureTimestamp,
};
use std::fmt;
use std::time::Duration;
use tenta_core_types::ContentAddress;
use tenta_core_types::ContentHash;

/// What a backend operation is, for the purpose of recovery.
///
/// The closed list is chapter 15's. `Custom` carries a registered identity rather than a name, so
/// an unregistered kind cannot be smuggled through as a string.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum BackendOperationKind {
    Submit,
    Copy,
    StateAppend,
    StateImport,
    ExecuteRegion,
    Collective,
    Custom(BackendOperationKindId),
}

impl BackendOperationKind {
    /// The tag of this kind, which is what the one table is keyed by.
    #[must_use]
    pub const fn tag(self) -> BackendOperationKindTag {
        match self {
            Self::Submit => BackendOperationKindTag::Submit,
            Self::Copy => BackendOperationKindTag::Copy,
            Self::StateAppend => BackendOperationKindTag::StateAppend,
            Self::StateImport => BackendOperationKindTag::StateImport,
            Self::ExecuteRegion => BackendOperationKindTag::ExecuteRegion,
            Self::Collective => BackendOperationKindTag::Collective,
            Self::Custom(_) => BackendOperationKindTag::Custom,
        }
    }

    fn entry(self) -> ExecutorResult<&'static crate::abi::OperationKindEntry> {
        let tag = self.tag();
        BACKEND_OPERATION_KINDS
            .iter()
            .find(|entry| entry.tag() == tag)
            .ok_or(ExecutorRefusal::UnknownVariant {
                subject: VariantSubject::BackendOperationKind,
            })
    }

    /// The name this kind has wherever it crosses a boundary. Read from the one table.
    pub fn name(self) -> ExecutorResult<&'static str> {
        Ok(self.entry()?.name())
    }

    /// Whether replaying it can be assumed harmless. Read from the one table.
    pub fn replay_safety(self) -> ExecutorResult<ReplaySafety> {
        Ok(self.entry()?.replay())
    }

    /// Reads a kind out of text, refusing one this build does not know.
    ///
    /// A custom kind is `Custom:<identity>`; a bare `Custom` is refused, because a custom kind
    /// without its registered identity is exactly the opaque `Custom` chapter 42 forbids.
    pub fn parse(text: &str) -> ExecutorResult<Self> {
        if let Some(rest) = text.strip_prefix("Custom:") {
            let raw = rest
                .parse::<u64>()
                .map_err(|_| ExecutorRefusal::UnknownVariant {
                    subject: VariantSubject::BackendOperationKind,
                })?;
            return Ok(Self::Custom(BackendOperationKindId::new(raw)?));
        }
        match text {
            "Submit" => Ok(Self::Submit),
            "Copy" => Ok(Self::Copy),
            "StateAppend" => Ok(Self::StateAppend),
            "StateImport" => Ok(Self::StateImport),
            "ExecuteRegion" => Ok(Self::ExecuteRegion),
            "Collective" => Ok(Self::Collective),
            _ => Err(ExecutorRefusal::UnknownVariant {
                subject: VariantSubject::BackendOperationKind,
            }),
        }
    }

    pub(crate) fn encode(self, writer: &mut CanonicalWriter) {
        match self {
            Self::Submit => writer.tag(1),
            Self::Copy => writer.tag(2),
            Self::StateAppend => writer.tag(3),
            Self::StateImport => writer.tag(4),
            Self::ExecuteRegion => writer.tag(5),
            Self::Collective => writer.tag(6),
            Self::Custom(id) => writer.tag(7).u64(id.get()),
        };
    }
}

impl fmt::Display for BackendOperationKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Custom(id) => write!(formatter, "Custom:{}", id.get()),
            other => match other.name() {
                Ok(name) => formatter.write_str(name),
                Err(_) => formatter.write_str("unknown operation kind"),
            },
        }
    }
}

/// How much a backend guarantees about an attempt after a crash.
///
/// No `Default`. A backend that declares nothing for an operation is at `None`, which is a value
/// this contract computes from the absence of a row — not a value a caller supplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum AttemptRecoveryLevel {
    /// No durable statement about an attempt.
    None,
    /// The status of a full `OperationAttemptKey` survives a crash and can be queried.
    DurableAttemptQuery,
    /// The same, and a second `dispatch_deduplicated` of one key creates no second effect.
    DurableAttemptQueryAndDedupe,
}

impl AttemptRecoveryLevel {
    pub const ALL: [Self; 3] = [
        Self::None,
        Self::DurableAttemptQuery,
        Self::DurableAttemptQueryAndDedupe,
    ];

    fn index(self) -> usize {
        match self {
            Self::None => 0,
            Self::DurableAttemptQuery => 1,
            Self::DurableAttemptQueryAndDedupe => 2,
        }
    }

    fn entry(self) -> ExecutorResult<&'static RecoveryLevelEntry> {
        RECOVERY_FUNCTIONS
            .get(self.index())
            .ok_or(ExecutorRefusal::UnknownVariant {
                subject: VariantSubject::AttemptRecoveryLevel,
            })
    }

    pub fn name(self) -> ExecutorResult<&'static str> {
        Ok(self.entry()?.name())
    }

    /// The functions a provider must offer at this level. Read from the one table.
    pub fn required_functions(self) -> ExecutorResult<&'static [RecoveryFunction]> {
        Ok(self.entry()?.required())
    }

    /// The same question by reference, for the iterator adaptors that hand one out.
    #[must_use]
    pub const fn is_durable_ref(level: &Self) -> bool {
        level.is_durable()
    }

    #[must_use]
    pub const fn is_durable(self) -> bool {
        matches!(
            self,
            Self::DurableAttemptQuery | Self::DurableAttemptQueryAndDedupe
        )
    }

    pub fn parse(text: &str) -> ExecutorResult<Self> {
        match text {
            "None" => Ok(Self::None),
            "DurableAttemptQuery" => Ok(Self::DurableAttemptQuery),
            "DurableAttemptQueryAndDedupe" => Ok(Self::DurableAttemptQueryAndDedupe),
            _ => Err(ExecutorRefusal::UnknownVariant {
                subject: VariantSubject::AttemptRecoveryLevel,
            }),
        }
    }
}

impl fmt::Display for AttemptRecoveryLevel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.name() {
            Ok(name) => formatter.write_str(name),
            Err(_) => formatter.write_str("unknown recovery level"),
        }
    }
}

/// What one operation kind is worth, in recovery terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttemptRecoveryOperationCapability {
    operation: BackendOperationKind,
    level: AttemptRecoveryLevel,
    in_flight_lease: Option<Duration>,
    max_resolution_time: Option<Duration>,
}

impl AttemptRecoveryOperationCapability {
    #[must_use]
    pub const fn new(
        operation: BackendOperationKind,
        level: AttemptRecoveryLevel,
        in_flight_lease: Option<Duration>,
        max_resolution_time: Option<Duration>,
    ) -> Self {
        Self {
            operation,
            level,
            in_flight_lease,
            max_resolution_time,
        }
    }

    #[must_use]
    pub const fn operation(&self) -> BackendOperationKind {
        self.operation
    }

    #[must_use]
    pub const fn level(&self) -> AttemptRecoveryLevel {
        self.level
    }

    #[must_use]
    pub const fn in_flight_lease(&self) -> Option<Duration> {
        self.in_flight_lease
    }

    #[must_use]
    pub const fn max_resolution_time(&self) -> Option<Duration> {
        self.max_resolution_time
    }
}

/// Everything a backend declares about attempt recovery.
///
/// Built only through [`AttemptRecoveryCapabilities::declare`], which is where the durations are
/// checked. A declaration whose in-flight lease outlives the retention that is supposed to
/// guarantee the status is not a weaker guarantee; it is a false one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttemptRecoveryCapabilities {
    operations: Vec<AttemptRecoveryOperationCapability>,
    backend_incarnation: BackendIncarnationId,
    recovery_domain: AttemptRecoveryDomainId,
    recoverable_incarnations: Vec<BackendIncarnationId>,
    status_retention: Duration,
}

impl AttemptRecoveryCapabilities {
    /// Takes a declaration and checks it, or says exactly which clause is false.
    pub fn declare(
        operations: Vec<AttemptRecoveryOperationCapability>,
        backend_incarnation: BackendIncarnationId,
        recovery_domain: AttemptRecoveryDomainId,
        recoverable_incarnations: Vec<BackendIncarnationId>,
        status_retention: Duration,
    ) -> ExecutorResult<Self> {
        if status_retention.is_zero() {
            return Err(ExecutorRefusal::RecoveryDurationNotPositive {
                field: DurationField::StatusRetention,
            });
        }
        let mut seen: Vec<BackendOperationKind> = Vec::new();
        for capability in &operations {
            if seen.contains(&capability.operation) {
                return Err(ExecutorRefusal::DuplicateOperationCapability);
            }
            seen.push(capability.operation);
            if !capability.level.is_durable() {
                continue;
            }
            let level = capability.level.name()?;
            for (field, value) in [
                (DurationField::InFlightLease, capability.in_flight_lease),
                (
                    DurationField::MaxResolutionTime,
                    capability.max_resolution_time,
                ),
            ] {
                let Some(value) = value else {
                    return Err(ExecutorRefusal::RecoveryDurationMissing { field, level });
                };
                if value.is_zero() {
                    return Err(ExecutorRefusal::RecoveryDurationNotPositive { field });
                }
                if value > status_retention {
                    return Err(ExecutorRefusal::RecoveryDurationExceedsRetention {
                        field,
                        value,
                        retention: status_retention,
                    });
                }
            }
        }
        Ok(Self {
            operations,
            backend_incarnation,
            recovery_domain,
            recoverable_incarnations,
            status_retention,
        })
    }

    #[must_use]
    pub fn operations(&self) -> &[AttemptRecoveryOperationCapability] {
        &self.operations
    }

    #[must_use]
    pub const fn backend_incarnation(&self) -> BackendIncarnationId {
        self.backend_incarnation
    }

    #[must_use]
    pub const fn recovery_domain(&self) -> AttemptRecoveryDomainId {
        self.recovery_domain
    }

    #[must_use]
    pub fn recoverable_incarnations(&self) -> &[BackendIncarnationId] {
        &self.recoverable_incarnations
    }

    #[must_use]
    pub const fn status_retention(&self) -> Duration {
        self.status_retention
    }

    #[must_use]
    pub fn capability_for(
        &self,
        operation: BackendOperationKind,
    ) -> Option<&AttemptRecoveryOperationCapability> {
        self.operations
            .iter()
            .find(|capability| capability.operation == operation)
    }

    /// The level for one operation kind.
    ///
    /// A kind with no row is `None`. That is the whole of "a missing entry means `None` and does
    /// not disqualify the backend": the absence is answered here, once, rather than each caller
    /// deciding what a missing row means.
    #[must_use]
    pub fn level_for(&self, operation: BackendOperationKind) -> AttemptRecoveryLevel {
        match self.capability_for(operation) {
            Some(capability) => capability.level,
            None => AttemptRecoveryLevel::None,
        }
    }

    /// What the executor may do about retrying this kind of operation.
    ///
    /// At a durable level the answer comes from the declaration. At `None` it comes from the
    /// replay safety of the operation itself, which is the cautious rule chapter 15 asks for while
    /// no ADR says otherwise.
    pub fn decide_retry(
        &self,
        operation: BackendOperationKind,
    ) -> ExecutorResult<RecoveryDecision> {
        match self.level_for(operation) {
            AttemptRecoveryLevel::DurableAttemptQueryAndDedupe => {
                Ok(RecoveryDecision::RequiresDeduplicatedDispatch)
            }
            AttemptRecoveryLevel::DurableAttemptQuery => Ok(RecoveryDecision::RequiresDurableQuery),
            AttemptRecoveryLevel::None => match operation.replay_safety()? {
                ReplaySafety::ReplaySafe => Ok(RecoveryDecision::ReplayPermitted),
                ReplaySafety::NotReplaySafe => Err(ExecutorRefusal::RetryWithoutDedupe {
                    operation: operation.name()?,
                }),
            },
        }
    }
}

/// What the executor is allowed to do about an attempt that may already have taken effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RecoveryDecision {
    /// The operation is replay-safe, so it may simply be run again.
    ReplayPermitted,
    /// The status must be read out of the recovery domain before anything else happens.
    RequiresDurableQuery,
    /// Only a deduplicated dispatch may proceed.
    RequiresDeduplicatedDispatch,
}

/// The caller's idea of "the same operation", as a content hash.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OperationIdempotencyKey(ContentHash);

impl OperationIdempotencyKey {
    #[must_use]
    pub const fn new(hash: ContentHash) -> Self {
        Self(hash)
    }

    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.0
    }
}

impl fmt::Display for OperationIdempotencyKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// The full key an attempt is recorded and queried under.
///
/// All five parts. A key without the incarnation and the domain would ask "did this happen" of
/// whichever provider answered, and the answer of the wrong provider is not evidence.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OperationAttemptKey {
    operation: BackendOperationKind,
    attempt: OperationAttemptId,
    idempotency_key: OperationIdempotencyKey,
    backend_incarnation: BackendIncarnationId,
    recovery_domain: AttemptRecoveryDomainId,
}

impl OperationAttemptKey {
    #[must_use]
    pub const fn new(
        operation: BackendOperationKind,
        attempt: OperationAttemptId,
        idempotency_key: OperationIdempotencyKey,
        backend_incarnation: BackendIncarnationId,
        recovery_domain: AttemptRecoveryDomainId,
    ) -> Self {
        Self {
            operation,
            attempt,
            idempotency_key,
            backend_incarnation,
            recovery_domain,
        }
    }

    #[must_use]
    pub const fn operation(&self) -> BackendOperationKind {
        self.operation
    }

    #[must_use]
    pub const fn attempt(&self) -> OperationAttemptId {
        self.attempt
    }

    #[must_use]
    pub const fn idempotency_key(&self) -> &OperationIdempotencyKey {
        &self.idempotency_key
    }

    #[must_use]
    pub const fn backend_incarnation(&self) -> BackendIncarnationId {
        self.backend_incarnation
    }

    #[must_use]
    pub const fn recovery_domain(&self) -> AttemptRecoveryDomainId {
        self.recovery_domain
    }

    /// The canonical identity of the key, in its own hash domain.
    ///
    /// Deduplication is keyed by this rather than by the attempt identity alone: two attempts of
    /// one idempotency key are two attempts, and one attempt identity in two domains is two keys.
    pub fn identity(&self) -> ExecutorResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.operation.encode(&mut writer);
        writer
            .u64(self.attempt.get())
            .digest(self.idempotency_key.hash())
            .u64(self.backend_incarnation.get())
            .u64(self.recovery_domain.get());
        Ok(writer.finish(schema("executor-operation-attempt-key", 1)?))
    }

    /// The same identity with the incarnation left out.
    ///
    /// This is what a takeover looks the attempt up by: a new incarnation answering for an old
    /// one's attempt is answering about the same operation, not about its own.
    pub fn portable_identity(&self) -> ExecutorResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.operation.encode(&mut writer);
        writer
            .u64(self.attempt.get())
            .digest(self.idempotency_key.hash())
            .u64(self.recovery_domain.get());
        // The name is a domain separator and it also has to fit the ABI's schema-name field, which
        // is thirty-two bytes. `executor-operation-attempt-portable-key` is thirty-nine, so every
        // attempt key built for the wire was refused — the identity a dedupe and a recovery lookup
        // are keyed by could not cross at all. Shortened here rather than by widening the wire
        // form, which is an ABI layout change and belongs with the backends that read it.
        Ok(writer.finish(schema("executor-attempt-portable-key", 1)?))
    }
}

impl fmt::Display for OperationAttemptKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} {} in {} of {}",
            self.operation, self.attempt, self.recovery_domain, self.backend_incarnation
        )
    }
}

/// The immutable record a provider writes before it dispatches.
///
/// Immutable is the operative word. The resolution deadline of every later status is derived from
/// this record, so a restart cannot extend an attempt's budget by writing a newer start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttemptStartRecord {
    attempt: OperationAttemptKey,
    started_sequence: RecoveryDomainSequence,
    started_at: SecureTimestamp,
    max_resolution_time: Duration,
    canonical_hash: ContentHash,
}

impl AttemptStartRecord {
    /// Writes down the start of an attempt, refusing a time from another domain and a budget of
    /// zero.
    pub fn open(
        attempt: OperationAttemptKey,
        started_sequence: RecoveryDomainSequence,
        started_at: SecureTimestamp,
        max_resolution_time: Duration,
        canonical_hash: ContentHash,
    ) -> ExecutorResult<Self> {
        if started_at.domain() != attempt.recovery_domain() {
            return Err(ExecutorRefusal::RecoveryCertificateForeign {
                expected: attempt.recovery_domain(),
                found: started_at.domain(),
            });
        }
        if max_resolution_time.is_zero() {
            return Err(ExecutorRefusal::RecoveryDurationNotPositive {
                field: DurationField::MaxResolutionTime,
            });
        }
        Ok(Self {
            attempt,
            started_sequence,
            started_at,
            max_resolution_time,
            canonical_hash,
        })
    }

    #[must_use]
    pub const fn attempt(&self) -> &OperationAttemptKey {
        &self.attempt
    }

    #[must_use]
    pub const fn started_sequence(&self) -> RecoveryDomainSequence {
        self.started_sequence
    }

    #[must_use]
    pub const fn started_at(&self) -> SecureTimestamp {
        self.started_at
    }

    #[must_use]
    pub const fn max_resolution_time(&self) -> Duration {
        self.max_resolution_time
    }

    /// The hash of the operation body this attempt is an attempt at.
    #[must_use]
    pub const fn canonical_hash(&self) -> &ContentHash {
        &self.canonical_hash
    }

    /// The deadline, derived here and nowhere else.
    pub fn resolution_deadline(&self) -> ExecutorResult<DurableRecoveryDeadline> {
        Ok(DurableRecoveryDeadline::at(
            self.started_at.checked_add(self.max_resolution_time)?,
        ))
    }

    /// The address this record is stored under, computed from the record.
    pub fn content_address(&self) -> ExecutorResult<ContentAddress<Self>> {
        let mut writer = CanonicalWriter::new();
        writer
            .digest(&self.attempt.identity()?)
            .u64(self.started_sequence.get())
            .u64(self.started_at.domain().get())
            .u64(self.started_at.micros_since_domain_epoch())
            .u128(self.max_resolution_time.as_micros())
            .digest(&self.canonical_hash);
        Ok(ContentAddress::in_domain(
            writer.finish(schema("executor-attempt-start-record", 1)?),
        )?)
    }
}

/// What happens to a non-terminal attempt when another incarnation takes the domain over.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum AttemptTakeoverSemantics {
    /// The new incarnation inherits the start record, the sequence and the remaining deadline,
    /// unchanged.
    PortableWithinRecoveryDomain,
    /// The new incarnation publishes `Ambiguous` at once for every non-terminal attempt of the old
    /// one, rather than pretending the attempt is still in flight.
    AmbiguousOnProviderTakeover,
}

impl AttemptTakeoverSemantics {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PortableWithinRecoveryDomain => "portable-within-recovery-domain",
            Self::AmbiguousOnProviderTakeover => "ambiguous-on-provider-takeover",
        }
    }

    pub fn parse(text: &str) -> ExecutorResult<Self> {
        match text {
            "portable-within-recovery-domain" => Ok(Self::PortableWithinRecoveryDomain),
            "ambiguous-on-provider-takeover" => Ok(Self::AmbiguousOnProviderTakeover),
            _ => Err(ExecutorRefusal::UnknownVariant {
                subject: VariantSubject::AttemptTakeoverSemantics,
            }),
        }
    }
}

impl fmt::Display for AttemptTakeoverSemantics {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The lease an `InFlight` status stands on.
///
/// The only constructor derives every time-bearing field from an immutable start record. There is
/// no way to build one whose resolution deadline says something the start record does not, which
/// is what "the resolution deadline follows from the immutable start record" has to mean.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttemptInFlightLease {
    id: AttemptInFlightLeaseId,
    backend_incarnation: BackendIncarnationId,
    recovery_domain: AttemptRecoveryDomainId,
    start_record: ContentAddress<AttemptStartRecord>,
    lease_sequence: RecoveryDomainSequence,
    valid_until: DurableRecoveryDeadline,
    resolution_deadline: DurableRecoveryDeadline,
    takeover: AttemptTakeoverSemantics,
}

impl AttemptInFlightLease {
    /// Derives a lease from the record that started the attempt.
    ///
    /// `answering_incarnation` is the incarnation that is answering now, which may differ from the
    /// one in the start record: that difference is precisely a takeover.
    pub fn from_start_record(
        record: &AttemptStartRecord,
        answering_incarnation: BackendIncarnationId,
        in_flight_lease: Duration,
        takeover: AttemptTakeoverSemantics,
    ) -> ExecutorResult<Self> {
        if in_flight_lease.is_zero() {
            return Err(ExecutorRefusal::RecoveryDurationNotPositive {
                field: DurationField::InFlightLease,
            });
        }
        let address = record.content_address()?;
        let id = lease_identity(&address)?;
        Ok(Self {
            id,
            backend_incarnation: answering_incarnation,
            recovery_domain: record.attempt().recovery_domain(),
            start_record: address,
            lease_sequence: record.started_sequence(),
            valid_until: DurableRecoveryDeadline::at(
                record.started_at().checked_add(in_flight_lease)?,
            ),
            resolution_deadline: record.resolution_deadline()?,
            takeover,
        })
    }

    #[must_use]
    pub const fn id(&self) -> AttemptInFlightLeaseId {
        self.id
    }

    #[must_use]
    pub const fn backend_incarnation(&self) -> BackendIncarnationId {
        self.backend_incarnation
    }

    #[must_use]
    pub const fn recovery_domain(&self) -> AttemptRecoveryDomainId {
        self.recovery_domain
    }

    #[must_use]
    pub const fn start_record(&self) -> &ContentAddress<AttemptStartRecord> {
        &self.start_record
    }

    #[must_use]
    pub const fn lease_sequence(&self) -> RecoveryDomainSequence {
        self.lease_sequence
    }

    #[must_use]
    pub const fn valid_until(&self) -> DurableRecoveryDeadline {
        self.valid_until
    }

    #[must_use]
    pub const fn resolution_deadline(&self) -> DurableRecoveryDeadline {
        self.resolution_deadline
    }

    #[must_use]
    pub const fn takeover(&self) -> AttemptTakeoverSemantics {
        self.takeover
    }
}

/// A lease identity that survives a restart, because it is derived from the start record and not
/// from a counter a process keeps.
fn lease_identity(
    address: &ContentAddress<AttemptStartRecord>,
) -> ExecutorResult<AttemptInFlightLeaseId> {
    let digest = address.hash().digest();
    let mut raw = 0u64;
    for byte in digest.iter().take(8) {
        raw = (raw << 8) | u64::from(*byte);
    }
    AttemptInFlightLeaseId::new(raw | 1)
}

/// A terminal answer about an attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AttemptResolution {
    Succeeded(ContentHash),
    Failed(BackendError),
}

/// What a provider says about an attempt.
///
/// Five values, and three of them are not answers: `Unknown`, `InFlight` and `Ambiguous` all mean
/// "not yet, and not this". [`BackendAttemptStatus::resolution`] is the only way to get a terminal
/// answer out, and it refuses all three rather than picking one.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BackendAttemptStatus {
    /// Nothing durable is known. Never a success, never a failure, never a dedupe decision — and
    /// that stays true after the retention window, when it is still `Unknown`.
    Unknown,
    InFlight(AttemptInFlightLease),
    Succeeded(ContentHash),
    Failed(BackendError),
    Ambiguous,
}

impl BackendAttemptStatus {
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::InFlight(_) => "in-flight",
            Self::Succeeded(_) => "succeeded",
            Self::Failed(_) => "failed",
            Self::Ambiguous => "ambiguous",
        }
    }

    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        matches!(self, Self::Succeeded(_) | Self::Failed(_))
    }

    /// Reads a status name out of text, refusing every one that cannot stand alone.
    ///
    /// `in-flight` is refused because an in-flight status without its lease is not a status this
    /// contract has; `succeeded` and `failed` are refused because they carry a result nobody sent.
    pub fn parse(text: &str) -> ExecutorResult<Self> {
        match text {
            "unknown" => Ok(Self::Unknown),
            "ambiguous" => Ok(Self::Ambiguous),
            "in-flight" => Err(ExecutorRefusal::InFlightWithoutLease),
            _ => Err(ExecutorRefusal::UnknownVariant {
                subject: VariantSubject::BackendAttemptStatus,
            }),
        }
    }

    /// The terminal answer, or a refusal naming why there is not one.
    pub fn resolution(&self) -> ExecutorResult<AttemptResolution> {
        match self {
            Self::Succeeded(hash) => Ok(AttemptResolution::Succeeded(hash.clone())),
            Self::Failed(error) => Ok(AttemptResolution::Failed(*error)),
            Self::Unknown => Err(ExecutorRefusal::UnknownStatusNotResolvable),
            Self::InFlight(_) => Err(ExecutorRefusal::AttemptNotTerminal {
                status: "in-flight",
            }),
            Self::Ambiguous => Err(ExecutorRefusal::AttemptNotTerminal {
                status: "ambiguous",
            }),
        }
    }
}

impl fmt::Display for BackendAttemptStatus {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Where a recovery domain is, as the domain itself says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveryDomainPosition {
    domain: AttemptRecoveryDomainId,
    sequence: RecoveryDomainSequence,
    observed_at: SecureTimestamp,
    certificate: RecoveryDomainCertificate,
}

impl RecoveryDomainPosition {
    /// Assembles a position, refusing one whose parts come from different domains.
    pub fn observed(
        sequence: RecoveryDomainSequence,
        observed_at: SecureTimestamp,
        certificate: RecoveryDomainCertificate,
    ) -> ExecutorResult<Self> {
        let domain = certificate.domain();
        if observed_at.domain() != domain {
            return Err(ExecutorRefusal::RecoveryCertificateForeign {
                expected: domain,
                found: observed_at.domain(),
            });
        }
        if certificate.sequence() != sequence {
            return Err(ExecutorRefusal::RecoverySequenceExhausted { at: sequence.get() });
        }
        Ok(Self {
            domain,
            sequence,
            observed_at,
            certificate,
        })
    }

    #[must_use]
    pub const fn domain(&self) -> AttemptRecoveryDomainId {
        self.domain
    }

    #[must_use]
    pub const fn sequence(&self) -> RecoveryDomainSequence {
        self.sequence
    }

    #[must_use]
    pub const fn observed_at(&self) -> SecureTimestamp {
        self.observed_at
    }

    #[must_use]
    pub const fn certificate(&self) -> &RecoveryDomainCertificate {
        &self.certificate
    }
}

/// The optional recovery half of a backend.
///
/// A backend that offers none of this is a legal backend; the executor then picks its recovery by
/// the replay safety of the operation. A backend that offers it must offer the whole group its
/// declared level names, which is the list in [`crate::abi::RECOVERY_FUNCTIONS`].
pub trait BackendAttemptRecovery: Send + Sync {
    fn recovery_position(&self) -> ExecutorResult<RecoveryDomainPosition>;

    fn query_attempt(&self, key: &OperationAttemptKey) -> ExecutorResult<BackendAttemptStatus>;

    fn dispatch_deduplicated(
        &self,
        key: OperationAttemptKey,
        operation: BackendOperation,
    ) -> ExecutorResult<ExecutionTicket>;
}
