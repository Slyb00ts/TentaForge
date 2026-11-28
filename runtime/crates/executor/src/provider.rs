// =============================================================================
// File: provider.rs
// Description: The recovery provider: the rules of chapter 15 written once, over any
//              recovery-domain store. Where a rule is about time, the time comes from the store.
// Example: provider.query_attempt(&key)?  // Ambiguous once the resolution deadline has passed
// =============================================================================

use crate::error::{DurationField, ExecutorRefusal, ExecutorResult};
use crate::identity::BackendIncarnationId;
use crate::operation::BackendOperation;
use crate::recovery::{
    AttemptInFlightLease, AttemptRecoveryCapabilities, AttemptRecoveryLevel, AttemptStartRecord,
    AttemptTakeoverSemantics, BackendAttemptRecovery, BackendAttemptStatus, OperationAttemptKey,
    RecoveryDomainPosition,
};
use crate::store::RecoveryDomainStore;
use crate::ticket::ExecutionTicket;
use crate::time::SecureTimestamp;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use tenta_core_types::ContentHash;

/// How a deduplicated dispatch actually reaches the executor.
///
/// The recovery contract has no plan in it, and the submission port needs one, so the two are
/// joined here rather than by widening `dispatch_deduplicated` with an argument chapter 15 does
/// not give it. In production this closes over a port and the plan of the published epoch.
pub trait DeduplicatedDispatch: Send + Sync {
    /// Creates the backend effect. Called at most once per `OperationAttemptKey`; that is the
    /// guarantee [`DurableAttemptRecovery`] is responsible for.
    fn dispatch_once(&self, operation: BackendOperation) -> ExecutorResult<ExecutionTicket>;
}

/// A recovery provider over any durable store.
///
/// Every rule of chapter 15's recovery contract lives here, and every one of them is checked
/// against the store rather than against anything the process remembers: the sequence, the time,
/// the recoverable incarnations and the start record all come out of the domain.
pub struct DurableAttemptRecovery<S: RecoveryDomainStore> {
    store: S,
    capabilities: AttemptRecoveryCapabilities,
    incarnation: BackendIncarnationId,
    takeover: AttemptTakeoverSemantics,
    sink: Arc<dyn DeduplicatedDispatch>,
    dispatched: Mutex<BTreeMap<ContentHash, ExecutionTicket>>,
}

impl<S: RecoveryDomainStore> DurableAttemptRecovery<S> {
    /// Binds a provider to a store, refusing a store of another domain than the capabilities name.
    pub fn attach(
        store: S,
        capabilities: AttemptRecoveryCapabilities,
        incarnation: BackendIncarnationId,
        takeover: AttemptTakeoverSemantics,
        sink: Arc<dyn DeduplicatedDispatch>,
    ) -> ExecutorResult<Self> {
        if store.domain() != capabilities.recovery_domain() {
            return Err(ExecutorRefusal::RecoveryDomainForeign {
                expected: capabilities.recovery_domain(),
                found: store.domain(),
            });
        }
        // The declared list of recoverable incarnations is checked against the store's own, which
        // is the only authority on what actually survived. Until this check existed the declared
        // list had no reader at all: a backend could name incarnations its store had never heard of
        // and the executor accepted the claim, then answered `Unknown` for every one of them.
        let backed = store.recoverable_incarnations()?;
        for declared in capabilities.recoverable_incarnations() {
            if !backed.contains(declared) {
                return Err(ExecutorRefusal::RecoverableIncarnationUnbacked {
                    incarnation: *declared,
                });
            }
        }
        Ok(Self {
            store,
            capabilities,
            incarnation,
            takeover,
            sink,
            dispatched: Mutex::new(BTreeMap::new()),
        })
    }

    fn in_flight_lease_for(
        &self,
        key: &OperationAttemptKey,
    ) -> ExecutorResult<std::time::Duration> {
        let level = self.capabilities.level_for(key.operation());
        self.capabilities
            .capability_for(key.operation())
            .and_then(crate::recovery::AttemptRecoveryOperationCapability::in_flight_lease)
            .ok_or(ExecutorRefusal::RecoveryDurationMissing {
                field: DurationField::InFlightLease,
                level: level.name()?,
            })
    }

    fn max_resolution_for(&self, key: &OperationAttemptKey) -> ExecutorResult<std::time::Duration> {
        let level = self.capabilities.level_for(key.operation());
        self.capabilities
            .capability_for(key.operation())
            .and_then(crate::recovery::AttemptRecoveryOperationCapability::max_resolution_time)
            .ok_or(ExecutorRefusal::RecoveryDurationMissing {
                field: DurationField::MaxResolutionTime,
                level: level.name()?,
            })
    }

    /// Whether this provider may answer for the incarnation the key names.
    ///
    /// The list comes from the store. A host-side list would be a claim about durability made by
    /// the party with no way to know it.
    fn may_answer_for(&self, key: &OperationAttemptKey) -> ExecutorResult<bool> {
        if key.recovery_domain() != self.store.domain() {
            return Ok(false);
        }
        if key.backend_incarnation() == self.incarnation {
            return Ok(true);
        }
        Ok(self
            .store
            .recoverable_incarnations()?
            .contains(&key.backend_incarnation()))
    }

    /// Writes the content-addressed start record and reads it back, before anything is dispatched.
    ///
    /// Chapter 15: "Before dispatch, the provider writes a content-addressed `AttemptStartRecord`
    /// into the recovery-domain store." One function for both durable levels, so the precondition cannot be
    /// satisfied on one path and skipped on the other.
    fn record_start(
        &self,
        key: &OperationAttemptKey,
        operation: &BackendOperation,
    ) -> ExecutorResult<AttemptStartRecord> {
        let position = self.store.position()?;
        let record = AttemptStartRecord::open(
            key.clone(),
            position.sequence(),
            position.observed_at(),
            self.max_resolution_for(key)?,
            operation.identity()?,
        )?;
        let address = self.store.put_start_record(&record)?;

        // The record is read back before anything is dispatched. A store that answered the write
        // and kept nothing would otherwise leave a backend effect no domain can be asked about,
        // which is the exact shape of "a retry of a non-idempotent operation without an epoch".
        let Some((stored_address, stored)) = self.store.start_record(key)? else {
            return Err(ExecutorRefusal::StartRecordMissing);
        };
        if stored_address != address || stored != record {
            return Err(ExecutorRefusal::StartRecordMismatch);
        }
        Ok(record)
    }

    /// Dispatch at `DurableAttemptQuery`: recorded before the effect, queryable after a crash.
    ///
    /// The level exists to let a caller ask, after a restart, whether an attempt happened — and
    /// that answer is `Unknown` for every attempt nobody wrote a start record for. Before this
    /// entry point existed, the only path that wrote one was `dispatch_deduplicated`, which refuses
    /// every operation below the dedupe level, so a backend at `DurableAttemptQuery` had its
    /// declaration validated and no way to satisfy it.
    ///
    /// It does not deduplicate, and it does not pretend to: the query level makes no such promise.
    /// What it refuses is a second dispatch under a key the domain already has a record for, which
    /// would leave two backend effects behind one queryable record.
    pub fn dispatch_recorded(
        &self,
        key: OperationAttemptKey,
        operation: BackendOperation,
    ) -> ExecutorResult<ExecutionTicket> {
        let level = self.capabilities.level_for(key.operation());
        if level != AttemptRecoveryLevel::DurableAttemptQuery {
            return Err(ExecutorRefusal::RecordedDispatchWithoutQueryLevel {
                declared: level.name()?,
            });
        }
        if key.recovery_domain() != self.store.domain() {
            return Err(ExecutorRefusal::RecoveryDomainForeign {
                expected: self.store.domain(),
                found: key.recovery_domain(),
            });
        }
        if self.store.outcome(&key)?.is_some() {
            return Err(ExecutorRefusal::AttemptAlreadyResolved);
        }
        if self.store.start_record(&key)?.is_some() {
            return Err(ExecutorRefusal::AttemptAlreadyStarted);
        }
        self.record_start(&key, &operation)?;
        self.sink.dispatch_once(operation)
    }

    /// `InFlight`, but only while the lease it stands on is still valid.
    ///
    /// Chapter 15: a provider may return `InFlight` only with a valid lease. The lease's own
    /// validity is `started_at + in_flight_lease`, which may legally be shorter than the resolution
    /// budget — and when it is, an attempt past its lease and before its deadline is one nothing can
    /// vouch for right now. That is `Ambiguous`, not `InFlight`: an expired lease certified as
    /// valid is the fail-open this rule exists to close.
    fn in_flight(
        &self,
        record: &AttemptStartRecord,
        observed: SecureTimestamp,
    ) -> ExecutorResult<BackendAttemptStatus> {
        let lease = AttemptInFlightLease::from_start_record(
            record,
            self.incarnation,
            self.in_flight_lease_for(record.attempt())?,
            self.takeover,
        )?;
        if lease.valid_until().has_passed(observed)? {
            return Ok(BackendAttemptStatus::Ambiguous);
        }
        Ok(BackendAttemptStatus::InFlight(lease))
    }
}

impl<S: RecoveryDomainStore> BackendAttemptRecovery for DurableAttemptRecovery<S> {
    fn recovery_position(&self) -> ExecutorResult<RecoveryDomainPosition> {
        self.store.position()
    }

    fn query_attempt(&self, key: &OperationAttemptKey) -> ExecutorResult<BackendAttemptStatus> {
        // A provider that cannot prove it holds the durable domain says `Unknown`, and `Unknown`
        // is where the answer stops. It is not turned into a success, a failure or a dedupe
        // decision anywhere below, and no elapsed retention changes that.
        if !self.may_answer_for(key)? {
            return Ok(BackendAttemptStatus::Unknown);
        }
        if let Some(resolution) = self.store.outcome(key)? {
            return Ok(match resolution {
                crate::recovery::AttemptResolution::Succeeded(hash) => {
                    BackendAttemptStatus::Succeeded(hash)
                }
                crate::recovery::AttemptResolution::Failed(error) => {
                    BackendAttemptStatus::Failed(error)
                }
            });
        }
        let Some((_, record)) = self.store.start_record(key)? else {
            return Ok(BackendAttemptStatus::Unknown);
        };

        // The deadline comes out of the immutable start record and the clock out of the store.
        // A restart therefore inherits the remaining budget instead of starting a new one.
        let observed = self.store.position()?.observed_at();
        if record.resolution_deadline()?.has_passed(observed)? {
            return Ok(BackendAttemptStatus::Ambiguous);
        }

        if record.attempt().backend_incarnation() == self.incarnation {
            return self.in_flight(&record, observed);
        }
        match self.takeover {
            AttemptTakeoverSemantics::PortableWithinRecoveryDomain => {
                self.in_flight(&record, observed)
            }
            AttemptTakeoverSemantics::AmbiguousOnProviderTakeover => {
                Ok(BackendAttemptStatus::Ambiguous)
            }
        }
    }

    fn dispatch_deduplicated(
        &self,
        key: OperationAttemptKey,
        operation: BackendOperation,
    ) -> ExecutorResult<ExecutionTicket> {
        let level = self.capabilities.level_for(key.operation());
        if level != AttemptRecoveryLevel::DurableAttemptQueryAndDedupe {
            return Err(ExecutorRefusal::DedupeWithoutDedupeLevel {
                declared: level.name()?,
            });
        }
        if key.recovery_domain() != self.store.domain() {
            return Err(ExecutorRefusal::RecoveryDomainForeign {
                expected: self.store.domain(),
                found: key.recovery_domain(),
            });
        }

        let identity = key.portable_identity()?;
        let mut dispatched = self
            .dispatched
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?;
        if let Some(ticket) = dispatched.get(&identity) {
            return Ok(ticket.clone());
        }
        if self.store.outcome(&key)?.is_some() {
            return Err(ExecutorRefusal::AttemptAlreadyResolved);
        }

        self.record_start(&key, &operation)?;

        let ticket = self.sink.dispatch_once(operation)?;
        dispatched.insert(identity, ticket.clone());
        Ok(ticket)
    }
}
