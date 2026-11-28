// =============================================================================
// File: store.rs
// Description: The recovery-domain store this contract is written against. The durable
//              implementation belongs to TF-P02-027; what lives here is the shape its rules are
//              checked on.
// Example: impl RecoveryDomainStore for MyDurableStore { .. }
// =============================================================================

use crate::error::ExecutorResult;
use crate::identity::{AttemptRecoveryDomainId, BackendIncarnationId};
use crate::recovery::{
    AttemptResolution, AttemptStartRecord, OperationAttemptKey, RecoveryDomainPosition,
};
use tenta_core_types::ContentAddress;

/// The durable side of the attempt recovery contract.
///
/// Two rules that are not visible in the signatures and are the reason the trait exists at all:
///
/// - lookups are keyed by [`OperationAttemptKey::portable_identity`], not by the full key. A new
///   incarnation answering for an old one's attempt is answering about the same operation, and a
///   store keyed by the full key would report `Unknown` for every attempt of every incarnation
///   that has since restarted — which is the failure mode that looks like correct fail-closed
///   behaviour and is actually amnesia.
/// - [`RecoveryDomainStore::put_start_record`] is first-writer-wins. A second write of one key
///   returns the first record's address unchanged; it does not replace it. A replaceable start
///   record would let a restart extend an attempt's budget.
pub trait RecoveryDomainStore: Send + Sync {
    /// The domain this store is the store of. Certificates and timestamps are stamped with it.
    fn domain(&self) -> AttemptRecoveryDomainId;

    /// Where the domain is: its sequence, its own time, and the certificate attesting both.
    fn position(&self) -> ExecutorResult<RecoveryDomainPosition>;

    /// The incarnations this store can answer for. It comes out of the store, never out of a host
    /// configuration file: a host that could list them would be asserting a durability it has no
    /// way to know about.
    fn recoverable_incarnations(&self) -> ExecutorResult<Vec<BackendIncarnationId>>;

    /// Writes a start record durably, first-writer-wins, and returns the address it lives under.
    fn put_start_record(
        &self,
        record: &AttemptStartRecord,
    ) -> ExecutorResult<ContentAddress<AttemptStartRecord>>;

    /// Reads back the start record of an attempt, if the domain has one.
    fn start_record(
        &self,
        key: &OperationAttemptKey,
    ) -> ExecutorResult<Option<(ContentAddress<AttemptStartRecord>, AttemptStartRecord)>>;

    /// Publishes a terminal outcome, refusing to replace one already published.
    fn publish_outcome(
        &self,
        key: &OperationAttemptKey,
        resolution: AttemptResolution,
    ) -> ExecutorResult<()>;

    /// The terminal outcome of an attempt, if the domain has one.
    fn outcome(&self, key: &OperationAttemptKey) -> ExecutorResult<Option<AttemptResolution>>;
}
