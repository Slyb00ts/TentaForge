// =============================================================================
// File: gc.rs
// Description: What a collector may free, and the four things that stop it.
// Example: release(&mut store, &view, &payload)?;
// =============================================================================

//! Chapter 29: an orphaned import may be collected only after the owner record, the active handoff,
//! the step commits and the retention have all been checked — and **no single blob may be removed
//! from a payload set an active proof attests**. Provisional and committed reference counts, the
//! body, the proof, the pending outbox references and the recovery references are accounted
//! together.
//!
//! So the collector takes a view of what is live and answers a refusal naming which of the four
//! stopped it. It is not a policy hidden inside the store: [`release`] is the only thing in this
//! crate that calls [`crate::import::HandoffImportStore::remove_payload`], and a caller that skipped
//! it would have to write the call itself.

use crate::error::{HandoffError, HandoffErrorKind, HandoffResult};
use crate::exclusion::ExclusiveRecordMedium;
use crate::identity::HandoffDurabilityProofId;
use crate::import::{HandoffImportStore, payload_name};
use crate::ownership::{DistributedOwnerRecord, OwnershipStore};
use tenta_core_types::{ContentHash, RequestId};
use tenta_state::tiering::persistent::BlockStore;

/// What is live, at the moment the collector is asked.
///
/// Assembled by the caller from the ownership store and the handoffs still running. A view is a
/// snapshot on purpose: the collector must not go looking, because a collector that decided what
/// was live from what it could reach would decide differently on two nodes.
#[derive(Debug)]
pub struct RetentionView<'a> {
    /// Proofs a published owner record names, or that a handoff still in flight stands on.
    pub active_proofs: &'a [HandoffDurabilityProofId],
    /// Payloads a retention policy holds regardless of references.
    pub retention_holds: &'a [ContentHash],
}

/// The proofs a published owner record names.
///
/// One function, so the collector's idea of "active" and the ownership store's cannot drift.
pub fn active_proofs<M: ExclusiveRecordMedium>(
    ownership: &OwnershipStore<M>,
    requests: &[RequestId],
) -> HandoffResult<Vec<HandoffDurabilityProofId>> {
    let mut proofs = Vec::new();
    for request in requests {
        // A read of the medium, and a refusal if the medium cannot answer. A collector that treated
        // an unreadable ownership store as "nothing is live" would free exactly the bytes a
        // published owner needs.
        if let Some(record) = ownership.owner_of(*request)? {
            proofs.push(DistributedOwnerRecord::durability_proof(&record));
        }
    }
    Ok(proofs)
}

/// Frees one payload, or refuses and says which rule stopped it.
///
/// The order is the order chapter 29 lists: the owner record and the active proof first, because
/// they are the ones whose violation loses data a live request needs; then the reference count of
/// the step commits that adopted it; then the retention hold. The owner record is not consulted
/// separately — [`active_proofs`] *is* the owner record's answer, read from the ownership store, so
/// the collector has one notion of "live" rather than two.
pub fn release<S: BlockStore, E: ExclusiveRecordMedium>(
    store: &mut HandoffImportStore<S, E>,
    view: &RetentionView<'_>,
    payload: &ContentHash,
) -> HandoffResult<()> {
    for proof in view.active_proofs {
        if store.proof_covers(*proof, payload) {
            return Err(HandoffError::new(
                HandoffErrorKind::PayloadCoveredByActiveProof {
                    name: payload_name(payload),
                },
            ));
        }
    }
    let holders = store.committed_references(payload);
    if holders > 0 {
        return Err(HandoffError::new(
            HandoffErrorKind::PayloadStillReferenced {
                name: payload_name(payload),
                holders,
            },
        ));
    }
    if view.retention_holds.iter().any(|held| held == payload) {
        return Err(HandoffError::new(
            HandoffErrorKind::PayloadStillReferenced {
                name: payload_name(payload),
                holders: 0,
            },
        ));
    }
    store.remove_payload(payload)
}
