// =============================================================================
// File: safe_point.rs
// Description: The commit store answering, for the layer below it, whether a committed safe point
//              is the one being stood on.
// Example: CommittedSafePointRef::attested_by(&HeadSafePoint::new(&store, request), hash)?
// =============================================================================

//! `tenta-executor` publishes plan epochs and cannot ask whether a committed safe point happened:
//! the authoritative register is [`crate::store::StepCommitStore`], and this crate already depends
//! on that one. `cargo metadata` for this workspace says so —
//! `tenta-request-runtime -> tenta-executor` — so an edge back is a cycle and Cargo refuses the
//! workspace. The dependency is inverted at the type level instead, exactly as
//! `tenta_executor::authorization::SlotAuthorization` is inverted for admission tokens: the
//! executor names the question, and the layer holding the store answers it.
//!
//! ## What is being attested
//!
//! Not "this commit exists". A commit that exists and is no longer the head is precisely the value
//! that used to pass — a hash replayed out of a chain, or a flow's own anchor left behind by a
//! commit it did not make. Invariant 26 puts a plan change at *a* committed safe point, and the one
//! a request is at is the head's. So [`HeadSafePoint`] compares against the head record and against
//! nothing else, and an older commit of the same request is refused with the reason spelled out.
//!
//! A store with no head for the request — nothing committed yet — attests nothing at all. There is
//! no safe point to stand on before the first commit, and answering "genesis" would be inventing
//! one.

use crate::store::StepCommitStore;
use tenta_core_types::{ContentHash, RequestId};
use tenta_executor::error::{ExecutorRefusal, ExecutorResult};
use tenta_executor::mutation::CommittedSafePointAuthority;

/// One request's head, as the authority on what committed safe point it stands on.
#[derive(Debug)]
pub struct HeadSafePoint<'a, S: StepCommitStore + ?Sized> {
    store: &'a S,
    request: RequestId,
}

impl<'a, S: StepCommitStore + ?Sized> HeadSafePoint<'a, S> {
    #[must_use]
    pub const fn new(store: &'a S, request: RequestId) -> Self {
        Self { store, request }
    }

    fn refuse(&self, reason: String) -> ExecutorRefusal {
        ExecutorRefusal::SafePointNotCommitted {
            authority: CommittedSafePointAuthority::description(self),
            reason,
        }
    }
}

impl<S: StepCommitStore + ?Sized> CommittedSafePointAuthority for HeadSafePoint<'_, S> {
    fn attest_committed_safe_point(&self, commit: &ContentHash) -> ExecutorResult<()> {
        let record = self
            .store
            .request_record(self.request)
            .map_err(|refusal| self.refuse(refusal.to_string()))?;
        let Some(head) = record.head() else {
            return Err(self.refuse(
                "the request has no committed head, so there is no safe point to stand on"
                    .to_owned(),
            ));
        };
        if head.commit_hash() == commit {
            return Ok(());
        }
        // The digest carries its own schema domain, so a hash minted for another kind of object
        // compares unequal here rather than being read as a commit that happened to collide.
        Err(self.refuse(format!(
            "the head is commit {}, and that is not the safe point offered",
            head.commit().get()
        )))
    }

    fn description(&self) -> String {
        format!(
            "{} at request {}",
            self.store.description(),
            self.request.get()
        )
    }
}
