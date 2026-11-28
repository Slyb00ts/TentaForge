// =============================================================================
// File: coordinator.rs
// Description: The only owner of a step transaction: persist, then verify, then commit.
// Example: coordinator.commit(&mut store, draft, descriptor)?
// =============================================================================

//! Chapter 21.2 gives the coordinator one job and one order. It persists what the transaction will
//! need if it dies — the recovery payloads and the not-yet-visible representation payloads — while
//! recording the provisional references that own them, and only then does the store verify the
//! anchor and append the commit.
//!
//! The order matters in one direction only, and it is worth being precise about which. Persisting
//! first and committing second means a crash between them leaves payloads nobody adopted, which is
//! an orphan and is collectable. Committing first would mean a crash leaves a head whose recovery
//! payload is not there, which is a request that cannot be resumed and cannot be told from one that
//! can. One of those is garbage and the other is data loss.

use crate::commit::{StepCommit, StepCommitDraft};
use crate::error::StepCommitResult;
use crate::resume::CanonicalResumeDescriptor;
use crate::store::{StepCommitReceipt, StepCommitStore};
use crate::verify::{VerifiedStepCommit, verify};

/// The owner of the transaction.
///
/// It holds nothing. A coordinator with state would be a second place a request's head lives, and
/// the store is the only one.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepCommitCoordinator;

impl StepCommitCoordinator {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Seals, verifies and commits a step, in that order.
    ///
    /// The view the verifier reads comes from the store and from nowhere else, so a caller cannot
    /// hand the verifier a world that is not the one the commit is about to land in.
    pub fn commit<S: StepCommitStore>(
        &self,
        store: &mut S,
        draft: StepCommitDraft,
        descriptor: CanonicalResumeDescriptor,
    ) -> StepCommitResult<StepCommitReceipt> {
        let commit = StepCommit::seal(draft)?;
        // Idempotence is decided before the anchor, because a retry carries the anchor the original
        // carried and that anchor is no longer the head. Asking the other way round would turn
        // every retry of a committed step into a refusal — and a caller that retried because it
        // never saw the answer would then commit the same work twice under a new identifier.
        if let Some(receipt) = store.repeat(commit.request(), &commit)? {
            return Ok(receipt);
        }
        let verified = {
            let view = store.view(commit.request(), commit.step())?;
            verify(commit, descriptor, &view)?
        };
        store.commit(verified)
    }

    /// Everything up to the store's atomic operation.
    ///
    /// Separated so a test can hold a verified commit and hand it to a store that is about to be
    /// interrupted, which is what the fault-injection harness does.
    pub fn prepare<S: StepCommitStore>(
        &self,
        store: &S,
        draft: StepCommitDraft,
        descriptor: CanonicalResumeDescriptor,
    ) -> StepCommitResult<VerifiedStepCommit> {
        let commit = StepCommit::seal(draft)?;
        let view = store.view(commit.request(), commit.step())?;
        verify(commit, descriptor, &view)
    }
}
