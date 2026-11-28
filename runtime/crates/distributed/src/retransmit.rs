// =============================================================================
// File: retransmit.rs
// Description: Replaying the pending outbox from cursor+1, without inventing a continuation.
// Example: let batch = retransmitter.after_source_loss()?;
// =============================================================================

//! Chapter 29 and chapter 30 together: the transport is at-least-once, one logical content lives at
//! one `OutputSequence` and is immutable after commit, the client deduplicates on
//! `(RequestId, OutputSequence)`, and a cursor that cannot be established unambiguously ends the
//! request with an error instead of a promise of exactly-once.
//!
//! So this holds the pending range and hands back **the records that are already there**. There is
//! no path here that produces content: a retransmission is the same reference, the same range and
//! the same checksum, from `first_unacked`.

use crate::error::{HandoffError, HandoffErrorKind, HandoffResult};
use crate::outbox::{PendingOutboxRecordRef, PendingUnackedOutbox};
use std::collections::BTreeSet;
use tenta_core_types::RequestId;
use tenta_request_runtime::OutputSequence;

/// One request's replay of its unacknowledged output.
#[derive(Debug)]
pub struct OutboxRetransmitter {
    request: RequestId,
    pending: PendingUnackedOutbox,
    /// Sequences a client has already been given, so a duplicate can be shown to be collapsed
    /// rather than re-emitted under a new content.
    delivered: BTreeSet<u64>,
}

impl OutboxRetransmitter {
    #[must_use]
    pub const fn new(request: RequestId, pending: PendingUnackedOutbox) -> Self {
        Self {
            request,
            pending,
            delivered: BTreeSet::new(),
        }
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn pending(&self) -> &PendingUnackedOutbox {
        &self.pending
    }

    /// The sequence a replay starts at: logically `cursor + 1`.
    ///
    /// `None` means the client has acknowledged everything committed, which is the only case in
    /// which nothing is retransmitted.
    pub fn resume_from(&self) -> HandoffResult<Option<OutputSequence>> {
        self.pending.resume_from()
    }

    /// The records the new owner sends after the source is lost.
    ///
    /// The whole pending range, in order, from `first_unacked`. Not a subset chosen by a heuristic:
    /// the client's cursor is what decides what it keeps, and the owner's job is to make everything
    /// after it available again.
    pub fn after_source_loss(&self) -> HandoffResult<&[PendingOutboxRecordRef]> {
        self.resume_from()?;
        Ok(self.pending.retransmission())
    }

    /// Records that a sequence reached the client.
    pub fn mark_delivered(&mut self, sequence: OutputSequence) -> HandoffResult<()> {
        if !self.pending.covers(sequence) {
            return Err(HandoffError::new(HandoffErrorKind::PendingOutboxGap {
                expected: self.pending.first_unacked().map_or(0, OutputSequence::get),
                found: sequence.get(),
            }));
        }
        self.delivered.insert(sequence.get());
        Ok(())
    }

    /// Whether `(request, sequence)` is a repeat of something already delivered.
    ///
    /// Both halves of chapter 21.2's key. A sequence from another request is not a duplicate of
    /// this one's, however equal the number is.
    #[must_use]
    pub fn is_duplicate(&self, request: RequestId, sequence: OutputSequence) -> bool {
        request == self.request && self.delivered.contains(&sequence.get())
    }
}
