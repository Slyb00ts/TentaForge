// =============================================================================
// File: dispatch.rs
// Description: The at-least-once outbox loop: a token per attempt, a cursor that only moves
//              forward, deduplication by request and sequence, and collection only after a durable
//              acknowledgement.
// Example: let sent = dispatcher.dispatch(&mut store, request, admission)?;
// =============================================================================

//! Chapter 21.2 makes output at-least-once with an outbox, and `TF-P02-019` builds the loop that
//! reads it. Four properties have to hold together, and each is a different mechanism.
//!
//! **Nothing is sent that a commit did not make durable.** The dispatcher's only source is
//! [`crate::store::StepCommitStore::committed_outbox`]. There is no method here that takes a
//! fragment, so a caller holding text it has just produced has no way to hand it to the transport.
//!
//! **Every attempt is authorised on its own.** [`OutboxDispatcher::dispatch`] takes an
//! `AdmissionBinding` by value, for `OutboxDispatch` and no other operation. The token from the
//! commit that produced the text does not carry over: it was spent on the commit.
//!
//! **A repeat is not a second thing.** The transport may deliver twice; what may not happen is two
//! logical contents under one sequence. [`Delivery`] carries the pair a receiver deduplicates on,
//! and [`OutboxDispatcher::dispatch`] is idempotent with respect to what has been acknowledged.
//!
//! **An ambiguous cursor ends the request.** A client that says it took sequence 9 when the outbox
//! holds through 6 is a client whose position nobody knows. Chapter 33's rule is that this is a
//! terminal error, and [`crate::error::StepCommitRefusal::AmbiguousAckCursor`] is that rule; the
//! flow does not resume "from the safest place", because there is no safe place to resume from.

use crate::consumption::AdmissionConsumption;
use crate::error::{StepCommitRefusal, StepCommitResult};
use crate::identity::OutputSequence;
use crate::outbox::{OutputAckCursor, StepOutboxRecord};
use crate::store::StepCommitStore;
use std::collections::BTreeSet;
use tenta_core_types::{RequestId, SecureClock, StepDurabilityClass};
use tenta_security::{AdmissionBinding, AuthorizedOperationKind};

/// One thing handed to the transport.
///
/// The pair `(request, sequence)` is what a receiver deduplicates on, and it is in the type so a
/// transport cannot be handed content without it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Delivery {
    request: RequestId,
    sequence: OutputSequence,
    text: String,
    /// The part of this delivery that is a thinking model's reasoning rather than its reply.
    ///
    /// Empty for every delivery of a run with no declared reasoning span, which is every run this
    /// tree made before `TF-P02-022` round 3 and every run of a model that does not think. The
    /// division is made once, by `tenta_serving::reasoning::ReasoningSplitter`, and travels here so
    /// that a transport writing a wire format with two fields does not have to make it again — and
    /// so that two transports of the same run cannot make it differently.
    ///
    /// It is a second string rather than a marker offset into [`Self::text`] because the closing
    /// marker is **removed**: an offset into text that no longer contains it is an index that goes
    /// wrong the first time somebody trusts it.
    reasoning: String,
    /// The function calls that were complete with this delivery, in order: found in the reply by whoever divides it, and
    /// taken out of [`Self::text`].
    calls: Vec<ParsedToolCall>,
}

/// One function call found in an answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    /// The function called.
    pub name: String,
    /// The arguments as one compact JSON object, ready to be the `arguments` string of the wire.
    pub arguments: String,
}

impl Delivery {
    /// One delivery of ordinary text: no reasoning, which is the ordinary case.
    #[must_use]
    pub fn of(request: RequestId, sequence: OutputSequence, text: String) -> Self {
        Self::split(request, sequence, String::new(), text, Vec::new())
    }

    /// The same delivery, divided into the model's thinking, its reply and the function calls it made.
    ///
    /// Any part may be empty. All empty is a real delivery and not an error: a step whose text
    /// was entirely the first half of a closing marker has nothing to hand over *yet*, and the
    /// sequence still has to be delivered so that a receiver's cursor and the outbox's agree.
    #[must_use]
    pub fn split(
        request: RequestId,
        sequence: OutputSequence,
        reasoning: String,
        text: String,
        calls: Vec<ParsedToolCall>,
    ) -> Self {
        Self {
            request,
            sequence,
            text,
            reasoning,
            calls,
        }
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn sequence(&self) -> OutputSequence {
        self.sequence
    }

    /// The reply half. For a run with no reasoning span this is the whole of the text.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The thinking half, empty when there is none.
    #[must_use]
    pub fn reasoning(&self) -> &str {
        &self.reasoning
    }

    /// The function calls complete with this delivery, after its text.
    #[must_use]
    pub fn calls(&self) -> &[ParsedToolCall] {
        &self.calls
    }

    /// The deduplication key, as a receiver holds it.
    #[must_use]
    pub const fn key(&self) -> (u64, u64) {
        (self.request.get(), self.sequence.get())
    }
}

/// Where a transport put a delivery.
///
/// A transport that cannot say is `Unknown`, and the loop treats that as not delivered — which is
/// what makes the transport at-least-once rather than at-most-once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DeliveryOutcome {
    Delivered,
    Unknown,
}

/// Where output goes.
pub trait OutputTransport {
    /// Sends one delivery. A transport that repeats is behaving correctly.
    fn send(&mut self, delivery: &Delivery) -> DeliveryOutcome;

    /// **Whether the other end has gone**, so the run feeding it can stop.
    ///
    /// A transport that cannot tell answers `false`, which is what every transport without a
    /// socket behind it is. One that can answers `true` once its peer has closed or a write has
    /// failed, and a driver that sees it ends that request instead of generating a long answer
    /// nobody will read. It must be cheap: a driver asks every turn.
    fn peer_gone(&mut self) -> bool {
        false
    }
}

/// A transport that keeps everything it was given, including repeats.
#[derive(Debug, Default)]
pub struct RecordingTransport {
    sent: Vec<Delivery>,
    fail_from: Option<u64>,
}

impl RecordingTransport {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The same transport, unable to deliver from `sequence` on. A partition, as the loop sees one.
    #[must_use]
    pub const fn failing_from(mut self, sequence: u64) -> Self {
        self.fail_from = Some(sequence);
        self
    }

    #[must_use]
    pub fn sent(&self) -> &[Delivery] {
        &self.sent
    }

    /// The distinct logical contents delivered, by deduplication key.
    ///
    /// A receiver that deduplicates sees this. If two different texts ever arrive under one key the
    /// map holds the first and the test that compares the counts fails.
    #[must_use]
    pub fn deduplicated(&self) -> Vec<(u64, u64, String)> {
        let mut seen = BTreeSet::new();
        let mut kept = Vec::new();
        for delivery in &self.sent {
            if seen.insert(delivery.key()) {
                kept.push((
                    delivery.request().get(),
                    delivery.sequence().get(),
                    delivery.text().to_owned(),
                ));
            }
        }
        kept
    }
}

impl OutputTransport for RecordingTransport {
    fn send(&mut self, delivery: &Delivery) -> DeliveryOutcome {
        if self
            .fail_from
            .is_some_and(|from| delivery.sequence().get() >= from)
        {
            return DeliveryOutcome::Unknown;
        }
        self.sent.push(delivery.clone());
        DeliveryOutcome::Delivered
    }
}

/// Where one attempt starts reading the outbox.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Resume {
    /// Everything the client has not acknowledged. The retry shape.
    AcknowledgementCursor,
    /// Everything that has not yet left. The streaming shape.
    WhatHasLeft,
}

/// The outbox dispatch loop of one request.
#[derive(Debug)]
pub struct OutboxDispatcher {
    request: RequestId,
    collected: BTreeSet<u64>,
    attempts: usize,
    /// The highest sequence this dispatcher has already handed to a transport, contiguously.
    ///
    /// Read by [`Self::stream`] and by nothing else. It is **not** a second acknowledgement cursor
    /// and it does not license collection: only [`Self::acknowledge`] moves what the store records
    /// and only that plus the request's unambiguous end lets [`Self::collect`] reclaim anything.
    /// What it is, is the answer to "has this fragment ever left" — which is the question a
    /// streaming caller asks after each commit, and a question the acknowledgement cursor cannot
    /// answer because the client has not spoken yet.
    ///
    /// It advances only past a delivery the transport accounted for, so a `Unknown` leaves it where
    /// it was and the next streaming attempt offers that sequence again.
    streamed_through: Option<OutputSequence>,
    /// How the request ended, once it has. The second half of the collection rule.
    outcome: Option<crate::flow::FlowOutcome>,
}

impl OutboxDispatcher {
    #[must_use]
    pub fn new(request: RequestId) -> Self {
        Self {
            request,
            collected: BTreeSet::new(),
            attempts: 0,
            streamed_through: None,
            outcome: None,
        }
    }

    /// Records how the request ended.
    ///
    /// Chapter 21.2 allows collection after a durable acknowledgement **or** after the request has
    /// unambiguously ended. Without this the second disjunct has nothing to read, and a finished
    /// request whose client is gone can never have its outbox reclaimed.
    pub fn terminate(&mut self, outcome: crate::flow::FlowOutcome) {
        self.outcome = Some(outcome);
    }

    /// How the request ended, if it has.
    #[must_use]
    pub const fn outcome(&self) -> Option<&crate::flow::FlowOutcome> {
        self.outcome.as_ref()
    }

    /// How many dispatch attempts were made. Each one spent its own token.
    #[must_use]
    pub const fn attempts(&self) -> usize {
        self.attempts
    }

    /// The highest sequence this dispatcher has handed over, contiguously.
    #[must_use]
    pub const fn streamed_through(&self) -> Option<OutputSequence> {
        self.streamed_through
    }

    /// One dispatch attempt, from just past the acknowledgement cursor.
    ///
    /// The token is consumed here: it is for `OutboxDispatch` and this attempt, and there is
    /// nothing left of it afterwards to authorise a second.
    ///
    /// This is the **retry** shape: it offers everything the client has not acknowledged,
    /// including what a transport already accepted, because a transport's acceptance is not a
    /// client's receipt. [`Self::stream`] is the other shape.
    pub fn dispatch<S: StepCommitStore + ?Sized, T: OutputTransport + ?Sized>(
        &mut self,
        store: &S,
        transport: &mut T,
        admission: AdmissionBinding,
        consumption: &mut AdmissionConsumption,
        clock: &dyn SecureClock,
    ) -> StepCommitResult<Vec<Delivery>> {
        self.attempt(
            store,
            transport,
            admission,
            consumption,
            clock,
            Resume::AcknowledgementCursor,
        )
    }

    /// One streaming attempt: what has been committed since this dispatcher last handed something
    /// over, and nothing before it.
    ///
    /// **Why this exists, since 2026-08-25.** Chapter 38.1 puts the emission at step 21, *inside*
    /// the decode loop, so a serving caller dispatches after every commit. Driving
    /// [`Self::dispatch`] that way is correct and quadratic: with no acknowledgement from the
    /// client the cursor never moves, so the attempt taken after commit `n` re-offers sequences
    /// `1..n` before it offers `n`. That is not only wasted work — it lands *inside* the interval
    /// between two handovers, so the very quantity the streaming emission exists to measure would
    /// grow linearly with the token index.
    ///
    /// Nothing about the outbox contract is weakened. One logical content per `OutputSequence` and
    /// deduplication by `(RequestId, OutputSequence)` are unchanged; a delivery the transport could
    /// not account for still stops the attempt and is offered again by the next one; and
    /// **nothing is collected or reclaimed on the strength of this** — [`Self::collect`] still
    /// requires a durable acknowledgement or an unambiguous end, so a client that comes back after
    /// a partition still gets everything it never acknowledged through [`Self::dispatch`].
    pub fn stream<S: StepCommitStore + ?Sized, T: OutputTransport + ?Sized>(
        &mut self,
        store: &S,
        transport: &mut T,
        admission: AdmissionBinding,
        consumption: &mut AdmissionConsumption,
        clock: &dyn SecureClock,
    ) -> StepCommitResult<Vec<Delivery>> {
        self.attempt(
            store,
            transport,
            admission,
            consumption,
            clock,
            Resume::WhatHasLeft,
        )
    }

    fn attempt<S: StepCommitStore + ?Sized, T: OutputTransport + ?Sized>(
        &mut self,
        store: &S,
        transport: &mut T,
        admission: AdmissionBinding,
        consumption: &mut AdmissionConsumption,
        clock: &dyn SecureClock,
        resume: Resume,
    ) -> StepCommitResult<Vec<Delivery>> {
        if admission.operation() != AuthorizedOperationKind::OutboxDispatch {
            return Err(StepCommitRefusal::Authorization(
                tenta_security::SecurityRefusal::AdmissionForAnotherOperation {
                    expected: AuthorizedOperationKind::OutboxDispatch,
                    found: admission.operation(),
                },
            ));
        }
        // Spent, not dropped. Until 2026-08-25 this line was `drop(admission);` after the operation
        // kind was checked and nothing else: a linear token silently discarded, recorded in
        // `AbandonedAdmissions` as issued and never used, with no `OperationIntent` anywhere for a
        // recovery to read. The consumption is the authoritative store's, it is durable because
        // that store's kind says so, and it takes the live authorization check inside its own
        // transaction — which is why nothing here re-checks the epoch or the expiry.
        //
        // It happens **before** the first delivery. The token authorises the attempt, so an attempt
        // whose token could not be spent must not put a byte on the wire.
        let _spent = consumption.consume(admission, clock)?;
        self.attempts += 1;

        let record = store.request_record(self.request)?;
        let cursor = record.acknowledged();
        // The floor this attempt resumes from. A retry reads the client's cursor and nothing else;
        // a streaming attempt takes the later of that cursor and what has already left, because
        // offering a fragment a second time inside a decode loop measures the loop rather than the
        // engine.
        let resume_past = match resume {
            Resume::AcknowledgementCursor => cursor.sequence(),
            Resume::WhatHasLeft => match (cursor.sequence(), self.streamed_through) {
                (Some(taken), Some(left)) => Some(taken.max(left)),
                (taken, left) => taken.or(left),
            },
        };
        // Only the tail past the floor: everything at or before it is skipped by the loop below,
        // and reading it to skip it is what made a token's delivery cost the tokens before it.
        let outbox = store.committed_outbox_after(self.request, resume_past)?;
        let mut sent = Vec::new();
        for entry in &outbox {
            for delivery in Self::deliveries_of(entry)? {
                // Nothing is offered to a client that the request record does not account for as
                // committed. `committed_through` moves inside the commit transaction, so a delivery
                // past it is a delivery whose commit is not in the store — the one shape in which
                // text could be emitted ahead of the step that produced it.
                match record.committed_through() {
                    Some(committed) if delivery.sequence() <= committed => {}
                    _ => {
                        return Err(StepCommitRefusal::EmissionBeforeCommit {
                            sequence: delivery.sequence().get(),
                        });
                    }
                }
                // Resume from the floor: everything at or before it was taken.
                if let Some(taken) = resume_past
                    && delivery.sequence() <= taken
                {
                    continue;
                }
                if self.collected.contains(&delivery.sequence().get()) {
                    continue;
                }
                match transport.send(&delivery) {
                    DeliveryOutcome::Delivered => {
                        // Contiguous by construction: the loop walks the outbox in sequence order
                        // and returns at the first delivery it cannot account for, so nothing past
                        // a hole is ever recorded here.
                        self.streamed_through = Some(match self.streamed_through {
                            Some(left) => left.max(delivery.sequence()),
                            None => delivery.sequence(),
                        });
                        sent.push(delivery);
                    }
                    // Nobody knows whether it arrived, so the loop stops here rather than sending
                    // past a hole. The next attempt starts from the cursor again.
                    DeliveryOutcome::Unknown => return Ok(sent),
                }
            }
        }
        Ok(sent)
    }

    /// Records the client's acknowledgement, refusing one the outbox cannot account for.
    ///
    /// The store's cursor rules do the ordering; what is added here is the terminal reading of a
    /// refusal. A cursor that retreated, skipped or ran past the committed output is not a cursor
    /// this loop can resume from, and the request ends.
    pub fn acknowledge<S: StepCommitStore + ?Sized>(
        &mut self,
        store: &mut S,
        cursor: OutputAckCursor,
    ) -> StepCommitResult<OutputAckCursor> {
        let reported = cursor.sequence().map_or(0, OutputSequence::get);
        store
            .acknowledge(self.request, cursor)
            .map_err(|_| StepCommitRefusal::AmbiguousAckCursor {
                request: self.request,
                reported,
            })
    }

    /// Collects one outbox record.
    ///
    /// The rule has two disjuncts and both are here. Either the acknowledgement has reached the
    /// medium the class demands — which the **store** answers, from its persisted cursor, rather
    /// than a flag a caller set — or the request has ended unambiguously, in which case there is no
    /// client left to acknowledge anything and holding the record forever reclaims nothing.
    pub fn collect<S: StepCommitStore + ?Sized>(
        &mut self,
        store: &S,
        sequence: OutputSequence,
    ) -> StepCommitResult<()> {
        let record = store.request_record(self.request)?;
        let class = record.durability();
        let acknowledged = record
            .acknowledged()
            .sequence()
            .is_some_and(|taken| sequence <= taken);
        let durable_enough = acknowledged
            && match class {
                StepDurabilityClass::Ephemeral => true,
                StepDurabilityClass::DurableLocal | StepDurabilityClass::DurableReplicated => store
                    .durably_acknowledged(self.request)?
                    .is_some_and(|taken| sequence <= taken),
            };
        // The second disjunct. An ambiguous ending is not an unambiguous one, so it does not
        // license collection: that is the case where nobody knows what the client saw.
        let ended = self
            .outcome
            .as_ref()
            .is_some_and(crate::flow::FlowOutcome::is_unambiguous);
        if !durable_enough && !ended {
            return Err(StepCommitRefusal::OutboxGcBeforeDurableAck {
                sequence: sequence.get(),
                class,
            });
        }
        self.collected.insert(sequence.get());
        Ok(())
    }

    /// The sequences collected.
    #[must_use]
    pub fn collected(&self) -> Vec<u64> {
        self.collected.iter().copied().collect()
    }

    /// The deliveries one outbox record carries, one per sequence.
    fn deliveries_of(record: &StepOutboxRecord) -> StepCommitResult<Vec<Delivery>> {
        let mut deliveries = Vec::new();
        let first = record.first_sequence().get();
        for (offset, fragment) in record.fragments().iter().enumerate() {
            let raw = first
                .checked_add(offset as u64)
                .ok_or(StepCommitRefusal::SequenceExhausted)?;
            let sequence = OutputSequence::new(raw)?;
            let text = match fragment {
                crate::outbox::StepOutputFragment::TokenText(text) => text.text().to_owned(),
                // An artifact is content-addressed and its bytes are not in the record. The loop
                // carries its address, because a loop that resolved it would be reading a store
                // that is not the outbox.
                crate::outbox::StepOutputFragment::Artifact(artifact) => {
                    format!("{}@{}", artifact.kind(), artifact.version())
                }
            };
            deliveries.push(Delivery::of(record.request(), sequence, text));
        }
        Ok(deliveries)
    }
}
