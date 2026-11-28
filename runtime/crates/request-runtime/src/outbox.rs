// =============================================================================
// File: outbox.rs
// Description: The only place output lives, and the cursor that says how much of it was taken.
// Example: cursor.advanced_to(OutputAckCursor::AcknowledgedThrough(sequence))?
// =============================================================================

//! Output transport is at-least-once, so two properties have to hold at once: nothing is emitted
//! that a commit did not make durable, and nothing is dropped that the client did not acknowledge.
//!
//! The first is why [`StepOutboxRecord`] is the only carrier. A workload payload holding a token,
//! a piece of text or an artifact alongside the outbox record would be a second copy of the same
//! content with a different lifetime, and the verifier refuses it.
//!
//! The second is [`OutputAckCursor`]. It is ordered — `BeforeFirst < AcknowledgedThrough(n)` — and
//! it only moves forward, one sequence at a time with no gaps. A gap is refused rather than
//! interpreted: "acknowledged through 7" arriving when 5 was the last acknowledgement means either
//! the client skipped something or somebody replayed an old stream, and both are questions for a
//! caller rather than for a comparison operator.

use crate::canonical::CanonicalWriter;
use crate::error::{StepCommitRefusal, StepCommitResult};
use crate::identity::OutputSequence;
use std::cmp::Ordering;
use std::fmt;
use tenta_core_types::{ContentHash, RequestId};

/// How much of a request's output the client has taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OutputAckCursor {
    /// Nothing has been acknowledged, unambiguously. Not "sequence zero" — there is no sequence
    /// zero, because [`OutputSequence`] refuses it.
    BeforeFirst,
    AcknowledgedThrough(OutputSequence),
}

impl OutputAckCursor {
    /// The sequence this cursor covers through, if any.
    #[must_use]
    pub const fn sequence(self) -> Option<OutputSequence> {
        match self {
            Self::BeforeFirst => None,
            Self::AcknowledgedThrough(sequence) => Some(sequence),
        }
    }

    /// Moves the cursor forward, refusing a retreat and refusing a gap.
    ///
    /// `next` is where the client says it has got to, and `committed_through` is the last sequence
    /// the outbox actually holds. Acknowledging past what was committed is refused too: a client
    /// cannot acknowledge output that does not exist.
    pub fn advanced_to(
        self,
        next: Self,
        committed_through: Option<OutputSequence>,
    ) -> StepCommitResult<Self> {
        match next.cmp(&self) {
            Ordering::Less => {
                return Err(StepCommitRefusal::AckCursorRetreated {
                    from: self,
                    to: next,
                });
            }
            Ordering::Equal => return Ok(self),
            Ordering::Greater => {}
        }
        let Some(target) = next.sequence() else {
            // `BeforeFirst` is never greater than anything, so this is unreachable through `cmp`
            // and is a refusal rather than an assumption.
            return Err(StepCommitRefusal::AckCursorRetreated {
                from: self,
                to: next,
            });
        };
        let Some(available) = committed_through else {
            return Err(StepCommitRefusal::AckBeyondCommittedOutput {
                acknowledged: target,
                committed: None,
            });
        };
        if target > available {
            return Err(StepCommitRefusal::AckBeyondCommittedOutput {
                acknowledged: target,
                committed: Some(available),
            });
        }
        // A gap: the client claims to have taken n while n-1 was never acknowledged and is not the
        // one immediately after where it was.
        let expected_first = match self.sequence() {
            None => None,
            Some(current) => Some(current.successor()?),
        };
        if let Some(expected) = expected_first
            && target < expected
        {
            return Err(StepCommitRefusal::AckCursorRetreated {
                from: self,
                to: next,
            });
        }
        Ok(next)
    }

    /// Whether this cursor covers the whole committed outbox.
    ///
    /// `BeforeFirst` satisfies it only for an empty outbox, which is the boundary case chapter 21.2
    /// calls out by name: no acknowledgement is a complete acknowledgement exactly when there was
    /// nothing to acknowledge.
    #[must_use]
    pub const fn covers_all(self, committed_through: Option<OutputSequence>) -> bool {
        match (self, committed_through) {
            (Self::BeforeFirst, None) => true,
            (Self::BeforeFirst, Some(_)) => false,
            (Self::AcknowledgedThrough(_), None) => false,
            (Self::AcknowledgedThrough(cursor), Some(last)) => cursor.get() >= last.get(),
        }
    }

    pub(crate) fn write_canonical(self, writer: &mut CanonicalWriter) {
        match self {
            Self::BeforeFirst => writer.text("before-first"),
            Self::AcknowledgedThrough(sequence) => {
                writer.text("acknowledged-through");
                writer.u64(sequence.get());
            }
        }
    }
}

impl PartialOrd for OutputAckCursor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OutputAckCursor {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::BeforeFirst, Self::BeforeFirst) => Ordering::Equal,
            (Self::BeforeFirst, Self::AcknowledgedThrough(_)) => Ordering::Less,
            (Self::AcknowledgedThrough(_), Self::BeforeFirst) => Ordering::Greater,
            (Self::AcknowledgedThrough(left), Self::AcknowledgedThrough(right)) => left.cmp(right),
        }
    }
}

impl fmt::Display for OutputAckCursor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BeforeFirst => formatter.write_str("before the first sequence"),
            Self::AcknowledgedThrough(sequence) => {
                write!(formatter, "acknowledged through {}", sequence.get())
            }
        }
    }
}

/// One piece of text a detokenizer produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputFragment {
    text: String,
}

impl OutputFragment {
    #[must_use]
    pub fn new(text: &str) -> Self {
        Self {
            text: text.to_owned(),
        }
    }

    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }
}

/// One versioned artifact a solver produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactOutboxFragment {
    kind: String,
    version: u32,
    content: ContentHash,
}

impl ArtifactOutboxFragment {
    #[must_use]
    pub fn new(kind: &str, version: u32, content: ContentHash) -> Self {
        Self {
            kind: kind.to_owned(),
            version,
            content,
        }
    }

    #[must_use]
    pub fn kind(&self) -> &str {
        &self.kind
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    #[must_use]
    pub const fn content(&self) -> &ContentHash {
        &self.content
    }
}

/// One thing to emit.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StepOutputFragment {
    TokenText(OutputFragment),
    Artifact(ArtifactOutboxFragment),
}

impl StepOutputFragment {
    pub(crate) fn write_canonical(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::TokenText(fragment) => {
                writer.text("token-text");
                writer.text(fragment.text());
            }
            Self::Artifact(fragment) => {
                writer.text("artifact");
                writer.text(fragment.kind());
                writer.u32(fragment.version());
                writer.digest(fragment.content());
            }
        }
    }
}

/// The output one step produced, as one contiguous run of sequences.
///
/// A record holds one logical content per sequence and the sequences are contiguous from
/// `first_sequence`. That is what lets a client deduplicate on `(RequestId, OutputSequence)` and
/// what lets a resume know exactly which sequence it is looking at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepOutboxRecord {
    request: RequestId,
    first_sequence: OutputSequence,
    fragments: Vec<StepOutputFragment>,
}

impl StepOutboxRecord {
    /// Builds a record, refusing an empty one.
    ///
    /// An empty outbox record and no outbox record are the same fact stated twice, and chapter 21.2
    /// says the second is how it is stated: `output: None` is explicitly a step without emission.
    pub fn new(
        request: RequestId,
        first_sequence: OutputSequence,
        fragments: Vec<StepOutputFragment>,
    ) -> StepCommitResult<Self> {
        if fragments.is_empty() {
            return Err(StepCommitRefusal::EmptyOutboxRecord);
        }
        Ok(Self {
            request,
            first_sequence,
            fragments,
        })
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn first_sequence(&self) -> OutputSequence {
        self.first_sequence
    }

    #[must_use]
    pub fn fragments(&self) -> &[StepOutputFragment] {
        &self.fragments
    }

    /// The last sequence this record covers.
    pub fn last_sequence(&self) -> StepCommitResult<OutputSequence> {
        let advance = (self.fragments.len() - 1) as u64;
        OutputSequence::new(
            self.first_sequence
                .get()
                .checked_add(advance)
                .ok_or(StepCommitRefusal::SequenceExhausted)?,
        )
    }

    /// Whether this record continues immediately after `previous`.
    pub fn follows(&self, previous: Option<OutputSequence>) -> StepCommitResult<()> {
        let expected = match previous {
            None => OutputSequence::new(1)?,
            Some(last) => last.successor()?,
        };
        if self.first_sequence != expected {
            return Err(StepCommitRefusal::OutboxSequenceGap {
                expected,
                found: self.first_sequence,
            });
        }
        Ok(())
    }

    pub(crate) fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text("step-outbox-record");
        writer.u64(self.request.get());
        writer.u64(self.first_sequence.get());
        writer.list(self.fragments.len());
        for fragment in &self.fragments {
            fragment.write_canonical(writer);
        }
    }
}
