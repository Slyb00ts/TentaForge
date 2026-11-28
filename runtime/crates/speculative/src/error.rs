// =============================================================================
// File: error.rs
// Description: Every way speculation refuses. An unknown mode, provider or rejection reason is one
//              of these and never a default.
// Example: SpeculationRefusal::UnknownVerificationMode { spelling: "fast".to_owned() }
// =============================================================================

use crate::phase::SpeculationPhase;
use std::error::Error;
use std::fmt;
use tenta_core_types::CoreError;
use tenta_processors::ProcessorRefusal;
use tenta_request_runtime::StepCommitRefusal;
use tenta_structured_output::ConstraintRefusal;
use tenta_telemetry::TelemetryError;

pub type SpeculationResult<T> = Result<T, SpeculationRefusal>;

/// Why speculation refused.
///
/// Three of these exist because chapter 25 and the card say the same thing three times: an unknown
/// verification mode, an unknown provider and an unknown rejection reason are errors, never
/// defaults. They carry the spelling they were given so the refusal names what was asked for.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum SpeculationRefusal {
    /// A verification mode spelled in a way this build does not have.
    UnknownVerificationMode {
        spelling: String,
    },
    /// A rejection reason spelled in a way this build does not have.
    UnknownRejectionReason {
        spelling: String,
    },
    /// A lossy verification profile spelled in a way this build does not have.
    UnknownLossyProfile {
        spelling: String,
    },
    /// A provider that is not a registry entry.
    UnknownProvider {
        provider: String,
    },
    /// Two registry entries under one name.
    DuplicateProvider {
        provider: String,
    },
    /// A composition policy naming no provider at all.
    EmptyComposition,

    /// A proposal longer than the budget, refused before the proposal is built.
    ProposalTooLong {
        requested: usize,
        limit: usize,
    },
    /// More parallel providers than the budget, refused before any of them runs.
    TooManyProviders {
        requested: usize,
        limit: usize,
    },
    /// A memory budget past the ceiling, refused before an allocation is made.
    MemoryBudgetTooLarge {
        requested: u64,
        limit: u64,
    },
    /// A budget of zero for something that has to have one.
    ZeroBudget {
        subject: &'static str,
    },
    /// A generator slot narrower than one draw, or wider than the ceiling.
    InvalidRngStride {
        requested: u32,
        limit: u32,
    },

    /// A provider offered a token the vocabulary does not have.
    ProposalOutsideVocabulary {
        token: u32,
        vocabulary: u32,
    },
    /// The target answered with a different number of positions than the proposal has.
    TargetOutputLengthMismatch {
        proposal: usize,
        positions: usize,
    },
    /// The target answered for a position other than the one being verified.
    TargetOutputPositionMismatch {
        expected: u64,
        found: u64,
    },

    /// One position's selection drew more randomness than its reserved slot holds.
    ///
    /// The whole point of the slot is that the generator's position after `n` accepted tokens is
    /// `n` slots on, whatever speculation attempted. A selection that overran its slot would break
    /// that, so it is refused rather than silently borrowed from the next position.
    RngSlotOverrun {
        position: u64,
        stride: u32,
        used: u64,
    },

    /// A snapshot written under a schema version this build does not have.
    SnapshotVersionMismatch {
        expected: u32,
        found: u32,
    },
    /// A snapshot of a different provider than the speculator being restored.
    SnapshotProviderMismatch {
        expected: String,
        found: String,
    },
    /// A snapshot whose body does not decode.
    MalformedSnapshot {
        reason: &'static str,
    },

    /// A checkpoint taken at a position other than the one the session stands at.
    ///
    /// The position is carried in [`SpeculationCheckpoint`](crate::SpeculationCheckpoint) and
    /// hashed into its digest, and until 2026-09-05 it was never compared: a checkpoint taken at
    /// position ten restored into a session standing at three without a word, handing every
    /// provider a state describing a history the session had not lived. A field that is carried
    /// and hashed but never checked protects nobody.
    CheckpointPositionMismatch {
        expected: u64,
        found: u64,
    },

    /// A fingerprint handed in that does not match the configuration it claims to describe.
    FingerprintMismatch,
    /// A lossy configuration whose execution fingerprint does not carry the lossy mark.
    LossyModeMissingFromFingerprint {
        profile: String,
    },

    /// A safe point that is not of this state, or is ahead of it.
    ForeignSafePoint {
        reason: &'static str,
    },
    /// A commit attempted for a cycle that was interrupted and not verified.
    CommitWithoutVerification {
        phase: SpeculationPhase,
    },
    /// A commit token list asked for with a bonus token the outcome does not take — or without the
    /// one it needs.
    ///
    /// A fully accepted proposal still owes the step a token and it is the target's own at the
    /// position after the accepted prefix; a rejected one already has the target's token as its
    /// correction. Offering a bonus in the second case, or omitting it in the first, is a caller
    /// that has a different idea of what a commit takes than verification does — which is the one
    /// disagreement this refusal exists to make impossible.
    BonusTokenDoesNotMatchOutcome {
        outcome: &'static str,
        offered: bool,
    },

    /// A token reached the accepted list that the proposal did not contain.
    ///
    /// A defect guard, not a user error: it is the one thing that would make speculation change
    /// the model's answer, so it stops here.
    AcceptedTokenNotProposed {
        token: u32,
        offset: usize,
    },

    /// Arithmetic on a value read from outside overflowed.
    ArithmeticOverflow {
        subject: &'static str,
    },

    Sampling(ProcessorRefusal),
    Constraint(ConstraintRefusal),
    Core(CoreError),
    Commit(StepCommitRefusal),
    Telemetry(TelemetryError),
}

impl fmt::Display for SpeculationRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownVerificationMode { spelling } => write!(
                formatter,
                "the verification mode `{spelling}` is not one this build has"
            ),
            Self::BonusTokenDoesNotMatchOutcome { outcome, offered } => write!(
                formatter,
                "a commit after {outcome} verification {} a bonus token",
                if *offered { "was offered" } else { "needs" }
            ),
            Self::UnknownRejectionReason { spelling } => write!(
                formatter,
                "the rejection reason `{spelling}` is not one this build has"
            ),
            Self::UnknownLossyProfile { spelling } => write!(
                formatter,
                "the lossy verification profile `{spelling}` is not one this build has"
            ),
            Self::UnknownProvider { provider } => {
                write!(
                    formatter,
                    "no speculation provider `{provider}` is registered"
                )
            }
            Self::DuplicateProvider { provider } => write!(
                formatter,
                "the speculation provider `{provider}` is already registered"
            ),
            Self::EmptyComposition => formatter.write_str("a composition policy names no provider"),
            Self::ProposalTooLong { requested, limit } => write!(
                formatter,
                "a proposal of {requested} tokens is past the budget of {limit}"
            ),
            Self::TooManyProviders { requested, limit } => write!(
                formatter,
                "{requested} parallel providers is past the budget of {limit}"
            ),
            Self::MemoryBudgetTooLarge { requested, limit } => write!(
                formatter,
                "a speculation memory budget of {requested} bytes is past the ceiling of {limit}"
            ),
            Self::ZeroBudget { subject } => {
                write!(formatter, "{subject} was declared as zero")
            }
            Self::InvalidRngStride { requested, limit } => write!(
                formatter,
                "a generator slot of {requested} draws per position is outside 1..={limit}"
            ),
            Self::ProposalOutsideVocabulary { token, vocabulary } => write!(
                formatter,
                "a provider proposed token {token}, which is outside a vocabulary of {vocabulary}"
            ),
            Self::TargetOutputLengthMismatch {
                proposal,
                positions,
            } => write!(
                formatter,
                "the target answered for {positions} positions and the proposal has {proposal}"
            ),
            Self::TargetOutputPositionMismatch { expected, found } => write!(
                formatter,
                "the target answered for position {found} and verification is at {expected}"
            ),
            Self::RngSlotOverrun {
                position,
                stride,
                used,
            } => write!(
                formatter,
                "the selection at position {position} drew {used} times from a slot of {stride}"
            ),
            Self::SnapshotVersionMismatch { expected, found } => write!(
                formatter,
                "a speculator snapshot of version {found} cannot restore a version {expected} speculator"
            ),
            Self::SnapshotProviderMismatch { expected, found } => write!(
                formatter,
                "a snapshot of provider `{found}` cannot restore provider `{expected}`"
            ),
            Self::MalformedSnapshot { reason } => {
                write!(formatter, "a speculator snapshot {reason}")
            }
            Self::CheckpointPositionMismatch { expected, found } => write!(
                formatter,
                "a speculation checkpoint taken at position {found} cannot restore a session standing at position {expected}"
            ),
            Self::FingerprintMismatch => formatter.write_str(
                "the execution fingerprint handed in is not the fingerprint of this configuration",
            ),
            Self::LossyModeMissingFromFingerprint { profile } => write!(
                formatter,
                "lossy verification `{profile}` is active and the execution fingerprint does not carry it"
            ),
            Self::ForeignSafePoint { reason } => {
                write!(formatter, "the safe point {reason}")
            }
            Self::CommitWithoutVerification { phase } => write!(
                formatter,
                "the cycle stopped at {phase} and has nothing verified to commit"
            ),
            Self::AcceptedTokenNotProposed { token, offset } => write!(
                formatter,
                "token {token} was accepted at offset {offset} and the proposal did not contain it"
            ),
            Self::ArithmeticOverflow { subject } => {
                write!(formatter, "{subject} overflowed")
            }
            Self::Sampling(inner) => write!(formatter, "sampling refused: {inner}"),
            Self::Constraint(inner) => write!(formatter, "the constraint refused: {inner}"),
            Self::Core(inner) => write!(formatter, "{inner}"),
            Self::Commit(inner) => write!(formatter, "the request transaction refused: {inner}"),
            Self::Telemetry(inner) => write!(formatter, "the measurement refused: {inner}"),
        }
    }
}

impl Error for SpeculationRefusal {}

impl From<ProcessorRefusal> for SpeculationRefusal {
    fn from(inner: ProcessorRefusal) -> Self {
        Self::Sampling(inner)
    }
}

impl From<ConstraintRefusal> for SpeculationRefusal {
    fn from(inner: ConstraintRefusal) -> Self {
        Self::Constraint(inner)
    }
}

impl From<CoreError> for SpeculationRefusal {
    fn from(inner: CoreError) -> Self {
        Self::Core(inner)
    }
}

impl From<StepCommitRefusal> for SpeculationRefusal {
    fn from(inner: StepCommitRefusal) -> Self {
        Self::Commit(inner)
    }
}

impl From<TelemetryError> for SpeculationRefusal {
    fn from(inner: TelemetryError) -> Self {
        Self::Telemetry(inner)
    }
}
