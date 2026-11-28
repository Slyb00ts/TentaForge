// =============================================================================
// File: error.rs
// Description: Every refusal this crate can produce, including the `ADR-0003` clause an entry
//              failed.
// Example: AutotuneRefusal::NotAMeasurement(ClauseFailure::TooFewCountedTrials { .. })
// =============================================================================

//! No `Other`, no `Unknown`, no `Default` and no catch-all. The refusals here are mostly about
//! *numbers that are not results*, and a catch-all would let one of those be handled as one of the
//! ordinary failures.

use crate::key::KeyComponent;
use std::error::Error;
use std::fmt;
use tenta_core_types::{ContentHash, CoreError};
use tenta_kernels::{KernelRefusal, VariantSubject};
use tenta_quant::{NumericError, RegisteredSemanticId};
use tenta_telemetry::{ClauseFailure, TelemetryError};

/// The result every fallible entry point of this crate returns.
pub type AutotuneResult<T> = Result<T, AutotuneRefusal>;

/// Which of the five validity conditions changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ValidityCondition {
    DeviceFingerprint,
    DriverVersion,
    BackendVersion,
    PowerMode,
    KernelVersion,
}

impl ValidityCondition {
    pub const ALL: [Self; 5] = [
        Self::DeviceFingerprint,
        Self::DriverVersion,
        Self::BackendVersion,
        Self::PowerMode,
        Self::KernelVersion,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeviceFingerprint => "device-fingerprint",
            Self::DriverVersion => "driver-version",
            Self::BackendVersion => "backend-version",
            Self::PowerMode => "power-mode",
            Self::KernelVersion => "kernel-version",
        }
    }
}

impl fmt::Display for ValidityCondition {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Every refusal of this crate.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum AutotuneRefusal {
    Core(CoreError),
    Numeric(Box<NumericError>),
    Telemetry(Box<TelemetryError>),
    Kernel(Box<KernelRefusal>),

    /// The measurement does not meet `ADR-0003`, and here is the clause it failed.
    ///
    /// The clause type is `tenta-telemetry`'s, not a copy: there is one statement of the protocol
    /// in this workspace and it is that crate's.
    NotAMeasurement(ClauseFailure),
    /// A trial produced a value that is not a measurement — the workload refused, or answered with
    /// something that cannot be reduced.
    TrialFailed {
        at: u32,
    },
    /// The declared warm-up is below what the protocol requires. Refused when the harness is built,
    /// not when the numbers come back, so no run happens under a warm-up nobody declared.
    WarmupBelowProtocol {
        required: u32,
        declared: u32,
    },

    /// A digest hit whose stored key is a different key. A finding, not a substitution.
    KeyDigestCollision {
        digest: ContentHash,
    },
    /// An entry already exists for this key. The cache is not updated in place.
    DuplicateEntry,
    /// An entry was asked for a configuration it was not measured on, naming the component that
    /// differs.
    EntryDoesNotDescribeRequest {
        component: KeyComponent,
    },
    /// A validity condition changed since the entry was taken.
    EntryInvalidated {
        condition: ValidityCondition,
    },
    /// A component of the key is a spelling this build does not know.
    ///
    /// The subject type is `tenta-kernels`', not a copy: the same three upstream
    /// `#[non_exhaustive]` enums are named there for the same reason, and one vocabulary for "which
    /// enum grew a variant" is one vocabulary. Never a default value — an unrecognised hardware
    /// identity, state encoding phase or state layout class would otherwise hash like every other
    /// unrecognised one, and the key is what says an entry describes this configuration.
    UnknownVariant {
        subject: VariantSubject,
    },
    /// Nothing has been measured for this key.
    NothingMeasured,
    /// A candidate was offered that the registry never produced as a legal answer.
    CandidateOutsideLegalSet,
    /// Two candidates were measured with different metrics, so their means are not comparable.
    IncomparableCandidates,
    /// The winning mean is inside the runner-up's 95% interval, or the runner-up's inside the
    /// winner's, so the two candidates were not told apart by the measurement that was taken.
    ///
    /// Refused rather than ranked. `ADR-0003` bounds the variation *within* one candidate's trials;
    /// it says nothing about two candidates, and a mean that wins by less than the two half-widths
    /// added together wins by noise. Such a choice does not reproduce: the same harness run again
    /// picks the other candidate.
    CandidatesDoNotSeparate {
        winner: Box<RegisteredSemanticId>,
        rival: Box<RegisteredSemanticId>,
    },
}

impl From<CoreError> for AutotuneRefusal {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl From<NumericError> for AutotuneRefusal {
    fn from(error: NumericError) -> Self {
        Self::Numeric(Box::new(error))
    }
}

impl From<TelemetryError> for AutotuneRefusal {
    fn from(error: TelemetryError) -> Self {
        match error {
            TelemetryError::NotGateGrade(clause) => Self::NotAMeasurement(clause),
            other => Self::Telemetry(Box::new(other)),
        }
    }
}

impl From<KernelRefusal> for AutotuneRefusal {
    fn from(refusal: KernelRefusal) -> Self {
        Self::Kernel(Box::new(refusal))
    }
}

impl fmt::Display for AutotuneRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(error) => write!(formatter, "{error}"),
            Self::Numeric(error) => write!(formatter, "{error}"),
            Self::Telemetry(error) => write!(formatter, "{error}"),
            Self::Kernel(refusal) => write!(formatter, "{refusal}"),
            Self::NotAMeasurement(clause) => {
                write!(formatter, "not a measurement: {clause:?}")
            }
            Self::TrialFailed { at } => write!(formatter, "trial {at} failed"),
            Self::WarmupBelowProtocol { required, declared } => write!(
                formatter,
                "the protocol declares {required} warm-up runs and {declared} were declared"
            ),
            Self::KeyDigestCollision { digest } => {
                write!(formatter, "two autotuning keys share the digest {digest}")
            }
            Self::DuplicateEntry => formatter.write_str("an entry already exists for this key"),
            Self::EntryDoesNotDescribeRequest { component } => {
                write!(formatter, "the entry was measured on another {component}")
            }
            Self::EntryInvalidated { condition } => {
                write!(
                    formatter,
                    "the {condition} changed since the entry was taken"
                )
            }
            Self::UnknownVariant { subject } => write!(formatter, "unknown {subject}"),
            Self::NothingMeasured => formatter.write_str("nothing has been measured for this key"),
            Self::CandidateOutsideLegalSet => {
                formatter.write_str("the candidate is outside the legal set")
            }
            Self::IncomparableCandidates => {
                formatter.write_str("two candidates were measured with different metrics")
            }
            Self::CandidatesDoNotSeparate { winner, rival } => {
                write!(
                    formatter,
                    "the intervals of {winner} and {rival} overlap, so the measurement did not \
                     tell the two candidates apart"
                )
            }
        }
    }
}

impl Error for AutotuneRefusal {}
