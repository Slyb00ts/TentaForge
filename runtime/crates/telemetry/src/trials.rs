// =============================================================================
// File: trials.rs
// Description: The counted trials of one cell, the path they were taken on, the metric they
//              measure and the warm-up declared in advance of them.
// Example: let trials = TrialSet::counted(path, metric, 10, values)?;
// =============================================================================

use crate::error::{TelemetryError, TelemetryResult};
use crate::metrics::MetricKind;
use crate::record::{MeasuredPath, MeasuredPathToken};
use std::fmt;
use tenta_core_types::ContentHash;

/// How many trials were run and thrown away *before* the clock started, declared in advance and
/// independently of what they produced.
///
/// The values of those runs are not stored, and there is no field for them anywhere in this
/// crate. That is deliberate: a warm-up whose numbers were kept could be consulted after the fact,
/// and a warm-up chosen after the fact is not a warm-up.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeclaredWarmup(u32);

impl DeclaredWarmup {
    /// Declares `trials` warm-up runs. Zero is representable and is a statement, not an omission:
    /// it means the measurement declared no warm-up, which the gate profile then refuses.
    #[must_use]
    pub const fn of(trials: u32) -> Self {
        Self(trials)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Whether the answers of the counted trials were compared, and what the comparison said.
///
/// `ADR-0003` has exactly one collection clause that is not statistical: "every trial must answer
/// the same — the same chosen token and the same sequence. A cell in which two trials answer
/// differently is not counted." Nothing about a mean, a deviation or an interval can notice that,
/// so it has to be checked where the answers still exist — at construction of the trial set — and
/// then carried, because a record that does not say whether the check happened cannot be told
/// apart from one that passed it.
///
/// There is no `Default`: a set built without answers records [`Self::NotRecorded`], which the
/// gate refuses, rather than the value that looks like a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AnswerAgreement {
    /// Every counted trial handed in the same answer digest, compared at construction.
    Checked,
    /// The set was built without the answers, so nothing compared them. An honest absence, not a
    /// pass: `GateResult::admit` refuses it.
    NotRecorded,
}

impl AnswerAgreement {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Checked => "checked",
            Self::NotRecorded => "not-recorded",
        }
    }
}

impl fmt::Display for AnswerAgreement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Where a set of trials came from, carried by every statistic computed over it.
///
/// The path is here rather than beside the record because a caller who declares the path next to a
/// finished number can declare any path at all. Attached to the trials, a production-path statistic
/// can only exist if production-path trials were handed in. The same argument puts the answer
/// agreement here: it is a fact about the runs, not a claim a report makes about them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TrialProvenance {
    path: MeasuredPath,
    metric: MetricKind,
    attempted: u32,
    counted: u32,
    answers: AnswerAgreement,
}

impl TrialProvenance {
    /// The path the runs went down. Not a field a report sets; a field the runs set.
    #[must_use]
    pub const fn path(self) -> MeasuredPath {
        self.path
    }

    /// What the runs measured. It decides which direction "best" points and whether zero is a
    /// legal trial.
    #[must_use]
    pub const fn metric(self) -> MetricKind {
        self.metric
    }

    /// How many counted runs were executed after the declared warm-up.
    #[must_use]
    pub const fn attempted(self) -> u32 {
        self.attempted
    }

    /// How many of them were handed to the statistic.
    #[must_use]
    pub const fn counted(self) -> u32 {
        self.counted
    }

    /// How many runs were executed and then left out.
    ///
    /// This is a subtraction, not a constant. A harness that runs eleven and keeps the best ten has
    /// to say so here, and the gate refuses the record; the previous version of this crate printed
    /// a hard-coded zero on every citation, which certified something it had not checked.
    #[must_use]
    pub const fn discarded_after_the_fact(self) -> u32 {
        self.attempted.saturating_sub(self.counted)
    }

    /// Whether every counted trial answered the same, and whether anything checked.
    #[must_use]
    pub const fn answers(self) -> AnswerAgreement {
        self.answers
    }
}

/// Every counted trial of one cell, in the order it was taken.
///
/// The values are `pub(crate)`: nothing outside this crate can read them, so nothing outside can
/// filter them and build a second set from what survived. That was the removal path that actually
/// existed — not a `discard` method, which nobody would have written, but `values()` followed by
/// `counted()`.
///
/// The token is the diagnostic one here on purpose: the production one cannot be minted from a
/// doctest, which is compiled as its own crate, so writing it would make this test fail for the
/// wrong reason and stop saying anything about `values()`.
///
/// ```compile_fail
/// use tenta_telemetry::metrics::MetricKind;
/// use tenta_telemetry::record::MeasuredPathToken;
/// use tenta_telemetry::trials::TrialSet;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let eleven = TrialSet::counted(
///     MeasuredPathToken::diagnostic(),
///     MetricKind::DecodeTokensPerSecond,
///     11,
///     vec![29.4, 28.1, 29.5, 29.4, 29.3, 29.5, 29.4, 29.2, 29.5, 29.4, 29.3],
/// )?;
/// let best_ten: Vec<f64> = eleven.values().iter().copied().filter(|value| *value > 28.5).collect();
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct TrialSet {
    provenance: TrialProvenance,
    counted: Vec<f64>,
}

impl TrialSet {
    /// Builds the set from every counted trial.
    ///
    /// **The path is a [`MeasuredPathToken`], not a [`MeasuredPath`].** `ADR-0004` point 7 states
    /// the contract as "the `path` parameter stops being supplied by the caller and comes only
    /// from a token that only the `tenta-serving` entry can issue", and until 2026-08-25 this
    /// parameter was the value rather than the token — so any holder of a production-path value
    /// could put it beside numbers of its own. The value is readable from a finished record
    /// ([`TrialProvenance::path`]), which is what a report prints; taking the token here is what
    /// stops a value read off one record from becoming the provenance of another.
    ///
    /// The value read off a finished record does not open a new set:
    ///
    /// ```compile_fail
    /// use tenta_telemetry::metrics::MetricKind;
    /// use tenta_telemetry::record::MeasuredPath;
    /// use tenta_telemetry::trials::TrialSet;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// // Whatever a report read off a record it was handed. The diagnostic variant is used here
    /// // because the production one cannot be written outside `tenta-telemetry` at all, so a
    /// // doctest naming it would fail for the wrong reason and prove nothing about this parameter.
    /// let read_off_a_record: MeasuredPath = MeasuredPath::DiagnosticHarness;
    /// let set = TrialSet::counted(
    ///     read_off_a_record,
    ///     MetricKind::DecodeTokensPerSecond,
    ///     10,
    ///     vec![29.4; 10],
    /// )?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// `attempted` is how many counted runs were executed. Passing more than were handed in is
    /// legal and is a confession: the difference is `discarded_after_the_fact`, and the gate
    /// refuses a record carrying one. Passing fewer is refused — a set cannot contain runs that
    /// were never made.
    ///
    /// A trial that is not finite is always refused: `NaN` travels silently through the mean, the
    /// deviation and the comparison. Zero is refused for a rate or a duration, where it has no
    /// coefficient of variation, and admitted for a count, a size or a fraction, where zero page
    /// faults is an answer rather than a missing one.
    pub fn counted(
        path: MeasuredPathToken,
        metric: MetricKind,
        attempted: u32,
        values: Vec<f64>,
    ) -> TelemetryResult<Self> {
        if values.is_empty() {
            return Err(TelemetryError::EmptyTrialSet);
        }
        let counted = u32::try_from(values.len()).unwrap_or(u32::MAX);
        if attempted < counted {
            return Err(TelemetryError::FewerAttemptsThanTrials { attempted, counted });
        }
        let admits_zero = metric.unit().admits_zero();
        for (at, value) in values.iter().enumerate() {
            let admissible = value.is_finite()
                && if admits_zero {
                    *value >= 0.0
                } else {
                    *value > 0.0
                };
            if !admissible {
                return Err(TelemetryError::TrialIsNotAMeasurement {
                    at,
                    value: *value,
                    metric,
                });
            }
        }
        Ok(Self {
            provenance: TrialProvenance {
                path: path.path(),
                metric,
                attempted,
                counted,
                answers: AnswerAgreement::NotRecorded,
            },
            counted: values,
        })
    }

    /// Builds the set from every counted trial **and** the answer each of them produced.
    ///
    /// This is the constructor a gate cell has to use. `ADR-0003` requires every trial of a cell to
    /// answer the same — the same chosen token and the same sequence — and says a cell where two
    /// trials answer differently "is not counted: the run ends in an error, not in a mean over two
    /// different answers". That is what this refuses, at the only point where the answers are still
    /// in hand.
    ///
    /// The answer is a [`ContentHash`], not the sequence: a digest is fixed-width and
    /// domain-separated, so the record cannot end up carrying generated tokens, which are tenant
    /// data. Comparison is by domain and digest through `try_equals`, so two digests taken in
    /// different domains are a refusal rather than a silent inequality.
    pub fn counted_agreeing(
        path: MeasuredPathToken,
        metric: MetricKind,
        attempted: u32,
        values: Vec<f64>,
        answers: &[ContentHash],
    ) -> TelemetryResult<Self> {
        let mut set = Self::counted(path, metric, attempted, values)?;
        let trials = set.provenance.counted;
        let given = u32::try_from(answers.len()).unwrap_or(u32::MAX);
        if given != trials {
            return Err(TelemetryError::AnswerCountMismatch {
                trials,
                answers: given,
            });
        }
        let Some((first, rest)) = answers.split_first() else {
            return Err(TelemetryError::AnswerCountMismatch {
                trials,
                answers: given,
            });
        };
        for (index, answer) in rest.iter().enumerate() {
            let same = first
                .try_equals(answer)
                .map_err(|_| TelemetryError::TrialsDisagreed { at: index + 1 })?;
            if !same {
                return Err(TelemetryError::TrialsDisagreed { at: index + 1 });
            }
        }
        set.provenance.answers = AnswerAgreement::Checked;
        Ok(set)
    }

    /// Where these runs came from and how many of them there were.
    #[must_use]
    pub const fn provenance(&self) -> TrialProvenance {
        self.provenance
    }

    /// Every counted trial, all of them, in order. Crate-private on purpose: see the type's note.
    pub(crate) fn values(&self) -> &[f64] {
        &self.counted
    }

    /// How many trials entered the statistic.
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.provenance.counted
    }

    /// Never true: the set refuses to exist empty. The method is here because `len` without it is
    /// a Clippy warning, and the answer it gives is part of the contract.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.provenance.counted == 0
    }
}
