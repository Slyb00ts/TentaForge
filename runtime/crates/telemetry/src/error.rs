// =============================================================================
// File: error.rs
// Description: Every refusal this crate can produce, including the protocol clause a measurement
//              failed, carried as data rather than as a sentence.
// Example: GateResult::admit(measurement, &MeasurementProtocol::PARITY_GATE_SHORT)?
// =============================================================================

use crate::environment::{EnvironmentField, EnvironmentLabel};
use crate::metrics::{HostOverheadPart, MetricKind};
use crate::record::MeasuredPath;
use crate::record::{ContextTokens, FrozenReference};
use crate::stats::ReductionKind;
use crate::trace::TraceStage;
use crate::trials::AnswerAgreement;
use std::error::Error;
use std::fmt;
use tenta_core_types::PhysicalDeviceId;

/// Every refusal this crate can produce.
///
/// `#[non_exhaustive]`, with no `Other`, no `Unknown` and no `Default`. A measurement that does
/// not meet the protocol comes back as one of these values, never as a warning printed beside a
/// number that was reported anyway.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum TelemetryError {
    /// The measurement is not a gate result, and the clause it failed is the payload. This is the
    /// whole point of the type: the caller learns which sentence of `ADR-0003` was not met and can
    /// put that sentence in the report instead of an averaged number.
    NotGateGrade(ClauseFailure),
    /// Records reduced two different ways were put into one quantity. `bench` reports the best
    /// run and `gate` reports the mean; those are different quantities and combining them makes a
    /// number that means nothing.
    ReductionMismatch {
        expected: ReductionKind,
        found: ReductionKind,
        at: usize,
    },
    /// Records of two different metrics were put into one quantity.
    MetricMismatch {
        expected: MetricKind,
        found: MetricKind,
        at: usize,
    },
    /// Records of two different models were put into one quantity. `ADR-0003` computes a
    /// geometric mean **per model**; a Bielik cell and a Qwen cell in one number is the mistake the
    /// document states most plainly.
    ModelMismatch {
        expected: EnvironmentLabel,
        found: EnvironmentLabel,
        at: usize,
    },
    /// Records taken on two different cards were put into one quantity. `ADR-0003` requires both
    /// sides of a comparison on the same physical card, so a model's geometric mean cannot span
    /// two of them.
    DeviceMismatch {
        expected: PhysicalDeviceId,
        found: PhysicalDeviceId,
        at: usize,
    },
    /// An aggregate over no records at all. Zero cells is not a result of value one.
    NothingToAggregate,
    /// A trial set with no counted trials. A reduction over nothing has no value to report.
    EmptyTrialSet,
    /// A trial that is not a measurement in its metric's unit. `NaN` propagates silently through
    /// every statistic below it; zero is refused for a rate or a duration, where it means the
    /// counter was not read, and admitted for a count, a size or a fraction.
    TrialIsNotAMeasurement {
        at: usize,
        value: f64,
        metric: MetricKind,
    },
    /// A set claiming fewer counted runs than the trials handed in. A set cannot contain runs that
    /// were never made.
    FewerAttemptsThanTrials { attempted: u32, counted: u32 },
    /// A statistic that came out non-finite. Individually finite trials can still sum to infinity,
    /// and the coefficient of variation is then `NaN` — which is below every threshold and above
    /// none, so a bound written either way lets it through.
    StatisticIsNotFinite {
        statistic: StatisticKind,
        value: f64,
    },
    /// A domain identity of zero.
    ZeroDomainIdentity,
    /// A mean was asked for over fewer than two trials. The sample deviation divides by `n - 1`,
    /// so one trial has no deviation, no interval and no coefficient of variation; it is an
    /// observation and the type says so by refusing to call it a mean.
    SampleDeviationUndefined { trials: u32 },
    /// A metric name this build does not know. The input is not echoed back: an error that
    /// repeats untrusted bytes into a log moves them somewhere they are trusted.
    UnknownMetric,
    /// A percentage above one hundred. A background load of a hundred and twenty is a bug in the
    /// reader, and storing it would make the record say something about the machine that is false.
    PercentOutOfRange { percent: u8 },
    /// A board power reading above anything this machine's hardware can draw, which is a unit
    /// confusion rather than a measurement.
    PowerOutOfRange { milliwatts: u32 },
    /// A cell whose metric is not the one the gate aggregates over, handed to the per-model
    /// geometric mean. `pp` is the case this exists for: it is a measured cell and it is outside
    /// every aggregation the frozen rule declares.
    MetricIsNotTheGateMetric {
        metric: crate::metrics::MetricKind,
        class: crate::metrics::GateMetricClass,
        at: usize,
    },
    /// Two references handed to the tie-break that are not measuring the same quantity.
    ReferencesAreNotComparable { field: CellField },
    /// A sweep order with no cells in it. A matrix has an order; an empty one is the field nobody
    /// filled.
    EmptySweepOrder,
    /// The same cell named twice in one sweep order.
    DuplicateSweepPosition { at: usize },
    /// Two matrices taken in different orders, handed to something that compares them. `ADR-0003`
    /// P2: a matrix taken in a different order from the one it is compared with is not a
    /// comparison.
    SweepOrderDiffers { at: usize },
    /// A context length of zero tokens. A cell of the matrix has a context; zero is the field
    /// nobody filled.
    ZeroContextLength,
    /// A label outside the canonical charset. Environment labels are bounded and lower-case so
    /// that no free-text field of a record can carry a prompt.
    MalformedLabel,
    /// A trace entered a stage that does not follow the one it was in. The chain in
    /// `ARCH-OBSERVABILITY` is a typed sequence, not a set of names to be written in any order.
    StageOutOfOrder { from: TraceStage, to: TraceStage },
    /// A total was asked for over host overhead parts that were not all measured. A sum over
    /// missing parts looks like a small overhead rather than an unknown one.
    HostOverheadPartUnavailable { part: HostOverheadPart },
    /// A trial set was handed a different number of answers than trials. Every counted trial has
    /// exactly one answer, and a set where the two counts differ has not been checked.
    AnswerCountMismatch { trials: u32, answers: u32 },
    /// Two counted trials of one cell answered differently. `ADR-0003` is explicit that such a
    /// cell "is not counted: the run ends in an error, not in a mean over two different answers",
    /// so the set does not come into existence.
    TrialsDisagreed { at: usize },
    /// A cell ratio was asked for against a reference measured on a different cell. A ratio is
    /// only a ratio when both sides are the same metric, model, card and context.
    ReferenceIsNotTheSameCell { field: CellField },
    /// The same context appeared twice among the cells of one model's geometric mean. `ADR-0003`
    /// computes it over the cells of the gate matrix, each of which appears once.
    DuplicateGateMatrixCell { context: ContextTokens, at: usize },
    /// A binary was offered as a frozen reference and its digest is not one of the two `ADR-0003`
    /// froze. The reference side of a ratio is identified by what it *is*, not by what a caller
    /// calls it, so an unrecognised digest is a refusal and never a warning.
    UnknownReferenceBinary { digest: [u8; 32] },
}

/// Which part of a cell a candidate and its frozen reference disagreed on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CellField {
    Metric,
    Model,
    Device,
    Context,
    /// The measurement profile the two sides were admitted under. `ADR-0003` as amended
    /// 2026-08-24: "a matrix taken under profile `v1` is not comparable with a matrix taken under
    /// profile `v2`; the profile identifier is recorded together with every cell."
    Protocol,
    /// The warm-up each side declared in advance. Two cells that declared different warm-ups were
    /// taken with two instruments even when the profile name is the same one.
    DeclaredWarmup,
}

impl CellField {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metric => "metric",
            Self::Model => "model",
            Self::Device => "device",
            Self::Context => "context",
            Self::Protocol => "measurement-protocol",
            Self::DeclaredWarmup => "declared-warmup",
        }
    }
}

impl fmt::Display for CellField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The clause of `tentaforge-parity-gate-v1` a measurement failed.
///
/// Each variant carries the numbers that were compared, so a gate report can state the failure
/// exactly rather than say that a cell "was noisy".
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ClauseFailure {
    /// The measurement was taken on a path other than the production one. `ARCH-BENCHMARKING`
    /// makes such a result diagnostic, and diagnostic is not a weaker gate — it is another thing.
    MeasuredPathIsNotProduction { path: MeasuredPath },
    /// No control compared this build's answers with this runtime's on this model, so the reference
    /// half of the ratio comes from a build nobody has shown to compute the right thing.
    ReferenceAnswersNotCompared { model: EnvironmentLabel },
    /// A control compared them and they differ. Named with the position and both tokens, because a
    /// reference that answers differently is measuring another computation and the ratio taken
    /// against it means nothing.
    ReferenceAnswersDiffer {
        model: EnvironmentLabel,
        position: usize,
        ours: u32,
        reference: u32,
    },
    /// The control offered is about the other frozen build. Evidence for one binary is not evidence
    /// for the other, and the two are frozen separately for exactly that reason.
    ReferenceControlIsForAnotherBuild {
        control: FrozenReference,
        cell: FrozenReference,
    },
    /// The reduction is not the arithmetic mean. Best-of-N measures the most favourable
    /// coincidence and has no interval; it is the right instrument for A/B and the wrong one for
    /// a gate cell.
    ReductionIsNotTheMean { reduction: ReductionKind },
    /// Fewer counted trials than the profile requires.
    TooFewCountedTrials { required: u32, counted: u32 },
    /// The coefficient of variation is above the profile's bound. The observed value travels with
    /// the refusal because it is a fact about the machine and belongs in the report.
    VariationAboveThreshold { observed: f64, threshold: f64 },
    /// Runs were made and then left out of the statistic. The only thing that may be left out is
    /// declared in advance and independent of its result: the warm-up.
    TrialsDiscardedAfterTheFact { attempted: u32, counted: u32 },
    /// No warm-up was declared in advance. This board's shader clock leaves idle after about two
    /// seconds, so a first counted run measures a different machine.
    WarmupNotDeclared { required: u32, declared: u32 },
    /// The trials of the cell were not shown to have answered the same. `ADR-0003`'s one
    /// non-statistical collection clause: a cell whose trials answer differently is not counted.
    /// `NotRecorded` fails here too — an unchecked cell is not a checked one.
    TrialsDidNotAgree { agreement: AnswerAgreement },
    /// The context is not a cell of the gate matrix. `ADR-0003` reports such a context as an
    /// observation and keeps it out of the per-model mean and the `0.98x` rule, so it cannot be
    /// admitted as a gate result in the first place.
    ContextOutsideGateMatrix {
        context: ContextTokens,
        matrix: &'static [u32],
    },
    /// The profile requires an environment field this run could not answer. Gate-only: an
    /// observation is admitted with any field unavailable, because `Recorded::Unavailable` is an
    /// honest answer and a gate cell is a claim.
    EnvironmentFieldMissingForGate { field: EnvironmentField },
    /// A measurement was offered as a frozen-reference cell and its trials were not taken from a
    /// frozen reference binary. The mirror image of [`Self::MeasuredPathIsNotProduction`]: the
    /// candidate side of a ratio has to be the production serving path and the reference side has
    /// to be one of the two frozen external builds, and neither position admits the other's value
    /// or a diagnostic harness of ours.
    MeasuredPathIsNotAFrozenReference { path: MeasuredPath },
}

/// Which statistic came out non-finite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum StatisticKind {
    Mean,
    SampleDeviation,
    IntervalHalfWidth,
    CoefficientOfVariation,
}

impl StatisticKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::SampleDeviation => "sample-deviation",
            Self::IntervalHalfWidth => "interval-half-width",
            Self::CoefficientOfVariation => "coefficient-of-variation",
        }
    }
}

impl fmt::Display for StatisticKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The result every fallible entry point of this crate returns.
pub type TelemetryResult<T> = Result<T, TelemetryError>;

impl fmt::Display for TelemetryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotGateGrade(clause) => write!(formatter, "not a gate result: {clause}"),
            Self::ReductionMismatch {
                expected,
                found,
                at,
            } => write!(
                formatter,
                "record {at} is reduced by {found}, the aggregate is {expected}"
            ),
            Self::MetricMismatch {
                expected,
                found,
                at,
            } => write!(
                formatter,
                "record {at} measures {found}, the aggregate measures {expected}"
            ),
            Self::DeviceMismatch {
                expected,
                found,
                at,
            } => write!(
                formatter,
                "record {at} was taken on {found}, the aggregate is on {expected}"
            ),
            Self::ModelMismatch {
                expected,
                found,
                at,
            } => write!(
                formatter,
                "record {at} measures {found}, the aggregate measures {expected}"
            ),
            Self::NothingToAggregate => formatter.write_str("no records to aggregate"),
            Self::EmptyTrialSet => formatter.write_str("a trial set with no counted trials"),
            Self::TrialIsNotAMeasurement { at, value, metric } => write!(
                formatter,
                "trial {at} is {value}, which is not a measurement of {metric}"
            ),
            Self::FewerAttemptsThanTrials { attempted, counted } => write!(
                formatter,
                "{counted} trials were handed in against {attempted} runs made"
            ),
            Self::StatisticIsNotFinite { statistic, value } => {
                write!(formatter, "the {statistic} came out {value}")
            }
            Self::ZeroDomainIdentity => formatter.write_str("domain identity is zero"),
            Self::SampleDeviationUndefined { trials } => write!(
                formatter,
                "the sample deviation is undefined over {trials} trial(s)"
            ),
            Self::UnknownMetric => formatter.write_str("unknown metric"),
            Self::ZeroContextLength => formatter.write_str("context length is zero"),
            Self::PercentOutOfRange { percent } => {
                write!(formatter, "{percent} is above one hundred percent")
            }
            Self::PowerOutOfRange { milliwatts } => {
                write!(
                    formatter,
                    "{milliwatts} milliwatts is above anything a board of this machine draws"
                )
            }
            Self::MetricIsNotTheGateMetric { metric, class, at } => {
                write!(
                    formatter,
                    "cell {at} measures {metric}, which is {class}; the gate's geometric mean is \
                     taken over the primary metric alone"
                )
            }
            Self::EmptySweepOrder => formatter.write_str("a sweep order names no cell"),
            Self::DuplicateSweepPosition { at } => {
                write!(formatter, "sweep position {at} is already in this order")
            }
            Self::SweepOrderDiffers { at } => {
                write!(
                    formatter,
                    "the two sweeps diverge at position {at}; a matrix taken in another order is \
                     not a comparison"
                )
            }
            Self::ReferencesAreNotComparable { field } => {
                write!(
                    formatter,
                    "the two frozen references disagree on {field} and are not two readings of one \
                     cell"
                )
            }
            Self::MalformedLabel => formatter.write_str("label is not canonical"),
            Self::StageOutOfOrder { from, to } => {
                write!(
                    formatter,
                    "{to} does not follow {from} in the request trace"
                )
            }
            Self::HostOverheadPartUnavailable { part } => {
                write!(formatter, "host overhead part {part} was not measured")
            }
            Self::AnswerCountMismatch { trials, answers } => write!(
                formatter,
                "{answers} answers were handed in for {trials} counted trials"
            ),
            Self::TrialsDisagreed { at } => write!(
                formatter,
                "trial {at} answered differently from the first trial of the cell"
            ),
            Self::ReferenceIsNotTheSameCell { field } => write!(
                formatter,
                "the reference differs from the candidate in {field}, so the two are not one cell"
            ),
            Self::DuplicateGateMatrixCell { context, at } => write!(
                formatter,
                "context {context} appears again at cell {at} of the same geometric mean"
            ),
            Self::UnknownReferenceBinary { digest } => {
                let mut hex = String::with_capacity(64);
                for byte in digest {
                    hex.push_str(&format!("{byte:02x}"));
                }
                write!(
                    formatter,
                    "sha256 {hex} is not one of the two reference builds ADR-0003 froze"
                )
            }
        }
    }
}

impl fmt::Display for ClauseFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MeasuredPathIsNotProduction { path } => {
                write!(
                    formatter,
                    "measured on the {path} path, not the production one"
                )
            }
            Self::ReferenceAnswersNotCompared { model } => write!(
                formatter,
                "no control compared the frozen reference build's answers with this runtime's on \
                 {model}, so the reference half of the ratio comes from a build nobody has shown to \
                 compute the right thing"
            ),
            Self::ReferenceAnswersDiffer {
                model,
                position,
                ours,
                reference,
            } => write!(
                formatter,
                "the frozen reference build and this runtime answer differently on {model}: at \
                 position {position} this runtime committed {ours} and the reference committed \
                 {reference}, so the two are not measuring the same computation"
            ),
            Self::ReferenceControlIsForAnotherBuild { control, cell } => write!(
                formatter,
                "the answer control offered is about {control} and this cell was taken with \
                 {cell}; evidence for one frozen build is not evidence for the other"
            ),
            Self::ReductionIsNotTheMean { reduction } => {
                write!(
                    formatter,
                    "reduced by {reduction}, not by the arithmetic mean"
                )
            }
            Self::TooFewCountedTrials { required, counted } => write!(
                formatter,
                "{counted} counted trials where the profile requires {required}"
            ),
            Self::VariationAboveThreshold {
                observed,
                threshold,
            } => write!(
                formatter,
                "coefficient of variation {observed:.4} above the bound {threshold:.4}"
            ),
            Self::TrialsDiscardedAfterTheFact { attempted, counted } => write!(
                formatter,
                "{} of {attempted} runs were left out after their result was known",
                attempted.saturating_sub(*counted)
            ),
            Self::WarmupNotDeclared { required, declared } => write!(
                formatter,
                "{declared} declared warm-up trials where the profile requires {required}"
            ),
            Self::TrialsDidNotAgree { agreement } => write!(
                formatter,
                "the answers of the counted trials are {agreement}, and the gate counts a cell \
                 only when every trial answered the same"
            ),
            Self::ContextOutsideGateMatrix { context, matrix } => write!(
                formatter,
                "context {context} is not a cell of the gate matrix {matrix:?}"
            ),
            Self::EnvironmentFieldMissingForGate { field } => write!(
                formatter,
                "the measurement profile requires {field} and this cell did not record it"
            ),
            Self::MeasuredPathIsNotAFrozenReference { path } => write!(
                formatter,
                "measured on the {path} path, which is not a frozen reference build"
            ),
        }
    }
}

impl Error for TelemetryError {}
