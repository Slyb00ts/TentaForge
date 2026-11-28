// =============================================================================
// File: stats.rs
// Description: The two reductions this crate can express and the statistics that belong to each:
//              a mean with a sample deviation, a Student interval and a coefficient of variation,
//              and a best-of-N with neither.
// Example: let reduction = Reduction::mean_of(&trials)?;
// =============================================================================

use crate::error::{StatisticKind, TelemetryError, TelemetryResult};
use crate::metrics::Direction;
use crate::protocol::student_95_two_sided;
use crate::trials::{TrialProvenance, TrialSet};
use std::fmt;

/// Which reduction produced a number. Not an annotation on a number: the tag of the value itself.
///
/// There is no `Default`. A reduction nobody declared must not decode as the one that happens to
/// look best.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ReductionKind {
    /// The arithmetic mean over every counted trial. What the gate reports.
    MeanOfTrials,
    /// The most favourable of the counted trials. What `bench` reports.
    BestOfTrials,
}

impl ReductionKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MeanOfTrials => "mean-of-trials",
            Self::BestOfTrials => "best-of-trials",
        }
    }
}

impl fmt::Display for ReductionKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A two-sided 95% interval of the mean, read from the Student table for `n - 1` degrees of
/// freedom.
///
/// This is the only interval type in the crate. A normal interval is not a variant, not a flag and
/// not a fallback: at ten trials `t` is `2.262` against `1.96`, so the normal one would be about
/// fifteen percent too narrow and would make a difference look like a result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StudentInterval {
    degrees_of_freedom: u32,
    t: f64,
    half_width: f64,
}

impl StudentInterval {
    #[must_use]
    pub const fn degrees_of_freedom(&self) -> u32 {
        self.degrees_of_freedom
    }

    /// The tabulated value used, so a report can state it instead of implying it.
    #[must_use]
    pub const fn t(&self) -> f64 {
        self.t
    }

    /// Half the width of the interval, which is `t * sd / sqrt(n)`.
    #[must_use]
    pub const fn half_width(&self) -> f64 {
        self.half_width
    }
}

/// The mean over every counted trial, with the spread that says how much to believe it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeanStatistics {
    provenance: TrialProvenance,
    trials: u32,
    mean: f64,
    sample_deviation: f64,
    interval: StudentInterval,
    coefficient_of_variation: f64,
}

impl MeanStatistics {
    /// Reduces a trial set to its mean.
    ///
    /// Statistics can only be built from trials. There is no constructor taking a mean and a
    /// deviation as numbers, so a record cannot carry a spread that no trial produced, and none
    /// can carry a path that its runs did not go down.
    ///
    /// Fewer than two trials is refused: the sample deviation divides by `n - 1`. A quantity that
    /// comes out non-finite is refused too — individually finite trials can still sum to infinity,
    /// and the coefficient of variation is then `NaN`, which passes every `>` comparison a
    /// threshold could be written with.
    pub fn over(trials: &TrialSet) -> TelemetryResult<Self> {
        let count = trials.len();
        if count < 2 {
            return Err(TelemetryError::SampleDeviationUndefined { trials: count });
        }
        let n = f64::from(count);
        let mean = trials.values().iter().sum::<f64>() / n;
        finite(mean, StatisticKind::Mean)?;
        let squared_departures = trials
            .values()
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>();
        let sample_deviation = (squared_departures / (n - 1.0)).sqrt();
        finite(sample_deviation, StatisticKind::SampleDeviation)?;
        let degrees_of_freedom = count.saturating_sub(1);
        let t = student_95_two_sided(degrees_of_freedom)
            .ok_or(TelemetryError::SampleDeviationUndefined { trials: count })?;
        let half_width = t * sample_deviation / n.sqrt();
        finite(half_width, StatisticKind::IntervalHalfWidth)?;
        let coefficient_of_variation = sample_deviation / mean;
        finite(
            coefficient_of_variation,
            StatisticKind::CoefficientOfVariation,
        )?;
        Ok(Self {
            provenance: trials.provenance(),
            trials: count,
            mean,
            sample_deviation,
            interval: StudentInterval {
                degrees_of_freedom,
                t,
                half_width,
            },
            coefficient_of_variation,
        })
    }

    /// Where the trials came from. Carried, never re-declared.
    #[must_use]
    pub const fn provenance(&self) -> TrialProvenance {
        self.provenance
    }

    #[must_use]
    pub const fn trials(&self) -> u32 {
        self.trials
    }

    #[must_use]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// The sample deviation, the one with `n - 1` in it: these are trials, not a population.
    #[must_use]
    pub const fn sample_deviation(&self) -> f64 {
        self.sample_deviation
    }

    #[must_use]
    pub const fn interval(&self) -> StudentInterval {
        self.interval
    }

    /// `sd / mean`, which the gate profile bounds.
    #[must_use]
    pub const fn coefficient_of_variation(&self) -> f64 {
        self.coefficient_of_variation
    }
}

/// The most favourable counted trial, with the trial count and nothing else.
///
/// There is no interval here and no coefficient of variation, and their absence is the point: the
/// best of N has no sampling distribution to build one from, and is biased upward the more trials
/// are run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BestStatistics {
    provenance: TrialProvenance,
    trials: u32,
    best: f64,
}

impl BestStatistics {
    /// Reduces a trial set to its most favourable trial, in the direction its metric improves.
    ///
    /// Ten of the metrics in the inventory are durations, where the most favourable run is the
    /// *shortest*. Folding every metric with `f64::max` reported the slowest run as the best one
    /// for all of them.
    pub fn over(trials: &TrialSet) -> TelemetryResult<Self> {
        let direction = trials.provenance().metric().direction();
        let best = match direction {
            Direction::LargerIsBetter => trials
                .values()
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max),
            Direction::SmallerIsBetter => trials
                .values()
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min),
        };
        // No refusal here, and the closed set that makes one unnecessary is `TrialSet::counted`:
        // it refuses an empty set (trials.rs, `EmptyTrialSet`) and refuses any trial that is not
        // finite (`TrialIsNotAMeasurement`), so the fold always sees at least one finite value and
        // returns one of them. The branch that used to stand here answered `EmptyTrialSet` for a
        // set that cannot be empty, which named the wrong condition; `trial_set_invariants_make_
        // the_best_finite` in lib.rs exercises the invariant it stood on.
        Ok(Self {
            provenance: trials.provenance(),
            trials: trials.len(),
            best,
        })
    }

    /// Where the trials came from.
    #[must_use]
    pub const fn provenance(&self) -> TrialProvenance {
        self.provenance
    }

    #[must_use]
    pub const fn trials(&self) -> u32 {
        self.trials
    }

    #[must_use]
    pub const fn best(&self) -> f64 {
        self.best
    }
}

/// The reduction a record carries. A mandatory field of every measurement, never an annotation
/// beside one.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Reduction {
    MeanOfTrials(MeanStatistics),
    BestOfTrials(BestStatistics),
}

impl Reduction {
    /// The mean over every counted trial.
    pub fn mean_of(trials: &TrialSet) -> TelemetryResult<Self> {
        MeanStatistics::over(trials).map(Self::MeanOfTrials)
    }

    /// The best of the counted trials.
    pub fn best_of(trials: &TrialSet) -> TelemetryResult<Self> {
        BestStatistics::over(trials).map(Self::BestOfTrials)
    }

    #[must_use]
    pub const fn kind(&self) -> ReductionKind {
        match self {
            Self::MeanOfTrials(_) => ReductionKind::MeanOfTrials,
            Self::BestOfTrials(_) => ReductionKind::BestOfTrials,
        }
    }

    /// How many counted trials this reduction stands on. Mandatory for both reductions, because a
    /// number whose trial count is unknown is not quotable.
    #[must_use]
    pub const fn trials(&self) -> u32 {
        match self {
            Self::MeanOfTrials(statistics) => statistics.trials(),
            Self::BestOfTrials(statistics) => statistics.trials(),
        }
    }

    /// The value a report would print.
    #[must_use]
    pub const fn value(&self) -> f64 {
        match self {
            Self::MeanOfTrials(statistics) => statistics.mean(),
            Self::BestOfTrials(statistics) => statistics.best(),
        }
    }

    /// Where the trials behind this reduction came from: the path, the metric, and how many runs
    /// were made against how many were counted.
    #[must_use]
    pub const fn provenance(&self) -> TrialProvenance {
        match self {
            Self::MeanOfTrials(statistics) => statistics.provenance(),
            Self::BestOfTrials(statistics) => statistics.provenance(),
        }
    }

    /// The mean's statistics, or `None` for a best-of-N — which has no interval to give.
    #[must_use]
    pub const fn mean_statistics(&self) -> Option<&MeanStatistics> {
        match self {
            Self::MeanOfTrials(statistics) => Some(statistics),
            Self::BestOfTrials(_) => None,
        }
    }
}

impl fmt::Display for Reduction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}(n={})", self.kind(), self.trials())
    }
}

/// Refuses a quantity that is not finite, naming which one it was.
fn finite(value: f64, statistic: StatisticKind) -> TelemetryResult<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(TelemetryError::StatisticIsNotFinite { statistic, value })
    }
}
