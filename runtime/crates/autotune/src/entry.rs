// =============================================================================
// File: entry.rs
// Description: One autotuning result: the candidate, the statistics, the interval, the conditions
//              that make it valid, and the observation it can never be quoted as more than.
// Example: AutotuneEntry::admit(candidate, measurement, &key)?
// =============================================================================

//! An entry is a number plus everything needed to know whether it still means anything. There is
//! one constructor and it applies `ADR-0003`'s clauses in order; a measurement that fails one does
//! not become an entry, and there is no field to set afterwards that would make it one.
//!
//! **What an entry holds is a `DiagnosticObservation`.** Autotuning numbers order candidates; they
//! are not gate numbers, and `tenta-telemetry` makes the difference a type rather than a label.
//! There is no method here that produces a `GateResult`, and there is no conversion in that crate
//! either — raising one to the other is an operation that does not exist:
//!
//! ```compile_fail
//! use tenta_autotune::AutotuneEntry;
//! use tenta_telemetry::GateResult;
//!
//! fn promote(entry: AutotuneEntry) -> GateResult {
//!     entry.observation().clone().into()
//! }
//! ```
//!
//! **Which clauses apply, one by one.** `GateResult::admit` runs **nine** checks — counted from
//! `tenta-telemetry`'s `record.rs`, not from a sentence about it. This constructor runs **six**
//! of them, and the three it does not run are named here, at the declaration, with the reason. The
//! list is the contract; a clause missing from a constructor and from the list at the same time is
//! how five became "the one place this crate differs".
//!
//! Applied here, in this order:
//!
//! 1. **The reduction is the arithmetic mean** (`ReductionIsNotTheMean`).
//! 2. **Nothing was discarded after the fact** (`TrialsDiscardedAfterTheFact`).
//! 3. **Every trial answered the same** (`TrialsDidNotAgree`). *"Every trial must answer the same
//!    way ... A cell in which two trials answer differently is not counted."* This is the
//!    clause an autotuner needs most and the one it went without: ranking two kernel variants by
//!    speed while one of them computes a different answer elects the fastest wrong kernel.
//!    `AnswerAgreement::NotRecorded` is refused here exactly as the gate refuses it — an unchecked
//!    agreement is an honest absence, not a pass — and [`crate::AutotuneHarness::collect`] makes it
//!    obtainable rather than merely required.
//! 4. **At least the profile's counted trials** (`TooFewCountedTrials`).
//! 5. **A warm-up declared in advance** (`WarmupNotDeclared`).
//! 6. **Variation within the bound** (`VariationAboveThreshold`).
//!
//! Not applied here, and why an autotuning number is a different kind of number from a gate cell:
//!
//! - **`MeasuredPathIsNotProduction`.** A gate cell is a claim about what the product does for a
//!   request, so it may only be taken on the serving path. An autotuning trial is a claim about
//!   one kernel variant against another under one key; there is no request, and the candidates
//!   have to be run in isolation for the comparison to be about them. Requiring the production
//!   path would make this rule unsatisfiable rather than strict. The path is still recorded, on
//!   the trials rather than beside them, and [`AutotuneEntry::path`] reports it.
//! - **`ContextOutsideGateMatrix`.** The gate matrix is `512 / 4096 / 16384` because those are the
//!   cells the roadmap's verdict is computed over. An autotuning key names a shape class, a dtype
//!   and an execution mode; the context length in `MeasurementConditions` is a field the record
//!   demands, not a cell of anybody's matrix, and refusing every key outside three integers would
//!   refuse the whole purpose of the cache.
//! - **`EnvironmentFieldMissingForGate`.** By its own comment in `tenta-telemetry` this clause is
//!   gate-only: it lets a profile demand an environment field of a cell while the same measurement
//!   remains a truthful observation. An entry here *is* an observation, so the clause has nothing
//!   to add. What replaces it is stricter in the only direction that matters to a cache: the
//!   entry's [`crate::key::ValidityConditions`], checked before every use.
//!
//! And the difference the three exclusions add up to: a gate cell is a **published claim about
//! product performance**, admitted once and quoted afterwards; an autotuning number is an
//! **ordering between candidates**, valid only under the conditions it was taken and discarded the
//! moment they move. That is why what an entry holds is a [`DiagnosticObservation`] and why there
//! is no conversion to a `GateResult` above.

use crate::error::{AutotuneRefusal, AutotuneResult, ValidityCondition};
use crate::key::{AutotuneKey, ValidityConditions};
use tenta_quant::RegisteredSemanticId;
use tenta_telemetry::{
    AnswerAgreement, ClauseFailure, DiagnosticObservation, MeanStatistics, MeasuredPath,
    Measurement, MeasurementProtocol, MetricKind, Reported, StudentInterval,
};

/// One measured candidate under one key.
#[derive(Clone, Debug, PartialEq)]
pub struct AutotuneEntry {
    candidate: RegisteredSemanticId,
    statistics: MeanStatistics,
    observation: DiagnosticObservation,
    validity: ValidityConditions,
}

impl AutotuneEntry {
    /// Admits a measurement as an autotuning result, or refuses with the clause it failed.
    ///
    /// The six clauses, in the order the module doc lists them: the mean reduction, nothing
    /// discarded after the fact, every trial having answered the same, the profile's counted-trial
    /// count, a warm-up declared in advance, and the bound on variation. A
    /// cell above the bound is **not** a result and is refused here rather than averaged in —
    /// `ADR-0003` says it has to be taken again, and if it will not come down it is a fact about
    /// the machine that belongs in a report.
    pub fn admit(
        candidate: RegisteredSemanticId,
        measurement: Measurement,
        key: &AutotuneKey,
    ) -> AutotuneResult<Self> {
        let protocol = MeasurementProtocol::PARITY_GATE_SHORT;
        let Some(statistics) = measurement.reduction().mean_statistics().copied() else {
            return Err(AutotuneRefusal::NotAMeasurement(
                ClauseFailure::ReductionIsNotTheMean {
                    reduction: measurement.reduction().kind(),
                },
            ));
        };
        let provenance = statistics.provenance();
        if provenance.discarded_after_the_fact() > 0 {
            return Err(AutotuneRefusal::NotAMeasurement(
                ClauseFailure::TrialsDiscardedAfterTheFact {
                    attempted: provenance.attempted(),
                    counted: provenance.counted(),
                },
            ));
        }
        // The clause no statistic can carry: two trials that answered differently are not two
        // samples of one number. `NotRecorded` is refused with them — an agreement nobody checked
        // is an absence, and the value that looks like a pass is the one this crate must not read.
        let agreement = provenance.answers();
        if agreement != AnswerAgreement::Checked {
            return Err(AutotuneRefusal::NotAMeasurement(
                ClauseFailure::TrialsDidNotAgree { agreement },
            ));
        }
        if statistics.trials() < protocol.counted_trials() {
            return Err(AutotuneRefusal::NotAMeasurement(
                ClauseFailure::TooFewCountedTrials {
                    required: protocol.counted_trials(),
                    counted: statistics.trials(),
                },
            ));
        }
        let declared = measurement.declared_warmup().get();
        if declared < protocol.minimum_declared_warmup() {
            return Err(AutotuneRefusal::NotAMeasurement(
                ClauseFailure::WarmupNotDeclared {
                    required: protocol.minimum_declared_warmup(),
                    declared,
                },
            ));
        }
        let observed = statistics.coefficient_of_variation();
        // Written as "within the bound" rather than "above" it: a comparison that has to be false
        // to pass is one a `NaN` satisfies.
        let within_bound = observed <= protocol.maximum_variation();
        if !within_bound {
            return Err(AutotuneRefusal::NotAMeasurement(
                ClauseFailure::VariationAboveThreshold {
                    observed,
                    threshold: protocol.maximum_variation(),
                },
            ));
        }
        Ok(Self {
            candidate,
            statistics,
            observation: DiagnosticObservation::of(measurement),
            validity: key.validity(),
        })
    }

    /// Which kernel this number is about.
    #[must_use]
    pub const fn candidate(&self) -> &RegisteredSemanticId {
        &self.candidate
    }

    /// The mean, the sample deviation, the interval and the coefficient of variation.
    #[must_use]
    pub const fn statistics(&self) -> &MeanStatistics {
        &self.statistics
    }

    /// The 95% Student interval of the mean. Mandatory: an entry cannot exist without one.
    #[must_use]
    pub const fn interval(&self) -> StudentInterval {
        self.statistics.interval()
    }

    /// The whole record, which can be cited and can never be cited as a gate result.
    #[must_use]
    pub const fn observation(&self) -> &DiagnosticObservation {
        &self.observation
    }

    /// The metric these trials measured, read off the trials.
    #[must_use]
    pub fn metric(&self) -> MetricKind {
        self.statistics.provenance().metric()
    }

    /// The path the runs went down, read off the trials rather than declared beside them.
    #[must_use]
    pub fn path(&self) -> MeasuredPath {
        self.statistics.provenance().path()
    }

    /// The one-line citation, carrying the reduction, the trial count, the interval, the card and
    /// the class.
    #[must_use]
    pub fn citation(&self) -> String {
        self.observation.citation()
    }

    /// Whether this entry is still valid under the conditions that hold now.
    pub fn still_valid(&self, current: &AutotuneKey) -> AutotuneResult<()> {
        self.validity
            .check(&current.validity())
            .map_err(|condition| AutotuneRefusal::EntryInvalidated { condition })
    }

    /// The conditions this entry was taken under.
    #[must_use]
    pub const fn validity(&self) -> &ValidityConditions {
        &self.validity
    }

    /// Which condition, if any, differs from the ones that hold now.
    #[must_use]
    pub fn invalidating_condition(&self, current: &AutotuneKey) -> Option<ValidityCondition> {
        self.validity.check(&current.validity()).err()
    }
}
