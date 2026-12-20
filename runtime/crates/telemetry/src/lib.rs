// =============================================================================
// File: lib.rs
// Description: The measurement record of this tree: what a number was reduced with, how many
//              trials it stands on, which card it was taken on, and whether it may be quoted as a
//              gate result at all.
// Example: let result = GateResult::admit(measurement, &MeasurementProtocol::PARITY_GATE_SHORT)?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! `telemetry` holds the shape of a measurement, not any measurement. Nothing here reads a clock,
//! opens a device or produces a performance number; it types what a number has to carry before
//! anybody is allowed to quote it.
//!
//! The reason is in this tree's own history. The `bench` harness reports the **best** run and the
//! `gate` command reports the **mean**, and numbers from those two sources must never appear in
//! one table. Two claims of the previous phase were withdrawn because they stood on single runs
//! while the board drifted by one and a half percent across a session. So the applied reduction is
//! part of the record rather than a note beside it:
//!
//! - a measurement without a declared reduction does not exist;
//! - a diagnostic observation is structurally not a gate result — no flag, no conversion, no path;
//! - records reduced two different ways cannot be combined into one quantity;
//! - a mean carries the sample deviation with `n - 1`, the Student interval for `n - 1` degrees of
//!   freedom and the coefficient of variation, and the normal interval is not expressible;
//! - the trial count, the declared warm-up, the model and the physical card are mandatory, and a
//!   trial dropped after seeing its result is a number the record carries and the gate refuses;
//! - the measured path travels with the trials, not beside the finished number, so a
//!   diagnostic-harness measurement cannot be re-declared as a production one;
//! - the software versions a number was produced under — kernel release, KFD ioctl minor, GPU
//!   firmware — are a mandatory part of every record as observed provenance, and records that
//!   differ only in them are directly comparable (`ADR-0030`);
//! - and the production path is not a name a caller can write. `MeasuredPath::ProductionServing`
//!   is `#[non_exhaustive]`, so only [`production_serving_measured_path`] issues it and only
//!   `tenta-serving` can expand that macro — `ADR-0004` point 7's third channel, closed by the
//!   compiler rather than by a rule.
//!
//! The numbers of the protocol — ten counted trials, one declared warm-up, `t = 2.262`, `CV ≤ 3%`
//! — live in one constant, [`protocol::MeasurementProtocol::PARITY_GATE_SHORT`], and a test reads
//! `ADR-0003` off disk to fail if the document and the constant drift apart.

pub mod environment;
pub mod error;
pub mod metrics;
pub mod profiler;
pub mod protocol;
pub mod record;
pub mod reference;
pub mod stats;
pub mod trace;
pub mod trials;

pub use environment::{
    EnvironmentField, EnvironmentLabel, EnvironmentRecord, HostEnvironment, PercentBusy,
    PowerMilliwatts, Recorded, UnavailableReason,
};
pub use error::{CellField, ClauseFailure, StatisticKind, TelemetryError, TelemetryResult};
pub use metrics::{
    BandwidthDomainId, BandwidthDomainLoad, ContentionDomainId, ContentionDomainLoad, Direction,
    DomainLoad, DurationNanos, GateMetricClass, HostOverheadPart, HostStepOverhead, MetricKind,
    MetricPhaseStatus, MetricUnit, StepCommitLatencyByDurability, StepDurabilityClass,
};
pub use profiler::{ProfiledSubject, ProfilerLevel};
pub use protocol::{MeasurementProtocol, student_95_two_sided};
pub use record::{
    Aggregate, CellRatio, ContextTokens, DiagnosticObservation, FrozenReference, GateGeomean,
    GateResult, GeomeanReproducibility, MEASURED_PATH_ENTRY_CRATE, MEASUREMENT_RECORD_SCHEMA_NAME,
    MEASUREMENT_RECORD_SCHEMA_VERSION, MeasuredPath, MeasuredPathToken, Measurement,
    MeasurementConditions, ReferenceChoice, Reported, ResultClass, SweepOrder, SweepPosition,
    measurement_record_schema,
};
pub use reference::{FrozenReferenceBinary, ReferenceAnswerControl, ReferenceCell};
pub use stats::{BestStatistics, MeanStatistics, Reduction, ReductionKind, StudentInterval};
pub use trace::{RequestTrace, TraceId, TraceStage};
pub use trials::{AnswerAgreement, DeclaredWarmup, TrialProvenance, TrialSet};

/// Mints the token that says a number came down the production serving path.
///
/// The one door `ADR-0004` point 7 leaves open, and it opens in one crate. The macro hands
/// [`record::MeasuredPathToken::__production_for_crate`] the value of `CARGO_CRATE_NAME`, which
/// Cargo sets for whichever crate is being compiled, and evaluates the call in a `const` block.
/// A crate whose name is not [`record::MEASURED_PATH_ENTRY_CRATE`] therefore fails to compile;
/// it does not fail at run time, and there is nothing to catch.
///
/// ```compile_fail
/// // This doctest is compiled as its own crate, which is not `tenta_serving`, so the constant
/// // below cannot be evaluated and the crate does not build.
/// let token = tenta_telemetry::production_serving_measured_path!();
/// let _ = token.path();
/// ```
///
/// And the variant itself cannot be written by name from outside either:
///
/// ```compile_fail
/// let _ = tenta_telemetry::MeasuredPath::ProductionServing;
/// ```
#[macro_export]
macro_rules! production_serving_measured_path {
    () => {
        const { $crate::record::MeasuredPathToken::__production_for_crate(env!("CARGO_CRATE_NAME")) }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_core_types::{ContentHash, PhysicalDeviceId, RequestId, SchemaId};

    const PRODUCTION: MeasuredPathToken = MeasuredPathToken::production_for_this_crate_s_tests();
    const DIAGNOSTIC: MeasuredPathToken = MeasuredPathToken::diagnostic();
    const RATE: MetricKind = MetricKind::DecodeTokensPerSecond;

    /// The digest one trial's answer is compared by. `ADR-0003` requires every trial of a cell to
    /// have produced the same token and the same sequence; the record carries a domain-separated
    /// digest of it rather than the tokens, which are tenant data.
    fn answer(byte: u8) -> ContentHash {
        ContentHash::new(
            SchemaId::new("telemetry-trial-answer", 1).expect("a canonical schema name"),
            [byte; 32],
        )
    }

    /// `count` trials that all answered the same.
    fn agreeing(count: usize) -> Vec<ContentHash> {
        vec![answer(0xa1); count]
    }

    /// Ten trials whose mean is exactly 100 and whose sample deviation is `(2/3) * sqrt(10)`:
    /// squared departures sum to `10 * 4 = 40`, so the sample variance is `40 / 9`. The Student
    /// half width is then `2.262 * sd / sqrt(10) = 2.262 * 2 / 3 = 1.508` exactly, and the
    /// coefficient of variation is `sd / 100 = 0.0210818...`, inside the three percent bound.
    fn stable_trials(path: MeasuredPathToken) -> TrialSet {
        TrialSet::counted_agreeing(
            path,
            RATE,
            10,
            vec![
                102.0, 98.0, 102.0, 98.0, 102.0, 98.0, 102.0, 98.0, 102.0, 98.0,
            ],
            &agreeing(10),
        )
        .expect("ten counted runs, ten trials, one answer")
    }

    /// The same ten trials with no answers handed in: a set nothing compared, which the gate
    /// refuses rather than treats as agreement.
    fn unchecked_trials(path: MeasuredPathToken) -> TrialSet {
        TrialSet::counted(
            path,
            RATE,
            10,
            vec![
                102.0, 98.0, 102.0, 98.0, 102.0, 98.0, 102.0, 98.0, 102.0, 98.0,
            ],
        )
        .expect("ten counted runs, ten trials")
    }

    /// The same shape with departures of three instead of two: squared departures sum to `90`, the
    /// sample variance is `10`, the deviation is `sqrt(10)`, the half width is
    /// `2.262 * sqrt(10) / sqrt(10) = 2.262` exactly, and the coefficient of variation is
    /// `sqrt(10) / 100 = 0.0316227...`, above the bound.
    fn noisy_trials() -> TrialSet {
        TrialSet::counted_agreeing(
            PRODUCTION,
            RATE,
            10,
            vec![
                103.0, 97.0, 103.0, 97.0, 103.0, 97.0, 103.0, 97.0, 103.0, 97.0,
            ],
            &agreeing(10),
        )
        .expect("ten counted runs, ten trials, one answer")
    }

    fn card(raw: u64) -> PhysicalDeviceId {
        PhysicalDeviceId::new(raw).expect("a card identity is not zero")
    }

    fn label(text: &str) -> EnvironmentLabel {
        EnvironmentLabel::new(text).expect("canonical label")
    }

    /// A plain host stamp. The versions are observed provenance and compared with nothing
    /// (`ADR-0030`), so any complete stamp will do.
    fn host() -> HostEnvironment {
        HostEnvironment::new(
            Recorded::Measured(label("6.12.0-fixture")),
            Recorded::Measured(23),
            Recorded::Measured(3_430),
        )
    }

    /// Another host whose versions all differ from [`host`].
    fn another_host() -> HostEnvironment {
        HostEnvironment::new(
            Recorded::Measured(label("7.9.1-1-another")),
            Recorded::Measured(24),
            Recorded::Measured(3_431),
        )
    }

    fn environment_on(host: HostEnvironment) -> EnvironmentRecord {
        EnvironmentRecord::new(
            host,
            Recorded::Measured(label("r9700-gfx1201")),
            Recorded::Measured(label("kfd-1.23")),
            Recorded::Measured(2_900),
            Recorded::Unavailable(UnavailableReason::NoSensor),
            Recorded::Unavailable(UnavailableReason::NoSensor),
            Recorded::Unavailable(UnavailableReason::NoSensor),
            Recorded::Unavailable(UnavailableReason::NoSensor),
            Recorded::Measured(PercentBusy::new(0).expect("zero percent")),
        )
    }

    fn environment() -> EnvironmentRecord {
        environment_on(host())
    }

    /// The environment a `v2` cell needs: the hotspot and the draw at both ends of it.
    fn environment_with_sensors() -> EnvironmentRecord {
        EnvironmentRecord::new(
            host(),
            Recorded::Measured(label("r9700-gfx1201")),
            Recorded::Measured(label("kfd-1.23")),
            Recorded::Measured(2_900),
            Recorded::Measured(73),
            Recorded::Measured(98),
            Recorded::Measured(PowerMilliwatts::new(264_000).expect("a draw")),
            Recorded::Measured(PowerMilliwatts::new(299_000).expect("a draw")),
            Recorded::Measured(PercentBusy::new(0).expect("zero percent")),
        )
    }

    fn conditions(device: PhysicalDeviceId, model: &str) -> MeasurementConditions {
        MeasurementConditions::new(
            device,
            label(model),
            ContextTokens::new(4_096).expect("four thousand tokens is not zero"),
        )
    }

    fn measurement(device: PhysicalDeviceId, reduction: Reduction) -> Measurement {
        Measurement::new(
            conditions(device, "bielik-7b"),
            DeclaredWarmup::of(1),
            reduction,
            environment(),
        )
    }

    fn measurement_on(
        device: PhysicalDeviceId,
        reduction: Reduction,
        host: HostEnvironment,
    ) -> Measurement {
        Measurement::new(
            conditions(device, "bielik-7b"),
            DeclaredWarmup::of(1),
            reduction,
            environment_on(host),
        )
    }

    fn gate_measurement() -> Measurement {
        measurement(
            card(7),
            Reduction::mean_of(&stable_trials(PRODUCTION)).expect("ten trials have a mean"),
        )
    }

    #[test]
    fn record_requires_declared_reduction() {
        // The rule itself is a compile failure: `Measurement::new` takes the reduction positionally
        // and the fields are private, so the artifact that exercises it is the `compile_fail`
        // doctest on `Measurement`, verified by hand as `E0061 ... argument #3 of type Reduction is
        // missing`. What is checkable at run time is the consequence: the reduction and its trial
        // count travel with the number wherever the number goes.
        let record = GateResult::admit(gate_measurement(), &MeasurementProtocol::PARITY_GATE_SHORT)
            .expect("the stable fixture meets every clause");
        assert_eq!(
            record.measurement().reduction().kind(),
            ReductionKind::MeanOfTrials
        );
        assert_eq!(record.measurement().reduction().trials(), 10);

        let citation = record.citation();
        assert!(citation.contains("mean-of-trials(n=10)"), "{citation}");
        assert!(citation.contains("gate"), "{citation}");

        // And the other reduction says so just as loudly, so the two can never be read alike.
        let best = DiagnosticObservation::of(measurement(
            card(7),
            Reduction::best_of(&stable_trials(DIAGNOSTIC)).expect("ten trials have a best"),
        ));
        assert!(best.citation().contains("best-of-trials(n=10)"));
        assert!(best.citation().contains("diagnostic"));
    }

    #[test]
    fn best_of_n_and_mean_do_not_aggregate() {
        let mean = DiagnosticObservation::of(measurement(
            card(7),
            Reduction::mean_of(&stable_trials(DIAGNOSTIC)).expect("mean"),
        ));
        let best = DiagnosticObservation::of(measurement(
            card(7),
            Reduction::best_of(&stable_trials(DIAGNOSTIC)).expect("best"),
        ));

        // Putting the two into one quantity is refused, and the refusal names which record differed
        // and how — data a report can print, not a sentence it would have to parse.
        assert_eq!(
            Aggregate::geometric_mean(&[mean.clone(), best]),
            Err(TelemetryError::ReductionMismatch {
                expected: ReductionKind::MeanOfTrials,
                found: ReductionKind::BestOfTrials,
                at: 1,
            })
        );

        // The same aggregate over one reduction is a value: two cells of 100 and 400 geomean to
        // exactly 200.
        let cell = |rate: f64| {
            DiagnosticObservation::of(measurement(
                card(7),
                Reduction::best_of(
                    &TrialSet::counted(DIAGNOSTIC, RATE, 1, vec![rate]).expect("one trial"),
                )
                .expect("best"),
            ))
        };
        let aggregate = Aggregate::geometric_mean(&[cell(100.0), cell(400.0)])
            .expect("one reduction, one metric, one model, one card");
        assert!((aggregate.value() - 200.0).abs() < 1.0e-9);
        assert_eq!(aggregate.reduction(), ReductionKind::BestOfTrials);
        assert_eq!(aggregate.class(), ResultClass::Diagnostic);

        // Aggregating nothing is not a value of one.
        let empty: [DiagnosticObservation; 0] = [];
        assert_eq!(
            Aggregate::geometric_mean(&empty),
            Err(TelemetryError::NothingToAggregate)
        );
        assert_eq!(
            mean.measurement().reduction().kind(),
            ReductionKind::MeanOfTrials
        );
    }

    #[test]
    fn cells_of_two_models_do_not_aggregate() {
        // `ADR-0003` computes the geometric mean per model. Two models in one number is the
        // mistake it states most plainly, and the aggregate now carries the model it is of.
        let bielik = GateResult::admit(gate_measurement(), &MeasurementProtocol::PARITY_GATE_SHORT)
            .expect("the stable fixture meets every clause");
        let qwen = GateResult::admit(
            Measurement::new(
                conditions(card(7), "qwen3-8b"),
                DeclaredWarmup::of(1),
                Reduction::mean_of(&stable_trials(PRODUCTION)).expect("mean"),
                environment(),
            ),
            &MeasurementProtocol::PARITY_GATE_SHORT,
        )
        .expect("the same fixture on the other model");

        assert_eq!(
            Aggregate::geometric_mean(&[bielik, qwen]),
            Err(TelemetryError::ModelMismatch {
                expected: label("bielik-7b"),
                found: label("qwen3-8b"),
                at: 1,
            })
        );

        let one_model = Aggregate::geometric_mean(&[
            GateResult::admit(gate_measurement(), &MeasurementProtocol::PARITY_GATE_SHORT)
                .expect("stable"),
            GateResult::admit(gate_measurement(), &MeasurementProtocol::PARITY_GATE_SHORT)
                .expect("stable"),
        ])
        .expect("one model");
        assert_eq!(one_model.model(), &label("bielik-7b"));
        assert!(one_model.to_string().contains("bielik-7b"));
    }

    #[test]
    fn diagnostic_result_cannot_become_gate_grade() {
        // A diagnostic measurement with flawless statistics: ten trials, a declared warm-up, a
        // coefficient of variation of exactly zero. Every clause of the profile is met except the
        // path, and it is still refused — being diagnostic is not a weaker gate, it is another
        // thing.
        let flawless =
            TrialSet::counted(DIAGNOSTIC, RATE, 10, vec![100.0; 10]).expect("ten identical trials");
        let statistics = MeanStatistics::over(&flawless).expect("ten trials have a mean");
        assert!(statistics.coefficient_of_variation() < 1.0e-12);

        let refusal = GateResult::admit(
            measurement(card(7), Reduction::MeanOfTrials(statistics)),
            &MeasurementProtocol::PARITY_GATE_SHORT,
        )
        .expect_err("a diagnostic path is never a gate result");
        assert_eq!(
            refusal,
            TelemetryError::NotGateGrade(ClauseFailure::MeasuredPathIsNotProduction {
                path: MeasuredPath::DiagnosticHarness,
            })
        );

        // And the path cannot be re-declared around the number. It is not a field of the record,
        // it is a field of the runs: `MeasurementConditions::new` has nowhere to put one, and the
        // only way to get a production-path statistic is to hand in production-path trials.
        assert_eq!(
            measurement(card(7), Reduction::MeanOfTrials(statistics)).path(),
            MeasuredPath::DiagnosticHarness
        );
        assert_eq!(
            Reduction::MeanOfTrials(statistics).provenance().path(),
            MeasuredPath::DiagnosticHarness
        );

        // Once it is an observation, nothing turns it back: the compile-failure doctest on
        // `DiagnosticObservation` proves there is no conversion, and the class is a constant of the
        // type rather than a field of the value.
        assert_eq!(DiagnosticObservation::CLASS, ResultClass::Diagnostic);
        assert_eq!(GateResult::CLASS, ResultClass::GateGrade);
    }

    #[test]
    fn mean_record_carries_interval_and_cv() {
        let statistics =
            MeanStatistics::over(&stable_trials(PRODUCTION)).expect("ten trials have a mean");

        // Mean 100, squared departures 10 * 4 = 40, sample variance 40 / 9, so the deviation is
        // (2/3) * sqrt(10) — the sample one. The population deviation would be sqrt(40 / 10) = 2.
        assert!((statistics.mean() - 100.0).abs() < 1.0e-12);
        let expected_deviation = 2.0 * 10.0_f64.sqrt() / 3.0;
        assert!((statistics.sample_deviation() - expected_deviation).abs() < 1.0e-12);
        assert!((statistics.sample_deviation() - 2.0).abs() > 0.1);

        // Nine degrees of freedom, t = 2.262, half width = 2.262 * sd / sqrt(10) = 2.262 * 2 / 3.
        assert_eq!(statistics.interval().degrees_of_freedom(), 9);
        assert!((statistics.interval().t() - 2.262).abs() < 1.0e-12);
        assert!((statistics.interval().half_width() - 1.508).abs() < 1.0e-12);

        // The normal interval is neither used nor expressible: 1.96 * 2 / 3 = 1.306666..., which is
        // about fifteen percent narrower than what is reported.
        let normal_half_width = 1.96 * 2.0 / 3.0;
        assert!((statistics.interval().half_width() - normal_half_width).abs() > 0.2);
        assert!((statistics.interval().half_width() / normal_half_width - 1.154).abs() < 0.001);

        // sd / mean, carried as its own field rather than recomputed by whoever reads the record.
        assert!(
            (statistics.coefficient_of_variation() - expected_deviation / 100.0).abs() < 1.0e-12
        );

        // A best-of-N has no interval to give and says so rather than giving one.
        let best = Reduction::best_of(&stable_trials(PRODUCTION)).expect("best");
        assert!(best.mean_statistics().is_none());
    }

    #[test]
    fn cv_above_threshold_is_not_a_result() {
        let statistics = MeanStatistics::over(&noisy_trials()).expect("ten trials have a mean");
        // Mean 100, squared departures 10 * 9 = 90, sample variance 10, deviation sqrt(10), so the
        // coefficient of variation is sqrt(10) / 100 = 0.0316227..., above three percent.
        let expected_variation = 10.0_f64.sqrt() / 100.0;
        assert!((statistics.coefficient_of_variation() - expected_variation).abs() < 1.0e-12);
        assert!(statistics.coefficient_of_variation() > 0.03);

        let refusal = GateResult::admit(
            measurement(card(7), Reduction::MeanOfTrials(statistics)),
            &MeasurementProtocol::PARITY_GATE_SHORT,
        )
        .expect_err("a cell above the bound is not a result");

        // The observed value travels with the refusal: it is a fact about the machine and belongs
        // in the gate report rather than under an average.
        match refusal {
            TelemetryError::NotGateGrade(ClauseFailure::VariationAboveThreshold {
                observed,
                threshold,
            }) => {
                assert!((observed - expected_variation).abs() < 1.0e-12);
                assert!((threshold - 0.03).abs() < 1.0e-12);
            }
            other => panic!("expected a variation refusal, got {other:?}"),
        }

        // And the same measurement is still recordable as an observation, with the variation on the
        // face of it rather than hidden.
        let observation =
            DiagnosticObservation::of(measurement(card(7), Reduction::MeanOfTrials(statistics)));
        assert!(
            observation.citation().contains("cv=0.0316"),
            "{}",
            observation.citation()
        );
    }

    #[test]
    fn a_non_finite_statistic_is_not_a_result() {
        // Every trial here is finite, and their sum is not: the mean overflows to infinity, the
        // deviation follows, and the coefficient of variation comes out NaN. `NaN > 0.03` is false,
        // so a bound written as "refuse when above" would have admitted this as gate-grade.
        let huge = TrialSet::counted(PRODUCTION, RATE, 10, vec![f64::MAX; 10])
            .expect("f64::MAX is a finite positive number");
        assert!(huge.provenance().counted() == 10);
        let refusal = MeanStatistics::over(&huge).expect_err("the mean overflows");
        assert!(matches!(
            refusal,
            TelemetryError::StatisticIsNotFinite {
                statistic: StatisticKind::Mean,
                ..
            }
        ));

        // The comparison is written as "within the bound" for the same reason, so the clause has to
        // be satisfied rather than merely not violated.
        // Neither comparison holds for a NaN, which is why the clause is written as a bound to
        // satisfy: "refuse when above" would have let it through, "admit when within" does not.
        let nan_cv: f64 = f64::NAN;
        assert_eq!(nan_cv.partial_cmp(&0.03), None);
        let within_bound = nan_cv <= 0.03;
        let above_bound = nan_cv > 0.03;
        assert!(!within_bound, "a NaN is not within the bound");
        assert!(!above_bound, "and it is not above it either");
    }

    #[test]
    fn single_trial_is_never_gate_grade() {
        // One trial has no sample deviation, because the divisor is n - 1. The mean refuses to
        // exist rather than report a spread of zero, which would read as a perfectly stable cell.
        let single =
            TrialSet::counted(PRODUCTION, RATE, 1, vec![29.46]).expect("one positive trial");
        assert_eq!(
            MeanStatistics::over(&single),
            Err(TelemetryError::SampleDeviationUndefined { trials: 1 })
        );

        // The one way a single trial is expressible is as a best-of-N observation, and that
        // reduction is refused by the gate whatever its trial count.
        let observation = measurement(
            card(7),
            Reduction::best_of(&single).expect("the best of one trial is that trial"),
        );
        assert_eq!(observation.reduction().trials(), 1);
        assert_eq!(
            GateResult::admit(observation, &MeasurementProtocol::PARITY_GATE_SHORT),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReductionIsNotTheMean {
                    reduction: ReductionKind::BestOfTrials,
                }
            ))
        );

        // Nine trials is a mean and still not the profile's ten.
        let nine = TrialSet::counted_agreeing(PRODUCTION, RATE, 9, vec![100.0; 9], &agreeing(9))
            .expect("nine trials, one answer");
        assert_eq!(
            GateResult::admit(
                measurement(
                    card(7),
                    Reduction::mean_of(&nine).expect("nine trials have a mean"),
                ),
                &MeasurementProtocol::PARITY_GATE_SHORT,
            ),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::TooFewCountedTrials {
                    required: 10,
                    counted: 9,
                }
            ))
        );
    }

    #[test]
    fn record_carries_device_identity() {
        // The card is a mandatory parameter of the conditions, and it is the physical card rather
        // than an adapter: this machine has two identical R9700s and only one of them faults.
        let first = GateResult::admit(gate_measurement(), &MeasurementProtocol::PARITY_GATE_SHORT)
            .expect("the stable fixture meets every clause");
        assert_eq!(first.measurement().conditions().device(), card(7));
        assert!(
            first.citation().contains("physical-device:7"),
            "{}",
            first.citation()
        );

        // A quantity may not span two cards. `ADR-0003` puts both sides of a comparison on one
        // card, so a model's geometric mean cannot silently mix them.
        let second = GateResult::admit(
            measurement(
                card(8),
                Reduction::mean_of(&stable_trials(PRODUCTION)).expect("mean"),
            ),
            &MeasurementProtocol::PARITY_GATE_SHORT,
        )
        .expect("the second card meets every clause too");
        assert_eq!(
            Aggregate::geometric_mean(&[first, second]),
            Err(TelemetryError::DeviceMismatch {
                expected: card(7),
                found: card(8),
                at: 1,
            })
        );
    }

    #[test]
    fn warmup_is_declared_not_discarded() {
        // Ten counted trials, one of them much worse than the rest. Sum 972, so the mean is 97.2.
        // A harness that dropped the worst run would report the mean of the other nine — 902 / 9 =
        // 100.222 — and the difference between those two numbers is the whole of this test.
        let values = vec![
            102.0, 98.0, 102.0, 98.0, 102.0, 98.0, 102.0, 98.0, 102.0, 70.0,
        ];
        let trials =
            TrialSet::counted(PRODUCTION, RATE, 10, values.clone()).expect("ten counted runs");
        let statistics = MeanStatistics::over(&trials).expect("ten trials have a mean");
        assert_eq!(statistics.trials(), 10);
        assert!((statistics.mean() - 97.2).abs() < 1.0e-12);

        let kept_nine: Vec<f64> = values
            .iter()
            .copied()
            .filter(|value| *value > 90.0)
            .collect();
        let thinned = TrialSet::counted(PRODUCTION, RATE, 10, kept_nine).expect("nine of ten kept");
        let thinned_mean = MeanStatistics::over(&thinned).expect("nine trials have a mean");
        assert!((thinned_mean.mean() - 902.0 / 9.0).abs() < 1.0e-12);
        assert!((thinned_mean.mean() - 100.222_222_222_222_2).abs() < 1.0e-9);
        assert!(statistics.mean() < thinned_mean.mean());

        // And the thinned set is not a gate result: ten runs were made, nine were handed in, and
        // the difference is a discard after the fact rather than a rounding of the record.
        assert_eq!(thinned.provenance().discarded_after_the_fact(), 1);
        assert_eq!(
            GateResult::admit(
                measurement(card(7), Reduction::MeanOfTrials(thinned_mean)),
                &MeasurementProtocol::PARITY_GATE_SHORT,
            ),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::TrialsDiscardedAfterTheFact {
                    attempted: 10,
                    counted: 9,
                }
            ))
        );

        let record = measurement(card(7), Reduction::MeanOfTrials(statistics));
        // The warm-up is a separate, declared count. Its runs have no values anywhere in the type,
        // so they cannot be consulted after the fact and promoted into the statistic.
        assert_eq!(record.declared_warmup().get(), 1);
        assert_eq!(record.reduction().trials(), 10);
        assert_eq!(record.discarded_after_the_fact(), 0);
        let observation = DiagnosticObservation::of(record);
        assert!(
            observation
                .citation()
                .contains("warmup=1 discarded-after-the-fact=0"),
            "{}",
            observation.citation()
        );

        // A set cannot claim fewer runs than the trials it was handed.
        assert_eq!(
            TrialSet::counted(PRODUCTION, RATE, 2, vec![100.0, 101.0, 102.0]),
            Err(TelemetryError::FewerAttemptsThanTrials {
                attempted: 2,
                counted: 3,
            })
        );

        // A run that declared no warm-up is not a gate cell: this board's shader clock leaves idle
        // after about two seconds, so a first counted run measures a different machine.
        let no_warmup = Measurement::new(
            conditions(card(7), "bielik-7b"),
            DeclaredWarmup::of(0),
            Reduction::mean_of(&stable_trials(PRODUCTION)).expect("mean"),
            environment(),
        );
        assert_eq!(
            GateResult::admit(no_warmup, &MeasurementProtocol::PARITY_GATE_SHORT),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::WarmupNotDeclared {
                    required: 1,
                    declared: 0,
                }
            ))
        );
    }

    #[test]
    fn best_of_n_follows_the_metric_direction() {
        // Time to first token in nanoseconds: the most favourable run is the shortest one. Folding
        // every metric with `f64::max`, which is what this did before, reported 3000 — the slowest
        // run — as the best of the three for every latency in the inventory.
        let latencies = TrialSet::counted(
            DIAGNOSTIC,
            MetricKind::TimeToFirstToken,
            3,
            vec![1_000.0, 3_000.0, 2_000.0],
        )
        .expect("three durations");
        let best = BestStatistics::over(&latencies).expect("three trials have a best");
        assert!((best.best() - 1_000.0).abs() < 1.0e-12);
        assert!((best.best() - 3_000.0).abs() > 1.0);

        // A throughput still points the other way.
        let rates =
            TrialSet::counted(DIAGNOSTIC, RATE, 3, vec![29.1, 29.5, 29.3]).expect("three rates");
        let fastest = BestStatistics::over(&rates).expect("three trials have a best");
        assert!((fastest.best() - 29.5).abs() < 1.0e-12);

        // The direction comes from the unit, so no metric can be added without one.
        assert_eq!(
            MetricUnit::Nanoseconds.direction(),
            Direction::SmallerIsBetter
        );
        assert_eq!(
            MetricUnit::TokensPerSecond.direction(),
            Direction::LargerIsBetter
        );
        for metric in MetricKind::ALL {
            assert_eq!(metric.direction(), metric.unit().direction());
        }
    }

    #[test]
    fn zero_is_a_trial_only_where_its_unit_admits_it() {
        // Zero page faults is an answer; zero tokens per second is a counter that was not read.
        let counts = TrialSet::counted(DIAGNOSTIC, MetricKind::PageFaults, 3, vec![0.0, 0.0, 1.0])
            .expect("zero page faults is a measurement");
        assert_eq!(counts.len(), 3);
        assert_eq!(
            TrialSet::counted(PRODUCTION, RATE, 1, vec![0.0]),
            Err(TelemetryError::TrialIsNotAMeasurement {
                at: 0,
                value: 0.0,
                metric: RATE,
            })
        );
        // Non-finite is refused whatever the unit, and so is a negative count.
        assert!(matches!(
            TrialSet::counted(DIAGNOSTIC, MetricKind::PageFaults, 1, vec![f64::NAN]),
            Err(TelemetryError::TrialIsNotAMeasurement { .. })
        ));
        assert!(matches!(
            TrialSet::counted(DIAGNOSTIC, MetricKind::PageFaults, 1, vec![-1.0]),
            Err(TelemetryError::TrialIsNotAMeasurement { .. })
        ));
    }

    #[test]
    fn trace_id_carries_no_tenant_data() {
        let request = RequestId::new(17).expect("a request identity is not zero");
        let identifier = TraceId::of(request, 0);

        // The property is that the identifier is a function of two runtime-assigned numbers and of
        // nothing else. It is reproducible from them, and it separates them.
        assert_eq!(identifier, TraceId::of(request, 0));
        assert_ne!(identifier, TraceId::of(request, 1));
        let mut seen = Vec::new();
        for raw in 1..=64_u64 {
            for span in 0..8_u32 {
                let rendered =
                    TraceId::of(RequestId::new(raw).expect("not zero"), span).to_string();
                assert!(!seen.contains(&rendered), "two identities share {rendered}");
                seen.push(rendered);
            }
        }
        assert_eq!(seen.len(), 512);

        // Its rendering is a fixed-width hexadecimal run: thirty-two digits and nothing else, so
        // even a caller who chose the request number cannot spell anything in it.
        let rendered = identifier.to_string();
        assert_eq!(rendered.len(), "trace:".len() + 32);
        assert!(
            rendered
                .trim_start_matches("trace:")
                .chars()
                .all(|character| character.is_ascii_digit() || matches!(character, 'a'..='f')),
            "{rendered}"
        );

        // And there is no channel in the other direction. The two `compile_fail` doctests on
        // `TraceId` are the artifact: `From<&str>` does not exist, and neither does the `parse`
        // that used to accept any thirty-two hex digits nor the `as_bytes` that used to hand the
        // payload straight back. Both were removed rather than tightened, because neither had a
        // consumer: this crate has no export boundary.
        assert_eq!(TraceId::of(request, 0).to_string(), rendered);
    }

    #[test]
    fn thresholds_have_single_source() {
        let profile = MeasurementProtocol::PARITY_GATE_SHORT;

        // The profile's t is read out of the same table any other degrees of freedom would be,
        // by the profile's own trial count. There is no second literal to keep in step.
        assert_eq!(profile.student_t(), student_95_two_sided(9));
        assert_eq!(profile.student_t(), Some(2.262));
        // The interval a record carries comes from that same lookup.
        let statistics = MeanStatistics::over(&stable_trials(PRODUCTION)).expect("mean");
        assert_eq!(Some(statistics.interval().t()), profile.student_t());
        assert_eq!(
            statistics.interval().degrees_of_freedom(),
            profile.counted_trials() - 1
        );
        // One trial has no interval, so the table answers with nothing rather than a number.
        assert_eq!(student_95_two_sided(0), None);

        // And every number of the profile is checked against the document that decided it, the
        // trial count and the warm-up included: they are spelled as words there, so the test spells
        // the profile's own values as words and fails if the profile moves to a value the document
        // does not name.
        let adr = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../decisions/ADR-0003-parity-gate-measurement-protocol.md"
        ))
        .expect("the accepted measurement protocol is in the tree");
        let spelled = |count: u32| -> String {
            match count {
                1 => "one".to_owned(),
                10 => "ten".to_owned(),
                _ => format!("<{count} is not spelled in ADR-0003>"),
            }
        };
        assert!(adr.contains(profile.profile()), "profile name");
        assert!(
            adr.to_lowercase().contains(&format!(
                "{} counted trials",
                spelled(profile.counted_trials())
            )),
            "counted trials"
        );
        assert!(
            adr.contains(&format!(
                "({} by default)",
                spelled(profile.minimum_declared_warmup())
            )),
            "declared warm-up"
        );
        assert!(adr.contains("`n - 1`"), "sample deviation divisor");
        assert!(
            adr.contains(&format!("t = {}", profile.student_t().unwrap_or_default())),
            "student value"
        );
        assert!(
            adr.contains(&format!("CV > {:.0}%", profile.maximum_variation() * 100.0)),
            "variation bound"
        );
        // The gate matrix is the same kind of pair: the document writes it as `512 / 4096 / 16384`
        // and the profile holds it as a list, so the two are bound here rather than remembered.
        let matrix = profile
            .gate_matrix_contexts()
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(" / ");
        assert!(adr.contains(&format!("`{matrix}` matrix")), "gate matrix");
        // And the contexts the document names as observations are outside it, all three of them.
        for outside in [8_192_u32, 32_768, 131_072] {
            assert!(
                adr.contains(&format!("`{outside}`")),
                "ADR-0003 names {outside} as an out-of-matrix context"
            );
            assert!(
                !profile.is_gate_matrix_context(outside),
                "{outside} must not be a gate cell"
            );
        }
    }

    #[test]
    fn unavailable_environment_field_is_marked() {
        let recorded = environment();

        // The sensor this machine does not have is marked, with the reason, and renders as a
        // statement rather than as a temperature of zero degrees.
        assert!(!recorded.temperature_celsius_at_start().is_available());
        assert_eq!(
            recorded.temperature_celsius_at_start().unavailable_reason(),
            Some(UnavailableReason::NoSensor)
        );
        assert_eq!(recorded.temperature_celsius_at_start().measured(), None);
        assert_eq!(
            recorded.temperature_celsius_at_start().to_string(),
            "unavailable(no-sensor)"
        );
        // Four of the eight are answered by this machine; the four sensor fields are not, and
        // `TF-P02-038` added three of those four.
        assert_eq!(recorded.available_fields(), 4);

        // A measured zero is a different value from an unavailable field, and the two do not
        // render alike — which is the confusion the type exists to prevent.
        let idle = Recorded::Measured(PercentBusy::new(0).expect("zero percent"));
        assert_eq!(idle.to_string(), "0%");
        assert!(idle.is_available());
        let unread: Recorded<PercentBusy> = Recorded::Unavailable(UnavailableReason::NotCollected);
        assert_ne!(idle.to_string(), unread.to_string());

        // The whole record says so too, so a report cannot print a plausible environment for a
        // machine nobody interrogated.
        let rendered = recorded.to_string();
        for field in [
            "temperature-at-start=unavailable(no-sensor)",
            "temperature-at-end=unavailable(no-sensor)",
            "power-at-start=unavailable(no-sensor)",
            "power-at-end=unavailable(no-sensor)",
        ] {
            assert!(
                rendered.contains(field),
                "{field} is not rendered: {rendered}"
            );
        }
    }

    #[test]
    fn per_domain_and_per_durability_metrics_carry_their_dimension() {
        // "Per bandwidth domain" is a quantity, not a name in a list: the reading carries the
        // domain it came from, so two domains cannot be added up by accident.
        let first = BandwidthDomainLoad::new(
            BandwidthDomainId::new(1).expect("not zero"),
            Recorded::Measured(PercentBusy::new(70).expect("seventy percent")),
        );
        let second = BandwidthDomainLoad::new(
            BandwidthDomainId::new(2).expect("not zero"),
            Recorded::Unavailable(UnavailableReason::NoProducerYet),
        );
        assert_ne!(first.domain(), second.domain());
        assert_eq!(first.domain().to_string(), "bandwidth-domain:1");
        assert!(!second.load().is_available());
        assert_eq!(
            BandwidthDomainId::new(0),
            Err(TelemetryError::ZeroDomainIdentity)
        );
        assert_eq!(
            ContentionDomainId::new(3).expect("not zero").to_string(),
            "contention-domain:3"
        );

        // Step commit latency is split per durability class, because an ephemeral commit and a
        // replicated one differ by orders of magnitude and one mean would hide whichever is rarer.
        let latencies = StepCommitLatencyByDurability::new(
            Recorded::Measured(DurationNanos::new(1_200)),
            Recorded::Measured(DurationNanos::new(180_000)),
            Recorded::Unavailable(UnavailableReason::NoProducerYet),
        );
        assert_eq!(
            latencies.of(StepDurabilityClass::Ephemeral).measured(),
            Some(&DurationNanos::new(1_200))
        );
        assert_eq!(
            latencies
                .of(StepDurabilityClass::DurableReplicated)
                .unavailable_reason(),
            Some(UnavailableReason::NoProducerYet)
        );
        assert_eq!(StepDurabilityClass::ALL.len(), 3);
    }

    #[test]
    fn trace_stages_follow_the_documented_chain() {
        let mut trace =
            RequestTrace::accepted(TraceId::of(RequestId::new(3).expect("not zero"), 0));
        for stage in [
            TraceStage::Preprocess,
            TraceStage::CacheLookup,
            TraceStage::Admission,
            TraceStage::PrefillQueue,
            TraceStage::PrefillExecution,
            TraceStage::StateTransfer,
            TraceStage::StatefulStepQueue,
            TraceStage::Decode,
            TraceStage::StepCommit,
            TraceStage::Emit,
            TraceStage::CachePublish,
            TraceStage::ResourceRelease,
        ] {
            trace.enter(stage).expect("the documented chain");
        }
        assert_eq!(trace.stage(), TraceStage::ResourceRelease);

        // Emission after a commit either loops back for the next step or finishes the request;
        // both are in the chain and neither is a string somebody typed.
        let mut opening =
            RequestTrace::accepted(TraceId::of(RequestId::new(4).expect("not zero"), 0));
        assert_eq!(
            opening.enter(TraceStage::Decode),
            Err(TelemetryError::StageOutOfOrder {
                from: TraceStage::Accepted,
                to: TraceStage::Decode,
            })
        );
        assert!(TraceStage::StatefulStepQueue.follows(TraceStage::Emit));
        assert!(!TraceStage::Emit.follows(TraceStage::Decode));
        assert_eq!(TraceStage::ALL.len(), 15);
    }

    #[test]
    fn profiler_levels_are_disjoint_scopes() {
        // Seven levels, seven different subjects: no level is another one seen in more detail.
        let mut subjects = Vec::new();
        for level in ProfilerLevel::ALL {
            let subject = level.subject();
            assert!(!subjects.contains(&subject), "{level} repeats a subject");
            subjects.push(subject);
        }
        assert_eq!(subjects.len(), 7);
        // The type carries no ordering, so "turn the profiler up" is not expressible; the
        // compile-failure doctest on `ProfilerLevel` is the other half of this.
        assert_eq!(
            ProfilerLevel::Kernel.subject(),
            ProfiledSubject::OneKernelLaunch
        );
    }

    #[test]
    fn host_overhead_total_refuses_a_missing_part() {
        let complete = HostStepOverhead::new(
            Recorded::Measured(DurationNanos::new(1_000)),
            Recorded::Measured(DurationNanos::new(2_000)),
            Recorded::Measured(DurationNanos::new(300)),
            Recorded::Measured(DurationNanos::new(4_000)),
            Recorded::Measured(DurationNanos::new(700)),
        );
        assert_eq!(complete.total(), Ok(DurationNanos::new(8_000)));

        // A sum over four of five parts is smaller than the overhead, so it is not offered.
        let partial = HostStepOverhead::new(
            Recorded::Measured(DurationNanos::new(1_000)),
            Recorded::Measured(DurationNanos::new(2_000)),
            Recorded::Unavailable(UnavailableReason::NoProducerYet),
            Recorded::Measured(DurationNanos::new(4_000)),
            Recorded::Measured(DurationNanos::new(700)),
        );
        assert_eq!(
            partial.total(),
            Err(TelemetryError::HostOverheadPartUnavailable {
                part: HostOverheadPart::Constraints,
            })
        );
    }

    #[test]
    fn metric_inventory_is_named_and_unknown_is_refused() {
        let mut names = Vec::new();
        for metric in MetricKind::ALL.iter().copied() {
            let name = metric.as_str();
            assert!(!names.contains(&name), "{name} appears twice");
            names.push(name);
            assert_eq!(MetricKind::parse(name), Ok(metric));
        }
        assert_eq!(names.len(), 122);
        assert_eq!(
            MetricKind::parse("tokens-per-second"),
            Err(TelemetryError::UnknownMetric)
        );
        assert_eq!(MetricKind::parse(""), Err(TelemetryError::UnknownMetric));
        // The metrics with no producer in this phase are named as such rather than zeroed.
        assert_eq!(
            MetricKind::OutboxAckLag.phase_status(),
            MetricPhaseStatus::SchemaPlaceOnly
        );
        assert_eq!(
            MetricKind::DecodeTokensPerSecond.phase_status(),
            MetricPhaseStatus::HasProducerInPhaseTwo
        );
    }

    #[test]
    fn environment_label_refuses_anything_but_a_canonical_label() {
        // This constructor is the whole barrier between a record's textual fields and a prompt.
        // Its refusal path had no test at all, so a widened charset or a raised bound would have
        // broken nothing; these are the four shapes the bound exists to stop.
        for rejected in [
            "the quick brown fox jumped over the lazy dog",
            "Bielik-7B",
            "a".repeat(65).as_str(),
            "",
            "model\ttab",
            "prompt: write a poem",
        ] {
            assert_eq!(
                EnvironmentLabel::new(rejected),
                Err(TelemetryError::MalformedLabel),
                "{rejected:?} is not a canonical label"
            );
        }
        // And the bound is a bound, not a mood: sixty-four characters is still a label.
        assert!(EnvironmentLabel::new(&"a".repeat(64)).is_ok());
        assert!(EnvironmentLabel::new("bielik-11b-q4_k_m.gguf:v1").is_ok());
    }

    #[test]
    fn trials_that_answered_differently_are_not_a_cell() {
        // ADR-0003's one non-statistical collection clause: every trial has to answer the same,
        // and a cell where two trials answer differently ends in an error rather than in a mean
        // over two different answers. Nothing about a mean can notice that, so it is checked where
        // the answers still exist.
        let mut answers = agreeing(10);
        answers[6] = answer(0xb2);
        assert_eq!(
            TrialSet::counted_agreeing(PRODUCTION, RATE, 10, vec![100.0; 10], &answers),
            Err(TelemetryError::TrialsDisagreed { at: 6 })
        );

        // A set handed fewer answers than trials has not been checked either.
        assert_eq!(
            TrialSet::counted_agreeing(PRODUCTION, RATE, 10, vec![100.0; 10], &agreeing(9)),
            Err(TelemetryError::AnswerCountMismatch {
                trials: 10,
                answers: 9,
            })
        );

        // A set built without answers records the absence rather than a pass, and the gate refuses
        // it — an unchecked cell is not a checked one.
        let unchecked = unchecked_trials(PRODUCTION);
        assert_eq!(
            unchecked.provenance().answers(),
            AnswerAgreement::NotRecorded
        );
        let measurement = measurement(
            card(7),
            Reduction::mean_of(&unchecked).expect("ten trials have a mean"),
        );
        assert!(
            DiagnosticObservation::of(measurement.clone())
                .citation()
                .contains("answers=not-recorded")
        );
        assert_eq!(
            GateResult::admit(measurement, &MeasurementProtocol::PARITY_GATE_SHORT),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::TrialsDidNotAgree {
                    agreement: AnswerAgreement::NotRecorded,
                }
            ))
        );

        // The checked set is admitted, and says so in the citation.
        let admitted =
            GateResult::admit(gate_measurement(), &MeasurementProtocol::PARITY_GATE_SHORT)
                .expect("the stable fixture answers the same every trial");
        // The whole citation, pinned: evidence quotes this line, so a change to the format is a
        // change to a document rather than a detail.
        assert_eq!(
            admitted.citation(),
            "100.0000 tokens/s mean-of-trials(n=10) ci95=\u{b1}1.5080(t=2.262,df=9) cv=0.0211 \
             gate on physical-device:7 model=bielik-7b context=4096 \
             metric=decode-tokens-per-second path=production-serving \
             protocol=tentaforge-parity-gate-v1 warmup=1 \
             discarded-after-the-fact=0 answers=checked kernel=6.12.0-fixture \
             kfd-minor=23 firmware=3430"
        );
    }

    #[test]
    fn a_context_outside_the_gate_matrix_is_not_a_gate_cell() {
        // ADR-0003: contexts outside the matrix are reported as observations and do not enter the
        // mean or the 0.98x rule. The refusal is here rather than in a report that has to remember
        // to leave them out.
        let protocol = MeasurementProtocol::PARITY_GATE_SHORT;
        assert_eq!(protocol.gate_matrix_contexts(), &[512, 4096, 16384]);
        for context in [8_192_u32, 32_768, 131_072, 1] {
            let conditions = MeasurementConditions::new(
                card(7),
                label("bielik-7b"),
                ContextTokens::new(context).expect("a non-zero context"),
            );
            let outside = Measurement::new(
                conditions,
                DeclaredWarmup::of(1),
                Reduction::mean_of(&stable_trials(PRODUCTION)).expect("ten trials have a mean"),
                environment(),
            );
            // It is still a perfectly good observation: the type refuses the gate, not the record.
            let observation = DiagnosticObservation::of(outside.clone());
            assert!(
                observation
                    .citation()
                    .contains(&format!("context={context}"))
            );
            assert_eq!(
                GateResult::admit(outside, &protocol),
                Err(TelemetryError::NotGateGrade(
                    ClauseFailure::ContextOutsideGateMatrix {
                        context: ContextTokens::new(context).expect("a non-zero context"),
                        matrix: protocol.gate_matrix_contexts(),
                    }
                ))
            );
        }
        // Every cell of the matrix itself is admitted.
        for context in protocol.gate_matrix_contexts().iter().copied() {
            let conditions = MeasurementConditions::new(
                card(7),
                label("bielik-7b"),
                ContextTokens::new(context).expect("a non-zero context"),
            );
            let inside = Measurement::new(
                conditions,
                DeclaredWarmup::of(1),
                Reduction::mean_of(&stable_trials(PRODUCTION)).expect("ten trials have a mean"),
                environment(),
            );
            assert!(
                GateResult::admit(inside, &protocol).is_ok(),
                "context {context}"
            );
        }
    }

    /// A gate result for one cell of one model, both sides taken the same way.
    fn gate_cell(model: &str, context: u32, values: Vec<f64>) -> GateResult {
        gate_cell_on(model, context, values, host())
    }

    /// The same, on a named host, so a comparison across two environments can be built at all.
    fn gate_cell_on(
        model: &str,
        context: u32,
        values: Vec<f64>,
        host: HostEnvironment,
    ) -> GateResult {
        let trials = TrialSet::counted_agreeing(PRODUCTION, RATE, 10, values, &agreeing(10))
            .expect("trials");
        let measurement = Measurement::new(
            MeasurementConditions::new(
                card(7),
                label(model),
                ContextTokens::new(context).expect("a non-zero context"),
            ),
            DeclaredWarmup::of(1),
            Reduction::mean_of(&trials).expect("ten trials have a mean"),
            environment_on(host),
        );
        GateResult::admit(measurement, &MeasurementProtocol::PARITY_GATE_SHORT)
            .expect("a gate cell")
    }

    /// The frozen binary of one of the two reference builds.
    /// **A reference cell cannot be built from a build nobody has shown to answer correctly.**
    ///
    /// `TF-P02-GATE`'s `Definition of Ready` asks for a reference that is frozen, correct and the
    /// faster of two. Frozen was enforced by the digest; faster by `ReferenceChoice`; **correct by
    /// nothing at all** — `ReferenceCell` had three fields and none of them was about answers, so
    /// every ratio's reference half came from a build whose arithmetic nobody had checked. This is
    /// that clause, and it is a clause rather than a note because the cell refuses without it.
    ///
    /// **Mutation, `reference.rs`: drop the `covers` check in `ReferenceCell::admit`.** An empty
    /// control is accepted and the gate cites a reference nobody controlled — the state this round
    /// found and closed.
    ///
    /// **Mutation, `reference.rs`: drop the digest check.** A control taken against `build-clean` is
    /// accepted for a `build-tuned` cell, which is evidence about the wrong binary.
    #[test]
    fn a_reference_cell_refuses_a_build_whose_answers_nobody_compared() {
        let binary = frozen(FrozenReference::BuildTuned);
        let trials = binary
            .counted_trials(RATE, 10, vec![100.0; 10])
            .expect("trials");
        let measurement = || {
            Measurement::new(
                MeasurementConditions::new(
                    card(7),
                    label("bielik-7b"),
                    ContextTokens::new(512).expect("a non-zero context"),
                ),
                DeclaredWarmup::of(20),
                Reduction::mean_of(&trials).expect("ten trials have a mean"),
                environment_with_sensors(),
            )
        };

        // Nobody compared anything: the refusal names the model rather than the cell passing.
        let empty = ReferenceAnswerControl::against(&binary);
        assert_eq!(
            ReferenceCell::admit(
                measurement(),
                &MeasurementProtocol::PARITY_GATE_WARM_SENSORS,
                binary,
                &empty,
            ),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReferenceAnswersNotCompared {
                    model: label("bielik-7b")
                }
            ))
        );

        // A control about the other frozen build is evidence about the other frozen build.
        let other = controlled(&frozen(FrozenReference::BuildClean), "bielik-7b");
        assert_eq!(
            ReferenceCell::admit(
                measurement(),
                &MeasurementProtocol::PARITY_GATE_WARM_SENSORS,
                binary,
                &other,
            ),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReferenceControlIsForAnotherBuild {
                    control: FrozenReference::BuildClean,
                    cell: FrozenReference::BuildTuned,
                }
            ))
        );

        // A control about another model does not cover this one.
        let elsewhere = controlled(&binary, "qwen38-27b");
        assert!(matches!(
            ReferenceCell::admit(
                measurement(),
                &MeasurementProtocol::PARITY_GATE_WARM_SENSORS,
                binary,
                &elsewhere,
            ),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReferenceAnswersNotCompared { .. }
            ))
        ));

        // And the control this cell needs admits it.
        assert!(
            ReferenceCell::admit(
                measurement(),
                &MeasurementProtocol::PARITY_GATE_WARM_SENSORS,
                binary,
                &controlled(&binary, "bielik-7b"),
            )
            .is_ok()
        );
    }

    /// A control is obtainable only by comparing two real sequences, and a difference is a refusal.
    ///
    /// **Mutation, `reference.rs`: in `agreeing`, record the model without comparing.** Every case
    /// below is accepted, and a reference that answers differently at token two becomes evidence
    /// that it answers the same.
    ///
    /// **Mutation, `reference.rs`: drop the `is_empty` guard.** Two empty sequences "agree", so a
    /// control covering every model can be minted from nothing at all.
    #[test]
    fn a_control_is_the_comparison_and_not_a_claim_about_it() {
        let binary = frozen(FrozenReference::BuildTuned);
        let control = ReferenceAnswerControl::against(&binary);
        assert!(control.models().is_empty());
        assert_eq!(control.build(), FrozenReference::BuildTuned);

        // Nothing compared is not agreement.
        for (ours, reference) in [
            (Vec::new(), vec![283_u32]),
            (vec![283_u32], Vec::new()),
            (Vec::new(), Vec::new()),
        ] {
            assert!(matches!(
                ReferenceAnswerControl::against(&binary).agreeing(
                    label("bielik-7b"),
                    &ours,
                    &reference
                ),
                Err(TelemetryError::NotGateGrade(
                    ClauseFailure::ReferenceAnswersNotCompared { .. }
                ))
            ));
        }

        // A difference is refused, with the position and both tokens in it.
        assert_eq!(
            ReferenceAnswerControl::against(&binary).agreeing(
                label("bielik-7b"),
                &[283, 263, 331],
                &[283, 263, 999]
            ),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReferenceAnswersDiffer {
                    model: label("bielik-7b"),
                    position: 2,
                    ours: 331,
                    reference: 999,
                }
            ))
        );

        // Agreement covers the model it was taken on and no other.
        let taken = controlled(&binary, "bielik-7b");
        assert!(taken.covers(&label("bielik-7b")));
        assert!(!taken.covers(&label("qwen38-27b")));
        assert_eq!(taken.digest_hex().len(), 64);
    }

    /// **The frozen control covers exactly the models `ADR-0003` recorded, and no others.**
    ///
    /// The frozen set is the same kind of written-down fact as the two build digests: it says *that
    /// the comparison was taken and agreed*, per build and per model, so a cell can cite it instead
    /// of every operator needing the reference build on disk and a free device. What it must never
    /// become is a way to mint a control for a model nobody compared.
    ///
    /// **Mutation, `reference.rs`: make `frozen` ignore the build and cover every row.** A control
    /// for `build-clean` starts covering models compared only against `build-tuned`, which is
    /// evidence about the wrong binary — the exact thing the digest check refuses.
    ///
    /// **Mutation, `reference.rs`: add a model to `FROZEN_ANSWER_CONTROLS` with no continuation.**
    /// It stops compiling, because the table's shape requires the answer that agreed to be stated.
    #[test]
    fn the_frozen_control_covers_the_models_the_decision_recorded() {
        for build in [FrozenReference::BuildClean, FrozenReference::BuildTuned] {
            let binary = frozen(build);
            let control = ReferenceAnswerControl::frozen(&binary);
            assert_eq!(control.build(), build);
            for model in ["bielik-7b", "bielik-11b", "qwen38-27b"] {
                assert!(
                    control.covers(&label(model)),
                    "{build} does not cover {model}"
                );
            }
            // The fourth frozen profile was never compared and must not be covered by silence.
            assert!(!control.covers(&label("qwen36-27b")));
            assert_eq!(control.models().len(), 3);
        }
    }

    /// The text form of the agreement is the same clause over the representation both sides emit.
    ///
    /// **Mutation, `reference.rs`: in `agreeing_on_text`, compare the whole strings instead of the
    /// shared prefix.** A reference stopped one token earlier than us — which is what a token budget
    /// does — is reported as a disagreement, and the control refuses a build that agreed.
    ///
    /// **Mutation, `reference.rs`: drop the `mine != theirs` check.** Two different answers are
    /// recorded as agreement, which is the whole hole this type was built to close.
    #[test]
    fn a_control_can_be_taken_over_the_text_both_instruments_emit() {
        let binary = frozen(FrozenReference::BuildTuned);
        let ours = "Warsaw. It is located in the central-eastern part of";
        let reference = "Warsaw. It is located in the central-eastern part";

        // A prefix that agrees is agreement over what the shorter instrument produced.
        let taken = ReferenceAnswerControl::against(&binary)
            .agreeing_on_text(label("bielik-7b"), ours, reference)
            .expect("a prefix that agrees is agreement");
        assert!(taken.covers(&label("bielik-7b")));

        // A character difference is not.
        assert_eq!(
            ReferenceAnswerControl::against(&binary).agreeing_on_text(
                label("bielik-7b"),
                "Warsaw. It is located",
                "Warsaw. It was located"
            ),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReferenceAnswersDiffer {
                    model: label("bielik-7b"),
                    position: 11,
                    ours: 0,
                    reference: 0,
                }
            ))
        );

        // And nothing compared is still not agreement.
        assert!(matches!(
            ReferenceAnswerControl::against(&binary).agreeing_on_text(label("bielik-7b"), "", "x"),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReferenceAnswersNotCompared { .. }
            ))
        ));
    }

    /// A control saying the frozen build answered exactly what this runtime answered.
    ///
    /// `TF-P02-GATE`'s missing half, in a test's smallest form: two identical sequences compared at
    /// construction, which is the only way one of these can come into existence. A test that wanted
    /// a reference cell now has to say which model's answers were controlled, because the cell
    /// refuses without it.
    fn controlled(binary: &FrozenReferenceBinary, model: &str) -> ReferenceAnswerControl {
        ReferenceAnswerControl::against(binary)
            .agreeing(label(model), &[283, 263, 331], &[283, 263, 331])
            .expect("two identical sequences agree")
    }

    fn frozen(build: FrozenReference) -> FrozenReferenceBinary {
        FrozenReferenceBinary::frozen_for_tests(build)
    }

    /// The reference side of a cell, taken with one of the two frozen external builds.
    ///
    /// The trials go through `TrialSet::counted`, not `counted_agreeing`: `llama-bench` reports no
    /// answer, so the cell records `NotRecorded` and prints it rather than claiming a comparison
    /// nothing made. See `reference.rs`.
    fn reference_cell(
        model: &str,
        context: u32,
        values: Vec<f64>,
        build: FrozenReference,
    ) -> ReferenceCell {
        reference_cell_on(model, context, values, build, host())
    }

    fn reference_cell_on(
        model: &str,
        context: u32,
        values: Vec<f64>,
        build: FrozenReference,
        host: HostEnvironment,
    ) -> ReferenceCell {
        let binary = frozen(build);
        let trials = binary.counted_trials(RATE, 10, values).expect("trials");
        let measurement = Measurement::new(
            MeasurementConditions::new(
                card(7),
                label(model),
                ContextTokens::new(context).expect("a non-zero context"),
            ),
            DeclaredWarmup::of(1),
            Reduction::mean_of(&trials).expect("ten trials have a mean"),
            environment_on(host),
        );
        let control = controlled(&binary, model);
        ReferenceCell::admit(
            measurement,
            &MeasurementProtocol::PARITY_GATE_SHORT,
            binary,
            &control,
        )
        .expect("a reference cell")
    }

    /// A host that reports no versions still produces an admissible gate result (ADR-0030).
    ///
    /// The versions are provenance: an unreported one is recorded as unavailable and never refuses
    /// the stamp, the record or its admission.
    #[test]
    fn unreported_host_versions_never_refuse_a_measurement() {
        let unreported = HostEnvironment::new(
            Recorded::Unavailable(UnavailableReason::NotExposedByDriver),
            Recorded::Unavailable(UnavailableReason::NotExposedByDriver),
            Recorded::Unavailable(UnavailableReason::NotExposedByDriver),
        );
        let record = GateResult::admit(
            measurement_on(
                card(7),
                Reduction::mean_of(&stable_trials(PRODUCTION)).expect("ten trials have a mean"),
                unreported,
            ),
            &MeasurementProtocol::PARITY_GATE_SHORT,
        )
        .expect("unreported versions do not refuse admission");
        let citation = record.citation();
        assert!(
            citation.contains("kernel=unavailable(not-exposed-by-driver)"),
            "{citation}"
        );
        assert!(
            citation.contains("firmware=unavailable(not-exposed-by-driver)"),
            "{citation}"
        );
    }

    /// Two cells taken with two instruments do not divide into a ratio.
    ///
    /// `ADR-0003` as amended 2026-08-24: a matrix taken under profile `v1` is not comparable with
    /// one taken under `v2`, and the profile identifier is recorded with every cell. Before this,
    /// `GateResult::admit` took the profile, checked it and dropped it, and `CellRatio` compared
    /// metric, model, device, context and host — so a `v2` candidate and a `v1` reference on one
    /// host built a cell in silence, and `GateGeomean` counted it.
    #[test]
    fn two_cells_taken_with_two_instruments_do_not_build_a_ratio() {
        let trials = |value: f64| {
            TrialSet::counted_agreeing(PRODUCTION, RATE, 10, vec![value; 10], &agreeing(10))
                .expect("trials")
        };
        let cell = |value: f64, warmup: u32, protocol: &MeasurementProtocol| {
            let measurement = Measurement::new(
                MeasurementConditions::new(
                    card(7),
                    label("bielik-7b"),
                    ContextTokens::new(512).expect("a non-zero context"),
                ),
                DeclaredWarmup::of(warmup),
                Reduction::mean_of(&trials(value)).expect("ten trials have a mean"),
                environment(),
            );
            GateResult::admit(measurement, protocol).expect("a gate cell")
        };
        let reference_side = |value: f64, warmup: u32, protocol: &MeasurementProtocol| {
            let binary = frozen(FrozenReference::BuildTuned);
            let set = binary
                .counted_trials(RATE, 10, vec![value; 10])
                .expect("trials");
            let measurement = Measurement::new(
                MeasurementConditions::new(
                    card(7),
                    label("bielik-7b"),
                    ContextTokens::new(512).expect("a non-zero context"),
                ),
                DeclaredWarmup::of(warmup),
                Reduction::mean_of(&set).expect("ten trials have a mean"),
                environment(),
            );
            let control = controlled(&binary, "bielik-7b");
            ReferenceCell::admit(measurement, protocol, binary, &control).expect("a reference cell")
        };

        // The profile travels with the cell rather than being an argument that was checked once.
        let reference = reference_side(100.0, 1, &MeasurementProtocol::PARITY_GATE_SHORT);
        assert_eq!(
            reference.protocol().profile(),
            MeasurementProtocol::PARITY_GATE_SHORT.profile()
        );
        assert!(
            reference
                .citation()
                .contains("protocol=tentaforge-parity-gate-v1"),
            "{}",
            reference.citation()
        );
        // A diagnostic observation was admitted under no profile and says so, rather than being
        // read as the current one.
        let observation = DiagnosticObservation::of(gate_measurement());
        assert!(
            observation.citation().contains("protocol=none"),
            "{}",
            observation.citation()
        );

        // Same host, same cell, another profile: refused, naming the instrument.
        let other_profile = cell(110.0, 1, &MeasurementProtocol::TEST_ALTERNATE_PROFILE);
        assert_eq!(
            CellRatio::of(&other_profile, &reference),
            Err(TelemetryError::ReferenceIsNotTheSameCell {
                field: CellField::Protocol
            })
        );

        // Same profile, two different declared warm-ups: also two instruments. The profile only
        // bounds the warm-up from below, so `v1` admits a cell that declared one and a cell that
        // declared twenty, and those two measured two different machines.
        let long_warmup = cell(110.0, 20, &MeasurementProtocol::PARITY_GATE_SHORT);
        assert_eq!(
            CellRatio::of(&long_warmup, &reference),
            Err(TelemetryError::ReferenceIsNotTheSameCell {
                field: CellField::DeclaredWarmup
            })
        );

        // And the geometric mean will not fold two cells taken under two profiles either.
        let matched = cell(110.0, 1, &MeasurementProtocol::PARITY_GATE_SHORT);
        let v1_cell = CellRatio::of(&matched, &reference).expect("one instrument, one ratio");
        assert_eq!(v1_cell.protocol(), "tentaforge-parity-gate-v1");
        let other_reference =
            reference_side(100.0, 1, &MeasurementProtocol::TEST_ALTERNATE_PROFILE);
        let other_cell =
            CellRatio::of(&other_profile, &other_reference).expect("one instrument, one ratio");
        assert_eq!(
            GateGeomean::over(&[v1_cell, other_cell]),
            Err(TelemetryError::ReferenceIsNotTheSameCell {
                field: CellField::Protocol
            })
        );
    }

    /// A profile may require an environment field, and requiring it never reaches an observation.
    ///
    /// **This is the shape `ADR-0003`'s amendment needs and the host triple does not have.** The
    /// triple is mandatory by being a positional parameter of a type `GateResult` and
    /// `DiagnosticObservation` both hold, so making a sensor reading mandatory the same way makes
    /// it mandatory for a diagnostic run on a machine with no sensor — the case `Recorded` and
    /// `UnavailableReason::NoSensor` exist for. The requirement therefore sits in
    /// `GateResult::admit`, driven by a list the profile declares,
    /// and `TF-P02-038` adds hotspot temperature and power by declaring them in `v2`.
    #[test]
    fn a_profile_may_require_an_environment_field_and_only_of_a_gate_cell() {
        // The fixture environment has no temperature: `Unavailable(NoSensor)`, which is the honest
        // answer this machine gives.
        let measurement = gate_measurement();
        assert!(
            !measurement
                .environment()
                .is_available(EnvironmentField::TemperatureCelsiusAtStart)
        );

        // `v1` requires none of the five, so the cell is admitted.
        assert!(
            GateResult::admit(measurement.clone(), &MeasurementProtocol::PARITY_GATE_SHORT).is_ok()
        );

        // A profile that requires it refuses the same cell, naming the field.
        assert_eq!(
            GateResult::admit(
                measurement.clone(),
                &MeasurementProtocol::TEST_REQUIRES_TEMPERATURE
            ),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::EnvironmentFieldMissingForGate {
                    field: EnvironmentField::TemperatureCelsiusAtStart
                }
            ))
        );

        // And the observation of the very same measurement is still constructible, which is the
        // half a constructor-level requirement would have destroyed.
        let observation = DiagnosticObservation::of(measurement);
        assert_eq!(observation.measurement().host(), &host());
        assert!(
            !observation
                .measurement()
                .environment()
                .is_available(EnvironmentField::TemperatureCelsiusAtStart)
        );
        assert_eq!(
            observation.measurement().environment().available_fields(),
            4
        );

        // The field the profile requires, once measured, admits the cell.
        let with_sensor = Measurement::new(
            conditions(card(7), "bielik-7b"),
            DeclaredWarmup::of(1),
            Reduction::mean_of(&stable_trials(PRODUCTION)).expect("mean"),
            EnvironmentRecord::new(
                host(),
                Recorded::Measured(label("r9700-gfx1201")),
                Recorded::Measured(label("kfd-1.23")),
                Recorded::Measured(2_900),
                Recorded::Measured(63),
                Recorded::Measured(100),
                Recorded::Measured(PowerMilliwatts::new(299_500).expect("a board draw")),
                Recorded::Measured(PowerMilliwatts::new(300_000).expect("a board draw")),
                Recorded::Measured(PercentBusy::new(0).expect("zero percent")),
            ),
        );
        assert!(
            GateResult::admit(with_sensor, &MeasurementProtocol::TEST_REQUIRES_TEMPERATURE).is_ok()
        );
    }

    /// The host stamp is mandatory and travels to the quoted line as provenance.
    #[test]
    fn a_measurement_without_kernel_kfd_and_firmware_is_not_constructible() {
        // The compile-time half is the `compile_fail` doctest on `Measurement`, which offers
        // `EnvironmentRecord::new` its old five arguments and does not compile.
        // And the three values travel all the way to the quoted line as provenance.
        let record = GateResult::admit(gate_measurement(), &MeasurementProtocol::PARITY_GATE_SHORT)
            .expect("the stable fixture meets every clause");
        let citation = record.citation();
        assert!(citation.contains("kernel=6.12.0-fixture"), "{citation}");
        assert!(citation.contains("kfd-minor=23"), "{citation}");
        assert!(citation.contains("firmware=3430"), "{citation}");
        assert_eq!(
            record.measurement().host().kfd_ioctl_minor(),
            Recorded::Measured(23)
        );
        assert_eq!(
            record.measurement().host().gpu_firmware(),
            Recorded::Measured(3_430)
        );
    }

    /// Records that differ only in their host software versions are directly comparable.
    ///
    /// `ADR-0030`: kernel release, KFD ioctl minor and GPU firmware are provenance. A ratio, the
    /// gate's per-model geometric mean and an absolute aggregate all accept two sides taken under
    /// different versions, and every record still carries the versions it was produced under.
    #[test]
    fn records_that_differ_only_in_host_versions_are_directly_comparable() {
        assert_ne!(host(), another_host());
        let today = gate_cell_on("bielik-7b", 512, vec![110.0; 10], host());
        let earlier = reference_cell_on(
            "bielik-7b",
            512,
            vec![100.0; 10],
            FrozenReference::BuildTuned,
            another_host(),
        );
        let ratio = CellRatio::of(&today, &earlier).expect("versions do not refuse a ratio");
        assert!((ratio.ratio() - 1.1).abs() < 1.0e-12);
        let geomean = GateGeomean::over(&[ratio]).expect("versions do not refuse the gate mean");
        assert!((geomean.value() - 1.1).abs() < 1.0e-12);
        assert_eq!(today.measurement().host(), &host());
        assert_eq!(earlier.measurement().host(), &another_host());

        let here = DiagnosticObservation::of(measurement(
            card(7),
            Reduction::mean_of(&stable_trials(DIAGNOSTIC)).expect("mean"),
        ));
        let there = DiagnosticObservation::of(measurement_on(
            card(7),
            Reduction::mean_of(&stable_trials(DIAGNOSTIC)).expect("mean"),
            another_host(),
        ));
        let aggregate =
            Aggregate::geometric_mean(&[here, there]).expect("versions do not refuse an aggregate");
        assert_eq!(aggregate.cells(), 2);

        // And a version move does not stop a cell being a gate result.
        let moved = measurement_on(
            card(7),
            Reduction::mean_of(&stable_trials(PRODUCTION)).expect("mean"),
            another_host(),
        );
        assert!(GateResult::admit(moved, &MeasurementProtocol::PARITY_GATE_SHORT).is_ok());
    }

    #[test]
    fn the_gate_number_is_a_geomean_of_ratios_against_a_named_reference() {
        // ADR-0003 decides the gate on a ratio taken from the MEANS, per cell, against the faster
        // of the two frozen references — and the choice of reference "has to be recorded together
        // with the result". Before this, the crate could only fold absolute values, so the
        // quantity the document defines was not expressible at all.
        //
        // Two cells, hand-computed: 110/100 = 1.1 and 90/100 = 0.9, whose geometric mean is
        // sqrt(0.99) = 0.99498743710662... The arithmetic mean of the two would be 1.0, which is
        // the mistake a geomean over ratios exists to avoid.
        let candidate_512 = gate_cell("bielik-7b", 512, vec![110.0; 10]);
        let reference_512 = reference_cell(
            "bielik-7b",
            512,
            vec![100.0; 10],
            FrozenReference::BuildTuned,
        );
        let candidate_4096 = gate_cell("bielik-7b", 4096, vec![90.0; 10]);
        let reference_4096 = reference_cell(
            "bielik-7b",
            4096,
            vec![100.0; 10],
            FrozenReference::BuildClean,
        );

        let low =
            CellRatio::of(&candidate_512, &reference_512).expect("both sides are the same cell");
        let high =
            CellRatio::of(&candidate_4096, &reference_4096).expect("both sides are the same cell");
        assert!((low.ratio() - 1.1).abs() < 1.0e-12, "{}", low.ratio());
        assert!((high.ratio() - 0.9).abs() < 1.0e-12, "{}", high.ratio());
        // The reference is in the value, not in a convention.
        assert_eq!(low.reference_build(), FrozenReference::BuildTuned);
        assert_eq!(high.reference_build(), FrozenReference::BuildClean);
        assert!(low.to_string().contains("build-tuned"), "{low}");
        // Both intervals travel with the ratio, as the document requires.
        assert_eq!(low.candidate().interval().t(), 2.262);
        assert_eq!(low.reference().interval().degrees_of_freedom(), 9);

        let geomean = GateGeomean::over(&[low.clone(), high]).expect("two cells of one model");
        assert_eq!(geomean.cells(), 2);
        let expected = 0.99_f64.sqrt();
        assert!(
            (geomean.value() - expected).abs() < 1.0e-12,
            "{} is not {expected}",
            geomean.value()
        );
        assert!((geomean.lowest_cell() - 0.9).abs() < 1.0e-12);

        // The two rendered forms, pinned because evidence quotes them.
        assert_eq!(
            geomean.to_string(),
            "0.9950x geomean of 2 ratio cells of bielik-7b, lowest cell 0.9000x, \
             metric=decode-tokens-per-second on physical-device:7"
        );
        assert_eq!(
            low.to_string(),
            "1.1000x bielik-7b context=512 against build-tuned \
             (candidate 110.0000±0.0000, reference 100.0000±0.0000) \
             metric=decode-tokens-per-second protocol=tentaforge-parity-gate-v1 warmup=1 \
             on physical-device:7"
        );

        // A reference measured on another cell is not this cell's reference.
        let other_context = reference_cell(
            "bielik-7b",
            16384,
            vec![100.0; 10],
            FrozenReference::BuildClean,
        );
        assert_eq!(
            CellRatio::of(&candidate_512, &other_context),
            Err(TelemetryError::ReferenceIsNotTheSameCell {
                field: CellField::Context,
            })
        );
        let other_model = reference_cell(
            "qwen3-8b",
            512,
            vec![100.0; 10],
            FrozenReference::BuildClean,
        );
        assert_eq!(
            CellRatio::of(&candidate_512, &other_model),
            Err(TelemetryError::ReferenceIsNotTheSameCell {
                field: CellField::Model,
            })
        );

        // And one context cannot be counted twice into a model's mean.
        let again = CellRatio::of(&candidate_512, &reference_512).expect("the same cell again");
        let once = CellRatio::of(&candidate_512, &reference_512).expect("the same cell");
        assert_eq!(
            GateGeomean::over(&[once, again]),
            Err(TelemetryError::DuplicateGateMatrixCell {
                context: ContextTokens::new(512).expect("a non-zero context"),
                at: 1,
            })
        );
        assert_eq!(
            GateGeomean::over(&[]),
            Err(TelemetryError::NothingToAggregate)
        );
    }

    #[test]
    fn the_constructors_refuse_what_they_say_they_refuse() {
        // Four refusal paths that existed with no test behind them: a widened bound on any of them
        // would have broken nothing.
        assert_eq!(
            ContextTokens::new(0),
            Err(TelemetryError::ZeroContextLength)
        );
        assert_eq!(
            PercentBusy::new(101),
            Err(TelemetryError::PercentOutOfRange { percent: 101 })
        );
        assert_eq!(
            PercentBusy::new(255),
            Err(TelemetryError::PercentOutOfRange { percent: 255 })
        );
        assert!(PercentBusy::new(100).is_ok());
        assert_eq!(
            TrialSet::counted(PRODUCTION, RATE, 0, Vec::new()),
            Err(TelemetryError::EmptyTrialSet)
        );
        assert_eq!(
            BandwidthDomainId::new(0),
            Err(TelemetryError::ZeroDomainIdentity)
        );

        // Two metrics do not aggregate into one number, and the refusal names which one differed
        // and where.
        let latency_trials = TrialSet::counted_agreeing(
            PRODUCTION,
            MetricKind::SchedulerDelay,
            10,
            vec![1_000.0; 10],
            &agreeing(10),
        )
        .expect("ten latency trials");
        let rate = DiagnosticObservation::of(measurement(
            card(7),
            Reduction::mean_of(&stable_trials(PRODUCTION)).expect("a mean"),
        ));
        let latency = DiagnosticObservation::of(measurement(
            card(7),
            Reduction::mean_of(&latency_trials).expect("a mean"),
        ));
        assert_eq!(
            Aggregate::geometric_mean(&[rate, latency]),
            Err(TelemetryError::MetricMismatch {
                expected: MetricKind::DecodeTokensPerSecond,
                found: MetricKind::SchedulerDelay,
                at: 1,
            })
        );
    }

    #[test]
    fn trial_set_invariants_make_the_best_finite() {
        // `BestStatistics::over` has no non-finite branch, and this is the closed set that makes
        // one unnecessary: an empty set and a non-finite trial are both refused at construction,
        // so the fold always sees at least one finite value and returns one of them. The branch
        // that used to stand there answered `EmptyTrialSet` for a set that cannot be empty.
        assert_eq!(
            TrialSet::counted(PRODUCTION, RATE, 1, Vec::new()),
            Err(TelemetryError::EmptyTrialSet)
        );
        for rogue in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            // `NaN != NaN`, so the shape is matched rather than compared.
            match TrialSet::counted(PRODUCTION, RATE, 2, vec![100.0, rogue]) {
                Err(TelemetryError::TrialIsNotAMeasurement { at, value, metric }) => {
                    assert_eq!(at, 1);
                    assert_eq!(metric, RATE);
                    assert!(!value.is_finite());
                }
                other => panic!("{rogue} was admitted as a trial: {other:?}"),
            }
        }
        // Every trial finite and at least one of them, so the best is one of the values.
        let set = stable_trials(PRODUCTION);
        let best = BestStatistics::over(&set).expect("a finite best");
        assert!(best.best().is_finite());
        assert!((best.best() - 102.0).abs() < 1.0e-12);
    }

    #[test]
    fn the_record_schema_names_itself_and_its_version() {
        // "Versioned" was declared by a constant nothing read: no test, no consumer, and the
        // version string sat outside the block the schema test compares byte for byte.
        let schema = measurement_record_schema().expect("the schema names itself");
        assert_eq!(schema.name(), MEASUREMENT_RECORD_SCHEMA_NAME);
        assert_eq!(schema.name(), "telemetry-measurement-record");
        assert_eq!(MEASUREMENT_RECORD_SCHEMA_VERSION, 5);
        assert_eq!(schema.to_string(), "telemetry-measurement-record/v5");
        // And the version is now inside the compared block, so a bump that is not carried into
        // evidence fails `evidence_schema_matches_the_code_exactly` rather than nothing.
        assert!(canonical_schema_listing().starts_with(&format!("schema: {schema}\n")));
    }

    #[test]
    fn the_record_carries_exactly_the_fields_its_version_claims() {
        // A field added to `Measurement` bumps the schema version, says record.rs. Nothing
        // enforced that, so this pins the field set the way the record actually renders it: every
        // named field of the record and everything nested in it. Adding one here is a deliberate
        // edit of this list and of `MEASUREMENT_RECORD_SCHEMA_VERSION` together.
        let rendered = format!("{:?}", gate_measurement());
        let mut fields: Vec<String> = Vec::new();
        for fragment in rendered.split(", ") {
            for piece in fragment.split(['{', '(']) {
                if let Some((name, _)) = piece.split_once(": ") {
                    let name = name.trim();
                    if !name.is_empty()
                        && name
                            .chars()
                            .all(|character| character.is_ascii_lowercase() || character == '_')
                        && !fields.iter().any(|seen| seen == name)
                    {
                        fields.push(name.to_owned());
                    }
                }
            }
        }
        fields.sort();
        assert_eq!(
            fields,
            vec![
                "answers",
                "attempted",
                "background_load",
                "coefficient_of_variation",
                "conditions",
                "context",
                "counted",
                "degrees_of_freedom",
                "device",
                "driver",
                "environment",
                "gpu_firmware",
                "half_width",
                "hardware",
                "host",
                "interval",
                "kernel_release",
                "kfd_ioctl_minor",
                "mean",
                "metric",
                "model",
                "path",
                "power_at_end",
                "power_at_start",
                "provenance",
                "reduction",
                "sample_deviation",
                "shader_clock_mhz",
                "t",
                "temperature_celsius_at_end",
                "temperature_celsius_at_start",
                "trials",
                "warmup",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>(),
            "the record's field set moved; bump MEASUREMENT_RECORD_SCHEMA_VERSION with it"
        );
    }

    // ---- the `v2` instrument (TF-P02-038) ------------------------------------------------------

    /// A gate cell over a metric the caller names, so a `pp` cell can be built at all.
    fn gate_cell_of(metric: MetricKind, context: u32, values: Vec<f64>) -> GateResult {
        let trials = TrialSet::counted_agreeing(PRODUCTION, metric, 10, values, &agreeing(10))
            .expect("trials");
        let measurement = Measurement::new(
            MeasurementConditions::new(
                card(7),
                label("bielik-7b"),
                ContextTokens::new(context).expect("a non-zero context"),
            ),
            DeclaredWarmup::of(1),
            Reduction::mean_of(&trials).expect("ten trials have a mean"),
            environment(),
        );
        GateResult::admit(measurement, &MeasurementProtocol::PARITY_GATE_SHORT)
            .expect("a gate cell")
    }

    /// The reference side over a metric the caller names.
    fn reference_cell_of(
        metric: MetricKind,
        context: u32,
        values: Vec<f64>,
        build: FrozenReference,
    ) -> ReferenceCell {
        let binary = frozen(build);
        let trials = binary.counted_trials(metric, 10, values).expect("trials");
        let measurement = Measurement::new(
            MeasurementConditions::new(
                card(7),
                label("bielik-7b"),
                ContextTokens::new(context).expect("a non-zero context"),
            ),
            DeclaredWarmup::of(1),
            Reduction::mean_of(&trials).expect("ten trials have a mean"),
            environment(),
        );
        let control = controlled(&binary, "bielik-7b");
        ReferenceCell::admit(
            measurement,
            &MeasurementProtocol::PARITY_GATE_SHORT,
            binary,
            &control,
        )
        .expect("a reference cell")
    }

    fn ratio_of(candidate: &GateResult, reference: &ReferenceCell) -> CellRatio {
        CellRatio::of(candidate, reference).expect("a ratio")
    }

    /// `PARITY_GATE_WARM_SENSORS` is `v1` with a measured warm-up and four required readings, and nothing else.
    ///
    /// The amendment of 2026-08-24 moved **no** threshold, and this asserts that in both
    /// directions: the warm-up and the required fields differ, every other number is identical.
    #[test]
    fn the_v2_profile_raises_the_warmup_and_no_threshold() {
        let v1 = MeasurementProtocol::PARITY_GATE_SHORT;
        let v2 = MeasurementProtocol::PARITY_GATE_WARM_SENSORS;
        assert_eq!(v1.profile(), "tentaforge-parity-gate-v1");
        assert_eq!(v2.profile(), "tentaforge-parity-gate-v2");
        assert_eq!(v1.minimum_declared_warmup(), 1);
        assert_eq!(v2.minimum_declared_warmup(), 20);
        assert_eq!(v1.counted_trials(), v2.counted_trials());
        assert!((v1.maximum_variation() - v2.maximum_variation()).abs() < f64::EPSILON);
        assert_eq!(v1.gate_matrix_contexts(), v2.gate_matrix_contexts());
        assert_eq!(v1.student_t(), v2.student_t());
        assert_eq!(v1.continuation_tokens(), v2.continuation_tokens());
        assert_eq!(v1.required_environment_fields(), &[]);
        assert_eq!(
            v2.required_environment_fields(),
            &[
                EnvironmentField::TemperatureCelsiusAtStart,
                EnvironmentField::TemperatureCelsiusAtEnd,
                EnvironmentField::PowerAtStart,
                EnvironmentField::PowerAtEnd,
            ]
        );
    }

    /// One trial is a prefill at the context length and the continuation the metric is named for.
    ///
    /// `ADR-0003` defines the pass and the frozen rule of `TF-P02-GATE` names the metric `tg256`
    /// after its continuation length, so the two are one number and it has one home. Before this,
    /// no part of the tree held it at all: a command that ran the profile's warm-up and the
    /// profile's counted trials would still have taken the continuation from its own literal, and
    /// a cell of a shorter continuation carries the longer one's name in every report.
    #[test]
    fn one_trial_is_a_prefill_and_the_continuation_the_metric_is_named_after() {
        assert_eq!(
            MeasurementProtocol::PARITY_GATE_WARM_SENSORS.continuation_tokens(),
            256
        );
        assert_eq!(
            MeasurementProtocol::PARITY_GATE_SHORT.continuation_tokens(),
            MeasurementProtocol::PARITY_GATE_WARM_SENSORS.continuation_tokens(),
            "the amendment of 2026-08-24 moved no part of the definition of a trial"
        );
    }

    /// `pp` is a measured cell and it is outside every aggregation the frozen rule declares.
    ///
    /// The distinction is a property of the metric, read off the inventory, so the geometric mean
    /// refuses a `pp` cell rather than a report remembering to leave it out.
    #[test]
    fn the_prompt_phase_is_an_observation_and_cannot_enter_the_geomean() {
        assert_eq!(
            MetricKind::DecodeTokensPerSecond.gate_class(),
            GateMetricClass::GateMetric
        );
        assert_eq!(
            MetricKind::PromptTokensPerSecond.gate_class(),
            GateMetricClass::PrePlateauObservation
        );
        assert_eq!(
            MetricKind::TimeToFirstToken.gate_class(),
            GateMetricClass::OutsideTheGate
        );

        let prompt = gate_cell_of(MetricKind::PromptTokensPerSecond, 512, vec![100.0; 10]);
        let reference = reference_cell_of(
            MetricKind::PromptTokensPerSecond,
            512,
            vec![100.0; 10],
            FrozenReference::BuildClean,
        );
        let cell = ratio_of(&prompt, &reference);
        assert_eq!(
            GateGeomean::over(&[cell]),
            Err(TelemetryError::MetricIsNotTheGateMetric {
                metric: MetricKind::PromptTokensPerSecond,
                class: GateMetricClass::PrePlateauObservation,
                at: 0,
            })
        );

        // And the primary metric still folds, so the refusal is about `pp` and not about ratios.
        let decode = gate_cell_of(MetricKind::DecodeTokensPerSecond, 512, vec![100.0; 10]);
        let decode_reference = reference_cell_of(
            MetricKind::DecodeTokensPerSecond,
            512,
            vec![100.0; 10],
            FrozenReference::BuildClean,
        );
        assert!(GateGeomean::over(&[ratio_of(&decode, &decode_reference)]).is_ok());
    }

    // ---- the reference side of a ratio (TF-P02-038, round five) --------------------------------

    /// A `v2` candidate cell of ours, for the ratio tests below.
    fn candidate_with_sensors(context: u32, values: Vec<f64>) -> GateResult {
        let trials = TrialSet::counted_agreeing(PRODUCTION, RATE, 10, values, &agreeing(10))
            .expect("trials");
        let measurement = Measurement::new(
            MeasurementConditions::new(
                card(7),
                label("bielik-7b"),
                ContextTokens::new(context).expect("a non-zero context"),
            ),
            DeclaredWarmup::of(20),
            Reduction::mean_of(&trials).expect("ten trials have a mean"),
            environment_with_sensors(),
        );
        GateResult::admit(measurement, &MeasurementProtocol::PARITY_GATE_WARM_SENSORS)
            .expect("a gate cell")
    }

    /// A `v2` reference cell, built the way the shipped command builds one.
    fn reference_with_sensors(
        context: u32,
        values: Vec<f64>,
        build: FrozenReference,
    ) -> TelemetryResult<ReferenceCell> {
        let binary = frozen(build);
        let trials = binary.counted_trials(RATE, 10, values).expect("trials");
        let measurement = Measurement::new(
            MeasurementConditions::new(
                card(7),
                label("bielik-7b"),
                ContextTokens::new(context).expect("a non-zero context"),
            ),
            DeclaredWarmup::of(20),
            Reduction::mean_of(&trials).expect("ten trials have a mean"),
            environment_with_sensors(),
        );
        let control = controlled(&binary, "bielik-7b");
        ReferenceCell::admit(
            measurement,
            &MeasurementProtocol::PARITY_GATE_WARM_SENSORS,
            binary,
            &control,
        )
    }

    /// Only one of the two digests `ADR-0003` froze opens the reference side.
    ///
    /// The build is derived from the digest rather than taken beside it, so a caller cannot run
    /// one binary and label the cell with the other's name. The third build on this machine —
    /// `llama-vulkan-latest`, which answers `nan` on this device and which `ADR-0003` excludes —
    /// is refused by not being on the list.
    #[test]
    fn only_a_frozen_reference_digest_opens_the_reference_side() {
        let clean = hex_bytes("2399693cb73e0b90e3bd0173c3aee873c75ba8bb30cf84d1c0f4569360e5396f");
        let tuned = hex_bytes("13282ac2d002b46a93ed1b78b38242a2c4e4f9f9516d4affa00b191d2a6817ff");
        let unfrozen =
            hex_bytes("72d2b35153d1f57d74430460e9e1205826b5fd764d4abc2d4d77ce5dabfc5515");
        assert_eq!(
            FrozenReferenceBinary::identify(clean)
                .expect("build-clean is frozen")
                .build(),
            FrozenReference::BuildClean
        );
        assert_eq!(
            FrozenReferenceBinary::identify(tuned)
                .expect("build-tuned is frozen")
                .build(),
            FrozenReference::BuildTuned
        );
        assert_eq!(
            FrozenReferenceBinary::identify(unfrozen),
            Err(TelemetryError::UnknownReferenceBinary { digest: unfrozen })
        );
        assert_eq!(
            FrozenReferenceBinary::identify([0u8; 32]),
            Err(TelemetryError::UnknownReferenceBinary { digest: [0u8; 32] })
        );
        // And the digest a report prints is the one `sha256sum` prints.
        assert_eq!(
            FrozenReferenceBinary::identify(clean)
                .expect("frozen")
                .digest_hex(),
            "2399693cb73e0b90e3bd0173c3aee873c75ba8bb30cf84d1c0f4569360e5396f"
        );
    }

    /// Neither of our own two classes of number can occupy the reference side.
    ///
    /// `ADR-0005` §6 forbids a diagnostic result of ours from being entered into a cell of the
    /// gate matrix and forbids a conversion that would let one in. The reference side is not that
    /// conversion: it refuses `diagnostic-harness` **and** `production-serving`, so neither a
    /// harness number nor a candidate cell of ours can become the denominator of a ratio.
    #[test]
    fn a_number_of_ours_cannot_be_the_reference_side_of_a_ratio() {
        let binary = frozen(FrozenReference::BuildClean);
        let mine = |token: MeasuredPathToken| {
            let trials = TrialSet::counted(token, RATE, 10, vec![100.0; 10]).expect("trials");
            Measurement::new(
                MeasurementConditions::new(
                    card(7),
                    label("bielik-7b"),
                    ContextTokens::new(512).expect("a non-zero context"),
                ),
                DeclaredWarmup::of(20),
                Reduction::mean_of(&trials).expect("ten trials have a mean"),
                environment_with_sensors(),
            )
        };
        let control = controlled(&binary, "bielik-7b");
        for token in [
            MeasuredPathToken::diagnostic(),
            MeasuredPathToken::production_for_this_crate_s_tests(),
        ] {
            assert_eq!(
                ReferenceCell::admit(
                    mine(token),
                    &MeasurementProtocol::PARITY_GATE_WARM_SENSORS,
                    binary,
                    &control,
                ),
                Err(TelemetryError::NotGateGrade(
                    ClauseFailure::MeasuredPathIsNotAFrozenReference { path: token.path() }
                )),
                "{} was admitted as a frozen reference",
                token.path()
            );
        }
        // And the mirror: a reference number is not a candidate cell either.
        let reference_trials = binary
            .counted_trials(RATE, 10, vec![100.0; 10])
            .expect("trials");
        let reference_measurement = Measurement::new(
            MeasurementConditions::new(
                card(7),
                label("bielik-7b"),
                ContextTokens::new(512).expect("a non-zero context"),
            ),
            DeclaredWarmup::of(20),
            Reduction::mean_of(&reference_trials).expect("ten trials have a mean"),
            environment_with_sensors(),
        );
        assert_eq!(
            GateResult::admit(
                reference_measurement,
                &MeasurementProtocol::PARITY_GATE_WARM_SENSORS
            ),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::MeasuredPathIsNotProduction {
                    path: MeasuredPath::ExternalFrozenReference
                }
            ))
        );
    }

    /// The reference side is held to every statistical clause of the profile.
    ///
    /// `ADR-0003` says the reference is measured "with the same protocol", and the protocol is the
    /// collection and the reduction. The one clause that is not applied is the answer agreement,
    /// which the instrument does not report — and the cell says so on its own face rather than
    /// reading as checked.
    #[test]
    fn a_reference_cell_is_held_to_the_same_protocol_as_our_own() {
        // Within the bound: admitted, and the agreement is recorded as unchecked, not as passed.
        let admitted = reference_with_sensors(512, vec![100.0; 10], FrozenReference::BuildClean)
            .expect("a quiet reference cell");
        assert_eq!(admitted.answers(), AnswerAgreement::NotRecorded);
        let citation = admitted.citation();
        assert!(citation.contains("answers=not-recorded"), "{citation}");
        assert!(
            citation.contains("path=external-frozen-reference"),
            "{citation}"
        );
        assert!(citation.contains("frozen-reference"), "{citation}");
        assert!(
            citation.contains("protocol=tentaforge-parity-gate-v2"),
            "{citation}"
        );

        // Above the variation bound: refused, with the observed value in the refusal.
        let noisy = vec![
            100.0, 110.0, 90.0, 105.0, 95.0, 108.0, 92.0, 103.0, 97.0, 100.0,
        ];
        let refusal =
            reference_with_sensors(512, noisy, FrozenReference::BuildClean).expect_err("too noisy");
        assert!(
            matches!(
                refusal,
                TelemetryError::NotGateGrade(ClauseFailure::VariationAboveThreshold { .. })
            ),
            "{refusal}"
        );

        // A context outside the gate matrix is an observation, not a reference cell.
        assert!(matches!(
            reference_with_sensors(8_192, vec![100.0; 10], FrozenReference::BuildClean),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::ContextOutsideGateMatrix { .. }
            ))
        ));

        // Fewer counted trials than the profile requires.
        let binary = frozen(FrozenReference::BuildClean);
        let short = binary
            .counted_trials(RATE, 9, vec![100.0; 9])
            .expect("trials");
        let short_measurement = Measurement::new(
            MeasurementConditions::new(
                card(7),
                label("bielik-7b"),
                ContextTokens::new(512).expect("a non-zero context"),
            ),
            DeclaredWarmup::of(20),
            Reduction::mean_of(&short).expect("nine trials have a mean"),
            environment_with_sensors(),
        );
        assert_eq!(
            ReferenceCell::admit(
                short_measurement,
                &MeasurementProtocol::PARITY_GATE_WARM_SENSORS,
                binary,
                &controlled(&binary, "bielik-7b"),
            ),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::TooFewCountedTrials {
                    required: 10,
                    counted: 9
                }
            ))
        );

        // A warm-up below the profile's, which is the clause `v2` raised to twenty.
        let under = binary
            .counted_trials(RATE, 10, vec![100.0; 10])
            .expect("trials");
        let under_measurement = Measurement::new(
            MeasurementConditions::new(
                card(7),
                label("bielik-7b"),
                ContextTokens::new(512).expect("a non-zero context"),
            ),
            DeclaredWarmup::of(19),
            Reduction::mean_of(&under).expect("ten trials have a mean"),
            environment_with_sensors(),
        );
        assert_eq!(
            ReferenceCell::admit(
                under_measurement,
                &MeasurementProtocol::PARITY_GATE_WARM_SENSORS,
                binary,
                &controlled(&binary, "bielik-7b"),
            ),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::WarmupNotDeclared {
                    required: 20,
                    declared: 19
                }
            ))
        );

        // And the board's two ends, which `v2` requires of a reference cell exactly as of ours.
        let sensorless = binary
            .counted_trials(RATE, 10, vec![100.0; 10])
            .expect("trials");
        let sensorless_measurement = Measurement::new(
            MeasurementConditions::new(
                card(7),
                label("bielik-7b"),
                ContextTokens::new(512).expect("a non-zero context"),
            ),
            DeclaredWarmup::of(20),
            Reduction::mean_of(&sensorless).expect("ten trials have a mean"),
            environment(),
        );
        assert!(matches!(
            ReferenceCell::admit(
                sensorless_measurement,
                &MeasurementProtocol::PARITY_GATE_WARM_SENSORS,
                binary,
                &controlled(&binary, "bielik-7b"),
            ),
            Err(TelemetryError::NotGateGrade(
                ClauseFailure::EnvironmentFieldMissingForGate { .. }
            ))
        ));
    }

    /// A production cell and a frozen reference cell divide into the gate's ratio.
    ///
    /// This is the whole of the gate quantity in one place: the candidate is ours and carries the
    /// production path, the reference is external and carries its build, and the ratio names which
    /// build it was taken against without anybody passing that name in.
    #[test]
    fn a_production_cell_and_a_frozen_reference_build_the_gate_ratio() {
        let candidate = candidate_with_sensors(512, vec![105.26; 10]);
        let reference = reference_with_sensors(512, vec![100.0; 10], FrozenReference::BuildTuned)
            .expect("a reference cell");
        let ratio = CellRatio::of(&candidate, &reference).expect("one cell, two sides");
        assert!(
            (ratio.ratio() - 1.0526).abs() < 1.0e-12,
            "{}",
            ratio.ratio()
        );
        // Read off the digest of the binary that produced the trials, not off a parameter.
        assert_eq!(ratio.reference_build(), FrozenReference::BuildTuned);
        assert_eq!(ratio.protocol(), "tentaforge-parity-gate-v2");
        assert_eq!(ratio.declared_warmup(), DeclaredWarmup::of(20));
        // Both intervals travel with it, as `ADR-0003` requires.
        assert_eq!(ratio.candidate().interval().degrees_of_freedom(), 9);
        assert_eq!(ratio.reference().interval().t(), 2.262);
        // And it folds into the per-model geometric mean the frozen rule declares.
        assert!(GateGeomean::over(&[ratio]).is_ok());

        // The tie-break of 2026-08-25 chooses between two reference cells and nothing else.
        let clean = reference_with_sensors(512, vec![100.0; 10], FrozenReference::BuildClean)
            .expect("a reference cell");
        let tuned = reference_with_sensors(512, vec![101.0; 10], FrozenReference::BuildTuned)
            .expect("a reference cell");
        let (chosen, statistics, why) =
            FrozenReference::faster_of(&clean, &tuned).expect("a choice");
        assert_eq!(chosen, FrozenReference::BuildTuned);
        assert!((statistics.mean() - 101.0).abs() < 1.0e-12);
        // The choice is recorded with the clause that decided it, which `ADR-0005` §1a
        // consequence 3 requires per cell.
        assert_eq!(why, ReferenceChoice::FasterMean);
    }

    /// A ratio is one candidate and one reference, and the values say so as well as the types.
    ///
    /// `ADR-0005` §1a consequence 1 in its own words: "two `ProductionServing` sides are not a
    /// gate ratio; two `ExternalFrozenReference` sides are not either. `CellRatio` has to refuse
    /// it with a refusal-path test of its own, not assume the caller hands in one of each." The
    /// two types already make the ordinary mistake unrepresentable — the `compile_fail` doctests
    /// on `CellRatio::of` hold that — and this is the same rule read off the labels, so the rule
    /// survives a constructor nobody has written yet.
    #[test]
    fn a_ratio_takes_exactly_one_side_of_each_kind() {
        use crate::record::one_side_of_each_kind;
        let production = MeasuredPath::ProductionServing;
        let external = MeasuredPath::ExternalFrozenReference;
        let diagnostic = MeasuredPath::DiagnosticHarness;

        assert_eq!(one_side_of_each_kind(production, external), Ok(()));

        for (candidate, reference, expected) in [
            (production, production, external),
            (production, diagnostic, external),
        ] {
            let _ = expected;
            assert!(
                matches!(
                    one_side_of_each_kind(candidate, reference),
                    Err(TelemetryError::NotGateGrade(
                        ClauseFailure::MeasuredPathIsNotAFrozenReference { .. }
                    ))
                ),
                "{candidate} over {reference} was accepted"
            );
        }
        for candidate in [external, diagnostic] {
            assert!(
                matches!(
                    one_side_of_each_kind(candidate, external),
                    Err(TelemetryError::NotGateGrade(
                        ClauseFailure::MeasuredPathIsNotProduction { .. }
                    ))
                ),
                "{candidate} was accepted as a candidate"
            );
        }

        // **And that `CellRatio::of` actually asks it.** The behaviour above is the function's;
        // this is the wiring, and without it the test would pass while the ratio ignored the rule
        // entirely — a mutation that dropped the `?` at the call site was green against the first
        // draft of this test, which is exactly the vacuity this project has been bitten by six
        // times. The source is `record.rs`, and this test lives in `lib.rs`, so the needle cannot
        // be inside the haystack.
        let record = include_str!("record.rs");
        let build = record
            .split_once("    pub fn of(candidate: &GateResult, reference: &ReferenceCell)")
            .map(|(_, after)| after)
            .and_then(|after| after.split_once("\n    #[must_use]"))
            .map(|(body, _)| body)
            .expect("CellRatio::of is in record.rs");
        // Comment lines are dropped before the search. Without that, commenting the call out
        // leaves the very text this looks for sitting in the body, and the mutation that removes
        // the rule reads as green — which is what happened on the first run of MR10.
        let executable: String = build
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            executable.contains("one_side_of_each_kind(left.path(), right.path())?;"),
            "CellRatio::of does not refuse a pair that is not one side of each kind"
        );
    }

    /// The sixty-four characters `sha256sum` prints, as bytes.
    fn hex_bytes(text: &str) -> [u8; 32] {
        let raw = text.as_bytes();
        let mut digest = [0u8; 32];
        for (index, byte) in digest.iter_mut().enumerate() {
            let high = raw.get(index * 2).copied().expect("sixty-four characters");
            let low = raw
                .get(index * 2 + 1)
                .copied()
                .expect("sixty-four characters");
            let nibble = |character: u8| match character {
                b'0'..=b'9' => character - b'0',
                _ => character - b'a' + 10,
            };
            *byte = (nibble(high) << 4) | nibble(low);
        }
        digest
    }

    /// The tie-break of 2026-08-25: equal means, then the narrower interval, then the identifier.
    ///
    /// The equal-means case is not hypothetical — Bielik 11B / `4096` / `tg256` had both frozen
    /// references on `69.860` — and before this rule the choice between them was left to whoever was
    /// holding the report, while the two intervals disagree about whether the cell is resolved.
    #[test]
    fn the_faster_reference_wins_and_a_tie_goes_to_the_narrower_interval() {
        let steady = vec![100.0; 10];
        let wobbly = vec![
            103.0, 97.0, 103.0, 97.0, 100.0, 100.0, 103.0, 97.0, 100.0, 100.0,
        ];
        // A larger mean wins outright, whichever build carries it.
        let faster = reference_cell_of(RATE, 512, vec![110.0; 10], FrozenReference::BuildClean);
        let slower = reference_cell_of(RATE, 512, steady.clone(), FrozenReference::BuildTuned);
        assert_eq!(
            FrozenReference::faster_of(&faster, &slower)
                .expect("a choice")
                .0,
            FrozenReference::BuildClean
        );
        let slower_as_clean =
            reference_cell_of(RATE, 512, steady.clone(), FrozenReference::BuildClean);
        let faster_as_tuned =
            reference_cell_of(RATE, 512, vec![110.0; 10], FrozenReference::BuildTuned);
        assert_eq!(
            FrozenReference::faster_of(&slower_as_clean, &faster_as_tuned)
                .expect("a choice")
                .0,
            FrozenReference::BuildTuned
        );

        // Equal means, different intervals: the narrower one is the better oracle and wins.
        let narrow = reference_cell_of(RATE, 512, steady.clone(), FrozenReference::BuildTuned);
        let wide = reference_cell_of(RATE, 512, wobbly, FrozenReference::BuildClean);
        let (chosen, statistics, why) =
            FrozenReference::faster_of(&wide, &narrow).expect("equal means are decided");
        assert_eq!(chosen, FrozenReference::BuildTuned);
        assert_eq!(why, ReferenceChoice::NarrowerInterval);
        assert!((statistics.mean() - 100.0).abs() < 1.0e-12);
        assert!(statistics.interval().half_width() < 1.0e-12);

        // Equal means and equal intervals: the lexicographically smaller identifier, deterministic
        // and written down in advance.
        let (last_resort, _, why) = FrozenReference::faster_of(
            &reference_cell_of(RATE, 512, steady.clone(), FrozenReference::BuildClean),
            &reference_cell_of(RATE, 512, steady, FrozenReference::BuildTuned),
        )
        .expect("the last tie is decided too");
        assert_eq!(last_resort, FrozenReference::BuildClean);
        assert_eq!(why, ReferenceChoice::SmallerIdentifier);
        assert!(FrozenReference::BuildClean.as_str() < FrozenReference::BuildTuned.as_str());

        // Two references that are not two readings of one cell are refused rather than ranked.
        assert_eq!(
            FrozenReference::faster_of(
                &reference_cell_of(RATE, 512, vec![100.0; 10], FrozenReference::BuildClean),
                &reference_cell_of(RATE, 4_096, vec![100.0; 10], FrozenReference::BuildTuned),
            ),
            Err(TelemetryError::ReferencesAreNotComparable {
                field: CellField::Context
            })
        );
    }

    /// The sweep order is recorded, and two sweeps taken in different orders are refused.
    ///
    /// `ADR-0003` P2: the whole thermal argument for keeping the order rests on both sides walking
    /// the same path through the same heat, so a tool that compared two orders anyway would be
    /// reporting a difference the procedure created.
    #[test]
    fn two_sweeps_taken_in_different_orders_are_not_a_comparison() {
        let position = |model: &str, context: u32| {
            SweepPosition::of(
                label(model),
                ContextTokens::new(context).expect("a non-zero context"),
            )
        };
        let taken = SweepOrder::taken(&[
            position("bielik-7b", 512),
            position("bielik-7b", 4_096),
            position("bielik-7b", 16_384),
        ])
        .expect("an order");
        assert_eq!(taken.positions().len(), 3);
        assert!(taken.to_string().contains("bielik-7b@512"));
        assert_eq!(taken.agrees_with(&taken), Ok(()));

        let reordered = SweepOrder::taken(&[
            position("bielik-7b", 512),
            position("bielik-7b", 16_384),
            position("bielik-7b", 4_096),
        ])
        .expect("an order");
        assert_eq!(
            taken.agrees_with(&reordered),
            Err(TelemetryError::SweepOrderDiffers { at: 1 })
        );

        assert_eq!(SweepOrder::taken(&[]), Err(TelemetryError::EmptySweepOrder));
        assert_eq!(
            SweepOrder::taken(&[position("bielik-7b", 512), position("bielik-7b", 512)]),
            Err(TelemetryError::DuplicateSweepPosition { at: 1 })
        );
    }

    /// Two full sweeps a side give the geomean's reproducibility, and a verdict inside it says so.
    ///
    /// `ADR-0003` P5 requires this of every gate report and moves no threshold with it: `1.00x` is
    /// still `1.00x`, and a verdict decided on less than the measured spread has to say that about
    /// itself.
    #[test]
    fn the_geomean_reproducibility_is_measured_over_two_sweeps_in_one_order() {
        let order = SweepOrder::taken(&[SweepPosition::of(
            label("bielik-7b"),
            ContextTokens::new(512).expect("a non-zero context"),
        )])
        .expect("an order");
        let sweep = |candidate: f64| {
            GateGeomean::over(&[ratio_of(
                &gate_cell_of(RATE, 512, vec![candidate; 10]),
                &reference_cell_of(RATE, 512, vec![100.0; 10], FrozenReference::BuildClean),
            )])
            .expect("one cell folds")
        };
        let first = sweep(100.2);
        let second = sweep(100.0);
        let reproducibility = GeomeanReproducibility::over(&first, &order, &second, &order)
            .expect("two sweeps in one order");
        assert!((reproducibility.spread() - 0.002).abs() < 1.0e-9);
        assert!(reproducibility.verdict_is_inside_the_noise(1.001, 1.0));
        assert!(!reproducibility.verdict_is_inside_the_noise(1.03, 1.0));
        assert!(
            reproducibility
                .to_string()
                .contains("geomean-reproducibility")
        );

        let reordered = SweepOrder::taken(&[SweepPosition::of(
            label("bielik-11b"),
            ContextTokens::new(512).expect("a non-zero context"),
        )])
        .expect("an order");
        assert_eq!(
            GeomeanReproducibility::over(&first, &order, &second, &reordered),
            Err(TelemetryError::SweepOrderDiffers { at: 0 })
        );
    }

    /// A duration becomes a number in the unit the inventory declares, and in no other.
    ///
    /// The pair of declarations this closes is recorded on `TF-P02-038`: the serving cell read its
    /// three durations "in microseconds" while this crate declared the metrics they are published
    /// under in nanoseconds. The unit lives here; the other side reads it.
    #[test]
    fn a_duration_becomes_a_number_in_the_unit_the_inventory_declares() {
        let span = std::time::Duration::from_micros(1_164);
        assert_eq!(MetricKind::TimeToFirstToken.unit(), MetricUnit::Nanoseconds);
        let nanoseconds = MetricUnit::Nanoseconds
            .of_duration(span)
            .expect("nanoseconds are a time");
        assert!((nanoseconds - 1_164_000.0).abs() < 1.0e-6);
        assert_eq!(MetricUnit::TokensPerSecond.of_duration(span), None);
        assert_eq!(MetricUnit::Count.of_duration(span), None);
    }

    #[test]
    fn the_gate_cli_holds_no_second_copy_of_this_protocol() {
        // `runtime/tools/tenta/src/stats.rs` used to hand-code the same thirty-entry Student table
        // and the same three-percent bound as `protocol.rs`, and the test that stood here bound the
        // two copies together so that changing one without the other failed here rather than in a
        // gate report. `ADR-0004` point 8 removed the copy instead: the CLI reduces its trials with
        // this crate now, reached through `tenta-serving`.
        //
        // So the bind is inverted. What is checked is that the second copy has not come back, and
        // that the binary reaches this crate the one legal way. The replacing proof for the removal
        // was taken before the file was deleted: `evidence/TF-P02-024/stats-replacement-proof.md`.
        let cli = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools/tenta"));
        assert!(
            !cli.join("src/stats.rs").exists(),
            "the CLI's own statistics module is back"
        );

        let mut sources = Vec::new();
        let mut skipped = Vec::new();
        collect_rust_sources(&cli.join("src"), &mut sources, &mut skipped);
        assert!(skipped.is_empty(), "the CLI walk skipped: {skipped:#?}");
        assert!(!sources.is_empty(), "the CLI has no sources to read");
        for path in &sources {
            let text = std::fs::read_to_string(path).expect("a CLI source file");
            assert!(
                !text.contains("12.706"),
                "{} declares a second Student table",
                path.display()
            );
            assert!(
                !text.contains("STUDENT_95"),
                "{} declares a second Student table",
                path.display()
            );
        }

        // And the road: the binary depends on `tenta-serving`, not on this crate directly, because
        // `ADR-0004` point 7 makes a direct edge to anything the serving core reaches an `E139`.
        let manifest = std::fs::read_to_string(cli.join("Cargo.toml")).expect("the CLI's manifest");
        // The dependency keys, not the prose: a comment naming this crate is a comment, and the
        // question is which edges the manifest declares.
        let mut section = String::new();
        let mut dependencies = Vec::new();
        for line in manifest.lines() {
            let line = line.trim();
            if line.starts_with('[') {
                section = line.to_owned();
                continue;
            }
            if section == "[dependencies]"
                && !line.is_empty()
                && !line.starts_with('#')
                && let Some((name, _)) = line.split_once('=')
            {
                dependencies.push(name.trim().to_owned());
            }
        }
        assert!(
            dependencies.iter().any(|name| name == "tenta-serving"),
            "the CLI does not depend on the serving core: {dependencies:?}"
        );
        assert!(
            !dependencies.iter().any(|name| name == "tenta-telemetry"),
            "the CLI reaches this crate directly instead of through the serving core"
        );
    }

    /// The canonical schema listing, rendered from the code that owns it.
    ///
    /// The schema identity is the first line of the block rather than a sentence beside it, so the
    /// byte-for-byte comparison covers the version too: a record schema quoted without its version
    /// is one nobody can check later, and a version sitting outside the compared region is one
    /// nothing checks.
    fn canonical_schema_listing() -> String {
        let schema = measurement_record_schema().expect("the record schema names itself");
        let mut listing = format!("schema: {schema}\n\nmetrics:\n");
        for metric in MetricKind::ALL {
            listing.push_str(&format!(
                "- {} ({}, {}, {})\n",
                metric.as_str(),
                metric.unit(),
                metric.direction(),
                metric.phase_status()
            ));
        }
        listing.push_str("\ntrace-stages:\n");
        for stage in TraceStage::ALL {
            listing.push_str(&format!("- {}\n", stage.as_str()));
        }
        listing.push_str("\nprofiler-levels:\n");
        for level in ProfilerLevel::ALL {
            listing.push_str(&format!("- {} ({})\n", level.as_str(), level.subject()));
        }
        listing
    }

    #[test]
    fn evidence_schema_matches_the_code_exactly() {
        // The measurement cards of this phase are told to cite the schema instead of describing it
        // in their own words, so the block in evidence has to *be* the list the code has — not a
        // superset that a substring search happens to satisfy, and not a subset that survives a
        // metric being dropped. It is compared byte for byte.
        const BEGIN: &str = "<!-- telemetry-schema:begin -->";
        const END: &str = "<!-- telemetry-schema:end -->";
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../evidence/TF-P02-005/summary.md"
        );
        let listing = canonical_schema_listing();

        let Ok(evidence) = std::fs::read_to_string(path) else {
            panic!(
                "the telemetry schema evidence is missing at {path}.\n\
                 Write it, with this block between the markers:\n\n{BEGIN}\n```\n{listing}```\n{END}\n"
            );
        };
        let Some(after_begin) = evidence.split_once(BEGIN) else {
            panic!(
                "{path} has no `{BEGIN}` marker.\nInsert:\n\n{BEGIN}\n```\n{listing}```\n{END}\n"
            );
        };
        let Some((block, _)) = after_begin.1.split_once(END) else {
            panic!("{path} has no `{END}` marker after the opening one.");
        };
        let recorded = block
            .trim()
            .trim_start_matches("```")
            .trim_end_matches("```");
        assert_eq!(
            recorded.trim(),
            listing.trim(),
            "the schema in evidence is not the schema in code. Replace the block between the \
             markers in {path} with:\n\n```\n{listing}```\n"
        );
    }

    #[test]
    fn telemetry_has_no_backend_or_serving_dependency() {
        // Telemetry sits beside the runtime, never inside a backend, and it knows nothing about
        // transport: no export, no OpenTelemetry, nothing that has heard of HTTP.
        let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
            .expect("the crate can read its own manifest");
        let mut section = String::new();
        let mut dependencies = Vec::new();
        for line in manifest.lines() {
            let line = line.trim();
            if line.starts_with('[') {
                section = line.to_owned();
                continue;
            }
            if section.contains("dependencies")
                && !line.is_empty()
                && !line.starts_with('#')
                && let Some((name, _)) = line.split_once('=')
            {
                dependencies.push(name.trim().to_owned());
            }
        }
        let forbidden = [
            "backend",
            "serving",
            "amd",
            "nvidia",
            "intel",
            "vulkan",
            "apple",
            "xdna",
            "qualcomm",
            "webgpu",
            "http",
            "axum",
            "hyper",
            "tokio",
            "opentelemetry",
            "tracing",
            "metrics",
            "serde",
        ];
        for dependency in &dependencies {
            for pattern in forbidden {
                assert!(
                    !dependency.contains(pattern),
                    "telemetry must not depend on `{dependency}`"
                );
            }
        }
        // Pinned exactly, so a dependency added here has to be argued in this test rather than
        // slipped in. `sha2` arrived with `reference.rs` on 2026-08-25: the reference side of a
        // ratio is identified by the SHA-256 of the binary that produced its trials, and that
        // digest is the door that keeps a number of ours out of the reference position.
        assert_eq!(
            dependencies,
            vec!["tenta-core-types".to_owned(), "sha2.workspace".to_owned()]
        );
    }

    /// The hidden constructor behind [`production_serving_measured_path`] is named nowhere in this
    /// tree but this crate and the serving crate.
    ///
    /// The macro already refuses to expand anywhere else — that refusal is the compiler's and two
    /// `compile_fail` doctests carry it. What the compiler cannot refuse is a crate spelling
    /// `MeasuredPathToken::__production_for_crate("tenta_serving")` by hand, passing the literal the
    /// check compares against. So this test reads the tree and says where the name appears. It is a
    /// test rather than a rule in a document because this tree has been bitten six times by rules in
    /// documents.
    #[test]
    fn only_the_serving_crate_mints_the_production_path() {
        const HIDDEN: &str = "__production_for_crate";
        const MACRO: &str = "production_serving_measured_path";
        let workspace = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(std::path::Path::parent)
            .expect("the workspace is two directories above this crate")
            .to_path_buf();
        // The crates entitled to name either. `tenta-telemetry` defines them; `tenta-serving` is
        // the entry `ADR-0004` point 1 names as the measured path.
        let entitled = [
            workspace.join("crates/telemetry"),
            workspace.join("crates/serving"),
        ];

        let mut offenders = Vec::new();
        let mut sources = Vec::new();
        let mut skipped = Vec::new();
        collect_rust_sources(&workspace, &mut sources, &mut skipped);
        assert!(
            sources.len() > 100,
            "the sweep found only {} files, so it is not reading the tree",
            sources.len()
        );
        // Nothing in this tree reaches a crate the walk above cannot read.
        //
        // **The scope of this sweep was a path expression and nothing tied it to the code it is
        // supposed to cover** — reported by the critic panel of 2026-08-25. The walk starts at
        // `CARGO_MANIFEST_DIR/../..`, which is `runtime/`, and every rule below is a statement
        // about the files it found; a crate compiled into the binary from outside that directory is
        // outside all of them.
        //
        // The panel's own form of the gap — a **workspace member** declared as `../something` — was
        // reproduced and does not exist: `cargo` answers "workspace member … is not hierarchically
        // below the workspace root" and refuses to load. The reachable form is a **path dependency**,
        // which cargo does allow to leave the root. Reproduced both ways: as a direct dependency of
        // the binary `E139` catches it, and as a dependency of `tenta-serving` **nothing did** — the
        // validator stayed green and every sweep here passed over a crate inside the measured
        // closure. Transcripts: `evidence/TF-P02-024/raw/round-ten-mutations-2026-08-25.txt`.
        //
        // So what is checked is the reachable thing: every `path =` in every manifest under the root
        // stays under the root.
        let mut manifests = Vec::new();
        collect_manifests(&workspace, &mut manifests, &mut skipped);
        assert!(
            manifests.len() > 20,
            "the manifest walk found only {} files, so it is not reading the tree",
            manifests.len()
        );
        let mut escaped = Vec::new();
        for manifest in &manifests {
            let Ok(text) = std::fs::read_to_string(manifest) else {
                skipped.push(format!("unreadable manifest: {}", manifest.display()));
                continue;
            };
            let Some(directory) = manifest.parent() else {
                continue;
            };
            for declared in declared_paths(&text) {
                if !normalised(&directory.join(&declared)).starts_with(&workspace) {
                    escaped.push(format!("{}: {declared}", manifest.display()));
                }
            }
        }
        assert!(
            escaped.is_empty(),
            "a manifest under the swept root reaches a path outside it, so code compiles into the \
             measured binary that no rule here reads: {escaped:#?}"
        );
        for path in &sources {
            if entitled.iter().any(|allowed| path.starts_with(allowed)) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(path) else {
                skipped.push(format!("unreadable source: {}", path.display()));
                continue;
            };
            // Comments and string literals are stripped first. A doc comment naming the hidden
            // constructor mints nothing, and the guarantee is deliberately written down in several
            // places that are not this crate — `tenta-core-types` explains the same limit for the
            // device attestation and cites this name while doing it.
            let clean = strip_comments_and_literals(&text);
            if mentions_word(&clean, HIDDEN) || mentions_word(&clean, MACRO) {
                offenders.push(path.display().to_string());
            }
        }
        assert!(
            offenders.is_empty(),
            "the production measured path is minted outside `tenta-serving`: {offenders:#?}"
        );

        // And the two entitled crates do carry it, so the sweep is not passing because it found
        // nothing anywhere.
        let defined =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/record.rs"))
                .expect("this crate can read its own record module");
        assert!(defined.contains(HIDDEN), "the hidden constructor moved");

        // ---- the second half, added 2026-08-22 after the critic panel ------------------------
        //
        // The sweep above searches for two names it knows. That is why it missed the route the
        // panel actually took: `tenta_serving::production_measured_path` was a **public function**
        // handing the token out, and `production_measured_path` is a substring of neither
        // `__production_for_crate` nor `production_serving_measured_path`. Every dependent of
        // `tenta-serving` — `runtime/tools/tenta` included — minted a production token in one
        // line, and the sweep passed.
        //
        // So this half does not search for a name at all. It searches for the *shape*: a `pub fn`
        // outside this crate whose return type is `MeasuredPathToken`. Under any name, in any
        // crate, in a library, an example or a test. The diagnostic half of the token is reached
        // through `MeasuredPathToken::diagnostic`, which lives here, so no crate needs to publish
        // a function of this shape and none may.
        //
        // **And since `TF-P02-042` it also refuses a public position that names no type at all.**
        // The shape check reads the type *written* in the return position, so a return type that
        // is written as a bound rather than as a name walked past it:
        // `pub fn f() -> Box<dyn std::any::Any> { Box::new(production_measured_path()) }` in
        // `tenta-serving`, whose caller recovers the token with `downcast` and feeds it to
        // `TrialSet::counted`. Every gate in this tree stayed green over that function; the
        // transcript is `evidence/TF-P02-042/raw/sweep-before-2026-08-25.txt`, and the recovery
        // from an out-of-workspace crate is `raw/outsider-recovery-2026-08-25.txt`.
        //
        // The facts the sweep needs are collected over the whole tree first, because neither of
        // them can be read off the file being swept: which traits the token satisfies is a
        // property of its declaration in `record.rs`, and an alias of it may be declared in one
        // file and used in another.
        let mut facts = TokenFacts::base();
        // Repeated until nothing new is learned, so neither the order of declarations in a file
        // nor the order of the walk decides what an alias of an alias means.
        loop {
            let before = facts.size();
            for path in &sources {
                let Ok(text) = std::fs::read_to_string(path) else {
                    skipped.push(format!("unreadable source: {}", path.display()));
                    continue;
                };
                facts.learn_from(&text);
            }
            if facts.size() == before {
                break;
            }
        }
        assert!(
            facts.satisfied.contains(&"Copy".to_owned())
                && facts.satisfied.contains(&"Any".to_owned()),
            "the sweep did not learn what the token satisfies, so its erasure check is vacuous: \
             {facts:#?}"
        );

        // **The reviewed exceptions, exact by file and declaration** (2026-10-03, TF-P02-076).
        // Each is matched exactly, counted, and carries the fact its reason rests on, which is
        // checked against the file too, so neither a stale line nor a changed premise passes.
        //
        // - The Objective-C bridge of each Apple backend declares `unsafe fn send<R>` on its
        //   private `Arguments` trait and implements it once in a macro: `objc_msgSend` cast to
        //   the C signature the call site names, so `R` is whatever the receiving method returns.
        //   The caller of the `unsafe fn` vouches for that signature, and the trait must stay
        //   private (third review: `pub trait Arguments` used to leave this green).
        // - `tenta_device::plugin::ffi::write_slice` is an `unsafe fn` that copies the caller's own
        //   `values: &[T]` into the caller's own `MutSliceRepr<T>` descriptor; it has no other
        //   source of a `T`, and its caller vouches for the descriptor.
        #[derive(Clone, Copy)]
        enum Premise {
            /// The named trait is declared in the file and never as `pub trait`.
            PrivateTrait(&'static str),
            /// The named function is declared `unsafe fn` in the file.
            UnsafeFn(&'static str),
            /// The side rows only store the caller's owned warm-up guard. No value flows back.
            StoreWarmUp,
        }
        const REVIEWED: [(&str, &str, usize, Premise); 4] = [
            (
                "crates/pool-runtime/src/side_rows.rs",
                "fn keep_beside(&mut self, held: Box<dyn std::any::Any + Send + Sync>)",
                1,
                Premise::StoreWarmUp,
            ),
            (
                "backends/apple-ane/src/ffi.rs",
                "fn send<R>(self, receiver: RawId, selector: RawSel) -> R",
                2,
                Premise::PrivateTrait("Arguments"),
            ),
            (
                "backends/apple-gpu/src/ffi.rs",
                "fn send<R>(self, receiver: RawId, selector: RawSel) -> R",
                2,
                Premise::PrivateTrait("Arguments"),
            ),
            (
                "crates/device/src/plugin/ffi.rs",
                "fn write_slice<T: Copy>( function: GroupFunction, slice: MutSliceRepr<T>, \
                 values: &[T], ) -> PluginResult<()>",
                1,
                Premise::UnsafeFn("write_slice"),
            ),
        ];
        for (file, declaration, _, premise) in REVIEWED {
            let text = std::fs::read_to_string(workspace.join(file))
                .expect("a reviewed exception's file can be read");
            let clean = strip_comments_and_literals(&text);
            let holds = match premise {
                Premise::StoreWarmUp => {
                    let expected = format!("pub {declaration} {{ self.beside = Some(held); }}");
                    let source = collapse(&clean);
                    word_positions(&clean, "keep_beside").len() == 1 && source.contains(&expected)
                }
                Premise::PrivateTrait(name) => {
                    let declared: Vec<usize> = word_positions(&clean, "trait")
                        .into_iter()
                        .filter(|at| {
                            word_at(&clean, skip_space(&clean, at + "trait".len())) == name
                        })
                        .collect();
                    !declared.is_empty()
                        && declared
                            .iter()
                            .all(|at| visibility_before(&clean, *at) != Visibility::Public)
                }
                Premise::UnsafeFn(name) => word_positions(&clean, "fn").into_iter().any(|at| {
                    word_at(&clean, skip_space(&clean, at + "fn".len())) == name
                        && is_unsafe_fn(&clean, at)
                }),
            };
            assert!(
                holds,
                "the reviewed exception `{declaration}` in {file} no longer rests on its premise"
            );
        }
        let mut reviewed_seen = [0usize; REVIEWED.len()];
        let mut handed_out = Vec::new();
        let mut erased = Vec::new();
        for path in &sources {
            if path.starts_with(&entitled[0]) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(path) else {
                skipped.push(format!("unreadable source: {}", path.display()));
                continue;
            };
            for door in token_doors(&text, &facts) {
                if !door.public {
                    continue;
                }
                if let Some(index) = REVIEWED.iter().position(|(file, declaration, _, _)| {
                    path == &workspace.join(file) && door.declaration == *declaration
                }) {
                    reviewed_seen[index] += 1;
                    continue;
                }
                if door.erased {
                    erased.push(format!("{}: {}", path.display(), door.declaration));
                } else {
                    handed_out.push(format!("{}: {}", path.display(), door.declaration));
                }
            }
        }
        assert!(
            handed_out.is_empty(),
            "a public function outside `tenta-telemetry` hands out a `MeasuredPathToken`, so any \
             dependent of that crate mints whichever path it carries: {handed_out:#?}"
        );
        assert!(
            erased.is_empty(),
            "a publicly reachable item outside `tenta-telemetry` returns a type-erased type a \
             `MeasuredPathToken` can inhabit, so a dependent recovers the token by `downcast` \
             without the signature ever naming it: {erased:#?}"
        );
        for (index, (file, declaration, expected, _)) in REVIEWED.iter().enumerate() {
            assert_eq!(
                reviewed_seen[index], *expected,
                "the reviewed exception `{declaration}` in {file} no longer matches what the \
                 sweep finds there, so the line has to be argued again"
            );
        }

        // The positive control: the serving crate does mint, and its mint is not public. Without
        // this the check above would pass on a tree where the mint had simply been deleted.
        //
        // Read through the same sweep rather than as a literal string, so the control is as
        // formatting-independent as the check it controls: a mint whose return type moved to the
        // next line still satisfies this, and a mint that became `pub` fails the check above.
        let serving = std::fs::read_to_string(workspace.join("crates/serving/src/lib.rs"))
            .expect("the serving crate can be read");
        let mint = token_doors(&serving, &facts);
        assert!(
            mint.iter().any(
                |door| !door.public && door.declaration.contains("fn production_measured_path")
            ),
            "the serving crate's mint is neither where nor what this test expects: {mint:#?}"
        );

        // And nothing was passed over in silence. A directory the walk could not open, or a file
        // that is not UTF-8, used to be a `continue`; either would take a source out of every
        // assertion above and leave the test green.
        assert!(
            skipped.is_empty(),
            "the sweep did not read part of the tree, so its result is about a subset of it: \
             {skipped:#?}"
        );
    }

    /// Every `Cargo.toml` under `directory` that is source rather than build output.
    fn collect_manifests(
        directory: &std::path::Path,
        into: &mut Vec<std::path::PathBuf>,
        skipped: &mut Vec<String>,
    ) {
        let Ok(entries) = std::fs::read_dir(directory) else {
            skipped.push(format!("unreadable directory: {}", directory.display()));
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("");
            if path.is_dir() {
                if name == "target" || name == ".git" {
                    continue;
                }
                collect_manifests(&path, into, skipped);
                continue;
            }
            if name == "Cargo.toml" {
                into.push(path);
            }
        }
    }

    /// Every `path = "…"` written in one manifest.
    ///
    /// A hand parse rather than a TOML dependency, for the reason this crate's dependency test
    /// gives: `tenta-telemetry` depends on `tenta-core-types` and `sha2` and nothing else. It reads
    /// more than dependency paths — a `[lib] path` and a `[[bin]] path` are matched too — and that
    /// is the fail-closed direction: those are inside their own crate, so they cost nothing, and a
    /// key this parse did not anticipate is checked rather than skipped.
    fn declared_paths(manifest: &str) -> Vec<String> {
        let mut declared = Vec::new();
        for line in manifest.lines() {
            let line = line.trim();
            if line.starts_with('#') {
                continue;
            }
            let mut rest = line;
            while let Some(at) = rest.find("path") {
                let after = rest
                    .get(at + "path".len()..)
                    .unwrap_or_default()
                    .trim_start();
                let Some(after) = after.strip_prefix('=') else {
                    rest = rest.get(at + "path".len()..).unwrap_or_default();
                    continue;
                };
                let after = after.trim_start();
                let Some(after) = after.strip_prefix('"') else {
                    rest = after;
                    continue;
                };
                let Some(close) = after.find('"') else {
                    break;
                };
                declared.push(after.get(..close).unwrap_or_default().to_owned());
                rest = after.get(close + 1..).unwrap_or_default();
            }
        }
        declared
    }

    /// A path with `.` and `..` resolved lexically, so `starts_with` means what it reads as.
    ///
    /// Lexical rather than `canonicalize`, because the point is to refuse a declaration that leaves
    /// the root, and a path that does not exist yet has to be refused just as loudly as one that
    /// does.
    fn normalised(path: &std::path::Path) -> std::path::PathBuf {
        let mut out = std::path::PathBuf::new();
        for part in path.components() {
            match part {
                std::path::Component::ParentDir => {
                    out.pop();
                }
                std::path::Component::CurDir => {}
                other => out.push(other),
            }
        }
        out
    }

    /// Only a backend crate says which device a number was taken on.
    ///
    /// **The second half of `ADR-0005` §4a, and until 2026-08-25 it had no mechanism at all.** The
    /// production label requires a device that attested itself, and what stood behind those words
    /// was `FlowRuntime::executing_device` — a default method of a public trait answering
    /// `Option<PhysicalDeviceId>`. The critic panel wrapped the shipped serving fixture in a newtype
    /// that overrode exactly that method and took a fully admitted `GateResult`
    /// (`path=production-serving`, `138.8371 tokens/s`) off `StubBackend` on a seat with no device.
    ///
    /// `tenta_core_types::DeviceAttestation` is what the answer costs now. The
    /// `attest_executing_device!` macro const-asserts that the crate it expands in is a
    /// `tenta-backend-*` crate, and that much the compiler enforces — **of the macro**. What the
    /// compiler does not enforce is a crate writing
    /// `DeviceAttestation::__attested_by_backend_crate("tenta_backend_amd", ..)` by hand, passing
    /// the literal the check compares against — the same limit
    /// [`crate::record::MeasuredPathToken::__production_for_crate`] carries and states.
    ///
    /// **Withdrawn 2026-09-08: this said "its one door is the macro", three lines above its own
    /// correction.** That is the shape `evidence/TF-P02-055/routed-out.md` §3 routes out of
    /// `ADR-0005` — the false sentence stands first and it is the one that gets quoted — and it was
    /// standing here, in Rust source, while five copies of it were withdrawn elsewhere. The door is
    /// `pub`; the sweep below is what holds the line, and a sweep is a convention.
    ///
    /// So this test reads the tree, exactly as
    /// [`Self::only_the_serving_crate_mints_the_production_path`]'s namesake does, with one
    /// difference that matters: outside the entitled directories the name is allowed **inside a
    /// `#[cfg(test)]` region and nowhere else**. That is the line the gate actually needs. The
    /// binary that produces a matrix cell is built without `cfg(test)` and without dev-dependencies,
    /// so a mint in a test cannot reach it, while a mint in shipped code — a harness, an example, a
    /// composition root — is refused here by name and by file.
    #[test]
    fn only_a_backend_crate_attests_an_executing_device() {
        const HIDDEN: &str = "__attested_by_backend_crate";
        const MACRO: &str = "attest_executing_device";
        let workspace = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(std::path::Path::parent)
            .expect("the workspace is two directories above this crate")
            .to_path_buf();
        // `tenta-core-types` defines the type and the macro; `runtime/backends` is where a crate
        // that owns a device lives, and where the macro is allowed to expand at all.
        let entitled = [
            workspace.join("crates/core-types"),
            workspace.join("backends"),
        ];

        let mut sources = Vec::new();
        let mut skipped = Vec::new();
        collect_rust_sources(&workspace, &mut sources, &mut skipped);
        assert!(
            sources.len() > 100,
            "the sweep found only {} files, so it is not reading the tree",
            sources.len()
        );

        let mut offenders = Vec::new();
        let mut minted_in_a_test = Vec::new();
        for path in &sources {
            if entitled.iter().any(|allowed| path.starts_with(allowed)) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(path) else {
                skipped.push(format!("unreadable source: {}", path.display()));
                continue;
            };
            // Comments and string literals are stripped first, so a doc comment that *names* the
            // door — and several of them do, because the guarantee is written where it holds — is
            // text rather than a mint.
            let clean = strip_comments_and_literals(&text);
            let regions = cfg_test_regions(&clean);
            for name in [HIDDEN, MACRO] {
                for at in word_positions(&clean, name) {
                    if regions.iter().any(|region| region.contains(&at)) {
                        minted_in_a_test.push(format!("{}: {name}", path.display()));
                    } else {
                        offenders.push(format!("{}: {name}", path.display()));
                    }
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "a device attestation is minted outside a backend crate and outside a `#[cfg(test)]` \
             region, so shipped code says which card a number was taken on without opening one: \
             {offenders:#?}"
        );
        assert!(
            skipped.is_empty(),
            "the sweep did not read part of the tree: {skipped:#?}"
        );

        // The positive controls, both halves. The type is defined where this test says it is, the
        // one real mint is in a backend crate, and the two test mints that exist are the ones this
        // rule deliberately allows — listed by name, so a third one has to be argued here.
        let defined =
            std::fs::read_to_string(workspace.join("crates/core-types/src/attestation.rs"))
                .expect("the attestation module can be read");
        assert!(defined.contains(HIDDEN), "the hidden constructor moved");
        let backend = std::fs::read_to_string(workspace.join("backends/amd/src/attest.rs"))
            .expect("the backend's mint can be read");
        assert!(
            backend.contains(MACRO),
            "the backend no longer attests the card it opened"
        );
        let mut named: Vec<String> = minted_in_a_test
            .iter()
            .map(|entry| {
                // Names are compared with `/` whatever the platform's separator is.
                let root = workspace
                    .display()
                    .to_string()
                    .replace(std::path::MAIN_SEPARATOR, "/");
                entry
                    .replace(std::path::MAIN_SEPARATOR, "/")
                    .replace(&format!("{root}/"), "")
            })
            .collect();
        named.sort();
        named.dedup();
        assert_eq!(
            named,
            vec![
                "crates/serving/src/tests.rs: __attested_by_backend_crate".to_owned(),
                "tools/tenta/src/serve.rs: __attested_by_backend_crate".to_owned(),
            ],
            "the set of test mints changed, and each one is a place the production label can be \
             obtained without a device: {named:#?}"
        );
    }

    /// The byte ranges of every `#[cfg(test)]` item body in `text`.
    ///
    /// An attribute followed by an item that opens braces gives the braces; an attribute on a `use`
    /// or on a `mod name;` opens nothing and contributes no range, which is the fail-closed
    /// direction — a name outside every range is reported.
    fn cfg_test_regions(text: &str) -> Vec<std::ops::Range<usize>> {
        let bytes = text.as_bytes();
        let mut regions = Vec::new();
        let mut searched = 0;
        while let Some(offset) = text[searched..].find("#[cfg(test)]") {
            let at = searched + offset;
            searched = at + "#[cfg(test)]".len();
            let mut cursor = searched;
            let mut open = None;
            while cursor < bytes.len() {
                match bytes[cursor] {
                    b'{' => {
                        open = Some(cursor);
                        break;
                    }
                    b';' => break,
                    _ => {}
                }
                cursor += 1;
            }
            let Some(open) = open else {
                continue;
            };
            let mut depth = 0i32;
            let mut cursor = open;
            while cursor < bytes.len() {
                match bytes[cursor] {
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
                cursor += 1;
            }
            regions.push(at..cursor.min(bytes.len()));
        }
        regions
    }

    /// The sweep sees the shapes that walked past the one it replaced, and does not report the
    /// shapes that are not doors.
    ///
    /// The old sweep was a substring match on `-> MeasuredPathToken` over lines beginning `pub fn `.
    /// Every source below was written against it by hand and passed it; each one hands a production
    /// token to any dependent. They are kept here as source rather than as prose because a sentence
    /// saying "the sweep is robust now" is exactly what the previous round's evidence said.
    #[test]
    fn the_token_sweep_sees_the_shapes_that_walked_past_the_old_one() {
        // Doors. Each is reachable from another crate.
        let doors = "
            pub fn wrapped() -> ServingResult<MeasuredPathToken> { unimplemented!() }
            pub fn optional() -> Option<MeasuredPathToken> { unimplemented!() }
            pub fn qualified() -> tenta_telemetry::MeasuredPathToken { unimplemented!() }
            pub fn on_the_next_line()
            -> MeasuredPathToken { unimplemented!() }
            pub fn with_a_clause<T>(subject: T) -> MeasuredPathToken
            where
                T: Copy,
            { unimplemented!() }
            pub type Minted = MeasuredPathToken;
            pub fn behind_an_alias() -> Minted { unimplemented!() }
            pub trait Mints { fn token(&self) -> MeasuredPathToken; }
            pub const READY: MeasuredPathToken = MeasuredPathToken::diagnostic();
            pub struct Carrier(pub MeasuredPathToken);
            pub struct Named { pub token: MeasuredPathToken }
            impl From<CriticProbe> for MeasuredPathToken {
                fn from(_probe: CriticProbe) -> Self { unimplemented!() }
            }
            impl Mints for CriticProbe {
                fn token(&self) -> MeasuredPathToken { unimplemented!() }
            }
            impl MeasuredPathToken {
                pub fn spare() -> Self { unimplemented!() }
            }
            impl Carrying for CriticProbe {
                type Held = MeasuredPathToken;
                fn held(&self) -> Self::Held { unimplemented!() }
            }
            impl Holding for CriticProbe {
                const SPARE: MeasuredPathToken = MeasuredPathToken::diagnostic();
            }
        ";
        let found = token_doors(doors, &TokenFacts::of_one_file(doors));
        let public: Vec<String> = found
            .iter()
            .filter(|door| door.public)
            .map(|door| door.declaration.clone())
            .collect();
        for expected in [
            "fn wrapped() -> ServingResult<MeasuredPathToken>",
            "fn optional() -> Option<MeasuredPathToken>",
            "fn qualified() -> tenta_telemetry::MeasuredPathToken",
            "fn on_the_next_line() -> MeasuredPathToken",
            "fn with_a_clause<T>(subject: T) -> MeasuredPathToken",
            "fn behind_an_alias() -> Minted",
            "fn token(&self) -> MeasuredPathToken",
            "pub const READY: MeasuredPathToken",
            "pub MeasuredPathToken",
            "pub token: MeasuredPathToken",
            // The fifth hole, closed 2026-08-25: a method of an `impl` block has no `pub` to read,
            // and the return type of one written for the token itself is spelled `Self`.
            "fn from(_probe: CriticProbe) -> Self",
            "fn token(&self) -> MeasuredPathToken",
            "fn spare() -> Self",
            "fn held(&self) -> Self::Held",
            "const SPARE: MeasuredPathToken",
        ] {
            assert!(
                public.iter().any(|door| door.contains(expected)),
                "the sweep did not see `{expected}`: {public:#?}"
            );
        }

        // Not doors. A restricted visibility is not reachable from another crate, a parameter is
        // not a return, and a mention inside a comment or a string literal is text.
        let closed = "
            pub(crate) fn crate_only() -> MeasuredPathToken { unimplemented!() }
            pub(super) fn parent_only() -> MeasuredPathToken { unimplemented!() }
            pub(in crate::measure) fn narrower() -> MeasuredPathToken { unimplemented!() }
            fn private() -> MeasuredPathToken { unimplemented!() }
            pub fn takes_one(token: MeasuredPathToken) -> u8 { 0 }
            /// A doc comment naming `pub fn doc() -> MeasuredPathToken` proves nothing.
            // pub fn commented_out() -> MeasuredPathToken {}
            pub fn quoted() -> &'static str { \"pub fn quoted_out() -> MeasuredPathToken\" }
            impl CriticProbe {
                fn inherent_private() -> MeasuredPathToken { unimplemented!() }
            }
            impl Elsewhere for CriticProbe {
                type Held = u8;
                fn held(&self) -> Self::Held { unimplemented!() }
                fn takes(&self, token: MeasuredPathToken) -> u8 { 0 }
            }
        ";
        let reported: Vec<String> = token_doors(closed, &TokenFacts::of_one_file(closed))
            .iter()
            .filter(|door| door.public)
            .map(|door| door.declaration.clone())
            .collect();
        assert!(
            reported.is_empty(),
            "the sweep reported something that is not a door: {reported:#?}"
        );

        // And the restricted ones are seen — as items, not as doors — so the positive control in
        // `only_the_serving_crate_mints_the_production_path` has something to find.
        let restricted = token_doors(closed, &TokenFacts::of_one_file(closed));
        assert!(
            restricted
                .iter()
                .any(|door| !door.public && door.declaration.contains("fn crate_only")),
            "the sweep does not see a `pub(crate)` mint at all: {restricted:#?}"
        );
    }

    /// A door does not have to name the token. It only has to return a type the token can be.
    ///
    /// **`TF-P02-042`, and the reason it is a card and not a sixth entry in the test above.** The
    /// three shapes closed before this one — a wrapper, a `pub trait` method, an `impl` block —
    /// were closed by teaching the sweep another way of *writing the name*. A type-erased return
    /// writes no name at all, so a fourth entry of that kind would have closed nothing: `impl Any`,
    /// `Box<dyn Send>`, `-> impl Any` and `Rc<dyn Any + Send + Sync>` are one shape as far as this
    /// sweep is concerned, and they are not the last one anybody can write.
    ///
    /// So the question changed instead. It used to be "does this type name the token?"; it is now
    /// "can the token **be** the value behind this type?" — answered for a named type by the name,
    /// and for an erased one by the bound, against the set of traits the token actually satisfies.
    /// The negative half below is the whole point of asking it that way: `&dyn CredentialVerifier`
    /// and `impl Iterator<Item = u8>` are erased too, and they are not doors, because the token
    /// implements neither trait. A rule that refused every `dyn` would have cost this tree four
    /// working accessors in `crates/serving/src/ports.rs` and bought nothing.
    #[test]
    fn a_door_that_names_no_type_is_still_a_door() {
        // Doors. Not one of them writes `MeasuredPathToken` anywhere.
        let erased = "
            pub fn boxed_any() -> Box<dyn std::any::Any> { unimplemented!() }
            pub fn opaque_any() -> impl std::any::Any { unimplemented!() }
            pub fn boxed_send() -> Box<dyn Send> { unimplemented!() }
            pub fn shared_any() -> Rc<dyn Any + Send + Sync> { unimplemented!() }
            pub fn still_erased() -> Box<dyn Any + 'static> { unimplemented!() }
            pub fn somewhere() -> Box<dyn Any> { unimplemented!() }
            pub struct Bag { pub inner: Box<dyn std::any::Any> }
            pub trait Hands { fn held(&self) -> Box<dyn Any>; }
            impl Hands for CriticProbe {
                fn held(&self) -> Box<dyn Any> { unimplemented!() }
            }
        ";
        let facts = TokenFacts::of_one_file(erased);
        let public: Vec<String> = token_doors(erased, &facts)
            .iter()
            .filter(|door| door.public && door.erased)
            .map(|door| door.declaration.clone())
            .collect();
        for expected in [
            "fn boxed_any() -> Box<dyn std::any::Any>",
            "fn opaque_any() -> impl std::any::Any",
            "fn boxed_send() -> Box<dyn Send>",
            "fn shared_any() -> Rc<dyn Any + Send + Sync>",
            "fn still_erased() -> Box<dyn Any + 'static>",
            "fn somewhere() -> Box<dyn Any>",
            "pub inner: Box<dyn std::any::Any>",
            "fn held(&self) -> Box<dyn Any>",
        ] {
            assert!(
                public.iter().any(|door| door.contains(expected)),
                "the sweep did not see `{expected}`: {public:#?}"
            );
        }

        // Not doors. Each names a trait the token does not implement, so the concrete type behind
        // it cannot be the token — and refusing them would cost this tree working code.
        let constrained = "
            pub fn verifier(&self) -> ServingResult<&'ports dyn CredentialVerifier> { todo!() }
            pub fn executor() -> Rc<RefCell<dyn ModelStepExecutor>> { todo!() }
            pub fn iterating(&self) -> impl Iterator<Item = u8> { todo!() }
            pub fn calling() -> Box<dyn Fn() -> u8> { todo!() }
            pub fn failing() -> Result<(), Box<dyn Error>> { todo!() }
            pub fn takes_one(subject: &dyn Any) -> u8 { 0 }
            pub(crate) fn crate_only() -> Box<dyn Any> { todo!() }
        ";
        let reported: Vec<String> = token_doors(constrained, &TokenFacts::of_one_file(constrained))
            .iter()
            .filter(|door| door.public)
            .map(|door| door.declaration.clone())
            .collect();
        assert!(
            reported.is_empty(),
            "the sweep refused an erasure the token cannot inhabit: {reported:#?}"
        );

        // A return position is not the only way out. A callable the caller supplies receives one
        // of each of its arguments on every call, and a return written as one of the function's
        // own generic parameters names no type while its bound says what may be put there.
        let sideways = "
            pub fn feeding(sink: impl FnMut(MeasuredPathToken)) { }
            pub fn feeding_boxed(sink: Box<dyn FnMut(MeasuredPathToken)>) { }
            pub fn feeding_erased(sink: impl FnOnce(Box<dyn Any>)) { }
            pub fn through_a_parameter<T: From<MeasuredPathToken>>() -> T { unimplemented!() }
            pub fn wrapped_parameter<T: From<MeasuredPathToken>>() -> Option<T> { todo!() }
        ";
        let out: Vec<String> = token_doors(sideways, &TokenFacts::of_one_file(sideways))
            .iter()
            .filter(|door| door.public)
            .map(|door| door.declaration.clone())
            .collect();
        for expected in [
            "fn feeding(sink: impl FnMut(MeasuredPathToken))",
            "fn feeding_boxed(sink: Box<dyn FnMut(MeasuredPathToken)>)",
            "fn feeding_erased(sink: impl FnOnce(Box<dyn Any>))",
            "fn through_a_parameter<T: From<MeasuredPathToken>>() -> T",
            "fn wrapped_parameter<T: From<MeasuredPathToken>>() -> Option<T>",
        ] {
            assert!(
                out.iter().any(|door| door.contains(expected)),
                "the sweep did not see `{expected}`: {out:#?}"
            );
        }

        // A generic subject the caller names and the function fills from state the caller cannot
        // see. Found by the TF-P02-076 reviews against `RetainedPanicView`, which lends a retained
        // `&dyn Any + Send`, and proved with `rustc` by the reviewer: in every shape below a
        // dependent names `MeasuredPathToken` at the call site and receives the token. None of
        // them writes the token, and the rule before the reviews passed every one.
        let chosen = "
            pub struct RetainedPanicView<'a> { payload: &'a (dyn Any + Send) }
            impl<'a> RetainedPanicView<'a> {
                pub fn downcast_ref<T: Any>(&self) -> Option<&'a T> { todo!() }
                pub fn get<T: Any>(&self) -> Option<&'a T> { todo!() }
                pub fn copied<T: Any + Copy>(&self) -> Option<T> { todo!() }
                pub fn static_only<T: 'static>(&self) -> Option<&T> { todo!() }
                pub fn in_where<T>(&self) -> Result<Box<T>, u8> where T: Send + Sync + 'static { todo!() }
                pub fn hinted<T: Any>(&self, _hint: Option<T>) -> Option<&T> { todo!() }
                pub fn first<T: Any>(items: &[T]) -> Option<&T> { todo!() }
                pub fn pointer<T: Any>(make: fn() -> T) -> Option<T> { todo!() }
                pub fn diverging<T: Any, F: FnOnce() -> T>(make: F) -> Option<T> { todo!() }
                pub fn via_into<T: Into<T> + 'static + Copy>(&self) -> Option<T> { todo!() }
                pub fn with<T: Any, F: FnOnce(&T)>(&self, f: F) { todo!() }
                pub fn with_dyn<T: Any>(&self, f: &mut dyn FnMut(&T)) { todo!() }
                pub fn with_impl<T: Any>(&self, f: impl FnOnce(T)) { todo!() }
                pub fn with_where<T: Any, F>(&self, f: F) where F: FnOnce(&T) { todo!() }
                pub fn read_into_generic<T: Any + Copy>(&self, out: &mut Option<T>) { todo!() }
                pub fn read_into(out: &mut Option<MeasuredPathToken>) { todo!() }
                pub fn extend_into(sink: &mut impl Extend<Box<dyn Any>>) { todo!() }
                pub fn projected<K: Extract>(&self) -> Option<K::Out> where K::Out: Any + Copy { todo!() }
                pub fn declared<K: Targeted>(&self) -> Option<K::Target> { todo!() }
                pub fn exact<T: Any>(value: T) -> Option<T> { todo!() }
                pub fn by_ref<'b, T: Any>(value: &'b T) -> &'b T { value }
                pub fn boxed<T: Any>(value: Box<T>) -> T { todo!() }
                pub fn read_witness<T: Any + Copy>(&self, out: &mut T) -> bool { todo!() }
                pub fn like<T: Any>(&self, _witness: &T) -> Option<&'a T> { todo!() }
                pub fn swap<T: Any>(&self, old: T) -> T { todo!() }
                pub fn typed<T: Any>(&self, _: *const T) -> Option<&'a T> { todo!() }
                pub fn write<T: Any + Copy>(&self, out: *mut T) { }
                pub fn fill_refcell(out: &RefCell<Option<MeasuredPathToken>>) { }
                pub fn fill_cell<T: Any + Copy>(&self, out: &Cell<Option<T>>) { }
                pub fn fill_mutex(out: &Mutex<Option<Box<dyn Any + Send>>>) { }
                pub fn subscribe(tx: std::sync::mpsc::Sender<MeasuredPathToken>) { }
                pub fn subscribe_erased(tx: SyncSender<Box<dyn Any + Send>>) { }
                pub fn slot<T: Any>(&self, out: Option<&mut T>) { }
                pub fn run(&self) -> std::thread::Result<u8> { todo!() }
                pub fn take(&self) -> Payload { todo!() }
            }
            pub type Payload = Box<dyn Any + Send>;
            pub type Cb<'a> = &'a mut dyn FnMut(MeasuredPathToken);
            pub type ErasedCb<'a> = &'a mut dyn FnMut(&dyn Any);
            pub type Slot = RefCell<Option<MeasuredPathToken>>;
            pub type ErasedSlot = RefCell<Option<Box<dyn Any>>>;
            pub fn aliased_callback(cb: Cb<'_>) { }
            pub fn aliased_erased_callback(cb: ErasedCb<'_>) { }
            pub fn aliased_slot(out: &Slot) { }
            pub fn aliased_erased_slot(out: &ErasedSlot) { }
            pub type Outer = Option<Inner>;
            pub type Inner = Box<dyn Any + Send>;
            pub fn outer_first(&self) -> Outer { todo!() }
            use std::any::Any as Erased;
            pub fn renamed() -> Box<dyn Erased> { todo!() }
            use tenta_telemetry::MeasuredPathToken as Tok;
            pub fn renamed_token() -> Tok { todo!() }
            use std::thread::Result as TR;
            pub fn renamed_thread_result() -> TR<u8> { todo!() }
            pub use self::Payload as P;
            pub fn renamed_erasure() -> P { todo!() }
            pub type A1 = RefCell<Option<MeasuredPathToken>>;
            pub type A2 = A1;
            pub fn alias_of_alias(out: &A2) { }
            pub type B1 = Option<MeasuredPathToken>;
            pub type B2 = Vec<B1>;
            pub fn wrapped_alias_of_alias(out: &RefCell<B2>) { }
            pub type C0 = RefCell<Option<Box<dyn Any>>>;
            pub type C1 = C0;
            pub type C2 = C1;
            pub type C3 = C2;
            pub type C4 = C3;
            pub type C5 = C4;
            pub type C6 = C5;
            pub type C7 = C6;
            pub type C8 = C7;
            pub type C9 = C8;
            pub type C10 = C9;
            pub fn deep_chain(out: &C10) { }
            pub trait Fill { fn fill<T: Any + Copy>(&self, out: &mut T); }
            pub trait Sink { fn accept(&mut self, token: MeasuredPathToken); }
            pub trait Visitor { fn visit(&mut self, payload: &dyn Any); }
            pub trait Generic { fn visit_generic<T: Any + Copy>(&mut self, payload: T); }
            pub trait Extract { type Out; }
            pub trait Targeted { type Target: Any; }
            pub struct Lens<T>(PhantomData<T>);
            impl<T: Any + Copy> Lens<T> {
                pub fn read(&self, holder: &Holder) -> Option<T> { todo!() }
            }
            pub trait Pick<T> { fn pick(&self) -> Option<T>; }
            impl<T: Any + Copy> Pick<T> for Holder { fn pick(&self) -> Option<T> { todo!() } }
            pub trait Defaulted<T: Any + Copy> { fn defaulted(&self) -> Option<T> { None } }
            trait Hidden { fn peek<U: Any + Copy>(&self) -> Option<U>; }
            impl Hidden for Holder { fn peek<U: Any + Copy>(&self) -> Option<U> { todo!() } }
            trait Raw { fn raw(&self) -> &dyn Any; }
            impl Raw for Holder { fn raw(&self) -> &dyn Any { todo!() } }
        ";
        // The tree learns `Copy` and `Clone` from the token's derive in `record.rs`; a fragment has
        // to be told.
        let mut chosen_facts = TokenFacts::of_one_file(chosen);
        chosen_facts.satisfied.push("Copy".to_owned());
        chosen_facts.satisfied.push("Clone".to_owned());
        let chosen_doors: Vec<String> = token_doors(chosen, &chosen_facts)
            .iter()
            .filter(|door| door.public)
            .map(|door| door.declaration.clone())
            .collect();
        for expected in [
            "fn downcast_ref<T: Any>(&self) -> Option<&'a T>",
            "fn get<T: Any>(&self) -> Option<&'a T>",
            "fn copied<T: Any + Copy>(&self) -> Option<T>",
            "fn static_only<T: 'static>(&self) -> Option<&T>",
            "fn in_where<T>(&self) -> Result<Box<T>, u8>",
            "fn hinted<T: Any>(&self, _hint: Option<T>) -> Option<&T>",
            "fn first<T: Any>(items: &[T]) -> Option<&T>",
            "fn pointer<T: Any>(make: fn() -> T) -> Option<T>",
            "fn diverging<T: Any, F: FnOnce() -> T>(make: F) -> Option<T>",
            "fn via_into<T: Into<T> + 'static + Copy>(&self) -> Option<T>",
            "fn with<T: Any, F: FnOnce(&T)>(&self, f: F)",
            "fn with_dyn<T: Any>(&self, f: &mut dyn FnMut(&T))",
            "fn with_impl<T: Any>(&self, f: impl FnOnce(T))",
            "fn with_where<T: Any, F>(&self, f: F)",
            "fn read_into_generic<T: Any + Copy>(&self, out: &mut Option<T>)",
            "fn read_into(out: &mut Option<MeasuredPathToken>)",
            "fn extend_into(sink: &mut impl Extend<Box<dyn Any>>)",
            "fn projected<K: Extract>(&self) -> Option<K::Out>",
            "fn declared<K: Targeted>(&self) -> Option<K::Target>",
            "fn read(&self, holder: &Holder) -> Option<T>",
            "fn pick(&self) -> Option<T> {",
            "fn defaulted(&self) -> Option<T>",
            "fn peek<U: Any + Copy>(&self) -> Option<U> {",
            "fn raw(&self) -> &dyn Any {",
            "fn exact<T: Any>(value: T) -> Option<T>",
            "fn by_ref<'b, T: Any>(value: &'b T) -> &'b T",
            "fn boxed<T: Any>(value: Box<T>) -> T",
            "fn read_witness<T: Any + Copy>(&self, out: &mut T) -> bool",
            "fn like<T: Any>(&self, _witness: &T) -> Option<&'a T>",
            "fn swap<T: Any>(&self, old: T) -> T",
            "fn typed<T: Any>(&self, _: *const T) -> Option<&'a T>",
            "fn write<T: Any + Copy>(&self, out: *mut T)",
            "fn fill_refcell(out: &RefCell<Option<MeasuredPathToken>>)",
            "fn fill_cell<T: Any + Copy>(&self, out: &Cell<Option<T>>)",
            "fn fill_mutex(out: &Mutex<Option<Box<dyn Any + Send>>>)",
            "fn subscribe(tx: std::sync::mpsc::Sender<MeasuredPathToken>)",
            "fn subscribe_erased(tx: SyncSender<Box<dyn Any + Send>>)",
            "fn slot<T: Any>(&self, out: Option<&mut T>)",
            "fn run(&self) -> std::thread::Result<u8>",
            "fn take(&self) -> Payload",
            "fn fill<T: Any + Copy>(&self, out: &mut T)",
            "fn accept(&mut self, token: MeasuredPathToken)",
            "fn visit(&mut self, payload: &dyn Any)",
            "fn visit_generic<T: Any + Copy>(&mut self, payload: T)",
            "fn aliased_callback(cb: Cb<'_>)",
            "fn aliased_erased_callback(cb: ErasedCb<'_>)",
            "fn aliased_slot(out: &Slot)",
            "fn aliased_erased_slot(out: &ErasedSlot)",
            "fn outer_first(&self) -> Outer",
            "fn renamed() -> Box<dyn Erased>",
            "fn renamed_token() -> Tok",
            "fn renamed_thread_result() -> TR<u8>",
            "fn renamed_erasure() -> P",
            "fn alias_of_alias(out: &A2)",
            "fn wrapped_alias_of_alias(out: &RefCell<B2>)",
            "fn deep_chain(out: &C10)",
        ] {
            let expected = expected.trim_end_matches(" {");
            assert!(
                chosen_doors.iter().any(|door| door.contains(expected)),
                "the sweep did not see `{expected}`: {chosen_doors:#?}"
            );
        }

        // **Two probes against a heuristic that lived one review** (2026-10-03): a trait of the
        // same last name declared privately anywhere in the file must not hide an `impl` of the
        // real one. Both are doors.
        let shadowed = "
            mod hidden { trait From<X> {} }
            impl core::convert::From<CriticProbe> for MeasuredPathToken {
                fn from(_: CriticProbe) -> Self { todo!() }
            }
            #[cfg(test)] mod tests { trait Iterator {} }
            impl Iterator for Minted {
                type Item = MeasuredPathToken;
                fn next(&mut self) -> Option<Self::Item> { None }
            }
        ";
        let shadowed_doors: Vec<String> = token_doors(shadowed, &TokenFacts::of_one_file(shadowed))
            .iter()
            .filter(|door| door.public)
            .map(|door| door.declaration.clone())
            .collect();
        for expected in [
            "fn from(_: CriticProbe) -> Self",
            "fn next(&mut self) -> Option<Self::Item>",
        ] {
            assert!(
                shadowed_doors.iter().any(|door| door.contains(expected)),
                "a privately declared namesake hid `{expected}`: {shadowed_doors:#?}"
            );
        }

        // The same shapes behind a restriction, with a bound the token does not satisfy, without
        // the `Any`/`'static` that safe code needs to produce one, or — in an `unsafe fn` only,
        // whose caller's contract vouches for it — handing back a value the caller passed in, are
        // not doors. The safe `exact`, `by_ref` and `boxed` above are doors: a witness token is
        // free to any dependent through `MeasuredPathToken::diagnostic()`.
        let held = "
            impl<'a> RetainedPanicView<'a> {
                pub(crate) fn downcast_ref<T: Any>(&self) -> Option<&'a T> { todo!() }
                pub fn parse<T: FromStr>(&self) -> Option<T> { todo!() }
                pub fn bounded<T>(&self) -> Option<T> where T: CredentialVerifier + 'static { todo!() }
                pub unsafe fn exact_unsafe<T: Any>(value: T) -> Option<T> { todo!() }
                pub unsafe fn written<T: Copy>(out: *mut T, value: T) { }
                pub fn fill(out: &mut Vec<u8>) { }
                pub fn with_slice<T, R, F>(body: F) -> R where F: FnOnce(&[T]) -> R { todo!() }
            }
            pub unsafe fn read_in<T: Copy>(pointer: *const T) -> Option<T> { todo!() }
            impl<T> Slab<T> { pub fn get(&self, at: usize) -> Option<&T> { todo!() } }
        ";
        let held_doors: Vec<String> = token_doors(held, &TokenFacts::of_one_file(held))
            .iter()
            .filter(|door| door.public)
            .map(|door| door.declaration.clone())
            .collect();
        assert!(
            held_doors.is_empty(),
            "the sweep refused a generic return the token cannot leave through: {held_doors:#?}"
        );

        // And the two mirrors of those, which are not doors. A callable whose *return* is a token
        // is one the caller has to feed; a generic return whose bound says nothing about the token
        // is a conduit that can only hand back what its caller already had.
        let mirrored = "
            pub fn asking(source: impl Fn() -> MeasuredPathToken) -> u8 { 0 }
            pub fn plain<T>(subject: T) -> T { subject }
            pub fn mapping(act: impl FnMut(&u8) -> u8) -> u8 { 0 }
        ";
        let mirrored_doors: Vec<String> = token_doors(mirrored, &TokenFacts::of_one_file(mirrored))
            .iter()
            .filter(|door| door.public)
            .map(|door| door.declaration.clone())
            .collect();
        assert!(
            mirrored_doors.is_empty(),
            "the sweep reported a position that hands nothing out: {mirrored_doors:#?}"
        );

        // A variant of a `pub enum` carries no `pub` of its own, so the sweep has to read the body
        // of the item and not only its head.
        let variants = "
            pub enum Envelope { Carried(MeasuredPathToken) }
            pub enum Erased { Carried(Box<dyn Any>) }
            pub enum Innocent { Empty, Counted(u8) }
        ";
        let seen: Vec<String> = token_doors(variants, &TokenFacts::of_one_file(variants))
            .iter()
            .filter(|door| door.public)
            .map(|door| door.declaration.clone())
            .collect();
        assert!(
            seen.iter().any(|door| door.contains("pub enum Envelope"))
                && seen.iter().any(|door| door.contains("pub enum Erased")),
            "the sweep does not read enum bodies: {seen:#?}"
        );
        assert!(
            !seen.iter().any(|door| door.contains("Innocent")),
            "the sweep reported an enum that carries nothing: {seen:#?}"
        );

        // An alias declared in one file and used in another. The facts are learned from the first
        // text and the second is swept with them, which is exactly what the tree sweep does.
        let declaring = "pub type Minted = MeasuredPathToken;";
        let using = "pub fn behind_a_foreign_alias() -> crate::Minted { unimplemented!() }";
        let mut across = TokenFacts::base();
        across.learn_from(declaring);
        assert!(
            token_doors(using, &across)
                .iter()
                .any(|door| door.public && !door.erased),
            "an alias declared in another file resolves to nothing"
        );
        assert!(
            token_doors(using, &TokenFacts::base())
                .iter()
                .all(|door| !door.public),
            "the control is broken: the alias was resolved without being declared anywhere"
        );

        // An associated type is not an alias of the token outside the block that binds it.
        let mut bound = TokenFacts::base();
        bound.learn_from("impl Carrying for Probe { type Held = MeasuredPathToken; }");
        assert!(
            !bound.names.iter().any(|name| name == "Held"),
            "an associated type escaped its `impl` block and renamed the token tree-wide: \
             {bound:#?}"
        );

        // An `impl` in a **type** position opens no block. `-> impl Any { … }` is followed by a
        // brace at depth zero exactly as an `impl` block is, and reading that brace as a block
        // body binds `Self` inside it to the opaque type instead of to the enclosing one.
        let type_position = "
            pub fn opaque() -> impl Any { unimplemented!() }
            pub fn taking(act: impl Fn()) -> u8 { 0 }
            impl Mints for Probe { fn token(&self) -> MeasuredPathToken { unimplemented!() } }
        ";
        let blocks = impl_blocks(&strip_comments_and_literals(type_position));
        assert_eq!(
            blocks.len(),
            1,
            "an `impl` in a type position was read as a block: {blocks:#?}"
        );
        assert_eq!(blocks[0].self_type, "Probe");

        // And the token's own declaration is what says which erasures it can inhabit.
        let mut declared = TokenFacts::base();
        declared.learn_from(
            "#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
             pub struct MeasuredPathToken(MeasuredPath);
             impl Ordered for MeasuredPathToken { }",
        );
        for trait_name in ["Copy", "Hash", "Ordered", "Any"] {
            assert!(
                declared.satisfied.iter().any(|name| name == trait_name),
                "the token satisfies `{trait_name}` and the sweep does not know it: {declared:#?}"
            );
        }
    }

    /// One place in a source file where a `MeasuredPathToken` can leave the item that owns it.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct TokenDoor {
        /// The declaration, whitespace collapsed onto one line.
        declaration: String,
        /// Reachable from another crate: `pub` with no restriction, or a method of a `pub trait`.
        public: bool,
        /// The item does not name a token type; it names a type a token can *inhabit*.
        ///
        /// `Box<dyn Any>`, `impl Any`, `Box<dyn Send>` — see [`inhabitable_erasure`]. Kept apart
        /// from a named door because the two are refused with different sentences: a named door is
        /// a token handed out under its own name, an erased one is a token handed out under no
        /// name at all.
        erased: bool,
    }

    /// The whole-tree facts the sweep needs before it reads any one file.
    ///
    /// **New with `TF-P02-042`, and both fields exist because a per-file sweep answered the wrong
    /// question.** A type alias declared in one file and used in another resolved to nothing, and
    /// the set of traits the token satisfies cannot be read off the file being swept — it is a
    /// property of the token's own declaration, which lives in `record.rs`.
    #[derive(Clone, Debug, Default)]
    struct TokenFacts {
        /// Every spelling that names the token type: the token, plus every alias of it.
        names: Vec<String>,
        /// Every trait a `MeasuredPathToken` satisfies.
        ///
        /// This is what decides whether an erased return type is a door: `dyn T` is a type the
        /// token can inhabit exactly when `MeasuredPathToken: T`, and the caller of such a
        /// function receives a value that *is* the token without the signature naming it. The set
        /// starts at the traits every sized `'static` value satisfies and grows by the token's own
        /// derives and by any `impl … for MeasuredPathToken` the tree contains.
        satisfied: Vec<String>,
        /// Every spelling of an **erased** type the token can inhabit: a free `type X = …;` alias
        /// whose right-hand side is one (`type Payload = Box<dyn Any + Send>;`), plus the one
        /// standard alias of that kind, `std::thread::Result<T>`, which is
        /// `Result<T, Box<dyn Any + Send + 'static>>` — the raw panic payload itself. Added
        /// 2026-10-03 by the third TF-P02-076 review: an alias hid the erasure from every rule.
        erasures: Vec<String>,
        /// Every free `type Name = …;` alias whose right-hand side carries the token or an erasure
        /// it inhabits, with that right-hand side, so an argument written as the alias is read as
        /// what it stands for. Added 2026-10-03 by the fourth TF-P02-076 review: `type Cb<'a> =
        /// &'a mut dyn FnMut(MeasuredPathToken); pub fn f(cb: Cb<'_>)` hid the callback, and
        /// `type Slot = RefCell<Option<MeasuredPathToken>>; pub fn f(out: &Slot)` the out-parameter.
        expansions: Vec<(String, String)>,
    }

    impl TokenFacts {
        /// The traits every sized `'static` value satisfies, so a bound naming only these
        /// constrains the concrete type to nothing at all.
        ///
        /// `Any` is the one that also hands the value back — `downcast` needs no cooperation from
        /// the type it recovers — and it is the reason this whole check exists. The rest are
        /// refused with it because a bound that admits every type admits this one, and refusing
        /// them costs this tree nothing: it returns no such type from any public position.
        const UNIVERSAL: &'static [&'static str] =
            &["Any", "Send", "Sync", "Unpin", "Sized", "Freeze"];

        fn base() -> Self {
            Self {
                names: vec!["MeasuredPathToken".to_owned()],
                satisfied: Self::UNIVERSAL
                    .iter()
                    .map(|name| (*name).to_owned())
                    .collect(),
                erasures: vec!["thread::Result".to_owned()],
                expansions: Vec::new(),
            }
        }

        /// The facts learned from one file on its own, for a unit test over a source fragment.
        fn of_one_file(text: &str) -> Self {
            let mut facts = Self::base();
            loop {
                let before = facts.size();
                facts.learn_from(text);
                if facts.size() == before {
                    return facts;
                }
            }
        }

        /// How much is known, so learning can be repeated until it stops growing: an alias of an
        /// alias is learned whichever of the two is declared, or walked, first.
        fn size(&self) -> usize {
            self.names.len() + self.satisfied.len() + self.erasures.len() + self.expansions.len()
        }

        /// `written` with every known alias replaced by what it stands for, nested aliases
        /// included. One round per known alias, plus one, reaches the end of the longest chain;
        /// the bound exists only because a cyclic alias is a compile error and must not hang a
        /// test.
        fn expand(&self, written: &str) -> String {
            let mut expanded = written.to_owned();
            for _ in 0..=self.expansions.len() {
                let mut next = expanded.clone();
                for (name, right) in &self.expansions {
                    next = replace_word(&next, name, &format!(" {right} "));
                }
                if next == expanded {
                    break;
                }
                expanded = next;
            }
            expanded
        }

        /// Adds what one file says about the token to what is already known.
        ///
        /// An **exact** alias — `type Name = MeasuredPathToken;`, or `use … MeasuredPathToken as
        /// Name` — becomes a spelling of the token everywhere. A looser alias (`type Wrapped =
        /// Option<MeasuredPathToken>;`) is not a spelling of the token, but since the fourth
        /// review it travels too, by bare name, as an expansion read in argument positions and
        /// as an erasure when it stands for one. A common name can therefore flag an unrelated
        /// type of the same name elsewhere; that fails closed, and the tree passes.
        fn learn_from(&mut self, text: &str) {
            let clean = strip_comments_and_literals(text);
            let blocks = impl_blocks(&clean);
            for at in word_positions(&clean, "type") {
                // An associated type inside an `impl` block binds a name that means something only
                // in that block — `type Held = MeasuredPathToken;` does not make `Held` a spelling
                // of the token anywhere else. Carrying one across the tree would make every
                // unrelated `-> Held`, `-> Output` or `-> Target` a reported door.
                if blocks.iter().any(|block| block.body.contains(&at)) {
                    continue;
                }
                let head = item_head(&clean, at);
                let Some((left, right)) = head.split_once('=') else {
                    continue;
                };
                {
                    let name = left.split_whitespace().nth(1).unwrap_or_default();
                    let name = name.split(['<', ':']).next().unwrap_or(name).trim();
                    // An alias of a carrying alias carries too (fifth review): `type A2 = A1;`
                    // and `type A2 = Vec<A1>;` over `type A1 = Option<MeasuredPathToken>;`. The
                    // fixed point closes the chain whatever the order.
                    let carries = self.names.iter().any(|known| mentions_word(right, known))
                        || self
                            .expansions
                            .iter()
                            .any(|(known, _)| mentions_word(right, known))
                        || inhabitable_erasure(right, self);
                    if carries
                        && !name.is_empty()
                        && !self.expansions.iter().any(|(known, _)| known == name)
                    {
                        self.expansions
                            .push((name.to_owned(), right.trim().to_owned()));
                    }
                }
                if inhabitable_erasure(right, self) {
                    let name = left.split_whitespace().nth(1).unwrap_or_default();
                    let name = name.split(['<', ':']).next().unwrap_or(name).trim();
                    if !name.is_empty() && !self.erasures.iter().any(|known| known == name) {
                        self.erasures.push(name.to_owned());
                    }
                    continue;
                }
                if !self.names.iter().any(|name| last_segment(right) == *name) {
                    continue;
                }
                let Some(name) = left.split_whitespace().nth(1) else {
                    continue;
                };
                let name = name.split(['<', ':']).next().unwrap_or(name).trim();
                if !name.is_empty() && !self.names.iter().any(|known| known == name) {
                    self.names.push(name.to_owned());
                }
            }
            // **A `use … X as Y` rename is `type Y = X;`** (reviews 4 and 5, 2026-10-03), `pub
            // use` included: `use std::any::Any as Erased` renames a trait the token satisfies,
            // `use tenta_telemetry::MeasuredPathToken as Tok` the token itself, `use
            // std::thread::Result as TR` or `use self::Payload as P` an erasure, and a rename of
            // a carrying alias carries. Each rename is learned into the same set as its original.
            for at in word_positions(&clean, "as") {
                let Some((original, original_at)) = previous_word(&clean, at) else {
                    continue;
                };
                let renamed = word_at(&clean, skip_space(&clean, at + "as".len()));
                let in_use = word_positions(clean.get(..at).unwrap_or_default(), "use")
                    .last()
                    .is_some_and(|start| !clean[*start..at].contains(';'));
                if !in_use || renamed.is_empty() || renamed == "_" {
                    continue;
                }
                // The whole path the rename names, so `thread::Result` is told from `Result`.
                let bytes = clean.as_bytes();
                let mut path_start = original_at;
                while path_start > 0
                    && (is_identifier_byte(bytes[path_start - 1]) || bytes[path_start - 1] == b':')
                {
                    path_start -= 1;
                }
                let path = tight_paths(clean.get(path_start..at).unwrap_or_default());
                let path = path.trim();
                let learn = |set: &mut Vec<String>| {
                    if !set.contains(&renamed) {
                        set.push(renamed.clone());
                    }
                };
                if self.satisfied.contains(&original) {
                    learn(&mut self.satisfied);
                }
                if self.names.contains(&original) {
                    learn(&mut self.names);
                }
                if self.erasures.iter().any(|alias| {
                    alias == &original || path == alias || path.ends_with(&format!("::{alias}"))
                }) {
                    learn(&mut self.erasures);
                }
                if let Some((_, right)) = self
                    .expansions
                    .iter()
                    .find(|(known, _)| *known == original)
                    .cloned()
                    && !self.expansions.iter().any(|(known, _)| *known == renamed)
                {
                    self.expansions.push((renamed.clone(), right));
                }
            }
            for name in self.names.clone() {
                for derived in derives_of(&clean, &name) {
                    if !self.satisfied.contains(&derived) {
                        self.satisfied.push(derived);
                    }
                }
            }
            for block in impl_blocks(&clean) {
                let Some(implemented) = &block.trait_name else {
                    continue;
                };
                if self
                    .names
                    .iter()
                    .any(|name| last_segment(&block.self_type) == *name)
                {
                    let implemented = last_segment(implemented);
                    if !self.satisfied.contains(&implemented) {
                        self.satisfied.push(implemented);
                    }
                }
            }
        }
    }

    /// The last `::`-separated segment of a type or trait path, generics dropped.
    fn last_segment(written: &str) -> String {
        let trimmed = written.trim().trim_start_matches('&').trim();
        let without_generics = trimmed.split('<').next().unwrap_or(trimmed);
        without_generics
            .rsplit("::")
            .next()
            .unwrap_or(without_generics)
            .trim()
            .to_owned()
    }

    /// The traits derived on the item named `name` in `text`.
    ///
    /// A derive is an implementation, so `#[derive(Copy)]` on the token puts `Copy` into the set
    /// of traits an erased return may not be bounded by.
    fn derives_of(text: &str, name: &str) -> Vec<String> {
        let mut derived = Vec::new();
        for keyword in ["struct", "enum", "union"] {
            for at in word_positions(text, keyword) {
                let after = skip_space(text, at + keyword.len());
                if word_at(text, after) != name {
                    continue;
                }
                // Everything between the previous item's end and this declaration is its attribute
                // block; a `derive` list inside it belongs to this item.
                let start = text
                    .get(..at)
                    .and_then(|before| before.rfind(['}', ';']))
                    .map_or(0, |end| end + 1);
                let attributes = text.get(start..at).unwrap_or_default();
                for open in word_positions(attributes, "derive") {
                    let Some(list) = parenthesised(attributes, open) else {
                        continue;
                    };
                    for entry in list.split(',') {
                        let entry = last_segment(entry);
                        if !entry.is_empty() {
                            derived.push(entry);
                        }
                    }
                }
            }
        }
        derived
    }

    /// The contents of the first parenthesised group at or after `from`.
    fn parenthesised(text: &str, from: usize) -> Option<&str> {
        let rest = text.get(from..)?;
        let open = rest.find('(')?;
        let bytes = rest.as_bytes();
        let mut depth = 0i32;
        let mut cursor = open;
        while cursor < bytes.len() {
            match bytes[cursor] {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        return rest.get(open + 1..cursor);
                    }
                }
                _ => {}
            }
            cursor += 1;
        }
        None
    }

    /// The argument lists of every `Fn`, `FnMut` and `FnOnce` bound written in `text`.
    ///
    /// A callable a caller hands in is a return position turned inside out: whatever its arguments
    /// are, the caller receives one of each, on every call.
    fn callable_arguments(text: &str) -> Vec<String> {
        let mut groups = Vec::new();
        for name in ["Fn", "FnMut", "FnOnce"] {
            for at in word_positions(text, name) {
                let after = skip_space(text, at + name.len());
                if !text.get(after..).is_some_and(|rest| rest.starts_with('(')) {
                    continue;
                }
                if let Some(group) = parenthesised(text, at) {
                    groups.push(group.to_owned());
                }
            }
        }
        groups
    }

    /// One generic type parameter a `fn` declares, with the bound written inline after its name.
    struct GenericParameter {
        name: String,
        bounds: String,
    }

    /// The generic type parameters the `fn` at `at` declares, and where its argument list begins.
    struct FnGenerics {
        declared: Vec<GenericParameter>,
        /// The offset from which the first parenthesised group is the argument list: just past
        /// the generic list when there is one, otherwise just past the name.
        arguments_from: Option<usize>,
    }

    /// The generic type parameters the `fn` at `at` declares.
    ///
    /// Only the function's own; the parameters of an enclosing `impl` or trait are read from its
    /// head by [`head_generics`]. Those are chosen by the caller just as freely — `Lens::<T>::new()`
    /// constructs a `Lens<T>` without any `T` — so they are subjects of the same test.
    /// Lifetime and `const` parameters are left out: neither is a type a value can be returned as.
    fn generic_parameters(text: &str, at: usize) -> FnGenerics {
        let start = skip_space(text, at + "fn".len());
        let name = word_at(text, start);
        let after = skip_space(text, start + name.len());
        if !text.get(after..).is_some_and(|rest| rest.starts_with('<')) {
            return FnGenerics {
                declared: Vec::new(),
                arguments_from: (!name.is_empty()).then_some(after),
            };
        }
        let (declared, close) = generic_list(text, after);
        FnGenerics {
            declared,
            arguments_from: Some(close + 1),
        }
    }

    /// The type parameters of the `<…>` list opening at `open`, and the offset of its `>`.
    fn generic_list(text: &str, open: usize) -> (Vec<GenericParameter>, usize) {
        let bytes = text.as_bytes();
        let mut depth = 0i32;
        let mut cursor = open;
        let mut close = open;
        while cursor < bytes.len() {
            match bytes[cursor] {
                b'<' => depth += 1,
                b'>' if cursor > 0 && bytes[cursor - 1] == b'-' => {}
                b'>' => {
                    depth -= 1;
                    if depth == 0 {
                        close = cursor;
                        break;
                    }
                }
                _ => {}
            }
            cursor += 1;
        }
        let list = text.get(open + 1..close).unwrap_or_default();
        let declared = split_top_level(list)
            .into_iter()
            .filter_map(|entry| {
                let (head, bounds) = split_bound(entry).unwrap_or((entry, ""));
                let head = head.trim();
                if head.is_empty() || head.starts_with('\'') || head.starts_with("const ") {
                    return None;
                }
                let name = word_at(head, 0);
                // A default (`T: Any = u8`) is not a bound; an `=` inside `<Item = X>` is.
                let mut depth = 0i32;
                let default_at = bounds.bytes().position(|byte| {
                    match byte {
                        b'<' | b'(' | b'[' => depth += 1,
                        b'>' | b')' | b']' => depth -= 1,
                        _ => {}
                    }
                    byte == b'=' && depth <= 0
                });
                let bounds = default_at.map_or(bounds, |at| bounds.get(..at).unwrap_or(bounds));
                (!name.is_empty()).then(|| GenericParameter {
                    name,
                    bounds: bounds.to_owned(),
                })
            })
            .collect();
        (declared, close)
    }

    /// `list` split at the commas that sit at its own nesting depth.
    fn split_top_level(list: &str) -> Vec<&str> {
        let mut entries = Vec::new();
        let mut depth = 0i32;
        let mut start = 0;
        let bytes = list.as_bytes();
        for (offset, byte) in bytes.iter().enumerate() {
            match byte {
                b'>' if offset > 0 && bytes[offset - 1] == b'-' => {}
                b'<' | b'(' | b'[' => depth += 1,
                b'>' | b')' | b']' => depth -= 1,
                b',' if depth <= 0 => {
                    entries.push(list.get(start..offset).unwrap_or_default());
                    start = offset + 1;
                }
                _ => {}
            }
        }
        entries.push(list.get(start..).unwrap_or_default());
        entries
    }

    /// The predicates of the `where` clause that starts at `from`, if one does: everything up to
    /// the `{` or `;` that ends the signature.
    fn where_clause(text: &str, from: usize) -> String {
        let start = skip_space(text, from);
        if word_at(text, start) != "where" {
            return String::new();
        }
        let begin = start + "where".len();
        let bytes = text.as_bytes();
        let mut cursor = begin;
        let mut depth = 0i32;
        while cursor < bytes.len() {
            match bytes[cursor] {
                b'>' if cursor > 0 && bytes[cursor - 1] == b'-' => {}
                b'(' | b'[' | b'<' => depth += 1,
                b')' | b']' | b'>' => depth -= 1,
                b'{' | b';' if depth <= 0 => break,
                _ => {}
            }
            cursor += 1;
        }
        text.get(begin..cursor).unwrap_or_default().to_owned()
    }

    /// The bounds a `where` clause places on the parameter `name`, joined with `+`.
    fn where_bounds_of(clause: &str, name: &str) -> String {
        let clause = tight_paths(clause);
        split_top_level(&clause)
            .into_iter()
            .filter_map(|predicate| {
                let (head, bounds) = split_bound(predicate)?;
                (head.trim() == name).then(|| bounds.to_owned())
            })
            .collect::<Vec<_>>()
            .join(" + ")
    }

    /// `text` split at its first `:` that is not half of a `::`.
    fn split_bound(text: &str) -> Option<(&str, &str)> {
        let bytes = text.as_bytes();
        let mut cursor = 0;
        while cursor < bytes.len() {
            if bytes[cursor] == b':' {
                if bytes.get(cursor + 1) == Some(&b':') {
                    cursor += 2;
                    continue;
                }
                return Some((text.get(..cursor)?, text.get(cursor + 1..)?));
            }
            cursor += 1;
        }
        None
    }

    /// `text` with the spaces around every `::` removed, so `K :: Out` reads as `K::Out`.
    fn tight_paths(text: &str) -> String {
        let mut out = text.to_owned();
        while out.contains(" ::") || out.contains(":: ") {
            out = out.replace(" ::", "::").replace(":: ", "::");
        }
        out
    }

    /// The generic type parameters an `impl` or trait head declares: `impl<T: Any> Lens<T>` and
    /// `pub trait Pick<T>` both give `T`.
    fn head_generics(head: &str) -> Vec<GenericParameter> {
        let open = if let Some(at) = word_positions(head, "trait").first() {
            let name_at = skip_space(head, at + "trait".len());
            skip_space(head, name_at + word_at(head, name_at).len())
        } else if let Some(at) = word_positions(head, "impl").first() {
            skip_space(head, at + "impl".len())
        } else {
            return Vec::new();
        };
        if !head.get(open..).is_some_and(|rest| rest.starts_with('<')) {
            return Vec::new();
        }
        generic_list(head, open).0
    }

    /// The `where` clause of an `impl` or trait head, empty when it has none.
    fn head_where(head: &str) -> String {
        word_positions(head, "where")
            .first()
            .and_then(|at| head.get(at + "where".len()..))
            .unwrap_or_default()
            .to_owned()
    }

    /// One type the caller names at the call site and the function may hand back: a generic
    /// parameter of the function or of the enclosing `impl` or trait, or a projection `P::Assoc`
    /// of one, with every bound written on it.
    struct GenericSubject {
        name: String,
        bounds: String,
    }

    impl GenericSubject {
        /// Every bound is one the token satisfies. A bound every type meets for itself counts
        /// whatever the token's own derives say: `T: Into<T>`, `From<T>`, `TryFrom<T>`,
        /// `TryInto<T>`, `Borrow<T>`, `BorrowMut<T>` by blanket `impl`s, and `ToOwned` for any
        /// `Clone` type.
        fn satisfiable(&self, facts: &TokenFacts) -> bool {
            const REFLEXIVE: [&str; 6] =
                ["From", "Into", "TryFrom", "TryInto", "Borrow", "BorrowMut"];
            let without_lifetimes = strip_lifetimes(&self.bounds);
            split_terms(&without_lifetimes).into_iter().all(|term| {
                let term = term.trim().trim_start_matches('?');
                if term.is_empty() {
                    return true;
                }
                let term = tight_paths(term);
                let last = term.rsplit("::").next().unwrap_or(&term).trim();
                if let Some((name, inner)) = last.split_once('<')
                    && REFLEXIVE.contains(&name.trim())
                    && inner.trim_end_matches('>').trim() == self.name
                {
                    return true;
                }
                if last == "ToOwned" && facts.satisfied.iter().any(|name| name == "Clone") {
                    return true;
                }
                bound_traits(&term)
                    .iter()
                    .all(|name| facts.satisfied.contains(name))
            })
        }

        /// Safe code can make a value of this type out of erased state: it is `Any` or
        /// `'static`, which `downcast_ref` needs.
        fn producible(&self) -> bool {
            self.bounds.contains("'static")
                || split_terms(&strip_lifetimes(&self.bounds))
                    .iter()
                    .any(|term| tight_paths(term).rsplit("::").next().map(str::trim) == Some("Any"))
        }

        fn named_in(&self, fragment: &str) -> bool {
            mentions_word(&tight_paths(fragment), &self.name)
        }
    }

    /// `bounds` split at the `+` signs at its own depth.
    fn split_terms(bounds: &str) -> Vec<&str> {
        let bytes = bounds.as_bytes();
        let mut terms = Vec::new();
        let mut depth = 0i32;
        let mut start = 0;
        for (offset, byte) in bytes.iter().enumerate() {
            match byte {
                b'>' if offset > 0 && bytes[offset - 1] == b'-' => {}
                b'<' | b'(' | b'[' => depth += 1,
                b'>' | b')' | b']' => depth -= 1,
                b'+' if depth <= 0 => {
                    terms.push(bounds.get(start..offset).unwrap_or_default());
                    start = offset + 1;
                }
                _ => {}
            }
        }
        terms.push(bounds.get(start..).unwrap_or_default());
        terms
    }

    /// Every generic subject in scope of one `fn`: its own parameters, the enclosing ones, and
    /// each projection `P::Assoc` of either that `scan` writes, with the bounds `wheres` and the
    /// file's trait declarations place on it.
    fn generic_subjects(
        own: &[GenericParameter],
        enclosing: &[GenericParameter],
        wheres: &str,
        scan: &str,
        associated: &[(String, String)],
    ) -> Vec<GenericSubject> {
        let scan = tight_paths(scan);
        let mut subjects = Vec::new();
        for parameter in own.iter().chain(enclosing) {
            subjects.push(GenericSubject {
                name: parameter.name.clone(),
                bounds: format!(
                    "{} + {}",
                    parameter.bounds,
                    where_bounds_of(wheres, &parameter.name)
                ),
            });
            let prefix = format!("{}::", parameter.name);
            for at in word_positions(&scan, &parameter.name) {
                let Some(rest) = scan.get(at..) else {
                    continue;
                };
                if !rest.starts_with(&prefix) {
                    continue;
                }
                let assoc = word_at(&scan, at + prefix.len());
                if assoc.is_empty() {
                    continue;
                }
                let name = format!("{prefix}{assoc}");
                if subjects
                    .iter()
                    .any(|known: &GenericSubject| known.name == name)
                {
                    continue;
                }
                let mut bounds = where_bounds_of(wheres, &name);
                for (declared, bound) in associated {
                    if *declared == assoc {
                        bounds.push_str(" + ");
                        bounds.push_str(bound);
                    }
                }
                subjects.push(GenericSubject { name, bounds });
            }
        }
        subjects
    }

    /// The written type of every argument but `self`.
    fn argument_types(arguments: &str) -> Vec<String> {
        split_top_level(arguments)
            .into_iter()
            .filter_map(|argument| {
                let (pattern, written) = split_bound(argument)?;
                let pattern = pattern.trim().trim_start_matches("mut ").trim();
                (pattern != "self").then(|| written.trim().to_owned())
            })
            .collect()
    }

    /// The argument type hands the function a value of `name`: exactly `T`, `&T`, `&mut T` or
    /// `Box<T>`, lifetimes aside, or a raw `*const T` / `*mut T`, which only an `unsafe` caller
    /// can make point at a `T` that is not one it already holds. Anything else that merely mentions it — `Option<T>`, `&[T]`,
    /// `PhantomData<T>`, `fn() -> T` — can be called without one.
    fn supplies(written: &str, name: &str) -> bool {
        let flat: String = tight_paths(&strip_lifetimes(written))
            .split_whitespace()
            .collect();
        flat == name
            || flat == format!("&{name}")
            || flat == format!("&mut{name}")
            || flat == format!("Box<{name}>")
            || flat == format!("*const{name}")
            || flat == format!("*mut{name}")
    }

    /// The contents of every `<…>` group in a type: `&RefCell<Option<T>>` gives `Option<T>` and
    /// `T`. A wrapper's own name is not in it, so `&dyn Any` alone gives nothing.
    fn generic_arguments(written: &str) -> Vec<String> {
        let bytes = written.as_bytes();
        let mut groups = Vec::new();
        for (open, byte) in bytes.iter().enumerate() {
            if *byte != b'<' {
                continue;
            }
            let mut depth = 0i32;
            let mut cursor = open;
            while cursor < bytes.len() {
                match bytes[cursor] {
                    b'<' => depth += 1,
                    b'>' if cursor > 0 && bytes[cursor - 1] == b'-' => {}
                    b'>' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
                cursor += 1;
            }
            groups.push(written.get(open + 1..cursor).unwrap_or_default().to_owned());
        }
        groups
    }

    /// The argument is one the function writes back into: `&mut X` or `*mut X`.
    fn is_out_parameter(written: &str) -> bool {
        let flat = strip_lifetimes(written);
        let flat = flat.trim_start();
        let Some(rest) = flat.strip_prefix('&').or_else(|| flat.strip_prefix('*')) else {
            return false;
        };
        let rest = rest.trim_start();
        word_at(rest, 0) == "mut"
    }

    /// The item type of every `Extend<…>` bound written in `text`: a sink that receives one of
    /// each on every call.
    fn extend_items(text: &str) -> Vec<String> {
        let mut items = Vec::new();
        for at in word_positions(text, "Extend") {
            let open = skip_space(text, at + "Extend".len());
            if !text.get(open..).is_some_and(|rest| rest.starts_with('<')) {
                continue;
            }
            let bytes = text.as_bytes();
            let mut depth = 0i32;
            let mut cursor = open;
            while cursor < bytes.len() {
                match bytes[cursor] {
                    b'<' => depth += 1,
                    b'>' if bytes[cursor - 1] == b'-' => {}
                    b'>' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
                cursor += 1;
            }
            items.push(text.get(open + 1..cursor).unwrap_or_default().to_owned());
        }
        items
    }

    /// The `fn` at `at` is declared `unsafe`, so its body may transmute into any type it returns.
    fn is_unsafe_fn(text: &str, at: usize) -> bool {
        let mut cursor = at;
        while let Some((word, start)) = previous_word(text, cursor) {
            match word.as_str() {
                "unsafe" => return true,
                "const" | "async" | "default" | "extern" => cursor = start,
                _ => return false,
            }
        }
        false
    }

    /// Whether a type written like this is one a `MeasuredPathToken` can inhabit without the
    /// signature naming it.
    ///
    /// **This is the whole of `TF-P02-042` and it is one question, not a list of shapes.** The
    /// sweep around it asks "does this type name the token?". A type-erased return does not name
    /// anything: `Box<dyn Any>`, `impl Any`, `Box<dyn Send>`, `Rc<dyn Any + Send + Sync>` all say
    /// only what the concrete type *satisfies*, and every one of them is satisfied by the token.
    /// So the question here is the same one, asked of the bound instead of the name: **can the
    /// token be the value behind this?** It can exactly when every trait in the erased bound is a
    /// trait the token implements — which is [`TokenFacts::satisfied`], read off the token's own
    /// declaration rather than guessed.
    ///
    /// A bound that names a trait the token does not implement is not a door and is not reported:
    /// `&dyn CredentialVerifier` constrains the concrete type to implementors of that trait, and
    /// the token is not one. That carve-out is why this rule costs the tree nothing today.
    fn inhabitable_erasure(written: &str, facts: &TokenFacts) -> bool {
        let tight = tight_paths(written);
        if facts
            .erasures
            .iter()
            .any(|alias| mentions_word(&tight, alias))
        {
            return true;
        }
        for keyword in ["dyn", "impl"] {
            for at in word_positions(written, keyword) {
                let bound = bound_after(written, at + keyword.len());
                let named = bound_traits(&bound);
                if named.iter().all(|name| facts.satisfied.contains(name)) {
                    return true;
                }
            }
        }
        false
    }

    /// The bound list that follows `dyn` or `impl` at `from`, up to the delimiter that ends it.
    ///
    /// Generic arguments, parenthesised `Fn` arguments and the `-> T` of an `Fn` bound are inside
    /// the list; the `>` that closes an enclosing `Box<…>`, and a `,`, `;`, `{` or `=` at the
    /// list's own depth, end it.
    fn bound_after(written: &str, from: usize) -> String {
        let bytes = written.as_bytes();
        let mut cursor = from;
        let mut depth = 0i32;
        while cursor < bytes.len() {
            match bytes[cursor] {
                b'(' | b'[' | b'<' => depth += 1,
                b'>' if cursor > 0 && bytes[cursor - 1] == b'-' => {}
                b')' | b']' | b'>' if depth > 0 => depth -= 1,
                b')' | b']' | b'>' | b',' | b';' | b'{' | b'}' | b'=' if depth <= 0 => break,
                _ => {}
            }
            cursor += 1;
        }
        written.get(from..cursor).unwrap_or_default().to_owned()
    }

    /// The trait names in one bound list, paths collapsed to their last segment and lifetimes
    /// dropped.
    ///
    /// A lifetime is dropped rather than kept because `'static` would otherwise read as a named
    /// trait and make `Box<dyn Any + 'static>` look constrained — which is the same type as
    /// `Box<dyn Any>`.
    fn bound_traits(bound: &str) -> Vec<String> {
        let without_lifetimes = strip_lifetimes(bound);
        let bytes = without_lifetimes.as_bytes();
        let mut named = Vec::new();
        let mut cursor = 0;
        while cursor < bytes.len() {
            if !is_identifier_byte(bytes[cursor]) || bytes[cursor].is_ascii_digit() {
                cursor += 1;
                continue;
            }
            let word = word_at(&without_lifetimes, cursor);
            let after = skip_space(&without_lifetimes, cursor + word.len());
            cursor += word.len();
            // A path prefix is not a trait: `std::any::Any` names `Any`.
            if without_lifetimes
                .get(after..)
                .is_some_and(|rest| rest.starts_with("::") && !rest.starts_with("::<"))
            {
                continue;
            }
            if matches!(
                word.as_str(),
                "dyn" | "impl" | "for" | "where" | "mut" | "as"
            ) {
                continue;
            }
            named.push(word);
        }
        named
    }

    /// `text` with every lifetime blanked, byte offsets unchanged.
    fn strip_lifetimes(text: &str) -> String {
        let bytes = text.as_bytes();
        let mut out = bytes.to_vec();
        let mut cursor = 0;
        while cursor < bytes.len() {
            if bytes[cursor] == b'\''
                && bytes
                    .get(cursor + 1)
                    .is_some_and(|byte| byte.is_ascii_alphabetic() || *byte == b'_')
            {
                out[cursor] = b' ';
                cursor += 1;
                while cursor < bytes.len() && is_identifier_byte(bytes[cursor]) {
                    out[cursor] = b' ';
                    cursor += 1;
                }
                continue;
            }
            cursor += 1;
        }
        String::from_utf8(out).unwrap_or_else(|_| text.to_owned())
    }

    /// Every item in `text` whose type says a `MeasuredPathToken` comes out of it.
    ///
    /// **Rewritten 2026-08-25, `TF-P02-024` round 9, and the rewrite is the finding.** What stood
    /// here searched for the literal substring `-> MeasuredPathToken` and then required the line it
    /// sat on to *begin* with `pub fn ` / `pub const fn ` / `pub async fn ` / `pub unsafe fn `. It
    /// was the guard between a caller and a production measured path, and a formatting choice
    /// walked past it: a return type placed on the next line, a `where` clause, a wrapper such as
    /// `ServingResult<…>` or `Option<…>`, a fully qualified `tenta_telemetry::MeasuredPathToken`, a
    /// type alias, or a method of a `pub trait` (whose line starts with `fn`, not `pub fn`). Each
    /// was reproduced against the old sweep and passed it.
    ///
    /// So this one does not read lines. It strips comments and string literals, resolves one level
    /// of type alias, and then reads items:
    ///
    /// - a `fn` whose **return type** mentions a token type — the parameter list is not a door, and
    ///   a signature spanning any number of lines, with or without a `where` clause, is one item;
    /// - any other `pub` item head — a `const`, a `static`, a struct field, a tuple-struct element —
    ///   that mentions a token type.
    ///
    /// Visibility is read from the declaration rather than from how the line starts: `pub` is a
    /// door, `pub(crate)`, `pub(super)` and `pub(in …)` are not, a bare `fn` is not unless it is a
    /// method of a `pub trait`, in which case it is exactly as reachable as the trait.
    ///
    /// **`impl` blocks, since 2026-08-25, and that omission was the fifth hole.** A method of an
    /// `impl` block has no `pub` of its own, so it read as `Visibility::None` and only a `pub trait`
    /// body rescued it — which an `impl` block is not. Its return type is usually `Self`, so the
    /// match on the type's name missed it too. `impl From<CriticProbe> for MeasuredPathToken`,
    /// written into `tenta-serving` where the orphan rule allows it, was a public door every gate in
    /// this tree passed over. The block's self type and its associated types are now resolved, a
    /// method or associated item of a trait `impl` is as reachable as the trait, and a bare method of
    /// an inherent `impl` stays private.
    ///
    /// ## What it still cannot see, said plainly
    ///
    /// - **A crate outside this workspace.** It reads this workspace's files and nothing else; the
    ///   `MeasuredPath` note says the same thing about the hidden constructor and names which ways
    ///   in are now closed.
    /// - **An item a macro expands to.** The text swept is what is written, not what is compiled.
    /// - **`Self` and `Self::Assoc` outside the `impl` block that binds them.** Free aliases and
    ///   `use … as` renames are learned across the whole tree (to a fixed point), but `Self` is
    ///   resolved only within its own block.
    /// - **A `pub use` re-export**, deliberately: a re-export names something that is already
    ///   public where it is defined, and every public definition in the workspace is swept here, so
    ///   there is nothing a re-export can reach that this has not already refused.
    ///
    /// And, for generic subjects (added with the TF-P02-076 reviews of 2026-10-03):
    ///
    /// - **Generics written by a macro's metavariables** — `impl<$($kind: Copy),*>` — are not read
    ///   as parameters; the item is still swept for what it names.
    /// - **A projection written in qualified form** (`<K as Trait>::Out`) is not a subject; only
    ///   `K::Out` is, and an associated type's declared bound counts only when its trait is in the
    ///   same file.
    /// - **A safe `fn` whose body uses `unsafe` to produce an unbounded generic.** Without `Any`
    ///   or `'static`, safe code cannot make a caller-chosen type out of erased state, so such a
    ///   parameter is a subject only in an `unsafe fn`. Only there does an argument of `T`, `&T`,
    ///   `&mut T`, `Box<T>` or a raw pointer to `T` count as the caller supplying one; in a safe
    ///   `fn` a witness is free (`MeasuredPathToken::diagnostic()`, `ptr::null()`).
    /// - **Side channels no signature shows**: a `JoinHandle` returned from a `pub fn` whose thread
    ///   panics with the token, and `panic_any(token)` / `resume_unwind(payload)` reaching a
    ///   caller's `catch_unwind`. No such use exists outside tests and the `tenta` binary's own
    ///   `resume_unwind`.
    /// - **`std::thread::Result` imported by `use` and written bare as `Result`, or reached
    ///   through a renamed module** (`use std::thread as th; … th::Result<u8>`). The path forms
    ///   `std::thread::Result` and `thread::Result` are erasures, as is any free `type X = …;`
    ///   alias or `use … as` rename of one anywhere in the tree; a bare `Result` and a renamed
    ///   module path are not read as one.
    /// - **A bound on a trait of this workspace with a blanket `impl` for every `Any` type.** Only
    ///   the traits the token is known to satisfy, and the reflexive standard ones, count.
    /// - It over-reaches in one direction on purpose: an `impl<T: Any …>` block's `fn new() ->
    ///   Self` is reported, because `Self` names `T`. No such item exists in the tree today.
    fn token_doors(text: &str, facts: &TokenFacts) -> Vec<TokenDoor> {
        let clean = strip_comments_and_literals(text);
        let mut types = facts.names.clone();
        for known in facts.names.clone() {
            collect_token_aliases(&clean, &known, &mut types);
        }
        let traits = trait_blocks(&clean);
        let associated_bounds = associated_type_bounds(&clean, &traits);
        let impls = impl_blocks(&clean);
        let mentions = |fragment: &str| types.iter().any(|name| mentions_word(fragment, name));

        let mut doors = Vec::new();
        for at in word_positions(&clean, "fn") {
            let Some((signature, returns)) = function_signature(&clean, at) else {
                continue;
            };
            let block = innermost_impl(&impls, at);
            let enclosing_trait = innermost_trait(&traits, at);
            // `signature` stays as written, because it is what the failure message prints and a
            // reader has to find it in the file. The analysis runs on a copy with `Self` resolved.
            let resolved = resolve_self(&signature, block);
            let returns = resolve_self(&returns, block);
            // Everything the signature says before the `->`: the generic parameters with their
            // bounds, and the argument list. `returns` is a suffix of `signature`, so this is the
            // rest of it.
            let before_arrow = resolved
                .get(..resolved.len().saturating_sub(returns.len()))
                .unwrap_or(&resolved);
            let generics = generic_parameters(&clean, at);
            let arguments = generics
                .arguments_from
                .and_then(|from| parenthesised(&clean, from))
                .map(|list| facts.expand(&resolve_self(list, block)))
                .unwrap_or_default();
            let fn_where = resolve_self(&where_clause(&clean, at + signature.len()), block);
            // What the signature says around the function: the generics and `where` clause of the
            // enclosing `impl` or trait, whose parameters the caller chooses just as freely.
            let (enclosing, enclosing_where) = match (block, enclosing_trait) {
                (Some(block), _) => (head_generics(&block.head), head_where(&block.head)),
                (None, Some(declared)) => {
                    (head_generics(&declared.head), head_where(&declared.head))
                }
                (None, None) => (Vec::new(), String::new()),
            };
            // Aliases are expanded where the shape matters — an argument's leading `&mut`, its
            // generic arguments, a `Fn*(…)` list — because an alias hides exactly that shape.
            let context = facts.expand(&format!("{before_arrow} {fn_where} {enclosing_where}"));
            let subjects = generic_subjects(
                &generics.declared,
                &enclosing,
                &format!("{fn_where}, {enclosing_where}"),
                &format!("{returns} {arguments} {before_arrow} {fn_where}"),
                &associated_bounds,
            );
            let unsafe_fn = is_unsafe_fn(&clean, at);
            let argument_types = argument_types(&arguments);
            // **A generic subject the caller fills in and the function produces.** A type the
            // caller names at the call site — a generic parameter of the function, of the
            // enclosing `impl` or trait, or a projection `P::Assoc` of one — is the token whenever
            // the caller says so. Such a subject is a door when all three hold:
            //
            // - every bound on it is one the token satisfies, counting the bounds every type meets
            //   for itself (`T: Into<T>`, `From<T>`, `Borrow<T>`, …) and `ToOwned` when it is
            //   `Clone`;
            // - the function can make one out of nothing the caller handed it: in safe code that
            //   takes `T: Any` or `T: 'static`, which is what `downcast_ref` needs; an `unsafe fn`
            //   needs no bound at all, because it can transmute;
            // - and, **in an `unsafe fn` only**, the caller supplies no value of it: no argument is
            //   exactly `T`, `&T`, `&mut T`, `Box<T>`, `*const T` or `*mut T`. Mentioning it is
            //   not supplying it — `Option<T>` is called with `None`, `&[T]` with `&[]`,
            //   `PhantomData<T>` carries nothing, and a callable that returns `T` may never
            //   return. In a safe `fn` nothing supplies it (third review, 2026-10-03):
            //   `MeasuredPathToken::diagnostic()` is a public `const fn`, so every dependent holds
            //   a token to hand in as a witness, and a safe caller makes `ptr::null::<T>()`
            //   without `unsafe`. The function ignores the witness and hands back the production
            //   token. In an `unsafe fn` the caller's contract is what the exemption rests on:
            //   `tenta_device::plugin::ffi::read_in` reads exactly the `T` its pointer holds.
            //
            // Widened twice on 2026-10-03 by TF-P02-076 reviews: the rule used to fire only on a
            // fn's own parameter written as the whole return type, so `-> Option<&'a T>` over a
            // retained `&dyn Any`, an `impl<T: Any + Copy>` parameter, a `K::Out` projection, an
            // `Option<T>` hint and a callback fed `&T` all walked past it.
            let produced: Vec<&GenericSubject> = subjects
                .iter()
                .filter(|subject| {
                    subject.satisfiable(facts)
                        && (subject.producible() || unsafe_fn)
                        && !(unsafe_fn
                            && argument_types
                                .iter()
                                .any(|written| supplies(written, &subject.name)))
                })
                .collect();
            let names_a_produced =
                |fragment: &str| produced.iter().any(|subject| subject.named_in(fragment));
            // A generic subject also carries the token when the signature around it mentions one
            // (`fn f<T: From<MeasuredPathToken>>() -> T`): the function builds the token into
            // whatever the caller names.
            let names_a_built = |fragment: &str| {
                (mentions(&context) || inhabitable_erasure(&context, facts))
                    && subjects.iter().any(|subject| subject.named_in(fragment))
            };
            let carries = |fragment: &str| {
                mentions(fragment)
                    || inhabitable_erasure(fragment, facts)
                    || names_a_produced(fragment)
            };
            // A token also leaves through a **callable the caller supplies**. `pub fn f(sink: impl
            // FnMut(MeasuredPathToken))` never writes the token in a return position, and the
            // caller receives one on every call. Only the argument list of the callable counts: a
            // callable whose *return* is a token is one the caller has to feed, not one that feeds
            // it. The bound may sit in the `where` clause or on the enclosing `impl`.
            let handed_to_a_callback = callable_arguments(&context)
                .iter()
                .any(|group| carries(group));
            // **And through an out-parameter**, added 2026-10-03 (TF-P02-076 review): a `&mut`
            // argument the function writes into, or an `Extend` sink, hands the caller whatever
            // lands there. `pub fn read_into(out: &mut Option<MeasuredPathToken>)` returns `()`.
            //
            // **Widened by the third review (2026-10-03).** Interior mutability and channels write
            // back through a shared or owned argument just as well — `&RefCell<Option<T>>`,
            // `&Cell<…>`, `&Mutex<…>`, `Sender<…>`, `Option<&mut T>` — so any argument whose
            // generic arguments carry the token, an erasure it inhabits or a produced subject is
            // refused, whatever wraps it. This costs the tree nothing today.
            let written_out = argument_types.iter().any(|written| {
                (is_out_parameter(written) && carries(written))
                    || generic_arguments(written)
                        .iter()
                        .any(|inner| carries(inner))
            }) || extend_items(&context).iter().any(|item| carries(item));
            // **A trait method's arguments are an output to every implementor** (third review,
            // 2026-10-03). Whoever calls `Sink::accept` hands its argument to an implementation
            // a dependent wrote, exactly as a `Fn*` callback does: `fn accept(&mut self, token:
            // MeasuredPathToken)`, `fn visit(&mut self, payload: &dyn Any)` and `fn visit<T: Any +
            // Copy>(&mut self, payload: T)` all deliver the token. Here the caller is the one who
            // picks `T`, so no argument supplies it: every subject the token satisfies and safe
            // code can name by `Any` counts.
            let handed_to_an_implementor = enclosing_trait.is_some()
                && argument_types.iter().any(|written| {
                    mentions(written)
                        || inhabitable_erasure(written, facts)
                        || subjects.iter().any(|subject| {
                            subject.satisfiable(facts)
                                && subject.producible()
                                && subject.named_in(written)
                        })
                });
            let through_a_parameter = names_a_produced(&returns) || names_a_built(&returns);
            if !mentions(&returns)
                && !inhabitable_erasure(&returns, facts)
                && !handed_to_a_callback
                && !written_out
                && !handed_to_an_implementor
                && !through_a_parameter
            {
                continue;
            }
            // Which of the two refusals this is: a door that writes the token's name somewhere, or
            // one that writes it nowhere at all.
            let erased = !mentions(&resolved) && !mentions(&fn_where);
            let public = match visibility_before(&clean, at) {
                Visibility::Public => true,
                Visibility::Restricted => false,
                // A bare `fn` is reachable from another crate in two places: the body of a trait,
                // and the body of an `impl Trait for Type`. In the second the method is as
                // reachable as the trait that declares it, however the `impl` block is written —
                // there is no `pub` to read, and that is what let
                // `impl From<CriticProbe> for MeasuredPathToken` walk past this sweep.
                //
                // **Every trait counts, `pub` or not** (2026-10-03, TF-P02-076 review). A private
                // trait is reachable through a `pub` trait that names it as a supertrait and
                // through a `&dyn` of it returned from a `pub fn`, so neither its default bodies
                // nor its impls are private. Exact, reviewed exceptions are listed by file in the
                // whole-tree sweep, not guessed here.
                Visibility::None => {
                    enclosing_trait.is_some() || block.is_some_and(|block| block.trait_impl)
                }
            };
            doors.push(TokenDoor {
                declaration: collapse(&signature),
                public,
                erased,
            });
        }
        // Associated items of a trait `impl` — `const NAME: T = ..;` and `type Name = T;` — carry no
        // visibility of their own either, and `<Type as Trait>::NAME` reaches them from anywhere the
        // trait and the type are reachable. The `pub` scan below cannot see them, because there is
        // no `pub` to see.
        for block in &impls {
            if !block.trait_impl {
                continue;
            }
            for keyword in ["const", "type"] {
                for at in word_positions(&clean, keyword) {
                    if !block.body.contains(&at) {
                        continue;
                    }
                    if !matches!(visibility_before(&clean, at), Visibility::None) {
                        continue;
                    }
                    // `const fn` is a function and is read above, by its return type.
                    if word_at(&clean, skip_space(&clean, at + keyword.len())) == "fn" {
                        continue;
                    }
                    let head = resolve_self(&item_head(&clean, at), Some(block));
                    let erased = inhabitable_erasure(&head, facts);
                    if mentions(&head) || erased {
                        doors.push(TokenDoor {
                            declaration: collapse(&head),
                            public: true,
                            erased,
                        });
                    }
                }
            }
        }
        for at in word_positions(&clean, "pub") {
            if matches!(visibility_at(&clean, at), Visibility::Restricted) {
                continue;
            }
            let after = skip_space(&clean, at + "pub".len());
            let word = word_at(&clean, after);
            // `fn` items are read above, by their return type: a token *taken* as a parameter is
            // not a door. The rest of the keywords open no item that can carry a value.
            if matches!(
                word.as_str(),
                "fn" | "use" | "mod" | "type" | "trait" | "impl" | "crate" | "extern"
            ) || word == "async"
                || word == "unsafe"
                || (word == "const"
                    && word_at(&clean, skip_space(&clean, after + word.len())) == "fn")
            {
                continue;
            }
            let head = item_head(&clean, after);
            // **A variant of a `pub enum` was the sixth hole, closed 2026-08-25 by `TF-P02-042`.**
            // It carries no `pub` of its own and is exactly as reachable as the enum, so
            // `pub enum Envelope { Carried(MeasuredPathToken) }` opened a door that no scan here
            // read: [`item_head`] stops at the `{`, and there is no inner `pub` for the scan to
            // find. The body is therefore read for an enum. Struct bodies are not, and that is not
            // an oversight: a struct field needs its own `pub` to be reachable, and this same scan
            // finds it when it has one.
            let read = if word == "enum" {
                match item_body(&clean, after) {
                    Some(body) => format!("{head} {}", clean.get(body).unwrap_or_default()),
                    None => head.clone(),
                }
            } else {
                head.clone()
            };
            let erased = inhabitable_erasure(&read, facts);
            if mentions(&read) || erased {
                doors.push(TokenDoor {
                    declaration: collapse(&format!("pub {head}")),
                    public: true,
                    erased,
                });
            }
        }
        doors
    }

    /// The braces of the item whose head begins at `at`, if it has a braced body.
    fn item_body(text: &str, at: usize) -> Option<std::ops::Range<usize>> {
        let bytes = text.as_bytes();
        let mut cursor = at;
        let mut depth = 0i32;
        let open = loop {
            let byte = *bytes.get(cursor)?;
            match byte {
                b'(' | b'[' | b'<' => depth += 1,
                b')' | b']' | b'>' if depth > 0 => depth -= 1,
                b'{' if depth <= 0 => break cursor,
                b';' if depth <= 0 => return None,
                _ => {}
            }
            cursor += 1;
        };
        let mut depth = 0i32;
        let mut cursor = open;
        while cursor < bytes.len() {
            match bytes[cursor] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
            cursor += 1;
        }
        Some(open..cursor.min(bytes.len()))
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Visibility {
        Public,
        Restricted,
        None,
    }

    /// The visibility written immediately before the item that starts at `at`.
    fn visibility_before(text: &str, at: usize) -> Visibility {
        let mut cursor = at;
        // Walk back over the modifiers that may sit between `pub` and `fn`.
        loop {
            let before = previous_word(text, cursor);
            let Some((word, start)) = before else {
                return Visibility::None;
            };
            match word.as_str() {
                "const" | "async" | "unsafe" | "default" | "extern" => cursor = start,
                "pub" => return visibility_at(text, start),
                _ => {
                    // `extern "C"` leaves a string literal, which stripping replaced by spaces.
                    if word.is_empty() {
                        return Visibility::None;
                    }
                    return Visibility::None;
                }
            }
        }
    }

    /// Whether the `pub` at `at` is unrestricted.
    fn visibility_at(text: &str, at: usize) -> Visibility {
        let after = skip_space(text, at + "pub".len());
        if text[after..].starts_with('(') {
            return Visibility::Restricted;
        }
        Visibility::Public
    }

    /// The signature of the `fn` beginning at `at`, and its return type on its own.
    ///
    /// The signature ends at the body's `{`, at the `;` of a declaration, or at a `where` clause,
    /// whichever comes first at depth zero. The return type is what follows `->` inside it.
    fn function_signature(text: &str, at: usize) -> Option<(String, String)> {
        let bytes = text.as_bytes();
        let mut cursor = at;
        let mut depth = 0i32;
        let mut arrow: Option<usize> = None;
        let mut end = None;
        while cursor < bytes.len() {
            let byte = bytes[cursor];
            match byte {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth -= 1,
                b'<' => depth += 1,
                b'>' if cursor > 0 && bytes[cursor - 1] == b'-' => {}
                b'>' => depth -= 1,
                b'{' | b';' if depth <= 0 => {
                    end = Some(cursor);
                    break;
                }
                b'-' if depth <= 0 && bytes.get(cursor + 1) == Some(&b'>') => {
                    if arrow.is_none() {
                        arrow = Some(cursor + 2);
                    }
                    cursor += 1;
                }
                // At a word boundary only: `fn somewhere() -> Box<dyn Any>` used to end its
                // signature inside its own name, at the `where` in `somewhere`, and so had no
                // return type to read (found 2026-10-03 by the `in_where` fixture).
                b'w' if depth <= 0
                    && !(cursor > 0 && is_identifier_byte(bytes[cursor - 1]))
                    && word_at(text, cursor) == "where" =>
                {
                    end = Some(cursor);
                    break;
                }
                _ => {}
            }
            cursor += 1;
        }
        let end = end.unwrap_or(bytes.len());
        let signature = text.get(at..end)?.to_owned();
        let returns = match arrow {
            Some(start) if start <= end => text.get(start..end)?.to_owned(),
            _ => String::new(),
        };
        Some((signature, returns))
    }

    /// The head of a non-`fn` item: everything up to the `;`, `{`, `,` or `)` that closes it.
    fn item_head(text: &str, at: usize) -> String {
        let bytes = text.as_bytes();
        let mut cursor = at;
        let mut depth = 0i32;
        while cursor < bytes.len() {
            match bytes[cursor] {
                b'(' | b'[' | b'<' => depth += 1,
                b')' | b']' | b'>' if depth > 0 => depth -= 1,
                b';' | b'{' | b'}' | b',' | b')' if depth <= 0 => break,
                _ => {}
            }
            cursor += 1;
        }
        text.get(at..cursor).unwrap_or_default().to_owned()
    }

    /// The names of the type aliases in `text` that resolve to `token`.
    fn collect_token_aliases(text: &str, token: &str, into: &mut Vec<String>) {
        for at in word_positions(text, "type") {
            let head = item_head(text, at);
            if !mentions_word(&head, token) {
                continue;
            }
            let Some((left, _)) = head.split_once('=') else {
                continue;
            };
            if let Some(name) = left.split_whitespace().nth(1) {
                let name = name.split(['<', ':']).next().unwrap_or(name).trim();
                if !name.is_empty() {
                    into.push(name.to_owned());
                }
            }
        }
    }

    /// One `impl` block: where its body is, what type it is for, and whether it implements a trait.
    ///
    /// **The sweep did not have this until 2026-08-25 and that was its fifth hole.** A method of an
    /// `impl` block carries no `pub`, so [`visibility_before`] answered `Visibility::None`, and the
    /// only rescue was the body of a `pub trait` — which an `impl` block is not. Worse, such a
    /// method's return type is usually written `Self`, so matching on the name `MeasuredPathToken`
    /// did not fire either. The critic panel wrote `impl From<CriticProbe> for MeasuredPathToken`
    /// into `tenta-serving`, which the orphan rule allows, and every gate stayed green.
    #[derive(Clone, Debug)]
    struct ImplBlock {
        /// The braces of the block, so a `fn` can be told to be inside it.
        body: std::ops::Range<usize>,
        /// The block's head from `impl` to the `{`, for its generic parameters and `where` clause.
        head: String,
        /// What `Self` means inside it, as written.
        self_type: String,
        /// `impl Trait for Type` rather than `impl Type`. A method of the first is reachable
        /// wherever the trait and the type are; a method of the second needs its own `pub`.
        trait_impl: bool,
        /// The trait being implemented, when there is one.
        ///
        /// Read so that [`TokenFacts`] can learn which traits a `MeasuredPathToken` satisfies: an
        /// erased return bounded only by traits the token implements is a type the token inhabits.
        trait_name: Option<String>,
        /// The associated types the block binds, so `Self::Item` resolves the same way `Self` does.
        associated: Vec<(String, String)>,
    }

    /// Every `impl` block in `text`, in source order.
    fn impl_blocks(text: &str) -> Vec<ImplBlock> {
        let bytes = text.as_bytes();
        let mut blocks = Vec::new();
        for at in word_positions(text, "impl") {
            // `impl` also appears in a **type** position — `-> impl Trait`, `argument: impl Trait`
            // — where it opens no block. Told apart by what precedes it rather than by what
            // follows: `fn f() -> impl Any { … }` is followed by a `{` at depth zero just as an
            // `impl` block is, and reading that brace as a block body used to bind `Self` to the
            // opaque type. Corrected 2026-08-25 with `TF-P02-042`, which introduced the first
            // `-> impl …` this sweep had to read.
            if !opens_a_block(text, at) {
                continue;
            }
            let Some((head, open)) = impl_head(text, at) else {
                continue;
            };
            let mut depth = 0i32;
            let mut cursor = open;
            while cursor < bytes.len() {
                match bytes[cursor] {
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
                cursor += 1;
            }
            let body = open..cursor.min(bytes.len());
            let (self_type, trait_impl) = impl_self_type(&head);
            let trait_name = impl_trait_name(&head);
            let associated = associated_types(text, &body);
            blocks.push(ImplBlock {
                body,
                head: head.clone(),
                self_type,
                trait_impl,
                trait_name,
                associated,
            });
        }
        blocks
    }

    /// Whether the `impl` keyword at `at` opens a block rather than standing in a type position.
    ///
    /// A block-opening `impl` is an item, so what precedes it is the end of another item, an
    /// attribute, or nothing. A type-position `impl` is always preceded by the punctuation that
    /// introduces a type.
    fn opens_a_block(text: &str, at: usize) -> bool {
        let before = text
            .get(..at)
            .unwrap_or_default()
            .trim_end_matches(char::is_whitespace);
        !matches!(
            before.chars().next_back(),
            Some('>' | '<' | '(' | ',' | ':' | '+' | '=' | '&' | '|')
        )
    }

    /// The trait named by an `impl … for …` head, if it names one.
    fn impl_trait_name(head: &str) -> Option<String> {
        let after_impl = head.get("impl".len()..)?;
        let rest = skip_generics(after_impl);
        let at = last_top_level_for(rest)?;
        Some(last_segment(rest.get(..at)?))
    }

    /// The head of the `impl` beginning at `at`, and the offset of the `{` that opens its body.
    ///
    /// `None` when the `impl` opens no block: `-> impl Trait` in a return position, or a
    /// declaration ended by `;` before any brace.
    fn impl_head(text: &str, at: usize) -> Option<(String, usize)> {
        let bytes = text.as_bytes();
        let mut cursor = at + "impl".len();
        let mut depth = 0i32;
        while cursor < bytes.len() {
            match bytes[cursor] {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth -= 1,
                b'<' => depth += 1,
                b'>' if cursor > 0 && bytes[cursor - 1] == b'-' => {}
                b'>' => depth -= 1,
                b'{' if depth <= 0 => return Some((text.get(at..cursor)?.to_owned(), cursor)),
                b';' | b'}' if depth <= 0 => return None,
                _ => {}
            }
            cursor += 1;
        }
        None
    }

    /// What `Self` means in an `impl` head, and whether the head names a trait.
    ///
    /// The self type is what follows the last ` for ` at depth zero, or — for an inherent block —
    /// what follows the generic parameter list. A `where` clause is cut off either way.
    fn impl_self_type(head: &str) -> (String, bool) {
        let after_impl = head.get("impl".len()..).unwrap_or_default();
        // Drop the generic parameter list of the `impl` itself, which is not part of the self type.
        let rest = skip_generics(after_impl);
        let mut trait_impl = false;
        let mut subject = rest.to_owned();
        if let Some(at) = last_top_level_for(rest) {
            trait_impl = true;
            subject = rest.get(at + "for".len()..).unwrap_or_default().to_owned();
        }
        if let Some(clause) = word_positions(&subject, "where").first() {
            subject = subject.get(..*clause).unwrap_or_default().to_owned();
        }
        (collapse(&subject), trait_impl)
    }

    /// `text` with a leading `<..>` generic list removed.
    fn skip_generics(text: &str) -> &str {
        let trimmed = text.trim_start();
        if !trimmed.starts_with('<') {
            return trimmed;
        }
        let bytes = trimmed.as_bytes();
        let mut depth = 0i32;
        let mut cursor = 0;
        while cursor < bytes.len() {
            match bytes[cursor] {
                b'<' => depth += 1,
                b'>' => {
                    depth -= 1;
                    if depth == 0 {
                        return trimmed.get(cursor + 1..).unwrap_or_default();
                    }
                }
                _ => {}
            }
            cursor += 1;
        }
        trimmed
    }

    /// The offset of the last `for` keyword of an `impl` head that is not inside brackets.
    ///
    /// The last rather than the first, because a trait's own generic arguments may contain one:
    /// `impl Trait<Box<dyn Fn() -> T>> for Type` is one block whose self type is `Type`.
    fn last_top_level_for(head: &str) -> Option<usize> {
        let candidates = word_positions(head, "for");
        let mut depth = 0i32;
        let mut found = None;
        for (at, byte) in head.bytes().enumerate() {
            if depth <= 0 && candidates.contains(&at) {
                found = Some(at);
            }
            match byte {
                b'(' | b'[' | b'<' => depth += 1,
                b')' | b']' | b'>' => depth -= 1,
                _ => {}
            }
        }
        found
    }

    /// The `type Name = Value;` bindings inside one `impl` body.
    fn associated_types(text: &str, body: &std::ops::Range<usize>) -> Vec<(String, String)> {
        let mut bound = Vec::new();
        for at in word_positions(text, "type") {
            if !body.contains(&at) {
                continue;
            }
            let head = item_head(text, at);
            let Some((left, right)) = head.split_once('=') else {
                continue;
            };
            let Some(name) = left.split_whitespace().nth(1) else {
                continue;
            };
            let name = name.split(['<', ':']).next().unwrap_or(name).trim();
            if !name.is_empty() {
                bound.push((name.to_owned(), collapse(right)));
            }
        }
        bound
    }

    /// The innermost `impl` block containing `at`, if any.
    fn innermost_impl(blocks: &[ImplBlock], at: usize) -> Option<&ImplBlock> {
        blocks
            .iter()
            .filter(|block| block.body.contains(&at))
            .min_by_key(|block| block.body.end - block.body.start)
    }

    /// A type as written, with `Self` and `Self::Assoc` replaced by what the `impl` block binds
    /// them to.
    ///
    /// Without this, `fn from(probe: CriticProbe) -> Self` inside
    /// `impl From<CriticProbe> for MeasuredPathToken` mentions no token type at all.
    fn resolve_self(written: &str, block: Option<&ImplBlock>) -> String {
        let Some(block) = block else {
            return written.to_owned();
        };
        let mut resolved = written.to_owned();
        for (name, value) in &block.associated {
            resolved = resolved.replace(&format!("Self::{name}"), value);
        }
        replace_word(&resolved, "Self", &block.self_type)
    }

    /// `text` with every whole-identifier occurrence of `word` replaced by `with`.
    fn replace_word(text: &str, word: &str, with: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut copied = 0;
        for at in word_positions(text, word) {
            out.push_str(text.get(copied..at).unwrap_or_default());
            out.push_str(with);
            copied = at + word.len();
        }
        out.push_str(text.get(copied..).unwrap_or_default());
        out
    }

    /// One trait declaration: the braces of its body and its head from `trait` to the `{`.
    struct TraitBlock {
        body: std::ops::Range<usize>,
        head: String,
    }

    /// Every trait declared in `text`, whatever its visibility.
    fn trait_blocks(text: &str) -> Vec<TraitBlock> {
        let bytes = text.as_bytes();
        let mut blocks = Vec::new();
        for at in word_positions(text, "trait") {
            let Some(open) = text[at..].find(['{', ';']).map(|offset| at + offset) else {
                continue;
            };
            if bytes[open] == b';' {
                continue;
            }
            let mut depth = 0i32;
            let mut cursor = open;
            while cursor < bytes.len() {
                match bytes[cursor] {
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
                cursor += 1;
            }
            blocks.push(TraitBlock {
                body: open..cursor.min(bytes.len()),
                head: text.get(at..open).unwrap_or_default().to_owned(),
            });
        }
        blocks
    }

    /// The innermost trait body containing `at`.
    fn innermost_trait(blocks: &[TraitBlock], at: usize) -> Option<&TraitBlock> {
        blocks
            .iter()
            .filter(|block| block.body.contains(&at))
            .min_by_key(|block| block.body.end - block.body.start)
    }

    /// The bounds every trait in the file declares on its associated types, by type name:
    /// `type Target: Any;` gives `("Target", "Any")`.
    fn associated_type_bounds(text: &str, traits: &[TraitBlock]) -> Vec<(String, String)> {
        let mut bounds = Vec::new();
        for block in traits {
            for at in word_positions(text, "type") {
                if !block.body.contains(&at) {
                    continue;
                }
                let head = item_head(text, skip_space(text, at + "type".len()));
                let head = head.split('=').next().unwrap_or_default();
                let Some((name, bound)) = split_bound(head) else {
                    continue;
                };
                let name = word_at(name.trim(), 0);
                if !name.is_empty() {
                    bounds.push((name, bound.to_owned()));
                }
            }
        }
        bounds
    }

    /// Comments and the contents of string and character literals, replaced by spaces.
    ///
    /// Spaces rather than removal, so every byte offset still points where it did: a declaration
    /// reported by this sweep has to be findable in the file a reader opens.
    fn strip_comments_and_literals(text: &str) -> String {
        let bytes = text.as_bytes();
        let mut out = vec![b' '; bytes.len()];
        let mut cursor = 0;
        while cursor < bytes.len() {
            let rest = &bytes[cursor..];
            if rest.starts_with(b"//") {
                while cursor < bytes.len() && bytes[cursor] != b'\n' {
                    cursor += 1;
                }
                continue;
            }
            if rest.starts_with(b"/*") {
                let mut depth = 1;
                cursor += 2;
                while cursor < bytes.len() && depth > 0 {
                    if bytes[cursor..].starts_with(b"/*") {
                        depth += 1;
                        cursor += 2;
                    } else if bytes[cursor..].starts_with(b"*/") {
                        depth -= 1;
                        cursor += 2;
                    } else {
                        cursor += 1;
                    }
                }
                continue;
            }
            // A raw string: `r`, any number of `#`, then a quote. Ends at the quote and the same
            // number of `#`.
            if bytes[cursor] == b'r' {
                let mut hashes = 0;
                let mut probe = cursor + 1;
                while bytes.get(probe) == Some(&b'#') {
                    hashes += 1;
                    probe += 1;
                }
                if bytes.get(probe) == Some(&b'"') {
                    let mut terminator = String::from('"');
                    terminator.push_str(&"#".repeat(hashes));
                    cursor = probe + 1;
                    while cursor < bytes.len()
                        && !bytes[cursor..].starts_with(terminator.as_bytes())
                    {
                        cursor += 1;
                    }
                    cursor = (cursor + terminator.len()).min(bytes.len());
                    continue;
                }
            }
            if bytes[cursor] == b'"' {
                cursor += 1;
                while cursor < bytes.len() {
                    if bytes[cursor] == b'\\' {
                        cursor += 2;
                        continue;
                    }
                    if bytes[cursor] == b'"' {
                        cursor += 1;
                        break;
                    }
                    cursor += 1;
                }
                continue;
            }
            // A character literal, told from a lifetime by what follows the quote.
            if bytes[cursor] == b'\'' {
                let escaped = bytes.get(cursor + 1) == Some(&b'\\');
                let plain = bytes.get(cursor + 2) == Some(&b'\'');
                if escaped || plain {
                    cursor += 1;
                    while cursor < bytes.len() {
                        if bytes[cursor] == b'\\' {
                            cursor += 2;
                            continue;
                        }
                        if bytes[cursor] == b'\'' {
                            cursor += 1;
                            break;
                        }
                        cursor += 1;
                    }
                    continue;
                }
            }
            out[cursor] = bytes[cursor];
            cursor += 1;
        }
        String::from_utf8(out).unwrap_or_default()
    }

    /// Whether `text` names `word` as a whole identifier rather than as part of a longer one.
    fn mentions_word(text: &str, word: &str) -> bool {
        !word_positions(text, word).is_empty()
    }

    /// Every offset at which `word` appears in `text` as a whole identifier.
    fn word_positions(text: &str, word: &str) -> Vec<usize> {
        let bytes = text.as_bytes();
        let mut found = Vec::new();
        let mut searched = 0;
        while let Some(offset) = text[searched..].find(word) {
            let at = searched + offset;
            searched = at + word.len();
            let before_ok = at == 0 || !is_identifier_byte(bytes[at - 1]);
            let after = at + word.len();
            let after_ok = after >= bytes.len() || !is_identifier_byte(bytes[after]);
            if before_ok && after_ok {
                found.push(at);
            }
        }
        found
    }

    const fn is_identifier_byte(byte: u8) -> bool {
        byte.is_ascii_alphanumeric() || byte == b'_'
    }

    fn skip_space(text: &str, from: usize) -> usize {
        let bytes = text.as_bytes();
        let mut cursor = from;
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        cursor
    }

    /// The identifier beginning at `at`, or an empty string.
    fn word_at(text: &str, at: usize) -> String {
        let bytes = text.as_bytes();
        let mut end = at;
        while end < bytes.len() && is_identifier_byte(bytes[end]) {
            end += 1;
        }
        text.get(at..end).unwrap_or_default().to_owned()
    }

    /// The identifier before `at`, with where it starts.
    fn previous_word(text: &str, at: usize) -> Option<(String, usize)> {
        let bytes = text.as_bytes();
        let mut end = at;
        while end > 0 && bytes[end - 1].is_ascii_whitespace() {
            end -= 1;
        }
        let mut start = end;
        while start > 0 && is_identifier_byte(bytes[start - 1]) {
            start -= 1;
        }
        if start == end {
            return None;
        }
        Some((text.get(start..end)?.to_owned(), start))
    }

    fn collapse(text: &str) -> String {
        text.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// Every `.rs` file under the workspace that is source rather than build output.
    ///
    /// **`skipped` is why this takes three arguments and not two, added 2026-08-25.** The walk used
    /// to answer `return` on a directory it could not read and the callers used to answer `continue`
    /// on a file that is not UTF-8, so a whole subtree could vanish from the sweep and leave nothing
    /// behind but a file count the guard `sources.len() > 100` would not notice. Every skip is now
    /// recorded and the sweep fails on a non-empty ledger: a sweep that quietly reads less than the
    /// tree is a sweep whose green means nothing.
    fn collect_rust_sources(
        directory: &std::path::Path,
        into: &mut Vec<std::path::PathBuf>,
        skipped: &mut Vec<String>,
    ) {
        let Ok(entries) = std::fs::read_dir(directory) else {
            skipped.push(format!("unreadable directory: {}", directory.display()));
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("");
            if path.is_dir() {
                if name == "target" || name == ".git" {
                    continue;
                }
                collect_rust_sources(&path, into, skipped);
                continue;
            }
            if name.ends_with(".rs") {
                into.push(path);
            }
        }
    }

    /// The diagnostic half of the token is public, and the two halves are different paths.
    #[test]
    fn the_diagnostic_token_is_anyones_and_the_production_one_is_not() {
        assert_eq!(
            MeasuredPathToken::diagnostic().path(),
            MeasuredPath::DiagnosticHarness
        );
        // Minted here, inside the defining crate, only to show the token carries what it claims.
        // No crate but `tenta-serving` can reach this constructor through the macro, and the two
        // `compile_fail` doctests on the macro are where that is proven.
        let production = MeasuredPathToken::__production_for_crate(MEASURED_PATH_ENTRY_CRATE);
        assert_eq!(production.path(), MeasuredPath::ProductionServing);
        assert_ne!(production, MeasuredPathToken::diagnostic());
        assert_eq!(MEASURED_PATH_ENTRY_CRATE, "tenta_serving");
    }
}
