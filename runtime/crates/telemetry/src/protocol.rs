// =============================================================================
// File: protocol.rs
// Description: The single source of the measurement protocol's numbers: counted trials, declared
//              warm-up, the Student table the interval is read from, and the bound on variation.
// Example: let profile = MeasurementProtocol::PARITY_GATE_SHORT;
// =============================================================================

use crate::environment::EnvironmentField;

/// Two-sided Student `t` at 95% for one through thirty degrees of freedom.
///
/// This table is the only place the value lives. `MeasurementProtocol` reads its own `t` out of it
/// by its own trial count, so the profile and the interval cannot disagree: there is no second
/// literal to keep in step.
const STUDENT_95_TWO_SIDED: [f64; 30] = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
    2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
    2.052, 2.048, 2.045, 2.042,
];

/// The two-sided 95% Student value for `degrees_of_freedom`.
///
/// Zero degrees of freedom has no value and returns `None`: one trial has no interval, and
/// answering with a number there would be inventing one. Beyond thirty degrees of freedom the
/// table's last entry is used, which is wider than the true value — an interval is allowed to be
/// reported wider than it is, never narrower.
#[must_use]
pub fn student_95_two_sided(degrees_of_freedom: u32) -> Option<f64> {
    if degrees_of_freedom == 0 {
        return None;
    }
    let index = usize::try_from(degrees_of_freedom.saturating_sub(1)).ok()?;
    match STUDENT_95_TWO_SIDED.get(index) {
        Some(value) => Some(*value),
        None => STUDENT_95_TWO_SIDED.last().copied(),
    }
}

/// A measurement profile: how many trials are counted, how much warm-up is declared, and how much
/// variation a cell may carry before it stops being a result.
///
/// The fields are private and the crate exposes exactly one instance. A looser profile is not a
/// configuration option, because a threshold that can be relaxed at the call site is not a
/// threshold — it is a default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasurementProtocol {
    profile: &'static str,
    counted_trials: u32,
    minimum_declared_warmup: u32,
    continuation_tokens: u32,
    maximum_variation: f64,
    gate_matrix_contexts: &'static [u32],
    required_environment_fields: &'static [EnvironmentField],
}

impl MeasurementProtocol {
    /// The short protocol (`tentaforge-parity-gate-v1` as accepted in `ADR-0003`): one declared warm-up pass and no required
    /// environment readings. The diagnostic tools and this crate's tests use it; a P02 gate cell may not.
    pub const PARITY_GATE_SHORT: Self = Self {
        profile: "tentaforge-parity-gate-v1",
        counted_trials: 10,
        minimum_declared_warmup: 1,
        // The `256` of `tg256`. `ADR-0003` defines one trial as a full prefill at the context
        // length followed by a continuation of this many tokens, and the amendment of 2026-08-24
        // moved no part of that definition — so `v2` inherits it unchanged.
        continuation_tokens: 256,
        maximum_variation: 0.03,
        gate_matrix_contexts: &[512, 4096, 16384],
        // `v1` requires none of the five optional environment fields, which is a statement about
        // `v1` and not a placeholder: `ADR-0003` as accepted asked for them to be recorded and did
        // not make any of them a condition of admitting a cell. The amendment of 2026-08-24 makes
        // hotspot temperature and power conditions of a **`v2`** cell, and `TF-P02-038` declares
        // them here rather than in `EnvironmentRecord::new`, so a diagnostic run on a sensorless
        // machine keeps compiling and keeps being honest.
        required_environment_fields: &[],
    };

    /// The warm-up and sensor protocol (`tentaforge-parity-gate-v2`), the profile `ADR-0003` carries since its amendment of
    /// 2026-08-24 and the only one a P02 gate cell may be admitted under.
    ///
    /// Three things separate it from `v1`, and each is a measured number rather than a preference:
    ///
    /// - **`minimum_declared_warmup: 20`.** `tg256` is within `0.2%` of its floor around pass 20 on
    ///   a fifty-pass sweep (`evidence/TF-P02-029/`). One declared pass is far before the plateau,
    ///   and the board does not ramp up — it walks down, `3345 → 3188 MHz`, as the hotspot climbs
    ///   from `63` to `100 °C` under a power cap it reaches in sixteen seconds. The warm-up stays
    ///   declared in advance and independent of its outcome; only its size moved.
    /// - **The thermal pair and the power pair are required.** A cell that cannot say what the
    ///   board's hotspot and draw were at each end of it cannot be told apart afterwards from a
    ///   cell whose difference was thermal, and the thermal range (`3.6%`) is wider than every
    ///   threshold the gate decides on.
    /// - **A different identifier.** A `v1` matrix and a `v2` matrix are not comparable, and
    ///   [`crate::record::CellRatio`] refuses two sides admitted under different profiles.
    ///
    /// Every other number is `v1`'s, unchanged and deliberately so: the amendment moved no
    /// threshold. Ten counted trials, `CV <= 3%`, and the matrix contexts `512 / 4096 / 16384`.
    pub const PARITY_GATE_WARM_SENSORS: Self = Self {
        profile: "tentaforge-parity-gate-v2",
        minimum_declared_warmup: 20,
        required_environment_fields: &[
            EnvironmentField::TemperatureCelsiusAtStart,
            EnvironmentField::TemperatureCelsiusAtEnd,
            EnvironmentField::PowerAtStart,
            EnvironmentField::PowerAtEnd,
        ],
        ..Self::PARITY_GATE_SHORT
    };

    /// A second profile identical to `PARITY_GATE_SHORT` in every number and different in name,
    /// used by this crate's tests to exercise the comparability refusal between two instruments
    /// that agree on every threshold. `PARITY_GATE_WARM_SENSORS` differs from `v1` in its warm-up as well,
    /// so it cannot stand in for this: a refusal that could be the warm-up clause proves nothing
    /// about the profile clause.
    #[cfg(test)]
    pub(crate) const TEST_ALTERNATE_PROFILE: Self = Self {
        profile: "tentaforge-test-alternate-profile",
        ..Self::PARITY_GATE_SHORT
    };

    /// A profile that requires one environment field and moves no other number.
    ///
    /// Kept after `PARITY_GATE_WARM_SENSORS` shipped, on purpose: `v2` requires four fields **and** twenty
    /// declared warm-up passes, and `GateResult::admit` reads the warm-up clause before the
    /// environment clause — so a refusal from `v2` could be either, and a test that asserted the
    /// field clause through `v2` would pass while the field clause was broken.
    ///
    /// **Stricter than `PARITY_GATE_SHORT`, never looser.** A looser profile is not a configuration
    /// option; a stricter one used only to prove a refusal path runs is a test fixture.
    #[cfg(test)]
    pub(crate) const TEST_REQUIRES_TEMPERATURE: Self = Self {
        profile: "tentaforge-test-requires-temperature",
        required_environment_fields: &[EnvironmentField::TemperatureCelsiusAtStart],
        ..Self::PARITY_GATE_SHORT
    };

    #[must_use]
    pub const fn profile(&self) -> &'static str {
        self.profile
    }

    /// How many trials are counted. Not "at least this many were run" — this many entered the
    /// statistic, because nothing is discarded after the fact.
    #[must_use]
    pub const fn counted_trials(&self) -> u32 {
        self.counted_trials
    }

    /// How many trials are declared as warm-up in advance, independently of their outcome.
    #[must_use]
    pub const fn minimum_declared_warmup(&self) -> u32 {
        self.minimum_declared_warmup
    }

    /// How many tokens the continuation of one trial produces.
    ///
    /// `ADR-0003` defines one trial as one full pass of the serving path: the prefill of a prompt
    /// at the context length, then a continuation of this many tokens through the cache that
    /// prefill left. The gate's primary metric is named after the number — `tg256` — so a command
    /// holding its own literal could take a cell of a shorter continuation and label it with the
    /// longer one's name. It is a number of the protocol and it is written here, once, for the
    /// same reason [`Self::counted_trials`] and [`Self::minimum_declared_warmup`] are.
    #[must_use]
    pub const fn continuation_tokens(&self) -> u32 {
        self.continuation_tokens
    }

    /// The bound on `sd / mean` above which a cell is not a result and has to be taken again.
    #[must_use]
    pub const fn maximum_variation(&self) -> f64 {
        self.maximum_variation
    }

    /// The context lengths that make up the gate matrix.
    ///
    /// `ADR-0003` is explicit that a context outside this list is an observation and does **not**
    /// enter the per-model geometric mean or the `0.98x` rule. Written here, once, so that the
    /// admission of a cell can refuse it instead of a report remembering to leave it out.
    #[must_use]
    pub const fn gate_matrix_contexts(&self) -> &'static [u32] {
        self.gate_matrix_contexts
    }

    /// Whether a context length is a cell of the gate matrix.
    #[must_use]
    pub fn is_gate_matrix_context(&self, context: u32) -> bool {
        self.gate_matrix_contexts.contains(&context)
    }

    /// The environment fields a cell must carry to be admitted under this profile.
    ///
    /// Gate-only by construction: the list is read by `GateResult::admit` and by nothing else, so
    /// requiring a sensor here never makes a diagnostic observation unrepresentable.
    #[must_use]
    pub const fn required_environment_fields(&self) -> &'static [EnvironmentField] {
        self.required_environment_fields
    }

    /// The Student value this profile's interval is read with, derived from its own trial count.
    #[must_use]
    pub fn student_t(&self) -> Option<f64> {
        student_95_two_sided(self.counted_trials.saturating_sub(1))
    }
}
