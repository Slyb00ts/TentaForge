// =============================================================================
// File: harness.rs
// Description: The only way a number enters this crate: a declared warm-up, then exactly the
//              protocol's counted trials, every one of which is kept.
// Example: harness.collect(path, metric, |role| workload.run(role))?
// =============================================================================

//! `ADR-0003` says four things about collection and each is structural here rather than
//! documented.
//!
//! **The warm-up is declared in advance.** [`AutotuneHarness::declaring`] takes it and refuses one
//! below the protocol's minimum, so a run under a warm-up nobody declared never starts. The warm-up
//! runs' outcomes are read into a `let _`, never compared, never stored, and there is no field for
//! them anywhere — `tenta-telemetry`'s [`DeclaredWarmup`] has none either.
//!
//! **Exactly the protocol's counted trials are run, and every one is kept.** The loop bound is
//! `protocol.counted_trials()`, the vector is handed whole to `TrialSet::counted_agreeing`, and
//! `attempted` is the same number. There is no parameter for "run more and keep the best", no
//! threshold, and nothing in this file compares one trial's duration with another's.
//!
//! **Every trial must answer the same.** `ADR-0003` §Collection: *"Every trial must answer the same
//! way — the same selected token and the same sequence. A cell in which two trials answer
//! differently is not counted: the run ends in an error, not an average over two different
//! answers."* That clause cannot be checked from a mean, a deviation or an interval, so it
//! is checked where the answers still exist: the workload returns a [`TrialOutcome`] carrying the
//! digest of what the run answered, and the whole list goes to `TrialSet::counted_agreeing`, which
//! ends the collection in an error when two of them differ. It is not possible to collect here and
//! leave the agreement unrecorded — there is no other constructor call in this file — which is why
//! [`crate::AutotuneEntry::admit`] can refuse `AnswerAgreement::NotRecorded` without making its own
//! rule unsatisfiable.
//!
//! For autotuning, "the answer" is what the candidate computed, not what a server replied: two
//! tilings of one kernel are ranked here, and the faster of two tilings that compute different
//! numbers is the wrong one. This is the clause that stops the fastest *wrong* variant winning.
//!
//! **Nothing is discarded after the fact.** The workload's answer is `Result<TrialOutcome, _>`: a
//! trial can *fail*, which ends the collection with
//! [`crate::error::AutotuneRefusal::TrialFailed`] naming its index, and that is not the same thing
//! as a trial being dropped because of what it said. A disagreement likewise *ends* the collection
//! rather than dropping the odd run out of it. A structural test reads this file and fails on any
//! of `filter`, `retain`, `sort`, `max`, `min`, `partial_cmp` or a comparison operator applied to
//! a trial.

use crate::error::{AutotuneRefusal, AutotuneResult};
use std::fmt;
use tenta_core_types::ContentHash;
use tenta_telemetry::{
    DeclaredWarmup, MeasuredPathToken, MeasurementProtocol, MetricKind, TrialSet,
};

/// Whether a run counts.
///
/// Handed to the workload so it can, for instance, skip an expensive assertion on the warm-up. It
/// is *declared in advance* — the harness decides the roles before the first run, from the profile
/// and the declared warm-up, and never from a result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum TrialRole {
    /// A run whose value is thrown away before the clock starts.
    Warmup,
    /// A counted run. Its value enters the statistic.
    Counted,
}

impl TrialRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Warmup => "warmup",
            Self::Counted => "counted",
        }
    }
}

impl fmt::Display for TrialRole {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What one run produced: the number the clock read, and the digest of what it answered.
///
/// Both, always. A constructor taking only the number would be the shape in which the answer
/// agreement clause goes unrecorded, and `ADR-0003` treats an unrecorded agreement as a failure
/// rather than as a pass.
///
/// The answer is a digest rather than the produced values: it is fixed-width and
/// domain-separated, so a record cannot end up carrying tenant data, and `tenta-telemetry`
/// compares two digests by domain as well as by bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct TrialOutcome {
    value: f64,
    answer: ContentHash,
}

impl TrialOutcome {
    #[must_use]
    pub const fn new(value: f64, answer: ContentHash) -> Self {
        Self { value, answer }
    }

    #[must_use]
    pub const fn value(&self) -> f64 {
        self.value
    }

    #[must_use]
    pub const fn answer(&self) -> &ContentHash {
        &self.answer
    }
}

/// The collection half of the protocol.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutotuneHarness {
    protocol: MeasurementProtocol,
    warmup: DeclaredWarmup,
}

impl AutotuneHarness {
    /// Builds a harness under `ADR-0003`'s profile, refusing a warm-up below its minimum.
    ///
    /// There is no constructor taking another profile. `tenta-telemetry` exposes exactly one
    /// instance and keeps its fields private, so a looser protocol is not a configuration option
    /// here either.
    pub fn declaring(warmup: DeclaredWarmup) -> AutotuneResult<Self> {
        let protocol = MeasurementProtocol::PARITY_GATE_SHORT;
        let declared = warmup.get();
        let required = protocol.minimum_declared_warmup();
        if declared < required {
            return Err(AutotuneRefusal::WarmupBelowProtocol { required, declared });
        }
        Ok(Self { protocol, warmup })
    }

    #[must_use]
    pub const fn protocol(&self) -> MeasurementProtocol {
        self.protocol
    }

    #[must_use]
    pub const fn declared_warmup(&self) -> DeclaredWarmup {
        self.warmup
    }

    /// Runs the warm-up and then the counted trials, and hands every counted outcome to the set.
    ///
    /// The workload is a closure taking the role, so it cannot be told the trial index — an index
    /// is the thing a workload would need to behave differently on the run that turned out badly.
    ///
    /// Each counted run returns its duration **and** the digest of what it answered; the set is
    /// built with `TrialSet::counted_agreeing`, so a run in which two trials answered differently
    /// ends in an error here rather than in a mean over two different answers.
    pub fn collect<Workload>(
        &self,
        path: MeasuredPathToken,
        metric: MetricKind,
        mut workload: Workload,
    ) -> AutotuneResult<TrialSet>
    where
        Workload: FnMut(TrialRole) -> AutotuneResult<TrialOutcome>,
    {
        for _ in 0..self.warmup.get() {
            // Read and dropped. Not stored, not compared, not returned: a warm-up whose numbers
            // were kept could be consulted after the fact, and a warm-up chosen after the fact is
            // not a warm-up. Its answer goes with it — an answer kept from a run whose number was
            // thrown away would be an agreement nobody measured.
            let _ = workload(TrialRole::Warmup)?;
        }
        let counted = self.protocol.counted_trials();
        let mut values = Vec::with_capacity(counted as usize);
        let mut answers = Vec::with_capacity(counted as usize);
        for index in 0..counted {
            let outcome = workload(TrialRole::Counted)
                .map_err(|_| AutotuneRefusal::TrialFailed { at: index })?;
            values.push(outcome.value());
            answers.push(outcome.answer().clone());
        }
        // `attempted` is the same number the loop ran. Passing anything larger would be a
        // confession of a discard, and there is nothing here that could produce one.
        Ok(TrialSet::counted_agreeing(
            path, metric, counted, values, &answers,
        )?)
    }
}
