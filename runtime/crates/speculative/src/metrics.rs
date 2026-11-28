// =============================================================================
// File: metrics.rs
// Description: The five quantities chapter 25 hands the scheduler, under the metric names the
//              telemetry inventory already has, plus the ADR-0003 reduction of an acceptance rate.
// Example: let readings = metrics.readings();
// =============================================================================

//! Chapter 25: *"The scheduler measures the draft cost, acceptance, the verify cost, memory
//! pressure and device sharing."* Three of those five already have entries in
//! [`tenta_telemetry::MetricKind`], so this module produces values under **those** names rather
//! than inventing a second set: `speculation-acceptance-rate`, `speculation-draft-cost` and
//! `speculation-verify-cost`. Memory pressure is reported as `memory-per-request` and device
//! sharing as `contention-domain-contention`, which is what a draft competing with the target for
//! one device is.
//!
//! ## What "acceptance" means here (`ADR-0006`)
//!
//! `ADR-0006` settles that `Lossless` in this engine is realisation equality with the
//! non-speculative path, not rejection sampling, and it names the consequence for this module: the
//! number carried under `MetricKind::SpeculationAcceptanceRate` is a **realisation-agreement
//! rate**, not a rejection-sampling acceptance rate. The arithmetic below was already that
//! quantity and is unchanged; what was wrong was the story told about it. The two quantities are
//! different — rejection sampling accepts an offset with probability `min(1, p/q)`, this rule with
//! the probability that the draft named the target's one seeded draw — so a scheduler tuned
//! against one is not tuned against the other. The enum spelling itself lives in
//! `tenta-telemetry`'s inventory and is that crate's to change; see this card's report.
//!
//! ## The statistic
//!
//! An acceptance rate is a number, so `ADR-0003` applies: ten counted trials, a declared warm-up
//! that is not one of them, arithmetic mean, sample deviation over `n - 1`, a 95% Student interval
//! and `CV <= 3%`, with nothing discarded after the fact. [`AcceptanceStatistic`] is that reduction
//! and it is taken over [`tenta_telemetry::MeanStatistics`], which is where the protocol lives.
//! The path is [`MeasuredPathToken::diagnostic`]: this crate's acceptance rate comes from a
//! session in a test process, not from the serving path, and calling it a production number would
//! be the lie the protocol exists to stop.

use crate::error::SpeculationResult;
use crate::provider::SpeculatorCapabilities;
use tenta_telemetry::metrics::MetricKind;
use tenta_telemetry::record::MeasuredPathToken;
use tenta_telemetry::{DeclaredWarmup, MeanStatistics, TrialSet};

/// What speculation cost and what it bought, accumulated over cycles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeculationMetrics {
    cycles: u64,
    proposed: u64,
    accepted: u64,
    corrections: u64,
    draft_cost_nanos: u64,
    verify_cost_nanos: u64,
    memory_bytes: u64,
    providers: u32,
    providers_sharing_target_device: u32,
}

impl SpeculationMetrics {
    /// Records what the providers declare. Memory pressure and device sharing come from here
    /// rather than from a measurement, because they are what the scheduler needs *before* it
    /// decides whether to speculate.
    pub fn declare_providers(&mut self, capabilities: &[SpeculatorCapabilities]) {
        self.providers = u32::try_from(capabilities.len()).unwrap_or(u32::MAX);
        self.providers_sharing_target_device = u32::try_from(
            capabilities
                .iter()
                .filter(|entry| entry.shares_target_device())
                .count(),
        )
        .unwrap_or(u32::MAX);
        self.memory_bytes = capabilities
            .iter()
            .map(SpeculatorCapabilities::memory_bytes)
            .fold(0_u64, u64::saturating_add);
    }

    /// Records one propose/verify cycle.
    pub fn record_cycle(
        &mut self,
        proposed: usize,
        accepted: usize,
        corrections: usize,
        draft_cost_nanos: u64,
        verify_cost_nanos: u64,
    ) {
        self.cycles = self.cycles.saturating_add(1);
        self.proposed = self.proposed.saturating_add(proposed as u64);
        self.accepted = self.accepted.saturating_add(accepted as u64);
        self.corrections = self.corrections.saturating_add(corrections as u64);
        self.draft_cost_nanos = self.draft_cost_nanos.saturating_add(draft_cost_nanos);
        self.verify_cost_nanos = self.verify_cost_nanos.saturating_add(verify_cost_nanos);
    }

    #[must_use]
    pub const fn cycles(&self) -> u64 {
        self.cycles
    }

    #[must_use]
    pub const fn proposed(&self) -> u64 {
        self.proposed
    }

    #[must_use]
    pub const fn accepted(&self) -> u64 {
        self.accepted
    }

    /// How many tokens came from the target's own selection after a rejection or after a fully
    /// accepted proposal. Not part of the acceptance rate.
    #[must_use]
    pub const fn corrections(&self) -> u64 {
        self.corrections
    }

    /// The **realisation-agreement rate**: accepted proposal tokens over proposed tokens. Zero
    /// proposals is a rate of zero, which is the truth about a speculator that offered nothing.
    ///
    /// Under [`crate::mode::VerificationMode::Lossless`] a token is accepted if and only if it is
    /// the token the target's own selection drew at that position, so this fraction is the share of
    /// the drafted block that named the target's realisation. It is **not** the acceptance rate of
    /// rejection sampling (`min(1, p/q)`), which is a different quantity for the same draft and the
    /// same target; `ADR-0006` records the distinction and
    /// `the_acceptance_rate_counts_realisation_agreement_not_rejection_sampling` measures the
    /// identity against an independent recomputation of the target's own answer.
    ///
    /// Offsets past the first disagreement are counted as not accepted. They were never examined —
    /// verification stops there and the logits of the offsets behind it are conditioned on a prefix
    /// that was not committed — so there is no realisation for them to agree with, and the fraction
    /// is deliberately *of the block offered*, not *of the offsets tested*.
    ///
    /// Under a lossy profile the numerator also contains tokens admitted by the profile rather than
    /// by agreement; [`crate::verify::AcceptedToken::is_lossy`] is what tells them apart, and a
    /// reading taken in a lossy mode is not a realisation-agreement rate.
    #[must_use]
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed == 0 {
            return 0.0;
        }
        self.accepted as f64 / self.proposed as f64
    }

    #[must_use]
    pub const fn draft_cost_nanos(&self) -> u64 {
        self.draft_cost_nanos
    }

    #[must_use]
    pub const fn verify_cost_nanos(&self) -> u64 {
        self.verify_cost_nanos
    }

    #[must_use]
    pub const fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// The fraction of providers that run on the device the target runs on.
    #[must_use]
    pub fn device_sharing(&self) -> f64 {
        if self.providers == 0 {
            return 0.0;
        }
        f64::from(self.providers_sharing_target_device) / f64::from(self.providers)
    }

    /// The five quantities, each under the inventory name it already has.
    #[must_use]
    pub fn readings(&self) -> Vec<(MetricKind, f64)> {
        vec![
            (
                MetricKind::SpeculationAcceptanceRate,
                self.acceptance_rate(),
            ),
            (
                MetricKind::SpeculationDraftCost,
                self.draft_cost_nanos as f64,
            ),
            (
                MetricKind::SpeculationVerifyCost,
                self.verify_cost_nanos as f64,
            ),
            (MetricKind::MemoryPerRequest, self.memory_bytes as f64),
            (
                MetricKind::ContentionDomainContention,
                self.device_sharing(),
            ),
        ]
    }
}

/// An acceptance rate reduced the way `ADR-0003` requires.
#[derive(Clone, Debug, PartialEq)]
pub struct AcceptanceStatistic {
    warmup: DeclaredWarmup,
    statistics: MeanStatistics,
}

impl AcceptanceStatistic {
    /// Reduces counted trials, with the warm-up declared and excluded before any of them ran.
    ///
    /// `rates` are the counted trials only. The warm-up is declared separately and is not in the
    /// list, which is the one exclusion `ADR-0003` permits: known in advance and independent of the
    /// result.
    pub fn over(warmup: DeclaredWarmup, rates: Vec<f64>) -> SpeculationResult<Self> {
        let attempted = u32::try_from(rates.len()).unwrap_or(u32::MAX);
        let trials = TrialSet::counted(
            MeasuredPathToken::diagnostic(),
            MetricKind::SpeculationAcceptanceRate,
            attempted,
            rates,
        )?;
        Ok(Self {
            warmup,
            statistics: MeanStatistics::over(&trials)?,
        })
    }

    #[must_use]
    pub const fn declared_warmup(&self) -> DeclaredWarmup {
        self.warmup
    }

    #[must_use]
    pub const fn statistics(&self) -> &MeanStatistics {
        &self.statistics
    }

    /// Whether the reduction meets `ADR-0003`: at least ten counted trials, nothing discarded after
    /// the fact, and a coefficient of variation no larger than three per cent.
    #[must_use]
    pub fn meets_adr_0003(&self) -> bool {
        let provenance = self.statistics.provenance();
        provenance.counted() >= 10
            && provenance.discarded_after_the_fact() == 0
            && self.statistics.coefficient_of_variation() <= 0.03
    }
}
