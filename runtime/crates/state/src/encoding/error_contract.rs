// =============================================================================
// File: error_contract.rs
// Description: What a lossy step costs, in units ADR-0002 can express, and how a budget accumulates
//              across steps instead of resetting.
// Example: contract.accumulate(&next)?
// =============================================================================

//! Chapter 17.3 makes three claims about error and this file is all three:
//!
//! **A lossy edge without a pinned contract is not a legal plan.** The contract is a value on the
//! edge, not a note beside it, and building a plan over an edge that has none fails by name.
//!
//! **The budget accumulates.** Two lossy steps cost more than one, and the accumulation is where
//! that is a number rather than an assumption. Exceeding the declared budget makes the plan
//! illegal.
//!
//! **Dequantization is not a quality upgrade.** Widening a format does not reduce the error already
//! accumulated, so nothing here subtracts. The only way out is
//! [`crate::encoding::transition::ExactBackingEvidence`] or a verified deterministic recompute.
//!
//! The units are ADR-0002's, deliberately: a threshold expressed here has to be expressible in the
//! conformance profile that checks it, or the contract is a number nobody can test against.

use crate::canonical::CanonicalWriter;
use crate::error::{StateRefusal, StateResult};
use std::fmt;
use tenta_core_types::ContentHash;
use tenta_device::state::QualityConformanceProfileId;

/// The unit an error budget is expressed in.
///
/// Only one of the two is ADR-0002's. `tentaforge-correctness-v1` states its threshold as a
/// relative error against the CPU reference — `5.0e-2` absolute at a reference scale of thousands,
/// about `1e-5` relative — and it states nothing about distributions: it explicitly refuses to make
/// logits a threshold and bounds only a near-tie envelope. [`Self::DistributionDivergence`] is this
/// crate's own unit, and no conformance profile in the tree defines a threshold for it yet, so a
/// contract expressed in it cannot be checked against `tentaforge-correctness-v1`. That is recorded
/// in `TF-P02-013`'s Known issues rather than papered over here, and it needs its own decision
/// record before anything is conformed against it.
///
/// A unit outside the two is refused rather than converted, because a conversion between them
/// depends on the data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ErrorUnit {
    /// Relative error against the exact value, as `tentaforge-correctness-v1` states it.
    RelativeError,
    /// A bound on the divergence of the output distribution. Declared here; no conformance profile
    /// defines a threshold for it, so it is not yet expressible in a conformance run.
    DistributionDivergence,
}

impl ErrorUnit {
    pub const ALL: [Self; 2] = [Self::RelativeError, Self::DistributionDivergence];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RelativeError => "relative-error",
            Self::DistributionDivergence => "distribution-divergence",
        }
    }
}

impl fmt::Display for ErrorUnit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A budget, in parts per million of its unit.
///
/// An integer rather than a float, and that is not fussiness: two budgets have to compare and add
/// exactly, and a plan that is legal or illegal depending on the order two floats were summed in is
/// a plan nobody can reproduce.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ErrorBudget {
    unit: ErrorUnit,
    parts_per_million: u64,
}

impl ErrorBudget {
    #[must_use]
    pub const fn new(unit: ErrorUnit, parts_per_million: u64) -> Self {
        Self {
            unit,
            parts_per_million,
        }
    }

    #[must_use]
    pub const fn unit(self) -> ErrorUnit {
        self.unit
    }

    #[must_use]
    pub const fn parts_per_million(self) -> u64 {
        self.parts_per_million
    }

    /// Adds two budgets of the same unit, refusing a mixture and refusing an overflow.
    ///
    /// Not `std::ops::Add`: that trait cannot refuse, and the two things this must refuse — a
    /// mixture of units and an overflow — are exactly the two a `+` would hide.
    ///
    /// Two units are not added. A relative error and a distribution divergence are two different
    /// measurements of two different things, and summing them would produce a number that is not a
    /// bound on either.
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, other: Self) -> StateResult<Self> {
        if self.unit != other.unit {
            return Err(StateRefusal::ErrorUnitsDiffer {
                left: self.unit,
                right: other.unit,
            });
        }
        let parts_per_million = self
            .parts_per_million
            .checked_add(other.parts_per_million)
            .ok_or(StateRefusal::RangeOverflow {
                at: self.parts_per_million,
            })?;
        Ok(Self {
            unit: self.unit,
            parts_per_million,
        })
    }

    pub(crate) fn encode(self, writer: &mut CanonicalWriter) {
        writer.text(self.unit.as_str());
        writer.u64(self.parts_per_million);
    }
}

impl fmt::Display for ErrorBudget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} ppm {}", self.parts_per_million, self.unit)
    }
}

/// The identity of one error contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateErrorContractId(u64);

impl StateErrorContractId {
    pub fn new(raw: u64) -> StateResult<Self> {
        if raw == 0 {
            return Err(StateRefusal::MalformedSemanticName);
        }
        Ok(Self(raw))
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for StateErrorContractId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "error-contract:{}", self.0)
    }
}

/// What one lossy transformation promises, and what it has already cost.
///
/// `quality_profile` is an `Option` and that is deliberate. Chapter 17.3's rule is that a lossy
/// transformation without a quality profile cannot be *planned* — not that such a contract cannot
/// be written down. Somebody will write one; making it unrepresentable would only move the mistake
/// to the point where the profile is invented to satisfy a constructor. So it is representable, and
/// [`crate::transcode::StateTranscodeGraph::plan`] refuses it by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateErrorContract {
    id: StateErrorContractId,
    step_budget: ErrorBudget,
    accumulated: ErrorBudget,
    limit: ErrorBudget,
    quality_profile: Option<QualityConformanceProfileId>,
}

impl StateErrorContract {
    /// Builds a contract, refusing one whose accumulated error already exceeds its limit.
    pub fn new(
        id: StateErrorContractId,
        step_budget: ErrorBudget,
        accumulated: ErrorBudget,
        limit: ErrorBudget,
        quality_profile: Option<QualityConformanceProfileId>,
    ) -> StateResult<Self> {
        if step_budget.unit() != limit.unit() || accumulated.unit() != limit.unit() {
            return Err(StateRefusal::ErrorUnitsDiffer {
                left: step_budget.unit(),
                right: limit.unit(),
            });
        }
        if accumulated.parts_per_million() > limit.parts_per_million() {
            return Err(StateRefusal::ErrorBudgetExceeded { accumulated, limit });
        }
        Ok(Self {
            id,
            step_budget,
            accumulated,
            limit,
            quality_profile,
        })
    }

    /// A contract at the start of a lineage: nothing accumulated yet.
    pub fn opening(
        id: StateErrorContractId,
        step_budget: ErrorBudget,
        limit: ErrorBudget,
        quality_profile: Option<QualityConformanceProfileId>,
    ) -> StateResult<Self> {
        let zero = ErrorBudget::new(limit.unit(), 0);
        Self::new(id, step_budget, zero, limit, quality_profile)
    }

    #[must_use]
    pub const fn id(&self) -> StateErrorContractId {
        self.id
    }

    #[must_use]
    pub const fn step_budget(&self) -> ErrorBudget {
        self.step_budget
    }

    /// What has been spent so far, including this contract's own step.
    #[must_use]
    pub const fn accumulated(&self) -> ErrorBudget {
        self.accumulated
    }

    #[must_use]
    pub const fn limit(&self) -> ErrorBudget {
        self.limit
    }

    /// The profile a conformance run checks this contract against, if the contract names one.
    ///
    /// `None` is what makes a plan over this edge illegal: there is nothing to conform against.
    #[must_use]
    pub const fn quality_profile(&self) -> Option<&QualityConformanceProfileId> {
        self.quality_profile.as_ref()
    }

    /// This contract with its own step spent.
    ///
    /// The first lossy step of a lineage costs its step budget: after taking it, that much has been
    /// spent. An opening contract carries zero because nothing has happened yet, and this is what
    /// happens.
    pub fn applied(&self) -> StateResult<Self> {
        let accumulated = self.accumulated.add(self.step_budget)?;
        if accumulated.parts_per_million() > self.limit.parts_per_million() {
            return Err(StateRefusal::ErrorBudgetExceeded {
                accumulated,
                limit: self.limit,
            });
        }
        Ok(Self {
            id: self.id,
            step_budget: self.step_budget,
            accumulated,
            limit: self.limit,
            quality_profile: self.quality_profile.clone(),
        })
    }

    /// Applies this contract's step to an accumulated budget, refusing to exceed the limit.
    ///
    /// The refusal is what makes the plan illegal, and it carries both numbers so an operator can
    /// see how far over it went rather than only that it did.
    pub fn accumulate(&self, next: &Self) -> StateResult<Self> {
        let accumulated = self.accumulated.add(next.step_budget)?;
        if accumulated.parts_per_million() > next.limit.parts_per_million() {
            return Err(StateRefusal::ErrorBudgetExceeded {
                accumulated,
                limit: next.limit,
            });
        }
        Ok(Self {
            id: next.id,
            step_budget: next.step_budget,
            accumulated,
            limit: next.limit,
            quality_profile: next.quality_profile.clone(),
        })
    }

    /// Whether a widening step may reduce what has accumulated. It may not.
    ///
    /// The function exists so the rule has a name in the code: chapter 17.3 says dequantization and
    /// transcode to a wider format do not reset lineage or accumulated error, and a caller looking
    /// for the place that would do it finds this instead.
    #[must_use]
    pub const fn widening_reduces_error() -> bool {
        false
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text("state-error-contract");
        writer.u64(self.id.get());
        self.step_budget.encode(writer);
        self.accumulated.encode(writer);
        self.limit.encode(writer);
        match &self.quality_profile {
            Some(profile) => {
                writer.text(profile.name());
                writer.u32(profile.version());
            }
            None => writer.text("no-quality-profile"),
        }
    }

    /// The digest of the whole contract.
    pub fn digest(&self) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.encode(&mut writer);
        writer.hash(crate::canonical::schema("state-error-contract", 1)?)
    }
}

impl fmt::Display for StateErrorContract {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} step {} accumulated {} of {} under {}",
            self.id,
            self.step_budget,
            self.accumulated,
            self.limit,
            match &self.quality_profile {
                Some(profile) => profile.to_string(),
                None => "no quality profile".to_owned(),
            }
        )
    }
}
