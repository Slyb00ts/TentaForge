// =============================================================================
// File: composition.rs
// Description: Chapter 25's three composition policies — fallback sequence, parallel proposals and
//              merge — over providers that are registry entries.
// Example: let policy = CompositionPolicy::merge(vec![ngram, lookup])?;
// =============================================================================

use crate::budget::SpeculationBudget;
use crate::error::{SpeculationRefusal, SpeculationResult};
use crate::provider::ProviderId;
use std::fmt;
use tenta_request_runtime::canonical::CanonicalWriter;

/// How several providers are combined for one position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompositionPolicy {
    /// Consult in order; the first provider with anything to offer supplies the whole proposal.
    FallbackSequence(Vec<ProviderId>),
    /// Consult all; the longest proposal wins, ties going to the earlier provider in the list.
    Parallel(Vec<ProviderId>),
    /// Consult all; offset by offset, the first provider in the list that offers a token there
    /// supplies it, and the proposal stops at the first offset none of them reaches.
    Merge(Vec<ProviderId>),
}

impl CompositionPolicy {
    pub fn fallback(providers: Vec<ProviderId>) -> SpeculationResult<Self> {
        let policy = Self::FallbackSequence(providers);
        policy.check_distinct()?;
        Ok(policy)
    }

    pub fn parallel(providers: Vec<ProviderId>) -> SpeculationResult<Self> {
        let policy = Self::Parallel(providers);
        policy.check_distinct()?;
        Ok(policy)
    }

    pub fn merge(providers: Vec<ProviderId>) -> SpeculationResult<Self> {
        let policy = Self::Merge(providers);
        policy.check_distinct()?;
        Ok(policy)
    }

    /// The providers this policy consults, in the order it consults them.
    #[must_use]
    pub fn providers(&self) -> &[ProviderId] {
        match self {
            Self::FallbackSequence(providers)
            | Self::Parallel(providers)
            | Self::Merge(providers) => providers,
        }
    }

    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::FallbackSequence(_) => "fallback-sequence",
            Self::Parallel(_) => "parallel",
            Self::Merge(_) => "merge",
        }
    }

    /// The numeric tag of this policy, for the execution fingerprint.
    #[must_use]
    pub const fn code(&self) -> u32 {
        match self {
            Self::FallbackSequence(_) => 1,
            Self::Parallel(_) => 2,
            Self::Merge(_) => 3,
        }
    }

    /// Refuses a policy that asks for more providers than the budget allows.
    pub fn admit(&self, budget: &SpeculationBudget) -> SpeculationResult<()> {
        budget.admit_providers(self.providers().len())
    }

    pub(crate) fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.u32(self.code());
        let providers = self.providers();
        writer.list(providers.len());
        for provider in providers {
            provider.write_canonical(writer);
        }
    }

    fn check_distinct(&self) -> SpeculationResult<()> {
        let providers = self.providers();
        if providers.is_empty() {
            return Err(SpeculationRefusal::EmptyComposition);
        }
        for (index, provider) in providers.iter().enumerate() {
            if providers
                .get(index + 1..)
                .is_some_and(|rest| rest.contains(provider))
            {
                return Err(SpeculationRefusal::DuplicateProvider {
                    provider: provider.to_string(),
                });
            }
        }
        Ok(())
    }
}

impl fmt::Display for CompositionPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}
