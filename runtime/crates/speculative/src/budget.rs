// =============================================================================
// File: budget.rs
// Description: The resource bounds of chapter 25, checked before the allocation they describe.
// Example: let budget = SpeculationBudget::declare(4, 2, 1 << 20)?;
// =============================================================================

//! Chapter 25 puts speculation on the same devices as the target model, and the card asks that an
//! untrusted configuration cannot block the scheduler. So the proposal length, the number of
//! parallel providers and the memory allowance are checked in [`SpeculationBudget::declare`],
//! **before** anything sized by them is allocated — a `Vec::with_capacity` reached from a
//! configuration field is the shape of the problem, and there is none here.

use crate::error::{SpeculationRefusal, SpeculationResult};

/// The longest proposal any configuration may ask for.
///
/// Sixteen because a draft is paid for by a target forward pass over the whole proposal: past a
/// dozen or so the verify cost dominates whatever the acceptance rate saves, and the number's job
/// is to bound an untrusted field rather than to be tuned.
pub const MAX_PROPOSAL_LENGTH: usize = 16;

/// The most providers a composition policy may run for one position.
pub const MAX_PARALLEL_PROVIDERS: usize = 4;

/// The most memory one request's speculation may declare.
pub const MAX_SPECULATION_MEMORY_BYTES: u64 = 64 * 1024 * 1024;

/// What one request's speculation is allowed to spend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeculationBudget {
    proposal_length: usize,
    providers: usize,
    memory_bytes: u64,
}

impl SpeculationBudget {
    /// Declares a budget, refusing one past any ceiling.
    ///
    /// Every refusal happens before a caller can turn the number into a capacity.
    pub fn declare(
        proposal_length: usize,
        providers: usize,
        memory_bytes: u64,
    ) -> SpeculationResult<Self> {
        if proposal_length == 0 {
            return Err(SpeculationRefusal::ZeroBudget {
                subject: "the proposal length",
            });
        }
        if proposal_length > MAX_PROPOSAL_LENGTH {
            return Err(SpeculationRefusal::ProposalTooLong {
                requested: proposal_length,
                limit: MAX_PROPOSAL_LENGTH,
            });
        }
        if providers == 0 {
            return Err(SpeculationRefusal::ZeroBudget {
                subject: "the provider count",
            });
        }
        if providers > MAX_PARALLEL_PROVIDERS {
            return Err(SpeculationRefusal::TooManyProviders {
                requested: providers,
                limit: MAX_PARALLEL_PROVIDERS,
            });
        }
        if memory_bytes == 0 {
            return Err(SpeculationRefusal::ZeroBudget {
                subject: "the speculation memory budget",
            });
        }
        if memory_bytes > MAX_SPECULATION_MEMORY_BYTES {
            return Err(SpeculationRefusal::MemoryBudgetTooLarge {
                requested: memory_bytes,
                limit: MAX_SPECULATION_MEMORY_BYTES,
            });
        }
        Ok(Self {
            proposal_length,
            providers,
            memory_bytes,
        })
    }

    #[must_use]
    pub const fn proposal_length(&self) -> usize {
        self.proposal_length
    }

    #[must_use]
    pub const fn providers(&self) -> usize {
        self.providers
    }

    #[must_use]
    pub const fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// Refuses a proposal longer than this budget allows.
    pub const fn admit_length(&self, length: usize) -> SpeculationResult<()> {
        if length > self.proposal_length {
            return Err(SpeculationRefusal::ProposalTooLong {
                requested: length,
                limit: self.proposal_length,
            });
        }
        Ok(())
    }

    /// Refuses a provider list longer than this budget allows.
    pub const fn admit_providers(&self, count: usize) -> SpeculationResult<()> {
        if count == 0 {
            return Err(SpeculationRefusal::EmptyComposition);
        }
        if count > self.providers {
            return Err(SpeculationRefusal::TooManyProviders {
                requested: count,
                limit: self.providers,
            });
        }
        Ok(())
    }
}
