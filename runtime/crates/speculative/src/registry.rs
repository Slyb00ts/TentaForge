// =============================================================================
// File: registry.rs
// Description: The provider registry and the one place a composition policy is executed.
// Example: registry.register(Box::new(PromptLookupSpeculator::new(3)?))?;
// =============================================================================

//! A provider is a registry entry. That is the whole reason this file exists: chapter 25 names nine
//! speculation methods and then says *"and future methods"*, and a public enum of nine names plus
//! a wildcard arm is exactly the shape the card forbids. Asking for a provider nobody registered is
//! [`SpeculationRefusal::UnknownProvider`], never a fallback to whichever one happens to be first.

use crate::composition::CompositionPolicy;
use crate::error::{SpeculationRefusal, SpeculationResult};
use crate::provider::{
    Proposal, ProposalTicket, ProposedToken, ProviderId, SpecContext, Speculator,
    SpeculatorSnapshot,
};

/// What consulting a composition policy produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompositionOutcome {
    ticket: ProposalTicket,
    consulted: Vec<ProviderId>,
}

impl CompositionOutcome {
    #[must_use]
    pub const fn ticket(&self) -> &ProposalTicket {
        &self.ticket
    }

    #[must_use]
    pub fn into_ticket(self) -> ProposalTicket {
        self.ticket
    }

    /// Which providers were asked, in the order they were asked.
    #[must_use]
    pub fn consulted(&self) -> &[ProviderId] {
        &self.consulted
    }
}

/// The registered providers.
#[derive(Default)]
pub struct SpeculatorRegistry {
    entries: Vec<(ProviderId, Box<dyn Speculator>)>,
}

impl SpeculatorRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a provider under the identity it declares, refusing a second entry for one name.
    pub fn register(&mut self, speculator: Box<dyn Speculator>) -> SpeculationResult<()> {
        let provider = speculator.capabilities().provider().clone();
        if self.index_of(&provider).is_some() {
            return Err(SpeculationRefusal::DuplicateProvider {
                provider: provider.to_string(),
            });
        }
        self.entries.push((provider, speculator));
        Ok(())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The registered providers, in registration order.
    pub fn providers(&self) -> impl Iterator<Item = &ProviderId> {
        self.entries.iter().map(|(provider, _)| provider)
    }

    /// What one registered provider declares, refusing a provider nobody registered.
    pub fn capabilities_of(
        &self,
        provider: &ProviderId,
    ) -> SpeculationResult<crate::provider::SpeculatorCapabilities> {
        let index = self
            .index_of(provider)
            .ok_or_else(|| SpeculationRefusal::UnknownProvider {
                provider: provider.to_string(),
            })?;
        self.entries
            .get(index)
            .map(|(_, speculator)| speculator.capabilities())
            .ok_or_else(|| SpeculationRefusal::UnknownProvider {
                provider: provider.to_string(),
            })
    }

    /// Refuses a policy naming a provider that is not registered.
    ///
    /// Called before any provider runs, so a policy with one unknown name proposes nothing at all
    /// rather than proposing from the names it did recognise.
    pub fn admit(&self, policy: &CompositionPolicy) -> SpeculationResult<()> {
        for provider in policy.providers() {
            if self.index_of(provider).is_none() {
                return Err(SpeculationRefusal::UnknownProvider {
                    provider: provider.to_string(),
                });
            }
        }
        Ok(())
    }

    /// Runs a composition policy for one position.
    pub fn propose(
        &mut self,
        policy: &CompositionPolicy,
        context: &SpecContext<'_>,
    ) -> SpeculationResult<CompositionOutcome> {
        policy.admit(&context.budget())?;
        self.admit(policy)?;

        let mut consulted: Vec<ProviderId> = Vec::new();
        let mut cost = 0_u64;
        let mut answers: Vec<Proposal> = Vec::new();

        for provider in policy.providers() {
            let index =
                self.index_of(provider)
                    .ok_or_else(|| SpeculationRefusal::UnknownProvider {
                        provider: provider.to_string(),
                    })?;
            let Some((_, speculator)) = self.entries.get_mut(index) else {
                return Err(SpeculationRefusal::UnknownProvider {
                    provider: provider.to_string(),
                });
            };
            let ticket = speculator.propose(context)?;
            consulted.push(provider.clone());
            cost = cost.checked_add(ticket.draft_cost_nanos()).ok_or(
                SpeculationRefusal::ArithmeticOverflow {
                    subject: "the accumulated draft cost",
                },
            )?;
            let proposal = ticket.into_proposal();
            let stop =
                matches!(policy, CompositionPolicy::FallbackSequence(_)) && !proposal.is_empty();
            answers.push(proposal);
            if stop {
                break;
            }
        }

        let entries = match policy {
            CompositionPolicy::FallbackSequence(_) => answers
                .into_iter()
                .find(|proposal| !proposal.is_empty())
                .map(|proposal| proposal.entries().to_vec())
                .unwrap_or_default(),
            // **`reduce` and not `max_by_key`, and the difference is the tie.** `Iterator::max_by_key`
            // returns the *last* maximum, and `CompositionPolicy::Parallel` documents the opposite:
            // "ties going to the earlier provider in the list". The order of providers enters the
            // execution fingerprint, so on a tie the fingerprint declared one provider and the run
            // attributed the token to another. Keeping the incumbent unless the next is strictly
            // longer is that rule, written once.
            CompositionPolicy::Parallel(_) => answers
                .into_iter()
                .reduce(
                    |best, next| {
                        if next.len() > best.len() { next } else { best }
                    },
                )
                .map(|proposal| proposal.entries().to_vec())
                .unwrap_or_default(),
            CompositionPolicy::Merge(_) => {
                Self::merge(&answers, context.budget().proposal_length())
            }
        };

        let proposal = Proposal::new(
            context.position(),
            entries,
            context.vocabulary(),
            &context.budget(),
        )?;
        Ok(CompositionOutcome {
            ticket: ProposalTicket::new(proposal, cost),
            consulted,
        })
    }

    /// Every registered provider's snapshot, in registration order.
    pub fn checkpoint(&self) -> SpeculationResult<Vec<SpeculatorSnapshot>> {
        self.entries
            .iter()
            .map(|(_, speculator)| speculator.checkpoint())
            .collect()
    }

    /// Restores every registered provider from a snapshot list in registration order.
    ///
    /// The list has to have one entry per registered provider and each entry has to be that
    /// provider's: a snapshot set taken from a different registry is refused whole rather than
    /// applied as far as it matches.
    pub fn restore(&mut self, snapshots: &[SpeculatorSnapshot]) -> SpeculationResult<()> {
        if snapshots.len() != self.entries.len() {
            return Err(SpeculationRefusal::MalformedSnapshot {
                reason: "set does not have one entry per registered provider",
            });
        }
        for (index, (provider, speculator)) in self.entries.iter_mut().enumerate() {
            let snapshot = snapshots
                .get(index)
                .ok_or(SpeculationRefusal::MalformedSnapshot {
                    reason: "set is shorter than the registry",
                })?;
            snapshot.admit(provider)?;
            speculator.restore(snapshot)?;
        }
        Ok(())
    }

    fn index_of(&self, provider: &ProviderId) -> Option<usize> {
        self.entries
            .iter()
            .position(|(registered, _)| registered == provider)
    }

    /// Offset by offset, the first answer that reaches that offset supplies the token.
    fn merge(answers: &[Proposal], limit: usize) -> Vec<ProposedToken> {
        let mut merged: Vec<ProposedToken> = Vec::new();
        for offset in 0..limit {
            let Some(entry) = answers
                .iter()
                .find_map(|proposal| proposal.entries().get(offset))
            else {
                break;
            };
            merged.push(entry.clone());
        }
        merged
    }
}
