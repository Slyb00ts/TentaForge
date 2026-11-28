// =============================================================================
// File: ngram.rs
// Description: The reference provider: prompt lookup over the request's own history, with a match
//              hint that makes its snapshot load-bearing.
// Example: let provider = PromptLookupSpeculator::new(2, 4)?;
// =============================================================================

//! The card asks for *"a trivial reference provider (n-gram or prompt lookup) sufficient for
//! tests, without a draft model"*. This is it: take the last `n` tokens of the history, find an
//! earlier occurrence of them, and propose whatever followed that occurrence.
//!
//! It carries one piece of state — the index the last successful match was found at, which bounds
//! where the next search starts. That is what real prompt-lookup implementations do, and it is also
//! what makes [`Speculator::checkpoint`] mean something: with the hint the provider finds the older
//! occurrence and without it the newest one, so a restore that dropped the hint would produce a
//! *different* sequence of proposals from a session that never stopped. Chapter 25 forbids exactly
//! that, and `snapshot_state_is_load_bearing` shows the field is not decoration.

use crate::error::{SpeculationRefusal, SpeculationResult};
use crate::provider::{
    Proposal, ProposalTicket, ProposedToken, ProviderId, SPECULATOR_SNAPSHOT_SCHEMA_VERSION,
    SpecContext, Speculator, SpeculatorCapabilities, SpeculatorSnapshot,
};
use tenta_request_runtime::TokenId;

/// The name this provider is registered under.
pub const PROMPT_LOOKUP_PROVIDER: &str = "prompt-lookup";

/// The version of this provider's registry entry.
pub const PROMPT_LOOKUP_VERSION: u32 = 1;

/// The snapshot body layout: version, pattern length, hint presence, hint, proposals made.
const SNAPSHOT_BODY_BYTES: usize = 4 + 4 + 1 + 8 + 8;

/// Prompt lookup over the request's own tokens.
pub struct PromptLookupSpeculator {
    capabilities: SpeculatorCapabilities,
    provider: ProviderId,
    pattern: usize,
    max_proposal_length: usize,
    hint: Option<u64>,
    proposals: u64,
}

impl PromptLookupSpeculator {
    /// Builds the provider, refusing a pattern of zero or a proposal length past the ceiling.
    ///
    /// The capabilities are built here, once, so [`Speculator::capabilities`] has nothing left that
    /// can fail and needs no fallback value.
    pub fn new(pattern: usize, max_proposal_length: usize) -> SpeculationResult<Self> {
        if pattern == 0 {
            return Err(SpeculationRefusal::ZeroBudget {
                subject: "the prompt-lookup pattern length",
            });
        }
        let provider = ProviderId::new(PROMPT_LOOKUP_PROVIDER, PROMPT_LOOKUP_VERSION)?;
        let capabilities = SpeculatorCapabilities::declare(
            provider.clone(),
            max_proposal_length,
            /* draft cost, declared: this provider does no device work */ 0,
            /* memory: it reads the history it was handed */ 0,
            /* it does not run on the target's device */ false,
        )?;
        Ok(Self {
            capabilities,
            provider,
            pattern,
            max_proposal_length,
            hint: None,
            proposals: 0,
        })
    }

    /// The match hint. Public so a test can show that dropping it changes the proposals.
    #[must_use]
    pub const fn hint(&self) -> Option<u64> {
        self.hint
    }

    /// How many times this provider has been asked.
    #[must_use]
    pub const fn proposals(&self) -> u64 {
        self.proposals
    }

    /// The greatest start index at or before `upper` where `needle` occurs.
    fn find_at_or_before(haystack: &[TokenId], needle: &[TokenId], upper: usize) -> Option<usize> {
        (0..=upper).rev().find(|start| {
            haystack
                .get(*start..start.saturating_add(needle.len()))
                .is_some_and(|window| window == needle)
        })
    }
}

impl Speculator for PromptLookupSpeculator {
    fn capabilities(&self) -> SpeculatorCapabilities {
        self.capabilities.clone()
    }

    fn propose(&mut self, context: &SpecContext<'_>) -> SpeculationResult<ProposalTicket> {
        self.proposals = self.proposals.saturating_add(1);

        let mut history: Vec<TokenId> = context.prompt().to_vec();
        history.extend_from_slice(context.committed());
        let length = history.len();

        // The suffix itself occupies `length - pattern ..`, so an *earlier* occurrence has to start
        // at `length - pattern - 1` or before. Fewer tokens than that means there is nothing to
        // look up, and an empty proposal is the honest answer.
        let Some(ceiling) = length
            .checked_sub(self.pattern)
            .and_then(|at| at.checked_sub(1))
        else {
            self.hint = None;
            return Ok(ProposalTicket::new(Proposal::empty(context.position()), 0));
        };
        let needle = history
            .get(length - self.pattern..)
            .ok_or(SpeculationRefusal::ArithmeticOverflow {
                subject: "the prompt-lookup pattern window",
            })?
            .to_vec();

        // The hint bounds the search; it never loses a match, because a search that finds nothing
        // at or before the hint falls back to the whole history.
        let upper = self
            .hint
            .and_then(|hint| usize::try_from(hint).ok())
            .map_or(ceiling, |hint| hint.min(ceiling));
        let found = Self::find_at_or_before(&history, &needle, upper)
            .or_else(|| Self::find_at_or_before(&history, &needle, ceiling));

        let Some(start) = found else {
            self.hint = None;
            return Ok(ProposalTicket::new(Proposal::empty(context.position()), 0));
        };
        self.hint = Some(start as u64);

        let after = start.saturating_add(self.pattern);
        let take = self
            .max_proposal_length
            .min(context.budget().proposal_length());
        let entries: Vec<ProposedToken> = history
            .get(after..)
            .unwrap_or(&[])
            .iter()
            .take(take)
            .map(|token| ProposedToken::new(*token, self.provider.clone()))
            .collect();

        let proposal = Proposal::new(
            context.position(),
            entries,
            context.vocabulary(),
            &context.budget(),
        )?;
        Ok(ProposalTicket::new(proposal, 0))
    }

    fn checkpoint(&self) -> SpeculationResult<SpeculatorSnapshot> {
        let mut body = Vec::with_capacity(SNAPSHOT_BODY_BYTES);
        body.extend_from_slice(&SPECULATOR_SNAPSHOT_SCHEMA_VERSION.to_be_bytes());
        body.extend_from_slice(&(self.pattern as u32).to_be_bytes());
        match self.hint {
            None => {
                body.push(0);
                body.extend_from_slice(&0_u64.to_be_bytes());
            }
            Some(hint) => {
                body.push(1);
                body.extend_from_slice(&hint.to_be_bytes());
            }
        }
        body.extend_from_slice(&self.proposals.to_be_bytes());
        Ok(SpeculatorSnapshot::of(self.provider.clone(), body))
    }

    fn restore(&mut self, snapshot: &SpeculatorSnapshot) -> SpeculationResult<()> {
        snapshot.admit(&self.provider)?;
        let body = snapshot.body();
        if body.len() != SNAPSHOT_BODY_BYTES {
            return Err(SpeculationRefusal::MalformedSnapshot {
                reason: "body is not the length this provider writes",
            });
        }
        let version = read_u32(body, 0)?;
        if version != SPECULATOR_SNAPSHOT_SCHEMA_VERSION {
            return Err(SpeculationRefusal::SnapshotVersionMismatch {
                expected: SPECULATOR_SNAPSHOT_SCHEMA_VERSION,
                found: version,
            });
        }
        let pattern = read_u32(body, 4)? as usize;
        if pattern == 0 {
            return Err(SpeculationRefusal::MalformedSnapshot {
                reason: "carries a pattern length of zero",
            });
        }
        // **The snapshot may not reconfigure the provider it restores.** `ProviderId` is a name and
        // a version, so two `prompt-lookup@1` built with different pattern lengths are
        // indistinguishable to `SpeculatorSnapshot::admit` — and until 2026-09-05 this line read
        // `self.pattern = pattern`, so a snapshot from a differently configured peer silently
        // changed what this provider proposes instead of being refused. Restore puts back a
        // provider's *state*; its *configuration* comes from the configuration.
        if pattern != self.pattern {
            return Err(SpeculationRefusal::MalformedSnapshot {
                reason: "carries a pattern length this provider was not configured with",
            });
        }
        let present = *body.get(8).ok_or(SpeculationRefusal::MalformedSnapshot {
            reason: "body ends before the hint marker",
        })?;
        let hint = read_u64(body, 9)?;
        let hint = match present {
            0 => None,
            1 => Some(hint),
            _ => {
                return Err(SpeculationRefusal::MalformedSnapshot {
                    reason: "carries a hint marker that is neither present nor absent",
                });
            }
        };
        self.hint = hint;
        self.proposals = read_u64(body, 17)?;
        Ok(())
    }
}

fn read_u32(body: &[u8], at: usize) -> SpeculationResult<u32> {
    let slice =
        body.get(at..at.saturating_add(4))
            .ok_or(SpeculationRefusal::MalformedSnapshot {
                reason: "body ends before a four-byte field",
            })?;
    let mut bytes = [0_u8; 4];
    bytes.copy_from_slice(slice);
    Ok(u32::from_be_bytes(bytes))
}

fn read_u64(body: &[u8], at: usize) -> SpeculationResult<u64> {
    let slice =
        body.get(at..at.saturating_add(8))
            .ok_or(SpeculationRefusal::MalformedSnapshot {
                reason: "body ends before an eight-byte field",
            })?;
    let mut bytes = [0_u8; 8];
    bytes.copy_from_slice(slice);
    Ok(u64::from_be_bytes(bytes))
}
