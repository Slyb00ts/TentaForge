// =============================================================================
// File: branching.rs
// Description: `n > 1` and best-of as an explicit fork of the request: a copy-on-write prefix and
//              one independent generator stream per branch, both derived from the request seed.
// Example: let mut branches = BranchSet::fork(&rng, prefix, 4, BestOfPolicy::CumulativeLogprob)?;
// =============================================================================

//! Chapter 21.1: *"`n > 1` completions and best-of as an explicit branching of the request state —
//! branches share the prefix state via copy-on-write and have independent RNG streams derived
//! deterministically from the request seed."*
//!
//! Two properties, and each of them is a test rather than a paragraph.
//!
//! **Copy-on-write, with the write really copying.** [`PrefixState`] is an `Arc<Vec<TokenId>>` and
//! [`PrefixState::append`] goes through `Arc::make_mut`. While every branch is only reading, they
//! share one allocation and [`PrefixState::shares_with`] says so. The first branch to write takes
//! its own copy, and no other branch sees the token. There is no method that writes through a
//! shared prefix, so a branch cannot make another branch's history change under it.
//!
//! **Deterministic under reordering.** A branch's generator comes from
//! [`crate::rng::LogicalRng::branch`], which is a function of the request seed and the branch
//! *index*. It is not a function of the parent's counter and not of the order branches were
//! started in, so running branch two before branch zero produces exactly the same two answers. That
//! is the card's `branch_rng_deterministic_under_reordering`, and it is a property of the
//! derivation rather than of the scheduler being careful.

use crate::error::{ProcessorRefusal, ProcessorResult};
use crate::rng::LogicalRng;
use std::fmt;
use std::sync::Arc;
use tenta_request_runtime::TokenId;

/// The most branches one request may fork.
///
/// A bound rather than a policy knob: `n` arrives from a client, each branch holds its own state,
/// and a request that could ask for a million branches is a request that can ask for the machine.
/// The admission class that would raise it is `TF-P02-020`'s and does not exist yet, which
/// `evidence/TF-P02-022/summary.md` says plainly.
pub const MAX_BRANCHES: u32 = 64;

/// Which branch of a forked request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BranchId(u32);

impl BranchId {
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for BranchId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "branch {}", self.0)
    }
}

/// A branch's view of the tokens before it.
///
/// Shared while it is only read; copied by the branch that writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixState {
    tokens: Arc<Vec<TokenId>>,
}

impl PrefixState {
    /// The prefix every branch of a request starts from.
    #[must_use]
    pub fn new(tokens: Vec<TokenId>) -> Self {
        Self {
            tokens: Arc::new(tokens),
        }
    }

    #[must_use]
    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Whether these two prefixes are still the same allocation.
    ///
    /// `true` means neither has written yet. The copy-on-write test reads it before and after a
    /// write, so "the prefix was shared and then it was not" is an observation and not a claim.
    #[must_use]
    pub fn shares_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.tokens, &other.tokens)
    }

    /// How many holders this prefix has.
    #[must_use]
    pub fn holders(&self) -> usize {
        Arc::strong_count(&self.tokens)
    }

    /// Appends one token to *this* branch's prefix, copying first if it is shared.
    ///
    /// `Arc::make_mut` is the copy-on-write: it clones when the count is above one and mutates in
    /// place when it is one. There is no other way to write, so a shared prefix cannot be written
    /// through.
    pub fn append(&mut self, token: TokenId) -> ProcessorResult<()> {
        let tokens = Arc::make_mut(&mut self.tokens);
        if tokens.len() == usize::MAX {
            return Err(ProcessorRefusal::BudgetOverflow {
                subject: "a branch prefix length",
            });
        }
        tokens.push(token);
        Ok(())
    }
}

/// How best-of picks the winner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BestOfPolicy {
    /// The largest total log-probability. Favours short completions.
    CumulativeLogprob,
    /// The largest log-probability per token. Length-normalized.
    MeanLogprob,
}

impl BestOfPolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CumulativeLogprob => "cumulative logprob",
            Self::MeanLogprob => "mean logprob",
        }
    }

    /// The score of one branch under this policy.
    ///
    /// A branch with no tokens scores negative infinity under both, so an empty branch never wins:
    /// "the best completion" cannot be the one that said nothing.
    #[must_use]
    pub fn score(self, cumulative: f64, tokens: u32) -> f64 {
        if tokens == 0 {
            return f64::NEG_INFINITY;
        }
        match self {
            Self::CumulativeLogprob => cumulative,
            Self::MeanLogprob => cumulative / f64::from(tokens),
        }
    }
}

impl fmt::Display for BestOfPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One branch of a forked request.
#[derive(Clone, Debug)]
pub struct Branch {
    id: BranchId,
    rng: LogicalRng,
    prefix: PrefixState,
    produced: Vec<TokenId>,
    cumulative_logprob: f64,
}

impl Branch {
    #[must_use]
    pub const fn id(&self) -> BranchId {
        self.id
    }

    /// This branch's generator. Independent of every other branch's.
    #[must_use]
    pub const fn rng(&self) -> &LogicalRng {
        &self.rng
    }

    /// This branch's generator, to draw from.
    pub const fn rng_mut(&mut self) -> &mut LogicalRng {
        &mut self.rng
    }

    /// This branch's prefix.
    #[must_use]
    pub const fn prefix(&self) -> &PrefixState {
        &self.prefix
    }

    /// The tokens this branch produced, in order.
    #[must_use]
    pub fn produced(&self) -> &[TokenId] {
        &self.produced
    }

    #[must_use]
    pub const fn cumulative_logprob(&self) -> f64 {
        self.cumulative_logprob
    }

    /// Accepts one token into this branch: it goes into the branch's own prefix and nowhere else.
    pub fn accept(&mut self, token: TokenId, logprob: f64) -> ProcessorResult<()> {
        if logprob.is_nan() {
            return Err(ProcessorRefusal::NonFiniteLogit { token: token.get() });
        }
        self.prefix.append(token)?;
        self.produced.push(token);
        self.cumulative_logprob += logprob;
        Ok(())
    }

    /// The branch's score under a policy.
    #[must_use]
    pub fn score(&self, policy: BestOfPolicy) -> f64 {
        policy.score(
            self.cumulative_logprob,
            u32::try_from(self.produced.len()).unwrap_or(u32::MAX),
        )
    }
}

/// The branches of one forked request.
#[derive(Clone, Debug)]
pub struct BranchSet {
    branches: Vec<Branch>,
    policy: BestOfPolicy,
}

impl BranchSet {
    /// Forks a request into `count` branches.
    ///
    /// Each branch gets [`LogicalRng::branch`] of its own index and a clone of the prefix, which is
    /// the same allocation until one of them writes. `count` is bounded by [`MAX_BRANCHES`] and
    /// zero is refused.
    pub fn fork(
        root: &LogicalRng,
        prefix: &PrefixState,
        count: u32,
        policy: BestOfPolicy,
    ) -> ProcessorResult<Self> {
        if count == 0 || count > MAX_BRANCHES {
            return Err(ProcessorRefusal::BranchCountRefused {
                requested: count,
                allowed: MAX_BRANCHES,
            });
        }
        let branches = (0..count)
            .map(|index| Branch {
                id: BranchId::new(index),
                rng: root.branch(index),
                prefix: prefix.clone(),
                produced: Vec::new(),
                cumulative_logprob: 0.0,
            })
            .collect();
        Ok(Self { branches, policy })
    }

    #[must_use]
    pub fn branches(&self) -> &[Branch] {
        &self.branches
    }

    #[must_use]
    pub const fn policy(&self) -> BestOfPolicy {
        self.policy
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.branches.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.branches.is_empty()
    }

    /// One branch, refusing an index this request did not fork.
    pub fn branch_mut(&mut self, id: BranchId) -> ProcessorResult<&mut Branch> {
        let branches = self.branches.len() as u32;
        self.branches
            .get_mut(id.get() as usize)
            .ok_or(ProcessorRefusal::BranchOutOfRange {
                branch: id.get(),
                branches,
            })
    }

    /// One branch, refusing an index this request did not fork.
    pub fn branch(&self, id: BranchId) -> ProcessorResult<&Branch> {
        let branches = self.branches.len() as u32;
        self.branches
            .get(id.get() as usize)
            .ok_or(ProcessorRefusal::BranchOutOfRange {
                branch: id.get(),
                branches,
            })
    }

    /// Takes a branch out of the set, so it can be driven independently and put back.
    ///
    /// This is how a caller runs branches in an arbitrary order: the branch is a value, not a
    /// borrow of the set, and nothing about it depends on the set's iteration order.
    pub fn detach(&mut self, id: BranchId) -> ProcessorResult<Branch> {
        Ok(self.branch(id)?.clone())
    }

    /// Puts a driven branch back, refusing one that does not belong to this set.
    pub fn attach(&mut self, branch: Branch) -> ProcessorResult<()> {
        let slot = self.branch_mut(branch.id())?;
        *slot = branch;
        Ok(())
    }

    /// The best branch under the set's policy.
    ///
    /// Ties break on the lower branch id, so best-of is reproducible when two branches score
    /// exactly alike — which happens more often than it sounds when the branches are short.
    pub fn best(&self) -> ProcessorResult<&Branch> {
        let mut best: Option<&Branch> = None;
        for branch in &self.branches {
            let better = match best {
                None => true,
                Some(current) => branch.score(self.policy) > current.score(self.policy),
            };
            if better {
                best = Some(branch);
            }
        }
        best.ok_or(ProcessorRefusal::BranchCountRefused {
            requested: 0,
            allowed: MAX_BRANCHES,
        })
    }

    /// Checks that no two branches share a prefix allocation any more.
    ///
    /// Called after the branches have written. Sharing after a write would mean one branch's token
    /// is visible in another's history, which is the failure `branch_cow_isolation` is about.
    pub fn assert_isolated(&self) -> ProcessorResult<()> {
        for (index, branch) in self.branches.iter().enumerate() {
            for other in self.branches.iter().skip(index + 1) {
                if branch.produced().is_empty() && other.produced().is_empty() {
                    continue;
                }
                if branch.prefix().shares_with(other.prefix()) {
                    return Err(ProcessorRefusal::BranchPrefixAliased {
                        branch: branch.id().get(),
                    });
                }
            }
        }
        Ok(())
    }
}
