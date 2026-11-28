// =============================================================================
// File: cost.rs
// Description: What the planner is told about a MoE region, as measured data. Chapter 27's list of
//              planner inputs, each of them a number taken from a run rather than a heuristic.
// Example: let inputs = CollectiveCostInputs::from_outcome(&outcome, &placement, ranks)?;
// =============================================================================

use crate::error::{CollectiveError, CollectiveErrorKind, CollectiveResult};
use crate::moe::{ExpertPlacement, MoeRegionOutcome};
use crate::rank::RankId;
use std::collections::BTreeMap;
use tenta_ir::identity::ExpertId;

/// How uneven the expert load was.
///
/// Held as an exact rational rather than a float mean, so two runs that saw the same load report
/// the same imbalance and a planner comparing two plans is not comparing rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadImbalance {
    busiest: u64,
    quietest: u64,
    total: u64,
    experts: u64,
}

impl LoadImbalance {
    #[must_use]
    pub const fn busiest(&self) -> u64 {
        self.busiest
    }

    #[must_use]
    pub const fn quietest(&self) -> u64 {
        self.quietest
    }

    #[must_use]
    pub const fn total(&self) -> u64 {
        self.total
    }

    #[must_use]
    pub const fn experts(&self) -> u64 {
        self.experts
    }

    /// The spread as a rational `(numerator, denominator)`: `busiest * experts` over `total`.
    ///
    /// One when the load is perfectly even, `experts` when one expert took everything. Returned as
    /// a pair so a caller decides its own precision instead of inheriting this crate's.
    pub fn spread(&self) -> CollectiveResult<(u64, u64)> {
        if self.total == 0 {
            return Err(CollectiveError::new(CollectiveErrorKind::NoTokens));
        }
        let numerator = self.busiest.checked_mul(self.experts).ok_or_else(|| {
            CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow)
        })?;
        Ok((numerator, self.total))
    }
}

/// One expert that would move, and what moving it costs in tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertMigrationCost {
    pub expert: ExpertId,
    pub from: RankId,
    pub to: RankId,
    /// How many token blocks stopped crossing a rank boundary because of the move.
    pub tokens_localized: u64,
}

/// What a MoE region cost, as data the planner reads.
///
/// Chapter 27's list, one field each: expert locality, hot experts, replication, migration,
/// imbalance, the all-to-all topology and the effect on request state. **Every number here comes
/// from a completed run.** There is no weighting, no threshold and no rule of thumb in this file:
/// the decision is the planner's, and this card does not change the planner.
#[derive(Clone, Debug, PartialEq)]
pub struct CollectiveCostInputs {
    expert_locality: BTreeMap<ExpertId, RankId>,
    expert_load: BTreeMap<ExpertId, u64>,
    replication: BTreeMap<ExpertId, u32>,
    imbalance: LoadImbalance,
    all_to_all_bytes: BTreeMap<(RankId, RankId), u64>,
    migrations: Vec<ExpertMigrationCost>,
    tokens_touching_remote_expert: u64,
    tokens_left_unrouted: u64,
    overflow_events: u64,
}

impl CollectiveCostInputs {
    /// Reads the cost inputs out of one completed run.
    ///
    /// `element_bytes` is how wide one token's activation is on the wire, so the all-to-all figure
    /// is bytes rather than an abstract unit a planner would have to guess a conversion for.
    ///
    /// **The local rank comes out of the run.** Until 2026-08-24 it was a separate argument, which
    /// made it the third independent spelling of "which rank is this" in one call chain — a caller
    /// that passed a different one got an `all_to_all_bytes` map keyed on pairs no member set had
    /// vouched for, with no refusal. [`MoeRegionOutcome::local_rank`] is the rank the region
    /// actually ran on, checked against its member set when it ran.
    pub fn from_outcome(
        outcome: &MoeRegionOutcome,
        placement: &ExpertPlacement,
        element_bytes: u64,
    ) -> CollectiveResult<Self> {
        let local = outcome.local_rank();
        let mut expert_locality = BTreeMap::new();
        let mut replication = BTreeMap::new();
        for (expert, descriptor) in placement.experts() {
            expert_locality.insert(*expert, descriptor.owner());
            // One placement per expert in this build. Recorded as a number rather than assumed to
            // be one, so a replicated placement has somewhere to be reported when it exists.
            replication.insert(*expert, 1_u32);
        }

        let mut expert_load: BTreeMap<ExpertId, u64> = placement
            .experts()
            .keys()
            .map(|expert| (*expert, 0_u64))
            .collect();
        let mut all_to_all_bytes: BTreeMap<(RankId, RankId), u64> = BTreeMap::new();
        let mut tokens_touching_remote_expert = 0_u64;
        // `checked_mul` like every other multiplication in this crate. Flagged 2026-08-24 as the
        // one place a width and an element size were multiplied without one.
        let block = (placement.width() as u64)
            .checked_mul(element_bytes)
            .ok_or_else(|| {
                CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow)
            })?;
        for assignment in outcome.assignments() {
            let load = expert_load.entry(assignment.expert).or_insert(0);
            *load = load.saturating_add(1);
            if assignment.owner != local {
                tokens_touching_remote_expert = tokens_touching_remote_expert.saturating_add(1);
                let entry = all_to_all_bytes
                    .entry((local, assignment.owner))
                    .or_insert(0);
                *entry = entry.saturating_add(block);
            }
        }

        let busiest = expert_load.values().copied().max().unwrap_or(0);
        let quietest = expert_load.values().copied().min().unwrap_or(0);
        let total = expert_load
            .values()
            .copied()
            .fold(0_u64, u64::saturating_add);
        let imbalance = LoadImbalance {
            busiest,
            quietest,
            total,
            experts: u64::from(placement.len()),
        };

        Ok(Self {
            expert_locality,
            expert_load,
            replication,
            imbalance,
            all_to_all_bytes,
            migrations: Vec::new(),
            tokens_touching_remote_expert,
            tokens_left_unrouted: outcome.overflow().tokens_left_unrouted(),
            overflow_events: outcome.overflow().total(),
        })
    }

    /// Records what moving one expert to another rank would have saved on this run.
    ///
    /// Measured from this run's assignments, not predicted: `tokens_localized` is the number of
    /// assignments to that expert that were remote and would not have been.
    pub fn with_migration(
        mut self,
        outcome: &MoeRegionOutcome,
        expert: ExpertId,
        to: RankId,
    ) -> CollectiveResult<Self> {
        let local = outcome.local_rank();
        let from = self.expert_locality.get(&expert).copied().ok_or_else(|| {
            CollectiveError::new(CollectiveErrorKind::ExpertNotPlaced {
                expert: expert.get(),
            })
        })?;
        let tokens_localized = outcome
            .assignments()
            .iter()
            .filter(|assignment| {
                assignment.expert == expert && assignment.owner != local && to == local
            })
            .count() as u64;
        self.migrations.push(ExpertMigrationCost {
            expert,
            from,
            to,
            tokens_localized,
        });
        Ok(self)
    }

    #[must_use]
    pub const fn expert_locality(&self) -> &BTreeMap<ExpertId, RankId> {
        &self.expert_locality
    }

    /// The hot experts: every expert with its observed assignment count, in expert order.
    #[must_use]
    pub const fn expert_load(&self) -> &BTreeMap<ExpertId, u64> {
        &self.expert_load
    }

    #[must_use]
    pub const fn replication(&self) -> &BTreeMap<ExpertId, u32> {
        &self.replication
    }

    #[must_use]
    pub const fn imbalance(&self) -> LoadImbalance {
        self.imbalance
    }

    /// The all-to-all topology as bytes per ordered rank pair.
    #[must_use]
    pub const fn all_to_all_bytes(&self) -> &BTreeMap<(RankId, RankId), u64> {
        &self.all_to_all_bytes
    }

    #[must_use]
    pub fn migrations(&self) -> &[ExpertMigrationCost] {
        &self.migrations
    }

    /// The effect on request state: how many of this request's tokens had to leave the local rank.
    #[must_use]
    pub const fn tokens_touching_remote_expert(&self) -> u64 {
        self.tokens_touching_remote_expert
    }

    #[must_use]
    pub const fn tokens_left_unrouted(&self) -> u64 {
        self.tokens_left_unrouted
    }

    #[must_use]
    pub const fn overflow_events(&self) -> u64 {
        self.overflow_events
    }

    /// The experts sorted by observed load, busiest first, ties broken by expert id.
    ///
    /// A view of the data, not a decision: which of them is "hot enough" to move is the planner's
    /// call and this crate does not make it.
    #[must_use]
    pub fn experts_by_load(&self) -> Vec<(ExpertId, u64)> {
        let mut ranked: Vec<(ExpertId, u64)> = self
            .expert_load
            .iter()
            .map(|(expert, load)| (*expert, *load))
            .collect();
        ranked.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
        ranked
    }
}
