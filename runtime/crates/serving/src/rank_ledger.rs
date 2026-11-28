// =============================================================================
// File: rank_ledger.rs
// Description: The per-rank ledger of a tensor group under one byte budget (memory plan of
//              2026-11-14, section 4): each rank is charged its own weights, fixed part, block
//              bytes and record bytes, one block id space covers every rank, and the movable
//              per-request items are placed on the rank with the most room left.
// Example: let ledger = one_budget_pool(&ranks, records, &movable)?;
// =============================================================================

//! **The bookkeeping is `tenta_cache::one_budget::OneBudget`, one per rank**: a rank's budget is what its
//! card has left after its fixed part, its weights and the granule slack of its cached layers' arenas;
//! its records, its blocks and the movable items placed on it are requests to that budget, so the
//! invariant `mapped <= P_effective` and the granule rounding are the type's, not a second ledger's.
//!
//! **Why a second rule beside [`crate::stages::tensor_pool`].** That rule charges every card the
//! busiest rank's weights and the largest block, which is right while every rank is cut alike and
//! wastes room as soon as ranks differ (unequal fixed parts, a split drafter's larger share, a
//! rank whose card has more memory). Under the one-budget pool kind a rank is charged what it
//! really holds:
//!
//! ```text
//! weights(r) + fixed(r) + cached(r) x 2 x granule + records x record(r)   <= free(r)
//! blocks x cached(r) x block_bytes(r) + placed movable bytes(r)           <= what is left
//! ```
//!
//! **One block id space.** A block needs bytes on every rank, so the poorest rank still bounds the
//! pool: the gain is that a rank is charged only its own bytes and that the movable per-request
//! items (drafter rings, snapshot records, the split drafter's larger share) go to the richer
//! ranks. Nothing here is read by an existing pool kind: [`crate::stages::tensor_pool`] and the
//! span rules are untouched, and equal ranks with no movable item answer the same pool as they do.

use std::io;

use tenta_cache::one_budget::{Grant, OneBudget};

use crate::stages::StageDevice;

/// **What one rank of a tensor group costs**, every figure its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankCost {
    /// The card's free memory and the fixed part it is charged before any weight (its own working
    /// set and the group's exchange buffers).
    pub device: StageDevice,
    /// This rank's own weight bytes.
    pub weights: u64,
    /// The cached (full-attention) layers this rank holds blocks of.
    pub cached_layers: u64,
    /// What one block costs this rank for one cached layer.
    pub block_bytes: u64,
    /// What one record (a seat's recurrent state share) costs this rank, before rounding.
    pub record_bytes: u64,
    /// The card's allocation granule; a record and each of a cached layer's two arenas round to it.
    pub granule: u64,
}

/// **The ledger of one rank once the pool is cut.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankShare {
    /// Bytes of this rank's blocks: `blocks x cached_layers x block_bytes`.
    pub block_bytes: u64,
    /// Bytes of this rank's records, each rounded to the granule.
    pub record_bytes: u64,
    /// Bytes of the movable items placed on this rank.
    pub movable_bytes: u64,
    /// What this rank has left.
    pub spare: u64,
}

/// **The group's ledger**: the pool in blocks, each rank's share, and the rank each movable item
/// (in the order given) was placed on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankLedger {
    pub blocks: u64,
    pub ranks: Vec<RankShare>,
    pub placement: Vec<usize>,
}

fn rounded(bytes: u64, granule: u64) -> u64 {
    if granule == 0 {
        bytes
    } else {
        bytes.div_ceil(granule).saturating_mul(granule)
    }
}

/// **A rank's budget `P`**: its free memory less its fixed part, its weights and a granule of rounding
/// for each of its cached layers' two arenas. `None` when the card has no room for them.
fn rank_budget(rank: &RankCost) -> Option<OneBudget> {
    let used = rank
        .device
        .fixed
        .saturating_add(rank.weights)
        .saturating_add(
            rank.cached_layers
                .saturating_mul(2)
                .saturating_mul(rank.granule),
        );
    let p = rank.device.free.checked_sub(used)?;
    Some(OneBudget::new(p, rank.granule.max(1)))
}

fn block_cost(rank: &RankCost, blocks: u64) -> u64 {
    rank.cached_layers
        .saturating_mul(rank.block_bytes)
        .saturating_mul(blocks)
}

/// What a rank's budget leaves once its records and `blocks` blocks are requested, with the grants
/// held (mapped) so the budget answers what is left.
fn charged(rank: &RankCost, records: u64, blocks: u64) -> Option<OneBudget> {
    let mut budget = rank_budget(rank)?;
    for bytes in [
        records.saturating_mul(rounded(rank.record_bytes, rank.granule)),
        block_cost(rank, blocks),
    ] {
        let grant: Grant = budget.request(bytes).ok()?;
        budget.mapped(grant);
    }
    Some(budget)
}

/// **Places each movable item on the rank with the most room left** (largest item first, ties to
/// the lower rank): each item is a request to that rank's budget. Answers the rank of every item in
/// the order given.
///
/// # Errors
///
/// An item no rank has room for, named with its bytes and the most any rank has left.
pub fn place_movable(items: &[u64], budgets: &mut [OneBudget]) -> io::Result<Vec<usize>> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(items.get(index).copied().unwrap_or(0)));
    let mut placement = vec![0_usize; items.len()];
    for index in order {
        let bytes = items.get(index).copied().unwrap_or(0);
        let richest = budgets
            .iter()
            .enumerate()
            .max_by_key(|&(rank, budget)| (budget.free(), std::cmp::Reverse(rank)))
            .map(|(rank, _)| rank);
        let granted = richest.and_then(|rank| {
            budgets.get_mut(rank).and_then(|budget| {
                budget
                    .request(bytes)
                    .ok()
                    .map(|grant| (rank, budget, grant))
            })
        });
        let Some((rank, budget, grant)) = granted else {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!(
                    "a movable item of {bytes} bytes fits no rank (the most any rank has left is {})",
                    budgets.iter().map(OneBudget::free).max().unwrap_or(0)
                ),
            ));
        };
        budget.mapped(grant);
        if let Some(slot) = placement.get_mut(index) {
            *slot = rank;
        }
    }
    Ok(placement)
}

/// The budgets of every rank charged for `records` and `blocks`, and the movable items placed.
fn trial(
    ranks: &[RankCost],
    records: u64,
    blocks: u64,
    movable: &[u64],
) -> Option<(Vec<OneBudget>, Vec<usize>)> {
    let mut budgets = ranks
        .iter()
        .map(|rank| charged(rank, records, blocks))
        .collect::<Option<Vec<_>>>()?;
    let placement = place_movable(movable, &mut budgets).ok()?;
    Some((budgets, placement))
}

/// **The pool, in blocks, of a tensor group under one byte budget a rank, with `records` records on
/// every rank and the `movable` items placed on the richer ranks** (largest pool for which both
/// hold).
///
/// A rank with no cached layer bounds no pool. Fewer blocks leave more room for the movable items,
/// so the largest feasible pool is found by bisection.
///
/// # Errors
///
/// No rank, a rank with no room for its weights, fixed part and records, a group whose movable
/// items fit no rank beside one block, or a pool of no block.
pub fn one_budget_pool(
    ranks: &[RankCost],
    records: u64,
    movable: &[u64],
) -> io::Result<RankLedger> {
    if ranks.is_empty() {
        return Err(io::Error::other("a tensor group of no ranks"));
    }
    for (index, rank) in ranks.iter().enumerate() {
        if charged(rank, records, 0).is_none() {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("rank {index} has no room for its weights, its fixed part and its records"),
            ));
        }
    }
    // the most blocks every rank holds with no movable item
    let ceiling = ranks
        .iter()
        .filter(|rank| rank.cached_layers > 0)
        .filter_map(|rank| {
            let free = charged(rank, records, 0)?.free();
            Some(free / rank.cached_layers.saturating_mul(rank.block_bytes).max(1))
        })
        .min()
        .unwrap_or(u64::MAX);
    if ceiling == u64::MAX {
        let (budgets, placement) = trial(ranks, records, 0, movable)
            .ok_or_else(|| io::Error::other("the movable items fit no rank"))?;
        return Ok(ledger(
            ranks,
            movable,
            &budgets,
            records,
            u64::MAX,
            placement,
        ));
    }
    let (mut low, mut high) = (0_u64, ceiling);
    while low < high {
        let middle = low + (high - low).div_ceil(2);
        if trial(ranks, records, middle, movable).is_some() {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    if low == 0 {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            "a rank of this group has no room for its records, its movable items and one block of cache",
        ));
    }
    let (budgets, placement) = trial(ranks, records, low, movable)
        .ok_or_else(|| io::Error::other("a pool the bisection lost"))?;
    Ok(ledger(ranks, movable, &budgets, records, low, placement))
}

/// **Each rank of a tensor group's cost, from the backend's own `get_tensor_placement` answer** (ABI 23): rank `i`
/// is charged the weights, the exchange, the block bytes and the working set that rank answered, on `devices[i]`'s own
/// free memory and one-card fixed part moved by the group's difference and charged its exchange (the answer's working set less
/// `devices[0].fixed` without `first_headroom`, the one-card figure of the same model, so a card whose own report
/// differs keeps that difference). A record is not a figure of the answer: a rank's recurrent state is part of its
/// working set, so `record_bytes` is zero and the caller asks for no records.
///
/// # Errors
///
/// An answer for another number of ranks than there are cards.
pub fn ranks_of_placement(
    answer: &[tenta_device::plugin::repr::TensorPlacementRepr],
    devices: &[StageDevice],
    first_headroom: u64,
    cached_layers: u64,
    granule: u64,
) -> io::Result<Vec<RankCost>> {
    if answer.len() != devices.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "a tensor group of {} cards answered for {} ranks",
                devices.len(),
                answer.len()
            ),
        ));
    }
    let first = devices
        .first()
        .map_or(0, |device| device.fixed.saturating_sub(first_headroom));
    Ok(answer
        .iter()
        .zip(devices)
        .map(|(rank, device)| RankCost {
            device: StageDevice {
                free: device.free,
                fixed: (i128::from(device.fixed)
                    + i128::from(rank.working_budgeted)
                    + i128::from(rank.exchange_bytes)
                    - i128::from(first))
                .clamp(0, i128::from(u64::MAX)) as u64,
            },
            weights: rank.weight_bytes,
            cached_layers,
            block_bytes: rank.cache_bytes_per_block,
            record_bytes: 0,
            granule,
        })
        .collect())
}

/// Each rank's share of a cut pool.
fn ledger(
    ranks: &[RankCost],
    movable: &[u64],
    budgets: &[OneBudget],
    records: u64,
    blocks: u64,
    placement: Vec<usize>,
) -> RankLedger {
    let shares = ranks
        .iter()
        .enumerate()
        .map(|(index, rank)| RankShare {
            block_bytes: if blocks == u64::MAX {
                0
            } else {
                block_cost(rank, blocks)
            },
            record_bytes: records.saturating_mul(rounded(rank.record_bytes, rank.granule)),
            movable_bytes: placement
                .iter()
                .zip(movable)
                .filter(|&(&rank, _)| rank == index)
                .map(|(_, &bytes)| bytes)
                .sum(),
            spare: budgets.get(index).map_or(0, OneBudget::free),
        })
        .collect();
    RankLedger {
        blocks,
        ranks: shares,
        placement,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::tensor_pool;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn rank(free: u64, fixed: u64, weights: u64) -> RankCost {
        RankCost {
            device: StageDevice { free, fixed },
            weights,
            cached_layers: 16,
            block_bytes: 64 << 10,
            record_bytes: 40_697_856,
            granule: 2 * MIB,
        }
    }

    /// Equal ranks and nothing movable answer the pool the busiest-rank rule answers, once the
    /// records are taken out of both.
    #[test]
    fn equal_ranks_cut_the_pool_the_existing_rule_cuts() {
        let ranks = [rank(8 * GIB, 100 * MIB, 3 * GIB); 2];
        let ledger = one_budget_pool(&ranks, 0, &[]).unwrap();
        let existing = tensor_pool(
            &[3 * GIB, 3 * GIB],
            0,
            16,
            (64 << 10, 2 * MIB),
            &[ranks[0].device, ranks[1].device],
        )
        .unwrap();
        assert_eq!(ledger.blocks, existing);
        assert!(ledger.placement.is_empty());
    }

    /// A rank is charged its own weights: the rank with fewer weights on a card with the same
    /// free memory is not bounded by the busier one's, so a richer card for the busier rank lifts
    /// the pool the busiest-rank rule would have cut at the poorer card.
    #[test]
    fn each_rank_is_charged_its_own_weights() {
        let busy = rank(8 * GIB, 100 * MIB, 4 * GIB);
        let light = rank(6 * GIB, 100 * MIB, 3 * GIB);
        let own = one_budget_pool(&[busy, light], 0, &[]).unwrap();
        let existing = tensor_pool(
            &[4 * GIB, 3 * GIB],
            0,
            16,
            (64 << 10, 2 * MIB),
            &[busy.device, light.device],
        )
        .unwrap();
        assert!(own.blocks > existing, "{} against {existing}", own.blocks);
        // each rank's own room bounds it: neither exceeds what it has
        for (cost, share) in [busy, light].iter().zip(&own.ranks) {
            assert!(share.block_bytes <= rank_budget(cost).unwrap().p());
        }
    }

    /// Records are charged to each rank in whole granules, and a rank's own block bytes differ.
    #[test]
    fn records_and_blocks_are_each_ranks_own() {
        let mut thin = rank(8 * GIB, 100 * MIB, 3 * GIB);
        thin.block_bytes = 32 << 10;
        thin.record_bytes = 40 * MIB + 1;
        let wide = rank(8 * GIB, 100 * MIB, 3 * GIB);
        let ledger = one_budget_pool(&[thin, wide], 4, &[]).unwrap();
        assert_eq!(ledger.ranks[0].record_bytes, 4 * 42 * MIB);
        assert_eq!(
            ledger.ranks[1].record_bytes,
            4 * rounded(40_697_856, 2 * MIB)
        );
        // the wide-block rank bounds the pool
        let bound = charged(&wide, 4, 0).unwrap().free() / (16 * (64 << 10));
        assert_eq!(ledger.blocks, bound);
    }

    /// Movable items go to the richer rank, largest first, and shrink the pool only as far as the
    /// ranks' room demands.
    #[test]
    fn movable_items_go_to_the_richer_rank() {
        let poor = rank(6 * GIB, 100 * MIB, 3 * GIB);
        let rich = rank(10 * GIB, 100 * MIB, 3 * GIB);
        let items = [GIB, 2 * GIB, 512 * MIB];
        let ledger = one_budget_pool(&[poor, rich], 0, &items).unwrap();
        // the rich rank has 4 GiB more room than the poor one: all items (3.5 GiB) fit there,
        // so the pool is the poor rank's, as with no item
        let bare = one_budget_pool(&[poor, rich], 0, &[]).unwrap();
        assert_eq!(ledger.blocks, bare.blocks);
        assert_eq!(ledger.placement, vec![1, 1, 1]);
        assert_eq!(ledger.ranks[1].movable_bytes, 3 * GIB + 512 * MIB);
        assert_eq!(ledger.ranks[0].movable_bytes, 0);
        // items that cannot all sit on the rich rank shrink the pool, never past a rank's room
        let heavy = [5 * GIB, 2 * GIB];
        let squeezed = one_budget_pool(&[poor, rich], 0, &heavy);
        let squeezed = squeezed.unwrap();
        assert!(squeezed.blocks < bare.blocks);
        for (cost, share) in [poor, rich].iter().zip(&squeezed.ranks) {
            assert_eq!(
                share.block_bytes + share.movable_bytes + share.spare,
                rank_budget(cost).unwrap().p() - share.record_bytes
            );
        }
        // one more block than the answer would not fit beside the heavy items
        let one_more = squeezed.blocks + 1;
        let mut budgets = [poor, rich]
            .iter()
            .map(|cost| charged(cost, 0, one_more).unwrap_or_else(|| rank_budget(cost).unwrap()))
            .collect::<Vec<_>>();
        assert!(place_movable(&heavy, &mut budgets).is_err());
    }

    /// An item no rank holds, a rank with no room for its records and an empty group are refused
    /// by name.
    #[test]
    fn what_fits_no_rank_is_refused() {
        let ranks = [rank(4 * GIB, 100 * MIB, 3 * GIB); 2];
        assert!(one_budget_pool(&ranks, 0, &[8 * GIB]).is_err());
        assert!(one_budget_pool(&ranks, 100, &[]).is_err());
        assert!(one_budget_pool(&[], 0, &[]).is_err());
        let mut small = [OneBudget::new(MIB, MIB), OneBudget::new(MIB, MIB)];
        let error = place_movable(&[GIB], &mut small).unwrap_err();
        assert!(error.to_string().contains("fits no rank"));
    }

    /// A group whose ranks cache nothing bounds no pool but still places its items.
    #[test]
    fn ranks_without_cache_bound_no_pool() {
        let mut none = rank(4 * GIB, 100 * MIB, GIB);
        none.cached_layers = 0;
        let ledger = one_budget_pool(&[none, none], 0, &[GIB]).unwrap();
        assert_eq!(ledger.blocks, u64::MAX);
        assert_eq!(ledger.placement.len(), 1);
    }

    fn answered(
        weights: u64,
        exchange: u64,
        working: u64,
    ) -> tenta_device::plugin::repr::TensorPlacementRepr {
        tenta_device::plugin::repr::TensorPlacementRepr {
            weight_bytes: weights,
            exchange_bytes: exchange,
            working_budgeted: working,
            cache_bytes_per_block: 16 << 10,
            ..tenta_device::plugin::repr::TensorPlacementRepr::UNWRITTEN
        }
    }

    /// **The backend's own answer feeds the ledger rank by rank**: for the symmetric ranks of the 27B on four
    /// cards, one of them holding the drafter's body, the pool is the pool the busiest-rank rule cuts (the ranks
    /// are equal, so no rank is charged less than the rule charged it), and the ledger names the room the other
    /// ranks keep. **Mutation caught:** the exchange left out of a rank's fixed part, the first rank's working set
    /// charged to every rank, a rank's own weights replaced by another's.
    #[test]
    fn symmetric_ranks_with_an_unequal_drafter_cut_the_existing_rules_pool_to_a_granule() {
        let answer = vec![answered(6 * GIB, GIB, 700 * MIB); 4];
        let drafter = [3_453_387_040_u64, 536_388_384, 536_388_384, 536_388_384];
        let devices: Vec<StageDevice> = drafter
            .iter()
            .map(|held| StageDevice {
                free: 23 * GIB - held,
                fixed: 700 * MIB + 100 * MIB,
            })
            .collect();
        let costs = ranks_of_placement(&answer, &devices, 100 * MIB, 16, 2 * MIB).unwrap();
        assert!(
            costs
                .iter()
                .all(|cost| cost.device.fixed == 800 * MIB + GIB)
        );
        let ledger = one_budget_pool(&costs, 0, &[]).unwrap();
        let existing = tensor_pool(&[6 * GIB; 4], GIB, 16, (16 << 10, 2 * MIB), &devices).unwrap();
        // the blocks of a rank are one request to its budget, rounded up to a granule once: never more than the
        // existing rule's, at most that granule's blocks fewer
        assert!(
            ledger.blocks <= existing && existing - ledger.blocks <= 2 * MIB / (16 * (16 << 10))
        );
        // rank 0 holds the drafter's body, so it is the rank that bounds the pool and the others keep the difference
        let kept: Vec<u64> = ledger.ranks.iter().map(|rank| rank.spare).collect();
        assert!(kept[0] < kept[1] && kept[1] == kept[2] && kept[2] == kept[3]);
        assert!(kept[1] - kept[0] >= drafter[0] - drafter[1] - 2 * MIB);
    }

    /// **Ranks that answer differently are charged what they answered**, and an answer for another number of
    /// ranks than cards is refused. **Mutation caught:** the pool of the first rank alone.
    #[test]
    fn ranks_that_answer_differently_are_charged_their_own() {
        let device = StageDevice {
            free: 8 * GIB,
            fixed: 100 * MIB,
        };
        let answer = [
            answered(4 * GIB, 0, 100 * MIB),
            answered(2 * GIB, 0, 100 * MIB),
        ];
        let costs = ranks_of_placement(&answer, &[device, device], 0, 16, 2 * MIB).unwrap();
        assert_eq!([costs[0].weights, costs[1].weights], [4 * GIB, 2 * GIB]);
        let pool = one_budget_pool(&costs, 0, &[]).unwrap();
        let busiest =
            tensor_pool(&[4 * GIB; 2], 0, 16, (16 << 10, 2 * MIB), &[device, device]).unwrap();
        assert_eq!(
            pool.blocks, busiest,
            "the busier rank bounds the pool either way"
        );
        assert!(pool.ranks[1].spare > pool.ranks[0].spare);
        assert!(ranks_of_placement(&answer, &[device], 0, 16, 2 * MIB).is_err());
    }
}
