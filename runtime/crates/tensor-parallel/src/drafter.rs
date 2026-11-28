// =============================================================================
// File: drafter.rs
// Description: Where a speculative drafter runs in a tensor-parallel group of any size (ADR-0049
//              decision 7, slice S24-10): its body on the last rank, its vocabulary head split by
//              the head's own rows over every card and gathered to the drafter's card, its
//              feed-forwards over at most two cards (rank zero and the drafter's), and which card
//              raises and which waits on each handoff of a split draft. One rule for the host
//              (which card the drafter loads on), the planner and the backend (which card drafts
//              and which help), each refusing by name where its card differs.
// Example: assert_eq!(tenta_tensor_parallel::drafter::drafter_rank(4)?, 3);
// =============================================================================

//! **The drafter of a tensor group** (ADR-0049 decision 7).
//!
//! - **Body.** On the group's last rank, [`drafter_rank`] — the card the host loads the drafter
//!   on, and the card the backend attaches it to. A span of pipeline stages keeps its drafter on its
//!   last stage by the same function.
//! - **Head.** Split by the target head's own rows over every card (`partition::head_tiles`, the
//!   share a pass's head reads), gathered to the drafter's card only: a draft's proposals are
//!   scanned there, so no other card needs whole rows. A row of logits depends on its own weights
//!   alone, so every proposal is the one the drafter's card alone computes over the same head.
//! - **Feed-forwards.** Over at most two cards until measured otherwise: the drafter's and rank
//!   zero ([`feed_forward_helper`]), the pair's split for any group. Every card past those two
//!   helps with the head alone.
//!
//! **The handoffs** ([`DraftSignal`], [`raisers`], [`waiters`]): the drafter hands its proposal
//! rows' tile to every helper; each helper hands back its share of the head; a split feed-forward
//! meets twice a layer between its two cards. Every signal has its raisers on one side and its
//! waiters on the other, and no card waits on a signal it raises.

use crate::error::{TensorParallelError, TensorParallelResult};
use crate::partition::MAX_TENSOR_RANKS;

/// **The rank a group of `ranks` cards keeps its drafter on**: the last, the card the host's
/// drafter door opens (multi-GPU slice E2) for a tensor group as for a span of stages.
///
/// # Errors
///
/// A group outside `1..=`[`MAX_TENSOR_RANKS`] cards.
pub fn drafter_rank(ranks: usize) -> TensorParallelResult<usize> {
    admit(ranks)?;
    Ok(ranks - 1)
}

/// **The card that shares the drafter's feed-forwards**, beside the drafter's: rank zero for any
/// group of two or more cards, none for one card.
///
/// # Errors
///
/// A group outside `1..=`[`MAX_TENSOR_RANKS`] cards.
pub fn feed_forward_helper(ranks: usize) -> TensorParallelResult<Option<usize>> {
    admit(ranks)?;
    Ok((ranks >= 2).then_some(0))
}

/// **What a card does in a split draft.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftRole {
    /// Runs the drafter's body, its share of the head, and scans the gathered rows.
    Drafter,
    /// Computes its share of the head into the drafter's rows; `feed_forward` when it also
    /// computes half of every drafter layer's feed-forward.
    Helper { feed_forward: bool },
}

/// **The role of `rank` in a split draft of a group of `ranks` cards.**
///
/// # Errors
///
/// A group of fewer than two cards (one card drafts alone) or more than [`MAX_TENSOR_RANKS`], or a
/// rank outside it.
pub fn draft_role(rank: usize, ranks: usize) -> TensorParallelResult<DraftRole> {
    admit(ranks)?;
    if ranks < 2 {
        return Err(TensorParallelError::GroupSize {
            ranks,
            limit: MAX_TENSOR_RANKS,
        });
    }
    if rank >= ranks {
        return Err(TensorParallelError::RankOutsideGroup { rank, ranks });
    }
    Ok(if rank == drafter_rank(ranks)? {
        DraftRole::Drafter
    } else {
        DraftRole::Helper {
            feed_forward: feed_forward_helper(ranks)? == Some(rank),
        }
    })
}

/// **The kinds of handoff a split draft makes.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftSignal {
    /// The proposal rows' tile has landed on every helper (raised by the drafter).
    Tile,
    /// This helper's share of the head has landed in the drafter's rows (raised by every helper;
    /// the drafter's scans wait on all of them).
    Head,
    /// A split feed-forward's handoff of one layer, raised by the drafter (`by_drafter`) or by its
    /// feed-forward helper.
    FeedForward { by_drafter: bool },
    /// **A drafter split over the group** (TF-P02-104 S4, DSpine): this card's partial of one of a
    /// layer's two residual sums has landed in every other card's slot. Every card raises it and
    /// every card waits on every other's, so each sums the group's partials in rank order.
    Exchange,
}

/// **A set of the ranks of one group**, one bit a rank (a group has at most [`MAX_TENSOR_RANKS`]
/// = 64 cards): what [`raisers`] and [`waiters`] answer, without an allocation a draft (review L3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankSet(u64);

impl RankSet {
    fn one(rank: usize) -> Self {
        Self(1 << rank)
    }

    /// Every rank of `0..ranks`.
    fn all(ranks: usize) -> Self {
        Self(if ranks >= 64 {
            u64::MAX
        } else {
            (1 << ranks) - 1
        })
    }

    /// Every rank of `0..ranks` but `except`.
    fn all_but(ranks: usize, except: usize) -> Self {
        let all = if ranks >= 64 {
            u64::MAX
        } else {
            (1 << ranks) - 1
        };
        Self(all & !(1 << except))
    }

    /// Whether `rank` is in the set.
    #[must_use]
    pub const fn contains(self, rank: usize) -> bool {
        rank < 64 && self.0 & (1 << rank) != 0
    }

    /// Whether the set holds no rank.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The ranks, in rank order.
    pub fn iter(self) -> impl Iterator<Item = usize> {
        (0..64).filter(move |rank| self.contains(*rank))
    }
}

/// **The cards that raise `signal`** in a split draft of `ranks` cards.
///
/// # Errors
///
/// As [`draft_role`].
pub fn raisers(signal: DraftSignal, ranks: usize) -> TensorParallelResult<RankSet> {
    let drafter = drafter_rank(ranks)?;
    draft_role(0, ranks)?;
    Ok(match signal {
        DraftSignal::Tile | DraftSignal::FeedForward { by_drafter: true } => RankSet::one(drafter),
        DraftSignal::Head => RankSet::all_but(ranks, drafter),
        DraftSignal::FeedForward { by_drafter: false } => {
            feed_forward_helper(ranks)?.map_or(RankSet::default(), RankSet::one)
        }
        DraftSignal::Exchange => RankSet::all(ranks),
    })
}

/// **The cards that wait on `signal`** in a split draft of `ranks` cards: the tile's every helper,
/// the head's the drafter, a feed-forward handoff the other card of the two.
///
/// # Errors
///
/// As [`draft_role`].
pub fn waiters(signal: DraftSignal, ranks: usize) -> TensorParallelResult<RankSet> {
    let drafter = drafter_rank(ranks)?;
    draft_role(0, ranks)?;
    Ok(match signal {
        DraftSignal::Tile => RankSet::all_but(ranks, drafter),
        DraftSignal::Head | DraftSignal::FeedForward { by_drafter: false } => RankSet::one(drafter),
        DraftSignal::FeedForward { by_drafter: true } => {
            feed_forward_helper(ranks)?.map_or(RankSet::default(), RankSet::one)
        }
        DraftSignal::Exchange => RankSet::all(ranks),
    })
}

fn admit(ranks: usize) -> TensorParallelResult<()> {
    if (1..=MAX_TENSOR_RANKS).contains(&ranks) {
        Ok(())
    } else {
        Err(TensorParallelError::GroupSize {
            ranks,
            limit: MAX_TENSOR_RANKS,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The pair is today's split draft**: the drafter on the second card, the first sharing its
    /// head and feed-forwards; past a pair the drafter stays last, rank zero shares the
    /// feed-forwards, every other card the head alone.
    ///
    /// **Mutation caught:** the drafter moved off the last rank (the host would load it on another
    /// card than the backend attaches it to), or a middle rank given the feed-forwards.
    #[test]
    fn the_drafter_is_last_and_rank_zero_shares_its_feed_forwards() {
        assert_eq!(drafter_rank(1), Ok(0));
        assert_eq!(feed_forward_helper(1), Ok(None));
        assert_eq!(drafter_rank(2), Ok(1));
        assert_eq!(
            draft_role(0, 2),
            Ok(DraftRole::Helper { feed_forward: true })
        );
        assert_eq!(draft_role(1, 2), Ok(DraftRole::Drafter));
        for ranks in 3..=MAX_TENSOR_RANKS {
            assert_eq!(drafter_rank(ranks), Ok(ranks - 1));
            assert_eq!(
                draft_role(0, ranks),
                Ok(DraftRole::Helper { feed_forward: true })
            );
            for rank in 1..ranks - 1 {
                assert_eq!(
                    draft_role(rank, ranks),
                    Ok(DraftRole::Helper {
                        feed_forward: false
                    })
                );
            }
            assert_eq!(draft_role(ranks - 1, ranks), Ok(DraftRole::Drafter));
        }
        // the widest group's sets, one bit a rank (review L3)
        let head = raisers(DraftSignal::Head, MAX_TENSOR_RANKS).expect("raisers");
        assert_eq!(head.iter().count(), MAX_TENSOR_RANKS - 1);
        assert!(!head.contains(MAX_TENSOR_RANKS - 1) && head.contains(0));
        assert!(!head.contains(MAX_TENSOR_RANKS));
        assert_eq!(
            waiters(DraftSignal::Head, 3)
                .expect("waiters")
                .iter()
                .collect::<Vec<_>>(),
            vec![2]
        );
        assert!(drafter_rank(0).is_err());
        assert!(drafter_rank(MAX_TENSOR_RANKS + 1).is_err());
        assert!(draft_role(0, 1).is_err());
        assert!(draft_role(3, 3).is_err());
    }

    /// **A split draft of every group size runs to its end**: each card's sequence of segments
    /// (the drafter's: hand out the tile after its layers, wait for every share of the head; a
    /// helper's: wait for the tile, raise its share; the feed-forward's four handoffs a layer
    /// between rank zero and the drafter), run as queues that wait on the signals they name,
    /// completes on every card. No signal is waited on by a card that raises it, and every waited
    /// signal has a raiser.
    ///
    /// **Mutation caught:** a helper waiting on the head's signal (a cycle: the drafter waits on it
    /// too), the tile raised by a helper, a feed-forward handoff raised by a card past the two.
    /// **A split drafter's exchange is raised and awaited by every card**: each card's partial goes to
    /// every other, so each waits on every other's signal and never on its own (the link filters a
    /// card's own rank out of what it waits on).
    ///
    /// **Mutation caught:** the exchange raised by the drafter alone (the other cards would sum before
    /// its partial landed), or awaited by one card.
    #[test]
    fn a_split_drafters_exchange_is_every_cards() {
        for ranks in 2..=MAX_TENSOR_RANKS {
            let raised = raisers(DraftSignal::Exchange, ranks).expect("raisers");
            let waited = waiters(DraftSignal::Exchange, ranks).expect("waiters");
            assert!((0..ranks).all(|rank| raised.contains(rank) && waited.contains(rank)));
            assert!(!raised.contains(ranks) && !waited.contains(ranks));
        }
    }

    #[test]
    fn a_split_draft_of_every_group_completes_on_every_card() {
        type Step = (Option<(DraftSignal, usize)>, Option<(DraftSignal, usize)>);
        let layers = 5;
        for ranks in 2..=MAX_TENSOR_RANKS {
            for signal in [
                DraftSignal::Tile,
                DraftSignal::Head,
                DraftSignal::FeedForward { by_drafter: true },
                DraftSignal::FeedForward { by_drafter: false },
            ] {
                let raised = raisers(signal, ranks).expect("raisers");
                let waited = waiters(signal, ranks).expect("waiters");
                assert!(
                    !raised.is_empty() && !waited.is_empty(),
                    "{signal:?} at {ranks}"
                );
                assert!(
                    waited.iter().all(|rank| !raised.contains(rank)),
                    "{signal:?} at {ranks}: a card waits on its own signal"
                );
            }
            // each card's segments: (what it waits on before, what it raises after); a signal is
            // (kind, layer)
            let drafter = drafter_rank(ranks).expect("drafter");
            let mut queues: Vec<Vec<Step>> = vec![Vec::new(); ranks];
            let mlp_in = |layer: usize| (DraftSignal::FeedForward { by_drafter: true }, 2 * layer);
            let mlp_back =
                |layer: usize| (DraftSignal::FeedForward { by_drafter: true }, 2 * layer + 1);
            let helper_half =
                |layer: usize| (DraftSignal::FeedForward { by_drafter: false }, 2 * layer);
            let helper_down = |layer: usize| {
                (
                    DraftSignal::FeedForward { by_drafter: false },
                    2 * layer + 1,
                )
            };
            for layer in 0..layers {
                // the drafter: input out; wait the helper's activation, raise its own; wait the
                // helper's down rows
                queues[drafter].push((None, Some(mlp_in(layer))));
                queues[drafter].push((Some(helper_half(layer)), Some(mlp_back(layer))));
                queues[drafter].push((Some(helper_down(layer)), None));
                queues[0].push((Some(mlp_in(layer)), Some(helper_half(layer))));
                queues[0].push((Some(mlp_back(layer)), Some(helper_down(layer))));
            }
            queues[drafter].push((None, Some((DraftSignal::Tile, 0))));
            queues[drafter].push((Some((DraftSignal::Head, 0)), None));
            for (rank, queue) in queues.iter_mut().enumerate() {
                if rank != drafter {
                    queue.push((Some((DraftSignal::Tile, 0)), Some((DraftSignal::Head, 0))));
                }
            }
            // raised[(signal, index)] = the cards that raised it
            let mut raised: Vec<((DraftSignal, usize), usize)> = Vec::new();
            let mut at = vec![0; ranks];
            loop {
                let mut moved = false;
                for rank in 0..ranks {
                    while let Some((wait, raise)) = queues[rank].get(at[rank]).copied() {
                        let open = wait.is_none_or(|signal| {
                            raisers(signal.0, ranks)
                                .expect("raisers")
                                .iter()
                                .all(|by| raised.contains(&(signal, by)))
                        });
                        if !open {
                            break;
                        }
                        if let Some(signal) = raise {
                            assert!(
                                raisers(signal.0, ranks).expect("raisers").contains(rank),
                                "rank {rank} raises {signal:?}, which is not its own at {ranks}"
                            );
                            raised.push((signal, rank));
                        }
                        at[rank] += 1;
                        moved = true;
                    }
                }
                if !moved {
                    break;
                }
            }
            for rank in 0..ranks {
                assert_eq!(
                    at[rank],
                    queues[rank].len(),
                    "rank {rank} of {ranks} stopped"
                );
            }
        }
    }
}
