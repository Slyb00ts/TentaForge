// =============================================================================
// File: execute/chain.rs
// Description: Reuse the weights of an unchanged ordered chain of prefix handles.
// Example: cargo test -p tenta-serving requests_behind
// =============================================================================

//! The watermark asks once about the entire cache and once about the first
//! handles that cover a gap. On a full pool both questions recur between
//! successive tokens. Only the radix tree and the paths still mapped on
//! idle seats enter the weight of an ordered chain. The backend still
//! prices every handle, and eligibility and the gap are always read anew.

use super::ExecutorFlowRuntime;
use crate::prefix_cache::{BlockKey, PrefixScope, SharedPrefixes};
use std::collections::BTreeMap;

/// No token arrays or tree nodes survive a walk. A seat gets a new use
/// stamp when its path is replaced. A refused open may restore just a
/// prefix with the old stamp, so the length matters too.
type IdlePath = (usize, u64, usize, (PrefixScope, BlockKey));

#[derive(Default)]
pub(super) struct History {
    changes: u64,
    idle: Vec<IdlePath>,
    /// Handle and cumulative positions after each prefix of the chain.
    weights: Vec<(u64, usize)>,
    /// The shortest chain in which a handle holds a freed block. A
    /// shorter walk must not inherit the rest of the chain's holders.
    holders: BTreeMap<u64, usize>,
}

/// The part of the last chain visited so far, and a live weighing only
/// if this question takes a different path or extends the last one.
pub(super) struct ChainWalk {
    history: History,
    through: usize,
    live: Option<tenta_cache::ChainWeighing>,
}

impl ExecutorFlowRuntime {
    pub(super) fn start_chain(&self, tree: &SharedPrefixes) -> ChainWalk {
        let changes = tree.changes();
        let mut history = self.chain_history.take();
        let idle: Vec<_> = match (self.residency.try_borrow(), self.active.try_borrow()) {
            (Ok(seats), Ok(active)) => seats
                .iter()
                .enumerate()
                .filter(|(index, _)| !active.get(*index).copied().unwrap_or(false))
                .filter_map(|(index, held)| {
                    let held = held.as_ref()?;
                    Some((
                        index,
                        held.stamp,
                        held.tokens.len(),
                        self.prefix_key(held.wrote)?,
                    ))
                })
                .collect(),
            _ => Vec::new(),
        };
        if history.changes != changes
            || changes == u64::MAX
            || history.idle != idle
            || idle.iter().any(|(_, stamp, _, _)| *stamp == u64::MAX)
        {
            history = History {
                changes,
                idle,
                ..History::default()
            };
        }
        ChainWalk {
            history,
            through: 0,
            live: None,
        }
    }

    fn weigh_idle(&self, tree: &SharedPrefixes, idle: &[IdlePath]) -> tenta_cache::ChainWeighing {
        #[cfg(test)]
        self.chain_walks.set(self.chain_walks.get() + 1);
        let Ok(seats) = self.residency.try_borrow() else {
            return tree.weigh_chain(&[]);
        };
        let mapped: Vec<_> = idle
            .iter()
            .filter_map(|&(index, _, _, key)| {
                let held = seats.get(index)?.as_ref()?;
                Some((key, held.tokens.as_slice()))
            })
            .collect();
        tree.weigh_chain(&mapped)
    }

    #[cfg(test)]
    pub(crate) fn chain_walks_for_test(&self) -> usize {
        self.chain_walks.get()
    }
}

impl ChainWalk {
    pub(super) fn weigh(
        &mut self,
        runtime: &ExecutorFlowRuntime,
        tree: &SharedPrefixes,
        handle: u64,
    ) -> usize {
        let past = &mut self.history;
        if let Some(&(same, positions)) = past.weights.get(self.through)
            && handle == same
        {
            self.through += 1;
            return positions;
        }
        // The first different handle invalidates the entire suffix.
        // Rebuild the common prefix once before adding the new handle.
        let live = self.live.get_or_insert_with(|| {
            past.weights.truncate(self.through);
            past.holders.retain(|_, first| *first <= self.through);
            let mut weighing = runtime.weigh_idle(tree, &past.idle);
            for &(previous, _) in &past.weights {
                tree.weigh_into(&mut weighing, previous);
            }
            weighing
        });
        let positions = tree.weigh_into(live, handle);
        self.through += 1;
        past.weights.push((handle, positions));
        let holders = live.holders();
        if holders.len() > past.holders.len() {
            // A newly freed block has to include the new handle. Most
            // steps therefore add just this one. Only the step that
            // frees an earlier handle's blocks needs to find the others.
            if holders.contains(&handle) {
                past.holders.entry(handle).or_insert(self.through);
            }
            if holders.len() > past.holders.len() {
                for &holder in holders {
                    past.holders.entry(holder).or_insert(self.through);
                }
            }
        }
        positions
    }

    pub(super) fn finish(self, runtime: &ExecutorFlowRuntime, chosen: &mut Vec<(u64, usize)>) {
        let mut present: Vec<_> = chosen.iter().map(|&(handle, _)| handle).collect();
        present.sort_unstable();
        for (&holder, &first) in &self.history.holders {
            if first <= self.through && present.binary_search(&holder).is_err() {
                chosen.push((holder, 0));
            }
        }
        runtime.chain_history.set(self.history);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execute::SeatResidency;
    use crate::prefix_cache::SHARED_BLOCK_TOKENS as BLOCK;
    use crate::tests::chain_runtime;

    fn weigh(runtime: &ExecutorFlowRuntime, handles: &[u64]) -> (Vec<usize>, Vec<u64>) {
        let tree = runtime.shared.borrow();
        let mut walk = runtime.start_chain(&tree);
        let mut chosen = Vec::new();
        let weights = handles
            .iter()
            .map(|&h| walk.weigh(runtime, &tree, h))
            .collect();
        walk.finish(runtime, &mut chosen);
        (weights, chosen.into_iter().map(|(h, _)| h).collect())
    }

    /// A step can free the blocks of more than one earlier holder.
    /// Prices and a backend's extra choices are fresh even on a hit.
    #[test]
    fn cached_prefixes_price_the_same_handles_as_a_fresh_walk() {
        let (runtime, owner) = chain_runtime();
        let key = runtime.prefix_key(owner).expect("a root");
        let mut tree = runtime.shared.borrow_mut();
        tree.attaching_at_own_end();
        for (h, branch, depth) in [(9, 1, 1), (6, 1, 2), (3, 1, 3), (2, 2, 1), (7, 3, 1)] {
            let path = vec![branch; depth * BLOCK];
            assert!(tree.published(key, &path, h).is_empty());
        }
        drop(tree);
        let tree = runtime.shared.borrow();
        let orders = [[9, 6, 3, 2, 7], [9, 6, 7, 2, 3], [3, 6, 2, 9, 7]];
        for order in orders {
            for len in [5, 1, 4, 3, 2, 5] {
                let mut walk = runtime.start_chain(&tree);
                let mut fresh = tree.weigh_chain(&[]);
                for &h in &order[..len] {
                    assert_eq!(
                        walk.weigh(&runtime, &tree, h),
                        tree.weigh_into(&mut fresh, h)
                    );
                }
                // A spill and an independently priced handle already
                // have a place. Earlier holders follow in tree order.
                let mut got = vec![(11, BLOCK), (order[len - 1], 2 * BLOCK)];
                let mut expected = got.clone();
                for &h in fresh.holders() {
                    if !expected.iter().any(|&(present, _)| present == h) {
                        expected.push((h, 0));
                    }
                }
                walk.finish(&runtime, &mut got);
                assert_eq!(got, expected, "order {order:?}, length {len}");
            }
        }
        assert_eq!(runtime.chain_walks_for_test(), orders.len());
    }

    /// The second handle unlocks the first one's blocks. The last handle
    /// branches from their common root. Taking the short prefix of a
    /// previous weighing must not release any of the later holders.
    #[test]
    fn shorter_and_reordered_chains_keep_only_their_own_holders() {
        let (runtime, owner) = chain_runtime();
        let key = runtime.prefix_key(owner).expect("a root");
        let mut tree = runtime.shared.borrow_mut();
        tree.attaching_at_own_end();
        let a = vec![1; 2 * BLOCK];
        let b = vec![2; BLOCK];
        assert!(tree.published(key, &a[..BLOCK], 1).is_empty());
        assert!(tree.published(key, &a, 2).is_empty());
        assert!(tree.published(key, &b, 3).is_empty());
        drop(tree);

        let all = (vec![0, 2 * BLOCK, 3 * BLOCK], vec![1, 2, 3]);
        assert_eq!(weigh(&runtime, &[1, 2, 3]), all);
        assert_eq!(weigh(&runtime, &[1]), (vec![0], vec![]));
        assert_eq!(weigh(&runtime, &[1, 2]), (vec![0, 2 * BLOCK], vec![1, 2]));
        assert_eq!(weigh(&runtime, &[1, 2, 3]), all);
        assert_eq!(runtime.chain_walks_for_test(), 1);
        assert_eq!(weigh(&runtime, &[1, 3]), (vec![0, BLOCK], vec![3]));
        assert_eq!(
            weigh(&runtime, &[1, 3, 2]),
            (vec![0, BLOCK, 3 * BLOCK], vec![1, 2, 3])
        );
        assert_eq!(
            weigh(&runtime, &[2, 1]),
            (vec![BLOCK, 2 * BLOCK], vec![1, 2])
        );
        runtime.shared.borrow_mut().forget(1);
        assert_eq!(weigh(&runtime, &[2]), (vec![2 * BLOCK], vec![2]));
    }

    /// Releasing a pinned handle can grow the candidate list without a
    /// tree change. Blocks shared with a pinned descendant stay in use
    /// until the descendant is eligible as well.
    #[test]
    fn releasing_a_pin_can_extend_an_unchanged_tree() {
        let (runtime, owner) = chain_runtime();
        let key = runtime.prefix_key(owner).expect("a root");
        let path = vec![1; 2 * BLOCK];
        let mut tree = runtime.shared.borrow_mut();
        tree.attaching_at_own_end();
        assert!(tree.published(key, &path[..BLOCK], 1).is_empty());
        assert!(tree.published(key, &path, 2).is_empty());
        drop(tree);
        let room = || {
            let candidates = runtime.shared.borrow().room_candidates();
            weigh(&runtime, &candidates)
        };
        let full = (vec![0, 2 * BLOCK], vec![1, 2]);
        assert_eq!(room(), full);
        runtime.shared.borrow_mut().attached(2, 2 * BLOCK);
        assert_eq!(room(), (vec![0], vec![]));
        let tick = runtime.shared.borrow().changes();
        runtime.shared.borrow_mut().released(2);
        assert_eq!(runtime.shared.borrow().changes(), tick);
        assert_eq!(room(), full);
        runtime.shared.borrow_mut().attached(1, BLOCK);
        assert_eq!(room(), (vec![BLOCK], vec![2]));
        runtime.shared.borrow_mut().released(1);
        assert_eq!(room(), (vec![BLOCK, 2 * BLOCK], vec![1, 2]));
    }

    /// An idle seat protects only the blocks it still maps. A failed
    /// open can restore a shorter path without changing its use stamp.
    #[test]
    fn a_cut_or_replaced_idle_path_is_weighed_again() {
        let (runtime, owner) = chain_runtime();
        let key = runtime.prefix_key(owner).expect("a root");
        let tokens = vec![1; 2 * BLOCK];
        assert!(
            runtime
                .shared
                .borrow_mut()
                .published(key, &tokens, 1)
                .is_empty()
        );
        let all = (vec![2 * BLOCK], vec![1]);
        assert_eq!(weigh(&runtime, &[1]), all);
        *runtime.residency.borrow_mut() = vec![Some(SeatResidency {
            wrote: owner,
            tokens,
            grid_frontier: 2 * BLOCK,
            stamp: runtime.next_use(),
            used_at: std::time::Instant::now(),
        })];
        assert_eq!(weigh(&runtime, &[1]), (vec![0], vec![]));
        assert_eq!(weigh(&runtime, &[1]), (vec![0], vec![]));
        assert_eq!(runtime.chain_walks_for_test(), 2);
        runtime.residency.borrow_mut()[0]
            .as_mut()
            .expect("held")
            .tokens
            .truncate(BLOCK);
        assert_eq!(weigh(&runtime, &[1]), (vec![BLOCK], vec![1]));
        *runtime.active.borrow_mut() = vec![true];
        assert_eq!(weigh(&runtime, &[1]), all);
        runtime.active.borrow_mut()[0] = false;
        assert_eq!(weigh(&runtime, &[1]), (vec![BLOCK], vec![1]));
        {
            let mut seats = runtime.residency.borrow_mut();
            let seat = seats[0].as_mut().expect("held");
            seat.tokens.fill(3);
            seat.stamp = runtime.next_use();
        }
        assert_eq!(weigh(&runtime, &[1]), all);
    }
}
