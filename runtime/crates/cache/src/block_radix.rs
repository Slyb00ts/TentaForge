// =============================================================================
// File: block_radix.rs
// Description: The serving road's prefix tree: a radix over whole blocks of token identifiers,
//              each node naming the prefix handles that hold it (ADR-0052).
// Example: let hit = tree.longest(&scope, &prompt);
// =============================================================================

//! A node of this tree says "the blocks of tokens on the path from the root to here are held, on
//! the backend, by these prefix handles". A handle is the backend's ordered, reference-counted list
//! of physical key/value blocks of one published prompt prefix; this tree holds only the handle's
//! number. What a block of the pool holds, and when it is freed, is the backend's: the tree decides
//! which handle a prompt may attach and which handle to give back.
//!
//! **Keyed by scope first.** Every lookup and every insertion names the scope it runs in, and a
//! scope is a tree of its own: a prompt in one scope cannot reach a node another scope inserted,
//! whether or not the tokens match. The scope is the serving runtime's: the security context, the
//! tenant or the whole deployment (ADR-0009's three policies, carried by ADR-0052).
//!
//! **Whole blocks only.** A path is cut into blocks of [`BlockRadix::block_tokens`]; the remainder of
//! a prompt that does not fill a block is never inserted and never matched. A shared block is
//! therefore always full, and the first write past a handle always lands in a fresh block.
//!
//! **Subsumption.** A handle whose whole path is a prefix of a newer handle's path holds nothing the
//! newer one does not reach, so inserting the newer one answers the older handles to give back.
//!
//! **Eviction order.** [`BlockRadix::victim`] answers the handle used longest ago among those no
//! live request has pinned, and only then among the pinned ones.
//!
//! This is `std` only, like [`crate::capacity`]: the serving path links it without the State
//! Runtime. [`crate::radix::RadixCache`] is the logical ledger of chapter 18 and answers a different
//! question (an exact fingerprint of a logical state); ADR-0052 records why the serving road uses
//! this tree instead.

use std::collections::{BTreeMap, BTreeSet};

/// One node: the block that leads here, the children by their block, and the handles that hold the
/// path from the root through this node.
#[derive(Clone, Debug)]
struct Node {
    parent: Option<usize>,
    block: Vec<u32>,
    children: BTreeMap<Vec<u32>, usize>,
    holders: BTreeSet<u64>,
    /// How many of the holders end here ([`HandleEntry::node`]): only where there is one are they looked through.
    ending: u32,
    /// **The block's content address**, when the caller keyed it: a digest of every block of the
    /// path and of the scope's pins (the serving road's `prefix_cache::block_keys`). What a tier
    /// below the device — host memory, a disk, a remote cache server — will name a block by.
    key: Option<[u8; 32]>,
}

/// What the tree records of one handle.
#[derive(Clone, Debug)]
struct HandleEntry<S> {
    scope: S,
    /// The deepest node of the handle's path.
    node: usize,
    /// How many blocks the path holds.
    blocks: usize,
    /// The tick this handle was last published or attached at.
    used: u64,
    /// How many live requests have it attached.
    pins: usize,
}

/// **The answer to a lookup: which handle, and how many of the prompt's blocks it holds.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockRadixHit {
    pub handle: u64,
    pub blocks: usize,
}

/// **Which handles a new one makes redundant.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Subsumption {
    /// Every handle whose whole path is a prefix of the new one's (blocks alone: ADR-0052).
    Prefixes,
    /// Only a handle ending at the same node (a snapshot valid at its own end: ADR-0053).
    SameEnd,
}

/// A refusal of this tree. Every one leaves the tree as it was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BlockRadixRefusal {
    /// A path that is not a whole, positive number of blocks.
    NotWholeBlocks { tokens: usize, block_tokens: usize },
    /// A handle already in the tree.
    HandleInUse { handle: u64 },
    /// A handle the tree does not hold.
    UnknownHandle { handle: u64 },
    /// A tree of blocks of zero tokens.
    EmptyBlock,
}

impl std::fmt::Display for BlockRadixRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotWholeBlocks {
                tokens,
                block_tokens,
            } => write!(
                formatter,
                "a path of {tokens} tokens is not a positive whole number of {block_tokens}-token \
                 blocks"
            ),
            Self::HandleInUse { handle } => write!(formatter, "prefix handle {handle} is in use"),
            Self::UnknownHandle { handle } => {
                write!(formatter, "prefix handle {handle} is not in the tree")
            }
            Self::EmptyBlock => formatter.write_str("a block of zero tokens holds nothing"),
        }
    }
}

impl std::error::Error for BlockRadixRefusal {}

/// **A chain of handles weighed together** ([`BlockRadix::weigh_chain`], [`BlockRadix::weigh_into`]): the
/// nodes the seats' paths reach, the handles weighed, the nodes they hold alone and those nodes' holders.
#[derive(Clone, Debug, Default)]
pub struct ChainWeighing {
    reached: BTreeSet<usize>,
    handles: BTreeSet<u64>,
    counted: BTreeSet<usize>,
    holders: BTreeSet<u64>,
}

impl ChainWeighing {
    /// The blocks no handle but the weighed ones holds, less those a seat's path reaches.
    #[must_use]
    pub fn blocks(&self) -> usize {
        self.counted.len()
    }

    /// The weighed handles that hold those blocks.
    #[must_use]
    pub const fn holders(&self) -> &BTreeSet<u64> {
        &self.holders
    }
}

/// **The prefix tree of one served model, over blocks of `block_tokens` tokens, keyed by scope.**
#[derive(Clone, Debug)]
pub struct BlockRadix<S: Ord + Clone> {
    block_tokens: usize,
    roots: BTreeMap<S, usize>,
    nodes: Vec<Option<Node>>,
    vacant: Vec<usize>,
    handles: BTreeMap<u64, HandleEntry<S>>,
    /// Every keyed node, by its content address.
    keyed: BTreeMap<[u8; 32], usize>,
    tick: u64,
}

impl<S: Ord + Clone> BlockRadix<S> {
    /// An empty tree over blocks of `block_tokens` tokens.
    pub fn new(block_tokens: usize) -> Result<Self, BlockRadixRefusal> {
        if block_tokens == 0 {
            return Err(BlockRadixRefusal::EmptyBlock);
        }
        Ok(Self {
            block_tokens,
            roots: BTreeMap::new(),
            nodes: Vec::new(),
            vacant: Vec::new(),
            handles: BTreeMap::new(),
            keyed: BTreeMap::new(),
            tick: 0,
        })
    }

    /// The tokens one block of a path holds.
    #[must_use]
    pub const fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    /// How many handles the tree holds.
    #[must_use]
    pub fn handles(&self) -> usize {
        self.handles.len()
    }

    /// How many nodes the tree holds, every scope together.
    #[must_use]
    pub fn nodes(&self) -> usize {
        self.nodes.len() - self.vacant.len()
    }

    /// Whether the tree holds `handle`.
    #[must_use]
    pub fn holds(&self, handle: u64) -> bool {
        self.handles.contains_key(&handle)
    }

    /// The scope `handle` was inserted in, or `None` for a handle the tree does not hold.
    #[must_use]
    pub fn scope_of(&self, handle: u64) -> Option<&S> {
        self.handles.get(&handle).map(|entry| &entry.scope)
    }

    /// The blocks `handle`'s path holds, or `None` for a handle the tree does not hold.
    #[must_use]
    pub fn blocks_of(&self, handle: u64) -> Option<usize> {
        self.handles.get(&handle).map(|entry| entry.blocks)
    }

    /// **Inserts `handle` as the holder of `tokens` in `scope`, and answers the handles it
    /// subsumes** — every handle of the same scope whose whole path is a prefix of this one's. They
    /// stay in the tree until the caller [`Self::remove`]s them, which it does once the backend has
    /// given them back.
    pub fn insert(
        &mut self,
        scope: &S,
        tokens: &[u32],
        handle: u64,
    ) -> Result<Vec<u64>, BlockRadixRefusal> {
        self.insert_keyed(scope, tokens, &[], handle)
    }

    /// **[`Self::insert`], recording each block's content address** — `keys[i]` for block `i`,
    /// one per whole block, or none at all. A node already keyed keeps its key: the same path in
    /// the same scope is the same content.
    pub fn insert_keyed(
        &mut self,
        scope: &S,
        tokens: &[u32],
        keys: &[[u8; 32]],
        handle: u64,
    ) -> Result<Vec<u64>, BlockRadixRefusal> {
        self.insert_subsuming(scope, tokens, keys, handle, Subsumption::Prefixes)
    }

    /// **[`Self::insert_keyed`] for a handle valid only at its own end** (ADR-0053): a prefix whose
    /// recurrent snapshot stands at exactly its last block. A shorter handle on the path is not a
    /// prefix of this one's use — it attaches where this one cannot — so only a handle ending at the
    /// same node is subsumed.
    pub fn insert_ending(
        &mut self,
        scope: &S,
        tokens: &[u32],
        keys: &[[u8; 32]],
        handle: u64,
    ) -> Result<Vec<u64>, BlockRadixRefusal> {
        self.insert_subsuming(scope, tokens, keys, handle, Subsumption::SameEnd)
    }

    fn insert_subsuming(
        &mut self,
        scope: &S,
        tokens: &[u32],
        keys: &[[u8; 32]],
        handle: u64,
        subsumption: Subsumption,
    ) -> Result<Vec<u64>, BlockRadixRefusal> {
        if !keys.is_empty() && keys.len() * self.block_tokens != tokens.len() {
            return Err(BlockRadixRefusal::NotWholeBlocks {
                tokens: tokens.len(),
                block_tokens: self.block_tokens,
            });
        }
        if tokens.is_empty() || !tokens.len().is_multiple_of(self.block_tokens) {
            return Err(BlockRadixRefusal::NotWholeBlocks {
                tokens: tokens.len(),
                block_tokens: self.block_tokens,
            });
        }
        if self.handles.contains_key(&handle) {
            return Err(BlockRadixRefusal::HandleInUse { handle });
        }
        let mut at = match self.roots.get(scope) {
            Some(root) => *root,
            None => {
                let root = self.allocate(Node {
                    parent: None,
                    block: Vec::new(),
                    children: BTreeMap::new(),
                    holders: BTreeSet::new(),
                    ending: 0,
                    key: None,
                });
                self.roots.insert(scope.clone(), root);
                root
            }
        };
        let mut path = Vec::with_capacity(tokens.len() / self.block_tokens);
        for (depth, block) in tokens.chunks(self.block_tokens).enumerate() {
            let key = keys.get(depth).copied();
            let next = self
                .node(at)
                .and_then(|node| node.children.get(block).copied());
            at = match next {
                Some(child) => child,
                None => {
                    let child = self.allocate(Node {
                        parent: Some(at),
                        block: block.to_vec(),
                        children: BTreeMap::new(),
                        holders: BTreeSet::new(),
                        ending: 0,
                        key,
                    });
                    if let Some(key) = key {
                        self.keyed.insert(key, child);
                    }
                    if let Some(node) = self.node_mut(at) {
                        node.children.insert(block.to_vec(), child);
                    }
                    child
                }
            };
            path.push(at);
        }
        let deepest = at;
        // a handle whose own deepest node is on the path is one whose whole path is a prefix of this one's
        let mut subsumed = BTreeSet::new();
        for node in &path {
            let asked = subsumption == Subsumption::Prefixes || *node == deepest;
            if asked && let Some(held) = self.node(*node).filter(|held| held.ending > 0) {
                let ends = |other: &&u64| {
                    (self.handles.get(other)).is_some_and(|entry| entry.node == *node)
                };
                subsumed.extend(held.holders.iter().filter(ends).copied());
            }
            if let Some(held) = self.node_mut(*node) {
                held.holders.insert(handle);
                held.ending = held.ending.saturating_add(u32::from(*node == deepest));
            }
        }
        self.tick = self.tick.saturating_add(1);
        self.handles.insert(
            handle,
            HandleEntry {
                scope: scope.clone(),
                node: deepest,
                blocks: path.len(),
                used: self.tick,
                pins: 0,
            },
        );
        Ok(subsumed.into_iter().collect())
    }

    /// **The handle holding the most of `tokens`' whole blocks in `scope`, and how many**, or
    /// nothing when no handle holds even the first block. A tie between handles of one node goes to
    /// the one used most recently.
    #[must_use]
    pub fn longest(&self, scope: &S, tokens: &[u32]) -> Option<BlockRadixHit> {
        let (blocks, deepest) = self.walk(scope, tokens, usize::MAX).last()?;
        let handle = self.used_last(&deepest.holders, |_| true)?;
        Some(BlockRadixHit { handle, blocks })
    }

    /// **The deepest handle that ends on `tokens`' path, at most `most_blocks` deep**, and how many
    /// blocks deep it ends (ADR-0053): the hit of a prefix that is valid only at its own end. A tie
    /// between handles ending at one node goes to the one used most recently.
    #[must_use]
    pub fn longest_ending(
        &self,
        scope: &S,
        tokens: &[u32],
        most_blocks: usize,
    ) -> Option<BlockRadixHit> {
        let path = self.walk(scope, tokens, most_blocks);
        let (blocks, end) = path.filter(|(_, node)| node.ending > 0).last()?;
        let handle = self.used_last(&end.holders, |entry| entry.blocks == blocks)?;
        Some(BlockRadixHit { handle, blocks })
    }

    /// The nodes of `tokens`' whole blocks that some handle of `scope` holds, `most_blocks` at most, each with how many blocks
    /// deep it lies. **No holder is looked at on the way**: behind 900 prefixes that begin alike, a look through them at every
    /// step made the lookups of 32 prompts 15 ms.
    fn walk<'a>(
        &'a self,
        scope: &S,
        tokens: &'a [u32],
        most_blocks: usize,
    ) -> impl Iterator<Item = (usize, &'a Node)> {
        let mut at = self.roots.get(scope).and_then(|root| self.node(*root));
        let blocks = tokens.chunks_exact(self.block_tokens).take(most_blocks);
        blocks.enumerate().map_while(move |(depth, block)| {
            let child = self.node(*at?.children.get(block)?);
            at = child.filter(|node| !node.holders.is_empty());
            Some((depth + 1, at?))
        })
    }

    /// The handle of `holders` used most recently, of those `counts` takes.
    fn used_last(
        &self,
        holders: &BTreeSet<u64>,
        counts: impl Fn(&HandleEntry<S>) -> bool,
    ) -> Option<u64> {
        let entries = holders
            .iter()
            .filter_map(|handle| Some((self.handles.get(handle)?, *handle)));
        let counted = entries.filter(|(entry, _)| counts(entry));
        counted
            .map(|(entry, handle)| (entry.used, handle))
            .max()
            .map(|(_, handle)| handle)
    }

    /// **The content address of the deepest block `handle` holds**, when it was keyed: the name a
    /// tier below the device gives the handle's whole chain.
    #[must_use]
    pub fn key_of(&self, handle: u64) -> Option<[u8; 32]> {
        let entry = self.handles.get(&handle)?;
        self.node(entry.node)?.key
    }

    /// **The tokens of `handle`'s whole path**, from the root to its deepest node, or `None` for a
    /// handle the tree does not hold: what a tier below the device indexes the handle's image by.
    #[must_use]
    pub fn path_of(&self, handle: u64) -> Option<Vec<u32>> {
        let entry = self.handles.get(&handle)?;
        let mut blocks = Vec::with_capacity(entry.blocks);
        let mut at = Some(entry.node);
        while let Some(index) = at {
            let node = self.node(index)?;
            if node.parent.is_some() {
                blocks.push(node.block.as_slice());
            }
            at = node.parent;
        }
        Some(blocks.into_iter().rev().flatten().copied().collect())
    }

    /// **The handle holding the block a content address names**, and how many blocks deep it is,
    /// or `None`: a lookup by content rather than by tokens, for a tier that names blocks only by
    /// their address.
    #[must_use]
    pub fn by_key(&self, key: &[u8; 32]) -> Option<BlockRadixHit> {
        let mut index = *self.keyed.get(key)?;
        let node = self.node(index)?;
        let handle = node
            .holders
            .iter()
            .filter_map(|handle| self.handles.get(handle).map(|entry| (entry.used, *handle)))
            .max()
            .map(|(_, handle)| handle)?;
        let mut blocks = 0;
        while let Some(parent) = self.node(index).and_then(|node| node.parent) {
            blocks += 1;
            index = parent;
        }
        Some(BlockRadixHit { handle, blocks })
    }

    /// Marks `handle` used now, so eviction gives up another one first.
    pub fn touch(&mut self, handle: u64) {
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;
        if let Some(entry) = self.handles.get_mut(&handle) {
            entry.used = tick;
        }
    }

    /// One more live request has `handle` attached.
    pub fn pin(&mut self, handle: u64) {
        if let Some(entry) = self.handles.get_mut(&handle) {
            entry.pins = entry.pins.saturating_add(1);
        }
    }

    /// One fewer live request has `handle` attached.
    pub fn unpin(&mut self, handle: u64) {
        if let Some(entry) = self.handles.get_mut(&handle) {
            entry.pins = entry.pins.saturating_sub(1);
        }
    }

    /// How many live requests have `handle` attached.
    #[must_use]
    pub fn pins(&self, handle: u64) -> usize {
        self.handles.get(&handle).map_or(0, |entry| entry.pins)
    }

    /// **The handle to give back first**: the one used longest ago that no live request has
    /// pinned, else the one used longest ago. `None` for an empty tree.
    #[must_use]
    pub fn victim(&self) -> Option<u64> {
        let unpinned = self
            .handles
            .iter()
            .filter(|(_, entry)| entry.pins == 0)
            .min_by_key(|(_, entry)| entry.used)
            .map(|(handle, _)| *handle);
        unpinned.or_else(|| {
            self.handles
                .iter()
                .min_by_key(|(_, entry)| entry.used)
                .map(|(handle, _)| *handle)
        })
    }

    /// **The blocks no handle but `handles` holds, and which of `handles` hold them**: every node on
    /// a path of `handles` whose holders are all among them, less the nodes on the paths of `mapped`
    /// (each a scope and its tokens: what a seat still maps). A host weighs a chain of handles by it:
    /// a conversation's turns published at their own ends share every block of the turn before
    /// ([`Self::insert_ending`] subsumes none of them), so no one of them is the last holder of
    /// those blocks and only giving them back together frees them. The whole set at once; a host
    /// that grows the set one handle at a time weighs it with [`Self::weigh_chain`].
    #[must_use]
    pub fn held_only_by(
        &self,
        handles: &BTreeSet<u64>,
        mapped: &[(&S, &[u32])],
    ) -> (usize, BTreeSet<u64>) {
        let mut weighing = self.weigh_chain(mapped);
        for handle in handles {
            self.weigh_into(&mut weighing, *handle);
        }
        (weighing.blocks(), weighing.holders)
    }

    /// **A chain weighing that holds no handle yet**, its seats' paths `mapped` walked once
    /// ([`Self::held_only_by`]'s answer, grown by [`Self::weigh_into`]).
    #[must_use]
    pub fn weigh_chain(&self, mapped: &[(&S, &[u32])]) -> ChainWeighing {
        let mut reached = BTreeSet::new();
        for (scope, tokens) in mapped {
            let Some(mut at) = self.roots.get(*scope).copied() else {
                continue;
            };
            for block in tokens.chunks_exact(self.block_tokens) {
                let Some(child) = self
                    .node(at)
                    .and_then(|node| node.children.get(block).copied())
                else {
                    break;
                };
                reached.insert(child);
                at = child;
            }
        }
        ChainWeighing {
            reached,
            ..ChainWeighing::default()
        }
    }

    /// **`handle` joins the weighed chain**, and the blocks the chain now holds alone are answered. Only
    /// the nodes on `handle`'s path can change: a node is held by every handle whose path runs through it,
    /// so one off the path does not name `handle`, and whether its holders lie among the chain is what it
    /// was. So a chain of `n` handles is weighed in `n` walks of their paths, never `n` walks of the whole
    /// chain (the watermark weighed every cached handle at every boundary so: 0.9 ms a round with the
    /// cache full, one R9700 serving Qwen4-35B-A3B, 2026-12-11).
    pub fn weigh_into(&self, weighing: &mut ChainWeighing, handle: u64) -> usize {
        weighing.handles.insert(handle);
        let mut at = self.handles.get(&handle).map(|entry| entry.node);
        while let Some(index) = at {
            let Some(node) = self.node(index) else {
                break;
            };
            if !weighing.counted.contains(&index)
                && !node.holders.is_empty()
                && !weighing.reached.contains(&index)
                && node.holders.is_subset(&weighing.handles)
            {
                weighing.counted.insert(index);
                weighing.holders.extend(node.holders.iter().copied());
            }
            at = node.parent;
        }
        weighing.blocks()
    }

    /// **Every handle no live request has pinned, used longest ago first**: the order a host weighs
    /// them in when it needs room.
    #[must_use]
    pub fn unpinned_by_age(&self) -> Vec<u64> {
        let mut unpinned: Vec<(u64, u64)> = self
            .handles
            .iter()
            .filter(|(_, entry)| entry.pins == 0)
            .map(|(handle, entry)| (entry.used, *handle))
            .collect();
        unpinned.sort_unstable();
        unpinned.into_iter().map(|(_, handle)| handle).collect()
    }

    /// **Every handle, pinned or not, used longest ago first** (ADR-0053: a full snapshot store).
    #[must_use]
    pub fn all_by_age(&self) -> Vec<u64> {
        let mut all: Vec<(u64, u64)> = self
            .handles
            .iter()
            .map(|(handle, entry)| (entry.used, *handle))
            .collect();
        all.sort_unstable();
        all.into_iter().map(|(_, handle)| handle).collect()
    }

    /// **The handle to give back first among those no live request has pinned**, or `None`.
    #[must_use]
    pub fn unpinned_victim(&self) -> Option<u64> {
        self.handles
            .iter()
            .filter(|(_, entry)| entry.pins == 0)
            .min_by_key(|(_, entry)| entry.used)
            .map(|(handle, _)| *handle)
    }

    /// **A number that moves whenever a lookup could answer otherwise**: at a publication, a use and a removal.
    #[must_use]
    pub const fn changes(&self) -> u64 {
        self.tick
    }

    /// **Forgets `handle`**, and every node only it held. Refused for a handle the tree does not
    /// hold.
    pub fn remove(&mut self, handle: u64) -> Result<(), BlockRadixRefusal> {
        let entry = self
            .handles
            .remove(&handle)
            .ok_or(BlockRadixRefusal::UnknownHandle { handle })?;
        self.tick = self.tick.saturating_add(1);
        let mut at = Some(entry.node);
        while let Some(index) = at {
            let Some(node) = self.node_mut(index) else {
                break;
            };
            node.holders.remove(&handle);
            node.ending = node.ending.saturating_sub(u32::from(index == entry.node));
            let parent = node.parent;
            let empty = node.holders.is_empty() && node.children.is_empty();
            if empty && parent.is_some() {
                let block = node.block.clone();
                if let Some(key) = node.key {
                    self.keyed.remove(&key);
                }
                if let Some(parent) = parent.and_then(|parent| self.node_mut(parent)) {
                    parent.children.remove(&block);
                }
                self.release(index);
            }
            at = parent;
        }
        // A root with no children is a scope with nothing left in it.
        let root = self.roots.get(&entry.scope).copied();
        if let Some(root) = root
            && self
                .node(root)
                .is_some_and(|node| node.children.is_empty() && node.holders.is_empty())
        {
            self.roots.remove(&entry.scope);
            self.release(root);
        }
        Ok(())
    }

    fn allocate(&mut self, node: Node) -> usize {
        if let Some(index) = self.vacant.pop()
            && let Some(slot) = self.nodes.get_mut(index)
        {
            *slot = Some(node);
            return index;
        }
        self.nodes.push(Some(node));
        self.nodes.len() - 1
    }

    fn release(&mut self, index: usize) {
        if let Some(slot) = self.nodes.get_mut(index)
            && slot.take().is_some()
        {
            self.vacant.push(index);
        }
    }

    fn node(&self, index: usize) -> Option<&Node> {
        self.nodes.get(index).and_then(Option::as_ref)
    }

    fn node_mut(&mut self, index: usize) -> Option<&mut Node> {
        self.nodes.get_mut(index).and_then(Option::as_mut)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    fn blocks(values: &[u32]) -> Vec<u32> {
        values
            .iter()
            .flat_map(|value| std::iter::repeat_n(*value, 4))
            .collect()
    }

    #[test]
    fn the_longest_holder_of_a_prompts_whole_blocks_is_found() {
        let mut tree = BlockRadix::<u64>::new(4).unwrap();
        assert!(tree.insert(&1, &blocks(&[1, 2, 3]), 10).unwrap().is_empty());
        assert!(tree.insert(&1, &blocks(&[1, 5]), 11).unwrap().is_empty());
        // Three blocks shared, then a block nobody holds.
        let mut prompt = blocks(&[1, 2, 3, 9]);
        prompt.extend([7, 7]);
        assert_eq!(
            tree.longest(&1, &prompt),
            Some(BlockRadixHit {
                handle: 10,
                blocks: 3
            })
        );
        // The first block is held by both; the second only by 11.
        assert_eq!(
            tree.longest(&1, &blocks(&[1, 5, 5])),
            Some(BlockRadixHit {
                handle: 11,
                blocks: 2
            })
        );
        assert_eq!(tree.longest(&1, &blocks(&[2])), None);
        // A partial block is never matched.
        assert_eq!(tree.longest(&1, &[1, 1, 1]), None);
    }

    #[test]
    fn a_chain_of_turns_frees_its_blocks_only_together() {
        let mut tree = BlockRadix::<u64>::new(4).unwrap();
        // two turns of one conversation at their own ends, and another conversation sharing its first block
        tree.insert_ending(&1, &blocks(&[1, 2, 3]), &[], 10)
            .unwrap();
        tree.insert_ending(&1, &blocks(&[1, 2, 3, 4]), &[], 11)
            .unwrap();
        tree.insert_ending(&1, &blocks(&[1, 7]), &[], 12).unwrap();
        let set = |handles: &[u64]| handles.iter().copied().collect::<BTreeSet<u64>>();
        // the older turn alone frees nothing, the newer its last block, both their own three
        assert_eq!(tree.held_only_by(&set(&[10]), &[]), (0, set(&[])));
        assert_eq!(tree.held_only_by(&set(&[11]), &[]), (1, set(&[11])));
        assert_eq!(tree.held_only_by(&set(&[10, 11]), &[]), (3, set(&[10, 11])));
        // the first block goes only with the other conversation's handle too
        assert_eq!(tree.held_only_by(&set(&[10, 11, 12]), &[]).0, 5);
        // a seat that still maps the first two blocks keeps them
        let seat = blocks(&[1, 2, 9]);
        assert_eq!(
            tree.held_only_by(&set(&[10, 11]), &[(&1, seat.as_slice())]),
            (2, set(&[10, 11]))
        );
        // another scope's seat maps nothing of this one
        assert_eq!(
            tree.held_only_by(&set(&[10, 11]), &[(&2, seat.as_slice())])
                .0,
            3
        );
    }

    #[test]
    fn a_scope_never_reaches_another_scopes_nodes() {
        let mut tree = BlockRadix::<u64>::new(4).unwrap();
        tree.insert(&1, &blocks(&[1, 2]), 10).unwrap();
        assert_eq!(tree.longest(&2, &blocks(&[1, 2])), None);
        tree.insert(&2, &blocks(&[1, 2]), 20).unwrap();
        assert_eq!(tree.longest(&2, &blocks(&[1, 2])).unwrap().handle, 20);
        assert_eq!(tree.longest(&1, &blocks(&[1, 2])).unwrap().handle, 10);
    }

    #[test]
    fn a_handle_whose_path_is_a_prefix_of_a_newer_one_is_subsumed() {
        let mut tree = BlockRadix::<u64>::new(4).unwrap();
        tree.insert(&1, &blocks(&[1, 2]), 10).unwrap();
        tree.insert(&1, &blocks(&[1, 3]), 11).unwrap();
        // 10's whole path is a prefix of 12's; 11's is not.
        assert_eq!(tree.insert(&1, &blocks(&[1, 2, 4]), 12).unwrap(), vec![10]);
        // An equal path subsumes too.
        assert_eq!(tree.insert(&1, &blocks(&[1, 3]), 13).unwrap(), vec![11]);
        // A shorter path subsumes nothing.
        assert!(tree.insert(&1, &blocks(&[1]), 14).unwrap().is_empty());
        // Another scope's handle is never subsumed.
        tree.insert(&2, &blocks(&[1, 2]), 20).unwrap();
        assert!(
            tree.insert(&1, &blocks(&[1, 2, 4, 5]), 15)
                .unwrap()
                .contains(&12)
        );
        assert!(tree.holds(20));
    }

    #[test]
    fn removal_prunes_only_what_nobody_else_holds() {
        let mut tree = BlockRadix::<u64>::new(4).unwrap();
        tree.insert(&1, &blocks(&[1, 2]), 10).unwrap();
        tree.insert(&1, &blocks(&[1, 3]), 11).unwrap();
        assert_eq!(tree.nodes(), 4);
        tree.remove(10).unwrap();
        assert_eq!(tree.nodes(), 3);
        assert_eq!(tree.longest(&1, &blocks(&[1, 2])).unwrap().blocks, 1);
        tree.remove(11).unwrap();
        assert_eq!(tree.nodes(), 0);
        assert_eq!(tree.handles(), 0);
        assert_eq!(
            tree.remove(11),
            Err(BlockRadixRefusal::UnknownHandle { handle: 11 })
        );
    }

    #[test]
    fn eviction_prefers_the_oldest_unpinned_handle() {
        let mut tree = BlockRadix::<u64>::new(4).unwrap();
        tree.insert(&1, &blocks(&[1]), 10).unwrap();
        tree.insert(&1, &blocks(&[2]), 11).unwrap();
        tree.insert(&1, &blocks(&[3]), 12).unwrap();
        assert_eq!(tree.victim(), Some(10));
        tree.pin(10);
        assert_eq!(tree.victim(), Some(11));
        tree.touch(11);
        assert_eq!(tree.victim(), Some(12));
        tree.pin(11);
        tree.pin(12);
        assert_eq!(tree.unpinned_victim(), None);
        // Everything pinned: the oldest overall.
        assert_eq!(tree.victim(), Some(10));
        tree.unpin(12);
        assert_eq!(tree.unpinned_victim(), Some(12));
        tree.unpin(10);
        assert_eq!(tree.unpinned_by_age(), vec![10, 12]);
    }

    #[test]
    fn a_keyed_block_is_found_by_its_content_address_and_forgotten_with_its_node() {
        let mut tree = BlockRadix::<u64>::new(4).unwrap();
        let keys = [[1_u8; 32], [2_u8; 32]];
        tree.insert_keyed(&1, &blocks(&[1, 2]), &keys, 10).unwrap();
        assert_eq!(tree.key_of(10), Some([2_u8; 32]));
        assert_eq!(
            tree.by_key(&[1_u8; 32]),
            Some(BlockRadixHit {
                handle: 10,
                blocks: 1
            })
        );
        assert_eq!(tree.by_key(&[2_u8; 32]).unwrap().blocks, 2);
        assert!(
            tree.insert_keyed(&1, &blocks(&[1, 2]), &keys[..1], 11)
                .is_err()
        );
        tree.remove(10).unwrap();
        assert_eq!(tree.by_key(&[1_u8; 32]), None);
        assert_eq!(tree.key_of(10), None);
    }

    /// **A handle's path is the tokens it was inserted with**, whatever other handles share of it.
    ///
    /// **Mutation.** Drop the `.rev()` (blocks root-last) or push the root's empty block: a row
    /// moves.
    #[test]
    fn a_handles_path_is_the_tokens_it_was_inserted_with() {
        let mut tree = BlockRadix::<u64>::new(4).unwrap();
        tree.insert(&1, &blocks(&[1, 2, 3]), 10).unwrap();
        tree.insert(&1, &blocks(&[1, 2]), 11).unwrap();
        tree.insert(&1, &blocks(&[1, 5]), 12).unwrap();
        assert_eq!(tree.path_of(10), Some(blocks(&[1, 2, 3])));
        assert_eq!(tree.path_of(11), Some(blocks(&[1, 2])));
        assert_eq!(tree.path_of(12), Some(blocks(&[1, 5])));
        assert_eq!(tree.path_of(13), None);
    }

    /// **A handle valid only at its end is found where it ends, and subsumes only its own end**
    /// (ADR-0053).
    ///
    /// **Mutation.** Answer `longest` (any holder's depth) for `longest_ending`, or subsume
    /// prefixes in `insert_ending`: a row moves.
    #[test]
    fn a_handle_valid_at_its_end_is_found_where_it_ends() {
        let mut tree = BlockRadix::<u64>::new(4).unwrap();
        assert!(
            tree.insert_ending(&1, &blocks(&[1, 2]), &[], 10)
                .unwrap()
                .is_empty()
        );
        // A longer handle on the same path keeps the shorter one: it attaches where 12 cannot.
        assert!(
            tree.insert_ending(&1, &blocks(&[1, 2, 3, 4]), &[], 12)
                .unwrap()
                .is_empty()
        );
        assert!(tree.holds(10));
        // A prompt matching three blocks hits the handle ending at two, never 12's depth.
        let prompt = blocks(&[1, 2, 3, 9]);
        assert_eq!(
            tree.longest_ending(&1, &prompt, 8),
            Some(BlockRadixHit {
                handle: 10,
                blocks: 2
            })
        );
        assert_eq!(tree.longest(&1, &prompt).unwrap().blocks, 3);
        // The whole longer path, but capped below it.
        let whole = blocks(&[1, 2, 3, 4, 5]);
        assert_eq!(tree.longest_ending(&1, &whole, 8).unwrap().handle, 12);
        assert_eq!(tree.longest_ending(&1, &whole, 3).unwrap().handle, 10);
        assert_eq!(tree.longest_ending(&1, &whole, 1), None);
        // The same end subsumes.
        assert_eq!(
            tree.insert_ending(&1, &blocks(&[1, 2]), &[], 13).unwrap(),
            vec![10]
        );
    }

    #[test]
    fn refusals_change_nothing() {
        let mut tree = BlockRadix::<u64>::new(4).unwrap();
        assert!(BlockRadix::<u64>::new(0).is_err());
        assert_eq!(
            tree.insert(&1, &[1, 2, 3], 10),
            Err(BlockRadixRefusal::NotWholeBlocks {
                tokens: 3,
                block_tokens: 4
            })
        );
        assert!(tree.insert(&1, &[], 10).is_err());
        tree.insert(&1, &blocks(&[1]), 10).unwrap();
        assert_eq!(
            tree.insert(&1, &blocks(&[2]), 10),
            Err(BlockRadixRefusal::HandleInUse { handle: 10 })
        );
        assert_eq!(tree.handles(), 1);
        assert_eq!(tree.nodes(), 2);
    }

    /// The handle a prompt finds and how deep, by the definition: every holder of every node on the path looked at; `end` for a handle
    /// that counts only where it ends.
    fn found_by_the_whole_walk(
        tree: &BlockRadix<u64>,
        scope: u64,
        tokens: &[u32],
        most: usize,
        end: bool,
    ) -> Option<BlockRadixHit> {
        let mut found = None;
        let mut at = *tree.roots.get(&scope)?;
        for (depth, block) in tokens
            .chunks_exact(tree.block_tokens)
            .take(most)
            .enumerate()
        {
            let child = tree.node(at).unwrap().children.get(block);
            let Some(child) = child.filter(|child| !tree.node(**child).unwrap().holders.is_empty())
            else {
                break;
            };
            at = *child;
            let entries = tree
                .node(at)
                .unwrap()
                .holders
                .iter()
                .map(|handle| (&tree.handles[handle], *handle));
            let counted = entries.filter(|(entry, _)| !end || entry.node == at);
            let last = counted.map(|(entry, handle)| (entry.used, handle)).max();
            found = last
                .map(|(_, handle)| BlockRadixHit {
                    handle,
                    blocks: depth + 1,
                })
                .or(found);
        }
        found
    }

    /// **A lookup that passes the holders by answers the walk that looks at each, and so does a publication's list of what it
    /// subsumes**, over random trees of two scopes: prefixes that begin alike, handles valid at their own ends beside others, several
    /// that end at one node, drops, a dropped handle back at another place, uses, and prompts cut and grown. (A node is one block: none
    /// is ever split or joined.) Every node's count of ends is the number of handles that end there after every step.
    ///
    /// **Mutations caught:** an end counted at every node of a path, or not taken back at a drop (a shorter prefix is missed); the
    /// last holder looked for among those that pass through; a publication that asks its own end alone.
    #[test]
    fn a_lookup_answers_the_walk_that_looks_at_every_holder() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        let (mut hits, mut lookups) = (0, 0);
        for _round in 0..400 {
            let mut tree = BlockRadix::<u64>::new(4).unwrap();
            let (mut held, mut gone) = (Vec::<u64>::new(), Vec::<u64>::new());
            for step in 0..40_u64 {
                let scope = next(2);
                let values: Vec<u32> = (0..=next(7)).map(|_| next(2) as u32).collect();
                let tokens = blocks(&values);
                match next(4) {
                    0 if !held.is_empty() => {
                        gone.push(held.remove(next(held.len() as u64) as usize));
                        tree.remove(*gone.last().unwrap()).unwrap();
                    }
                    1 if !held.is_empty() => tree.touch(held[next(held.len() as u64) as usize]),
                    kind => {
                        let ends = |entry: &HandleEntry<u64>, path: &[u32]| {
                            entry.scope == scope && path.len() == entry.blocks * 4
                        };
                        let own_end = kind == 2;
                        let expected: Vec<u64> =
                            (held.iter().copied().collect::<BTreeSet<_>>().into_iter())
                                .filter(|other| {
                                    let path = tree.path_of(*other).unwrap();
                                    ends(&tree.handles[other], &path)
                                        && tokens.starts_with(&path)
                                        && (!own_end || path == tokens)
                                })
                                .collect();
                        let handle =
                            if next(2) == 0 { gone.pop() } else { None }.unwrap_or(step + 1);
                        let subsumed = if own_end {
                            tree.insert_ending(&scope, &tokens, &[], handle)
                        } else {
                            tree.insert(&scope, &tokens, handle)
                        };
                        assert_eq!(subsumed.unwrap(), expected);
                        held.push(handle);
                    }
                }
                for (index, node) in tree.nodes.iter().enumerate() {
                    let Some(node) = node else { continue };
                    let ending = node
                        .holders
                        .iter()
                        .filter(|handle| tree.handles[handle].node == index);
                    assert_eq!(
                        node.ending as usize,
                        ending.count(),
                        "the ends of node {index}"
                    );
                }
                let asked: Vec<u32> = (0..=next(9)).map(|_| next(2) as u32).collect();
                let (asked, most) = (blocks(&asked), next(9) as usize);
                let whole = |most, end| found_by_the_whole_walk(&tree, scope, &asked, most, end);
                assert_eq!(tree.longest(&scope, &asked), whole(usize::MAX, false));
                assert_eq!(tree.longest_ending(&scope, &asked, most), whole(most, true));
                lookups += 1;
                hits += usize::from(tree.longest_ending(&scope, &asked, most).is_some());
            }
        }
        assert!(
            4 * hits > lookups,
            "too few prompts find a prefix: {hits} of {lookups}"
        );
    }

    /// **The whole walk a chain weighing must answer**: every node on a path of `handles` whose holders are all among
    /// them and no seat's path in `mapped` reaches, and those nodes' holders (the definition, walked from scratch).
    fn chain_by_the_whole_walk(
        tree: &BlockRadix<u64>,
        handles: &BTreeSet<u64>,
        mapped: &[(&u64, &[u32])],
    ) -> (usize, BTreeSet<u64>) {
        let mut reached = BTreeSet::new();
        for (scope, tokens) in mapped {
            let Some(mut at) = tree.roots.get(*scope).copied() else {
                continue;
            };
            for block in tokens.chunks_exact(tree.block_tokens) {
                let Some(child) = tree
                    .node(at)
                    .and_then(|node| node.children.get(block).copied())
                else {
                    break;
                };
                reached.insert(child);
                at = child;
            }
        }
        let mut nodes = BTreeSet::new();
        for handle in handles {
            let mut at = tree.handles.get(handle).map(|entry| entry.node);
            while let Some(index) = at {
                nodes.insert(index);
                at = tree.node(index).and_then(|node| node.parent);
            }
        }
        let mut holders = BTreeSet::new();
        let mut counted = 0;
        for index in nodes {
            let node = tree.node(index).unwrap();
            if !node.holders.is_empty()
                && !reached.contains(&index)
                && node.holders.is_subset(handles)
            {
                counted += 1;
                holders.extend(node.holders.iter().copied());
            }
        }
        (counted, holders)
    }

    /// **A chain weighed one handle at a time answers the whole walk after every handle**, over random trees of two
    /// scopes: prefixes published subsuming their shorter ones (left in the tree until given back, as the host does),
    /// handles at their own ends subsuming none (a ring's, Gemma 4's `prefix-at-own-end`, and a conversation's turns),
    /// drops, attaches and seats still mapping a path (a live ring's seat), in random weighing orders.
    ///
    /// **Mutation caught:** a weighing that stops at a node walked for an earlier handle (the whole walk's shortcut,
    /// wrong once the chain grows: a node an earlier handle passed may be held alone once a later one joins), or one
    /// that forgets the seats' paths.
    #[test]
    fn a_chain_weighed_one_handle_at_a_time_answers_the_whole_walk() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        for _round in 0..200 {
            let mut tree = BlockRadix::<u64>::new(4).unwrap();
            let mut held: Vec<u64> = Vec::new();
            let mut paths: Vec<(u64, Vec<u32>)> = Vec::new();
            for handle in 1..=(4 + next(20)) {
                let scope = next(2);
                let depth = 1 + next(6) as usize;
                let values: Vec<u32> = (0..depth).map(|_| next(3) as u32).collect();
                let tokens = blocks(&values);
                let inserted = if next(2) == 0 {
                    tree.insert(&scope, &tokens, handle)
                } else {
                    tree.insert_ending(&scope, &tokens, &[], handle)
                };
                if inserted.is_ok() {
                    held.push(handle);
                    paths.push((scope, tokens));
                    tree.touch(handle);
                }
                // a drop now and then, of any handle held
                if !held.is_empty() && next(5) == 0 {
                    let gone = held.remove(next(held.len() as u64) as usize);
                    tree.remove(gone).unwrap();
                }
            }
            // attached handles are pinned (their weight is the same: a pin names no node)
            for handle in &held {
                if next(3) == 0 {
                    tree.pin(*handle);
                }
            }
            // seats still mapping a path: a published one cut or grown, or another
            let seats: Vec<(u64, Vec<u32>)> = (0..next(3))
                .map(|_| {
                    let (scope, mut tokens) = paths[next(paths.len() as u64) as usize].clone();
                    let keep = 4 * next(1 + tokens.len() as u64 / 4) as usize;
                    tokens.truncate(keep);
                    tokens.extend(blocks(&[next(3) as u32]));
                    (scope, tokens)
                })
                .collect();
            let mapped: Vec<(&u64, &[u32])> = seats
                .iter()
                .map(|(scope, tokens)| (scope, tokens.as_slice()))
                .collect();
            let mut order = held.clone();
            for at in (1..order.len()).rev() {
                order.swap(at, next(at as u64 + 1) as usize);
            }
            let mut weighing = tree.weigh_chain(&mapped);
            let mut chain = BTreeSet::new();
            for handle in order {
                chain.insert(handle);
                let blocks = tree.weigh_into(&mut weighing, handle);
                let whole = chain_by_the_whole_walk(&tree, &chain, &mapped);
                assert_eq!((blocks, weighing.holders().clone()), whole);
                assert_eq!(tree.held_only_by(&chain, &mapped), whole);
            }
        }
    }
}
