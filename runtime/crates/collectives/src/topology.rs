// =============================================================================
// File: topology.rs
// Description: The shape of the group, as the thing that decides the order of summation. A flat
//              group and a two-level group reduce in different orders and get different bits.
// Example: Topology::new(&[GroupWidth::new(4)?, GroupWidth::new(2)?], members)?
// =============================================================================

use crate::canonical::{TOPOLOGY_SCHEMA, domain};
use crate::error::{CollectiveError, CollectiveErrorKind, CollectiveResult};
use crate::rank::{MemberSet, RankId};
use tenta_core_types::ContentHash;
use tenta_security::CanonicalWriter;

/// How wide one level of the hierarchy is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GroupWidth(u32);

impl GroupWidth {
    /// A width, refusing zero. A level of width zero contains no rank and multiplies the extent to
    /// nothing, so it is not "no grouping" — it is a malformed topology.
    pub fn new(width: u32) -> CollectiveResult<Self> {
        if width == 0 {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ZeroTopologyGroup { level: 0 },
            ));
        }
        Ok(Self(width))
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// The physical shape the group reduces along.
///
/// A topology is a list of level widths, innermost first: `[4, 2]` over eight ranks means four
/// ranks per node and two nodes. That is not decoration — chapter 27's `TP=8` on one host and
/// `TP=2, EP=4` across two are different orders of summation, and `ADR-0002` treats a changed
/// order of summation as a changed answer. The whole reason this type exists is so the order is a
/// function of a declared shape rather than of whatever the scheduler happened to do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    levels: Vec<GroupWidth>,
    members: u32,
    fold: LevelFold,
}

/// **How each group of one level folds its members** (ADR-0049 decision 4, added 2026-10-20).
///
/// Both rules keep the group's lowest rank as its leader and are a pure function of the declared
/// shape, so either is one fixed order a topology. They are different orders: for three or more
/// members a sequential fold and a balanced tree give different last bits, which is why the rule is
/// part of the topology's hash and not a runtime choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LevelFold {
    /// The leader takes its members' payloads one after another in increasing rank order:
    /// `((p0 + p1) + p2) + p3`. This crate's order since `TF-P02-024`.
    Sequential,
    /// One balanced binary tree over the group, split at the upper middle:
    /// `(p0 + p1) + (p2 + p3)`, `((p0 + p1) + p2) + (p3 + p4)`. The tensor-parallel rank tree of
    /// ADR-0049: a flat group of `N` folds exactly as `tenta_tensor_parallel`'s `rank_tree_sum`,
    /// and a hierarchical one is island trees, then a tree over the island leaders.
    RankTree,
}

impl Topology {
    /// Builds a topology, refusing an empty level list and refusing widths that do not multiply to
    /// the member count.
    ///
    /// The extent check is the whole safety of the schedule builder: with it, every rank is in
    /// exactly one group at every level, and the builder needs no bounds guessing.
    pub fn new(levels: &[GroupWidth], members: &MemberSet) -> CollectiveResult<Self> {
        if levels.is_empty() {
            return Err(CollectiveError::new(CollectiveErrorKind::EmptyTopology));
        }
        let mut product: u64 = 1;
        for (index, level) in levels.iter().enumerate() {
            if level.get() == 0 {
                return Err(CollectiveError::new(
                    CollectiveErrorKind::ZeroTopologyGroup { level: index },
                ));
            }
            product = product.checked_mul(u64::from(level.get())).ok_or_else(|| {
                CollectiveError::new(CollectiveErrorKind::TopologyArithmeticOverflow)
            })?;
        }
        let count = u64::from(members.len());
        if product != count {
            return Err(CollectiveError::new(
                CollectiveErrorKind::TopologyExtentMismatch {
                    product,
                    members: count,
                },
            ));
        }
        Ok(Self {
            levels: levels.to_vec(),
            members: members.len(),
            fold: LevelFold::Sequential,
        })
    }

    /// The one-level topology: every rank in one group, folded in rank order.
    pub fn flat(members: &MemberSet) -> CollectiveResult<Self> {
        Self::new(&[GroupWidth::new(members.len())?], members)
    }

    /// The same levels as [`Topology::new`], each group folded by the balanced rank tree
    /// ([`LevelFold::RankTree`]) instead of sequentially. The extent checks are `new`'s.
    pub fn rank_tree(levels: &[GroupWidth], members: &MemberSet) -> CollectiveResult<Self> {
        let mut topology = Self::new(levels, members)?;
        topology.fold = LevelFold::RankTree;
        Ok(topology)
    }

    /// How each group of every level folds.
    #[must_use]
    pub const fn fold(&self) -> LevelFold {
        self.fold
    }

    #[must_use]
    pub fn levels(&self) -> &[GroupWidth] {
        &self.levels
    }

    #[must_use]
    pub const fn members(&self) -> u32 {
        self.members
    }

    /// The content hash of this topology.
    ///
    /// It covers the member count as well as the widths, so a `[4, 2]` over eight and a `[4, 2]`
    /// that somebody re-used against a group of six cannot collide.
    ///
    /// A sequential topology's body is exactly the one this crate hashed before the rank tree was
    /// added, so no recorded schedule hash moves; a rank-tree topology is told apart by its own
    /// leading text, and cannot collide with a sequential one of the same widths.
    pub fn content_hash(&self) -> CollectiveResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text(match self.fold {
            LevelFold::Sequential => "topology",
            LevelFold::RankTree => "topology-rank-tree",
        });
        writer.u32(self.members);
        writer.list(self.levels.len());
        for level in &self.levels {
            writer.u32(level.get());
        }
        writer
            .hash(domain(TOPOLOGY_SCHEMA)?)
            .map_err(|_| CollectiveError::new(CollectiveErrorKind::CanonicalDomain))
    }

    /// The canonical fold order this topology implies: a list of `(target, source)` pairs.
    ///
    /// Level by level, innermost first. Inside a level, each group folds its members' payloads into
    /// the group's lowest-numbered rank, taking sources in increasing rank order; the next level
    /// then folds those group leaders the same way. Under [`LevelFold::RankTree`] each group's
    /// leaders are folded by one balanced tree instead (the lower half into its first member, the
    /// upper half into its first, then the upper first into the lower first), which leaves the
    /// group's lowest rank holding the tree's sum. Two runs of this function on one topology
    /// return the same list, and two different topologies over one member set return different
    /// lists — which is the point, and is what the schedule hash records.
    pub fn fold_order(&self) -> CollectiveResult<Vec<(RankId, RankId)>> {
        // The leaders surviving each level. Starts as every rank, in order.
        let mut leaders: Vec<u32> = (0..self.members).collect();
        let mut order = Vec::new();
        for level in &self.levels {
            let width = level.get() as usize;
            let mut next = Vec::new();
            for group in leaders.chunks(width) {
                let Some((leader, rest)) = group.split_first() else {
                    // `chunks` never yields an empty chunk for a non-zero width, and `GroupWidth`
                    // refuses zero. Reported rather than panicked because "cannot happen" is not a
                    // reason to write a panic on a path a caller's data reaches.
                    return Err(CollectiveError::new(
                        CollectiveErrorKind::TopologyArithmeticOverflow,
                    ));
                };
                match self.fold {
                    LevelFold::Sequential => {
                        for source in rest {
                            order.push((RankId::new(*leader), RankId::new(*source)));
                        }
                    }
                    LevelFold::RankTree => tree_fold(group, &mut order),
                }
                next.push(*leader);
            }
            leaders = next;
        }
        Ok(order)
    }

    /// The rank the fold order ends at: the single leader left after the last level.
    pub fn fold_root(&self) -> CollectiveResult<RankId> {
        // Every level divides the leader list by its width, and the widths multiply to the member
        // count, so exactly one leader survives. Rank zero is that leader by construction: each
        // group keeps its lowest member and group zero always contains rank zero.
        if self.members == 0 {
            return Err(CollectiveError::new(CollectiveErrorKind::EmptyMemberSet));
        }
        Ok(RankId::new(0))
    }
}

/// The balanced rank tree's folds over `group`, appended to `order`: the lower half (the upper
/// middle split, `ceil(len / 2)` members) into its first member, the upper half into its first,
/// then the upper first into the lower first. Recursion depth is `log2` of a group bounded by
/// `MEMBER_CEILING`.
fn tree_fold(group: &[u32], order: &mut Vec<(RankId, RankId)>) {
    if group.len() < 2 {
        return;
    }
    let (low, high) = group.split_at(group.len().div_ceil(2));
    tree_fold(low, order);
    tree_fold(high, order);
    if let (Some(target), Some(source)) = (low.first(), high.first()) {
        order.push((RankId::new(*target), RankId::new(*source)));
    }
}
