// =============================================================================
// File: group_map.rs
// Description: A tensor group's map, all or none (ADR-0069 section 3 and slice 2b-6, decided change b): the most extents each kind of backing may reach on every rank while the group runs one word (the least any rank's budget backs), the extents a refused word gives back on every rank so each stands as before it, and the ranks' extents held to one cut.
// Example: let caps = group_caps(&readings); for rank in ranks { rank.pool.group_caps = Some(caps); } /* the word */ for (rank, floor) in ranks.zip(refused_floors(&before, &after)) { /* give back to floor */ }
// =============================================================================

//! **The rule** (ADR-0069 section 3): a tensor group's ranks map an extent on every rank or on
//! none, and a refused map answers the group's ordinary `BUSY` with nothing mapped. Today's fault
//! (`evidence/TF-P02-104/amd-storeless-import-backing-20261121.md`): each rank backs from its own
//! budget under the group's one `P`, so where one card's budget is spent the other backs alone
//! (`backed=1,0`); the ranks then take different roads in the same word (one backs, the other
//! spills) and their extents stay apart.
//!
//! **How the rule is kept.** A group's ranks run a word's room roads one rank after another on the
//! calling thread (a promise on every stage, a rehearsed pass, an import's room on every card) and
//! its passes on a thread a rank, each rank reaching only its own card. So no rank's road can map
//! another rank's card; the group's map is held at the word instead, in two halves:
//!
//! 1. **Before the word**, every rank reads what its budget can back now
//!    ([`RankReading`]) and every rank is given the least of them ([`group_caps`]): no rank backs an
//!    extent another cannot, so the ranks take the same road in the same word (they hold one block
//!    table each, in lockstep) and back the same extents. This is the case of a spent budget.
//! 2. **After a refused word**, every rank gives back the extents this word backed past where it
//!    stood ([`refused_floors`]), so a map a card itself refused after the others mapped leaves
//!    every card as it was, and the word answers the ordinary `BUSY`.
//!
//! A word the group answered whole leaves its extents as `N` independent ranks would, since no rank
//! met its cap or each met it alike.
//!
//! **At the cut** every rank's extents must agree but in what is backed ([`extents_agree`]).

use tenta_cache::kv_extents::KvExtents;

/// **What one rank's budget can back now**, in extents of its pool: the extents it holds backed,
/// and the extents its budget's free bytes back plainly and past its promised seats' records (with
/// their drafter rings, `optional`, and without them, `required`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankReading {
    /// Extents backed.
    pub backed: usize,
    /// More extents the budget's free bytes back.
    pub plain: usize,
    /// More extents past the promised seats' records and drafter rings.
    pub optional: usize,
    /// More extents past the promised seats' records, their drafter rings left out.
    pub required: usize,
}

/// **The most extents a rank of a group may reach in one word**, each kind of backing apart: a
/// promise's (`plain`, [`crate::back_kv`]) and a step's or an import's past the records
/// ([`crate::back_kv_past_records`], with and without the drafter rings).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupCaps {
    pub plain: usize,
    pub optional: usize,
    pub required: usize,
}

impl GroupCaps {
    /// The cap of a backing past the records, `optional` with the drafter rings.
    #[must_use]
    pub const fn past_records(self, optional: bool) -> usize {
        if optional {
            self.optional
        } else {
            self.required
        }
    }
}

/// **The group's caps for one word**: of every kind, the least extents any rank reaches (what it
/// holds backed and what its budget backs more); `None` for no rank.
#[must_use]
pub fn group_caps(readings: &[RankReading]) -> Option<GroupCaps> {
    let least = |more: fn(&RankReading) -> usize| {
        readings
            .iter()
            .map(|reading| reading.backed.saturating_add(more(reading)))
            .min()
    };
    Some(GroupCaps {
        plain: least(|reading| reading.plain)?,
        optional: least(|reading| reading.optional)?,
        required: least(|reading| reading.required)?,
    })
}

/// **What a word gives back on each rank once the ranks back apart**: the extents a rank backed
/// past both where it stood before the word and the least any rank backs after it
/// (`Some(floor)`, the give-back's floor, `floor = max(before, min(after))`), `None` where it
/// backs no more than that. So an extent the word backed on one rank alone goes (a map a card
/// refused after another mapped), and an extent every rank now backs stays: a word that succeeded
/// backed what it needs on every rank, so the least rank backs it and nothing it answered for is
/// given back (ranks apart before the word, `[5, 3]` growing to `[5, 4]`, keep the fourth extent of
/// the second rank, whose blocks the word's answer already counted).
#[must_use]
pub fn refused_floors(before: &[usize], after: &[usize]) -> Vec<Option<usize>> {
    let least = after.iter().copied().min().unwrap_or(0);
    before
        .iter()
        .zip(after)
        .map(|(&before, &after)| {
            let floor = before.max(least);
            (after > floor).then_some(floor)
        })
        .collect()
}

/// **Why a group's ranks cannot serve one map**: the rank whose extents differ from rank zero's in
/// more than what is backed, and both.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupExtentsDiffer {
    pub rank: usize,
    pub first: KvExtents,
    pub other: KvExtents,
}

impl std::fmt::Display for GroupExtentsDiffer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (first, other) = (&self.first, &self.other);
        write!(
            formatter,
            "group_extents_differ: rank {} cut extent_blocks={} slack_blocks={} extents={} \
             pool_blocks={} host_extents={} where rank 0 cut {} {} {} {} {}",
            self.rank,
            other.extent_blocks,
            other.slack_blocks,
            other.extents,
            other.pool_blocks,
            other.host_extents,
            first.extent_blocks,
            first.slack_blocks,
            first.extents,
            first.pool_blocks,
            first.host_extents,
        )
    }
}

impl std::error::Error for GroupExtentsDiffer {}

/// **Whether every rank's extents agree with rank zero's but in what is backed** (the cut's rule
/// of a group's one map: the same extents, slack, range, pool and store chunks on every card).
///
/// # Errors
/// The first rank that differs.
pub fn extents_agree(extents: &[KvExtents]) -> Result<(), GroupExtentsDiffer> {
    let Some(first) = extents.first() else {
        return Ok(());
    };
    let shape = |extents: &KvExtents| {
        (
            extents.extent_blocks,
            extents.slack_blocks,
            extents.extents,
            extents.pool_blocks,
            extents.host_extents,
        )
    };
    match extents
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, other)| shape(other) != shape(first))
    {
        Some((rank, other)) => Err(GroupExtentsDiffer {
            rank,
            first: *first,
            other: *other,
        }),
        None => Ok(()),
    }
}
