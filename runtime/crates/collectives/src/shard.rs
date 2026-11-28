// =============================================================================
// File: shard.rs
// Description: Sharding as part of the type: a global logical range, exactly one write owner, and
//              the collectives the shard needs. A gap or an overlap is illegal, not repaired.
// Example: ShardSet::new(1024, &[draft(0, 512, rank(0)), draft(512, 512, rank(1))], &comm)?
// =============================================================================

use crate::communicator::Communicator;
use crate::error::{CollectiveError, CollectiveErrorKind, CollectiveResult};
use crate::ops::CollectiveKind;
use crate::rank::RankId;
use std::collections::BTreeSet;

/// A shard as a caller writes it down, before it is checked.
///
/// `write_owner` is an `Option` **so that leaving it out is expressible**. Invariant 14 says every
/// shard has exactly one write owner; a draft type that could not represent a missing owner would
/// make that invariant untestable, and `ShardSet::new` is where the absence becomes a refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardDraft {
    pub offset: u64,
    pub length: u64,
    pub write_owner: Option<RankId>,
    pub required_collectives: BTreeSet<CollectiveKind>,
}

/// One checked shard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardDescriptor {
    offset: u64,
    length: u64,
    write_owner: RankId,
    required_collectives: BTreeSet<CollectiveKind>,
}

impl ShardDescriptor {
    /// The first logical element this shard holds.
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    #[must_use]
    pub const fn length(&self) -> u64 {
        self.length
    }

    /// One past the last logical element this shard holds.
    pub fn end(&self) -> CollectiveResult<u64> {
        self.offset
            .checked_add(self.length)
            .ok_or_else(|| CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow))
    }

    /// The single rank allowed to write this shard.
    #[must_use]
    pub const fn write_owner(&self) -> RankId {
        self.write_owner
    }

    #[must_use]
    pub const fn required_collectives(&self) -> &BTreeSet<CollectiveKind> {
        &self.required_collectives
    }
}

/// A complete, checked cover of one global logical extent.
///
/// The whole content of this type is the three refusals in its constructor. A shard set with a gap
/// leaves elements nobody computes; a shard set with an overlap gives one element two writers,
/// which is invariant 14's failure; a shard without a write owner is the same failure written more
/// quietly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardSet {
    extent: u64,
    shards: Vec<ShardDescriptor>,
}

impl ShardSet {
    /// Builds and checks the cover.
    ///
    /// Shards are sorted by offset here rather than required to arrive sorted, because the order a
    /// caller wrote them in is not part of the answer — but the *coverage* is, and it is checked
    /// after sorting so a gap cannot hide behind an unordered list.
    pub fn new(
        extent: u64,
        drafts: &[ShardDraft],
        communicator: &Communicator,
    ) -> CollectiveResult<Self> {
        if extent == 0 {
            return Err(CollectiveError::new(CollectiveErrorKind::ZeroShardExtent));
        }
        if drafts.is_empty() {
            return Err(CollectiveError::new(CollectiveErrorKind::EmptyShardSet));
        }
        let mut shards = Vec::with_capacity(drafts.len());
        for (index, draft) in drafts.iter().enumerate() {
            if draft.length == 0 {
                return Err(CollectiveError::new(CollectiveErrorKind::EmptyShardRange {
                    index,
                }));
            }
            let end = draft.offset.checked_add(draft.length).ok_or_else(|| {
                CollectiveError::new(CollectiveErrorKind::MalformedShardRange { index })
            })?;
            if end > extent {
                return Err(CollectiveError::new(
                    CollectiveErrorKind::MalformedShardRange { index },
                ));
            }
            let Some(owner) = draft.write_owner else {
                return Err(CollectiveError::new(
                    CollectiveErrorKind::ShardWithoutWriteOwner { index },
                ));
            };
            communicator.members().check_rank(owner).map_err(|_| {
                CollectiveError::new(CollectiveErrorKind::ShardOwnerNotAMember {
                    rank: owner.get(),
                })
            })?;
            shards.push(ShardDescriptor {
                offset: draft.offset,
                length: draft.length,
                write_owner: owner,
                required_collectives: draft.required_collectives.clone(),
            });
        }
        shards.sort_by_key(|shard| shard.offset);

        let mut cursor = 0_u64;
        for shard in &shards {
            if shard.offset < cursor {
                return Err(CollectiveError::new(CollectiveErrorKind::ShardOverlap {
                    at: shard.offset,
                }));
            }
            if shard.offset > cursor {
                return Err(CollectiveError::new(CollectiveErrorKind::ShardGap {
                    at: cursor,
                }));
            }
            cursor = shard.end()?;
        }
        if cursor != extent {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ShardCoverageShort {
                    covered: cursor,
                    extent,
                },
            ));
        }
        Ok(Self { extent, shards })
    }

    #[must_use]
    pub const fn extent(&self) -> u64 {
        self.extent
    }

    #[must_use]
    pub fn shards(&self) -> &[ShardDescriptor] {
        &self.shards
    }

    /// Every collective any shard of this set declares it needs.
    #[must_use]
    pub fn required_collectives(&self) -> BTreeSet<CollectiveKind> {
        self.shards
            .iter()
            .flat_map(|shard| shard.required_collectives().iter().copied())
            .collect()
    }

    /// The shard holding a logical element, or a refusal.
    pub fn owner_of(&self, element: u64) -> CollectiveResult<RankId> {
        for shard in &self.shards {
            if element >= shard.offset() && element < shard.end()? {
                return Ok(shard.write_owner());
            }
        }
        Err(CollectiveError::new(CollectiveErrorKind::ShardGap {
            at: element,
        }))
    }

    /// Refuses a shard set whose declared collectives do not cover what a strategy needs.
    ///
    /// The check exists so that "TP needs an all-reduce" is a statement two values can disagree
    /// about, rather than a sentence in a comment somebody has to remember.
    pub fn check_covers(&self, required: &[CollectiveKind]) -> CollectiveResult<()> {
        let declared = self.required_collectives();
        for kind in required {
            if !declared.contains(kind) {
                return Err(CollectiveError::new(
                    CollectiveErrorKind::ShardCollectiveNotDeclared { code: kind.code() },
                ));
            }
        }
        Ok(())
    }
}
