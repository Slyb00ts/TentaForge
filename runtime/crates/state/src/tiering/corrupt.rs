// =============================================================================
// File: corrupt.rs
// Description: What a failed verification does to a placement, and where recovery goes afterwards.
// Example: let (placement, recovery) = corrupt_and_recover(&placement, refusal, &context, rule)?;
// =============================================================================

//! Chapter 16's `LocalPersistent` contract ends a verification failure in two things, not one: the
//! block becomes `Corrupt` and fail-closed, **and** recovery goes to another correct replica or to
//! a recompute. The refusal alone is half of it — a checksum mismatch that returns an error and
//! leaves the placement `Clean` says the bytes are bad and leaves them in the residency that means
//! they are good.
//!
//! Only the three failures the chapter names reach this: a checksum mismatch, an AEAD tag mismatch,
//! and a key that is lost or unusable. Anything else is handed back unchanged, because turning an
//! unrelated refusal into a corruption would mark a block bad for a reason that was not about its
//! bytes.

use crate::error::{StateRefusal, StateResult};
use std::fmt;
use tenta_memory::{
    ExpectedContentIdentity, StateBackingRule, StateBlockPlacement, StateBlockResidency,
    StateReplicaId, TransitionContext,
};

/// Where recovery goes once a block is corrupt.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CorruptRecovery {
    /// Another replica holds the same content generation and was verified.
    OtherReplica { replica: StateReplicaId },
    /// No usable replica; the content is recomputable under this rule.
    Recompute {
        descriptor: tenta_core_types::ContentHash,
    },
}

impl fmt::Display for CorruptRecovery {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OtherReplica { replica } => write!(formatter, "replica {replica}"),
            Self::Recompute { .. } => formatter.write_str("recompute"),
        }
    }
}

/// Whether a refusal is one of the three chapter 16 calls corruption.
#[must_use]
pub const fn is_corruption(refusal: &StateRefusal) -> bool {
    matches!(
        refusal,
        StateRefusal::ChecksumMismatch
            | StateRefusal::AeadTagMismatch
            | StateRefusal::KeyStateForbids { .. }
    )
}

/// Marks a placement corrupt and names where recovery goes.
///
/// The order is the point: the placement is moved to `Corrupt` first, so a caller that ignores the
/// recovery still leaves a block nothing will read as clean. A verification failure with neither a
/// verified replica nor a recompute rule is [`StateRefusal::NoRecoverySource`] — there is nothing
/// honest to do with it, and answering `Ok` would be answering that the data is recoverable.
///
/// # Errors
///
/// The original refusal, if it is not one of the three; the memory runtime's refusal if the
/// transition to `Corrupt` is not admitted; and `NoRecoverySource` when nothing can rebuild it.
pub fn corrupt_and_recover(
    placement: &StateBlockPlacement,
    failure: StateRefusal,
    context: &TransitionContext,
    backing: Option<&StateBackingRule>,
) -> StateResult<(StateBlockPlacement, CorruptRecovery)> {
    if !is_corruption(&failure) {
        return Err(failure);
    }
    let corrupt = placement.transition(
        StateBlockResidency::Corrupt,
        ExpectedContentIdentity::preparing(),
        context,
    )?;
    let recovery = match backing {
        Some(StateBackingRule::Replica {
            replica, verified, ..
        }) if *verified => CorruptRecovery::OtherReplica { replica: *replica },
        // `deterministic` is matched, not swallowed by a `..`. A non-deterministic recompute does
        // not reproduce the sealed bytes, so answering `Recompute` for one tells the caller the
        // content is recoverable when what it would produce is different numbers under the same
        // `StateVersion` and the same numerical lineage. `EvictionBacking::admit` refuses exactly
        // this case as `BackingRefusal::RecomputeNotDeterministic`; one rule, and it was two
        // behaviours eight files apart.
        Some(StateBackingRule::Recompute {
            descriptor,
            deterministic: true,
        }) => CorruptRecovery::Recompute {
            descriptor: descriptor.clone(),
        },
        // An unverified replica is a claim rather than a copy, a non-deterministic recompute is not
        // a reproduction, and a backing rule this build does not know is not a rule it may act on:
        // `StateBackingRule` is `#[non_exhaustive]`, and a recovery source nobody here can name is
        // no recovery source.
        Some(_) | None => return Err(StateRefusal::NoRecoverySource),
    };
    Ok((corrupt, recovery))
}
