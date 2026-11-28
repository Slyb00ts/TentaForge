// =============================================================================
// File: backing.rs
// Description: What may stand behind a copy that is about to be evicted. A lossy replica is not
//              exact backing, and a rule that cannot be verified backs nothing.
// Example: rule.admit_last_exact_eviction()?  // Err(BackingRefusal::LossyReplicaIsNotExact)
// =============================================================================

use crate::identity::{ContentGeneration, StateReplicaId};
use std::fmt;
use tenta_core_types::ContentHash;

/// Why a backing rule does not permit the eviction of a last exact copy.
///
/// Each variant is a distinct mistake somebody actually makes, and a caller recovering from one
/// does something different in each case: no rule means "write one back first", a lossy replica
/// means "this replica cannot stand in", an unverified backing means "verify it, then retry".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BackingRefusal {
    /// No rule was given at all.
    NoRule,
    /// A lossy representation was offered as the backing for an exact one. It is a different
    /// value, not a cheaper copy of the same one.
    LossyReplicaIsNotExact,
    /// An exact backing was named but its verification has not been recorded.
    BackingNotVerified,
    /// A recompute was named but it is not deterministic, so it does not reproduce the bytes.
    RecomputeNotDeterministic,
}

impl fmt::Display for BackingRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::NoRule => "no backing rule was given",
            Self::LossyReplicaIsNotExact => "a lossy replica is not exact backing",
            Self::BackingNotVerified => "the exact backing is not verified",
            Self::RecomputeNotDeterministic => "the recompute is not deterministic",
        })
    }
}

/// Whether a transformation between two representations loses anything.
///
/// This is stated, never inferred from the formats: whether one encoding is an exact re-encoding
/// of another is a property of the transformation's contract, and TF-P02-013 owns that contract.
/// What this card owns is the consequence: only `Exact` may back an exact copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReplicaExactness {
    /// Bit-exact, or exact under a transformation whose contract proves it.
    Exact,
    /// Lossy. It carries an error contract elsewhere; here it is simply not a backing.
    Lossy,
}

/// What stands behind a copy, so that dropping the copy loses nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StateBackingRule {
    /// Another replica holds the same content. Both the exactness and whether the claim was
    /// actually verified are part of the rule, because "there is another copy" is not evidence.
    Replica {
        replica: StateReplicaId,
        content_generation: ContentGeneration,
        exactness: ReplicaExactness,
        verified: bool,
    },
    /// The content can be recomputed. The descriptor hash is what makes the claim checkable: a
    /// recompute nobody can name is not a recompute.
    Recompute {
        descriptor: ContentHash,
        deterministic: bool,
    },
}

impl StateBackingRule {
    /// Whether this rule permits dropping the last exact copy.
    ///
    /// Invariant 61 in one function: a lossy replica is not exact backing, an unverified exact
    /// backing has not been established, and a non-deterministic recompute does not reproduce the
    /// bytes. The refusal names which of the three it was.
    pub const fn admit_last_exact_eviction(&self) -> Result<(), BackingRefusal> {
        match self {
            Self::Replica {
                exactness: ReplicaExactness::Lossy,
                ..
            } => Err(BackingRefusal::LossyReplicaIsNotExact),
            Self::Replica {
                exactness: ReplicaExactness::Exact,
                verified: false,
                ..
            } => Err(BackingRefusal::BackingNotVerified),
            Self::Replica {
                exactness: ReplicaExactness::Exact,
                verified: true,
                ..
            } => Ok(()),
            Self::Recompute {
                deterministic: false,
                ..
            } => Err(BackingRefusal::RecomputeNotDeterministic),
            Self::Recompute {
                deterministic: true,
                ..
            } => Ok(()),
        }
    }
}

/// Whether a copy is the last exact one, and what is offered behind it.
///
/// The two travel together because they are only meaningful together: a backing rule is irrelevant
/// for a copy that is not the last, and "last" without a rule is a refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvictionBacking {
    pub last_exact_copy: bool,
    pub rule: Option<StateBackingRule>,
}

impl EvictionBacking {
    /// A copy that other exact copies stand behind. Nothing further is required.
    #[must_use]
    pub const fn not_the_last_copy() -> Self {
        Self {
            last_exact_copy: false,
            rule: None,
        }
    }

    /// The last exact copy, with whatever rule was offered.
    #[must_use]
    pub const fn last_exact_copy(rule: Option<StateBackingRule>) -> Self {
        Self {
            last_exact_copy: true,
            rule,
        }
    }

    /// Whether this copy may be evicted.
    pub fn admit(&self) -> Result<(), BackingRefusal> {
        if !self.last_exact_copy {
            return Ok(());
        }
        match &self.rule {
            None => Err(BackingRefusal::NoRule),
            Some(rule) => rule.admit_last_exact_eviction(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_core_types::SchemaId;

    fn descriptor(byte: u8) -> ContentHash {
        ContentHash::new(
            SchemaId::new("recompute-descriptor", 1).expect("canonical"),
            [byte; 32],
        )
    }

    fn replica(raw: u64) -> StateReplicaId {
        StateReplicaId::new(raw).expect("non-zero")
    }

    #[test]
    fn a_lossy_replica_is_not_exact_backing() {
        let lossy = StateBackingRule::Replica {
            replica: replica(2),
            content_generation: ContentGeneration::initial(),
            exactness: ReplicaExactness::Lossy,
            verified: true,
        };
        assert_eq!(
            lossy.admit_last_exact_eviction(),
            Err(BackingRefusal::LossyReplicaIsNotExact)
        );
        // Verified changes nothing: what was verified is that a lossy value exists.
        let unverified_exact = StateBackingRule::Replica {
            replica: replica(2),
            content_generation: ContentGeneration::initial(),
            exactness: ReplicaExactness::Exact,
            verified: false,
        };
        assert_eq!(
            unverified_exact.admit_last_exact_eviction(),
            Err(BackingRefusal::BackingNotVerified)
        );
        let verified_exact = StateBackingRule::Replica {
            replica: replica(2),
            content_generation: ContentGeneration::initial(),
            exactness: ReplicaExactness::Exact,
            verified: true,
        };
        assert_eq!(verified_exact.admit_last_exact_eviction(), Ok(()));
    }

    #[test]
    fn a_recompute_backs_only_when_it_is_deterministic() {
        assert_eq!(
            StateBackingRule::Recompute {
                descriptor: descriptor(1),
                deterministic: false,
            }
            .admit_last_exact_eviction(),
            Err(BackingRefusal::RecomputeNotDeterministic)
        );
        assert_eq!(
            StateBackingRule::Recompute {
                descriptor: descriptor(1),
                deterministic: true,
            }
            .admit_last_exact_eviction(),
            Ok(())
        );
    }

    #[test]
    fn a_copy_that_is_not_the_last_needs_no_rule() {
        assert_eq!(EvictionBacking::not_the_last_copy().admit(), Ok(()));
        assert_eq!(
            EvictionBacking::last_exact_copy(None).admit(),
            Err(BackingRefusal::NoRule)
        );
    }
}
