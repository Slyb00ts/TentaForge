// =============================================================================
// File: identity.rs
// Description: The identities of logical state, and the range a handle covers. Nothing here names a
//              physical block: that is the whole point of the separation.
// Example: StateRange::of(0, 512)?
// =============================================================================

use crate::error::{StateRefusal, StateResult};
use std::fmt;

macro_rules! identity {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Refuses zero, for the reason `tenta-core-types` gives: zero is the vacant slot, and an
        /// identity that admitted it would let untouched memory answer as a live one.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(std::num::NonZeroU64);

        impl $name {
            pub fn new(raw: u64) -> StateResult<Self> {
                match std::num::NonZeroU64::new(raw) {
                    Some(value) => Ok(Self(value)),
                    None => Err(StateRefusal::ZeroIdentity {
                        subject: stringify!($name),
                    }),
                }
            }

            #[must_use]
            pub const fn get(self) -> u64 {
                self.0.get()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{}:{}", stringify!($name), self.0)
            }
        }
    };
}

identity!(
    StateId,
    "The identity of one logical state. It outlives every physical representation of itself."
);
identity!(
    StateTypeId,
    "The identity of a registered state semantic, which is what a `StateKind::Custom` names."
);
identity!(
    SecurityScopeId,
    "The security scope a state belongs to. Resolution outside it is refused, never widened."
);
identity!(
    ModelVersionId,
    "The exact model version the state was produced for. State is not portable across it."
);
identity!(
    SafePointId,
    "A committed safe point. Fork and migration happen at one, and never between two."
);
// `NumericalLineageRoot` and the encoding map's identity were opaque newtypes here while
// `TF-P02-012` had nothing to put in them. `TF-P02-013` gave both a body — the lineage root is a
// Merkle root over the per-span leaves and the map's identity is its own Merkle root — so they live
// in `crate::encoding` now and this module does not keep a second spelling of either.

/// The half-open range of logical positions a state covers.
///
/// Half-open and checked: `end` is the first position *not* covered, the constructor refuses an
/// inverted range, and every arithmetic operation on it is checked. An off-by-one here is a prefix
/// that shares a fingerprint with a different prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateRange {
    start: u64,
    end: u64,
}

impl StateRange {
    /// The empty range at a position. A state that covers nothing yet is a legal state.
    #[must_use]
    pub const fn empty_at(start: u64) -> Self {
        Self { start, end: start }
    }

    /// A range, refusing one that ends before it starts.
    pub fn of(start: u64, end: u64) -> StateResult<Self> {
        if end < start {
            return Err(StateRefusal::InvertedRange { start, end });
        }
        Ok(Self { start, end })
    }

    #[must_use]
    pub const fn start(self) -> u64 {
        self.start
    }

    #[must_use]
    pub const fn end(self) -> u64 {
        self.end
    }

    #[must_use]
    pub const fn len(self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.end == self.start
    }

    /// Extends the range by `count` positions, refusing an overflow rather than wrapping.
    pub fn extended_by(self, count: u64) -> StateResult<Self> {
        let end = self
            .end
            .checked_add(count)
            .ok_or(StateRefusal::RangeOverflow { at: self.end })?;
        Ok(Self {
            start: self.start,
            end,
        })
    }

    /// Whether this range covers the whole of another.
    #[must_use]
    pub const fn covers(self, other: Self) -> bool {
        self.start <= other.start && other.end <= self.end
    }
}

impl fmt::Display for StateRange {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "[{}, {})", self.start, self.end)
    }
}
