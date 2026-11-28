// =============================================================================
// File: limits.rs
// Description: The bounds a deployment declares. No `Default`: an unbounded collective is how a
//              hostile count becomes an allocation, and a number nobody chose is not a bound.
// Example: CollectiveLimits::new(64, 4096, 128, 512)?
// =============================================================================

use crate::error::{CollectiveError, CollectiveErrorKind, CollectiveResult};

// **A note on the four numbers below.** `E141` matches a constant by name *and* value, so the same
// value under a different name is invisible to it. These four were swept against the tree by hand
// on 2026-08-21. `4_096` appears in twelve other places under twelve other names — a pickle stack
// depth, a GGUF name limit, an RMS column count, a state block count — and `65_536` in three.
// None of them is this concept, so none of them is a duplicate: they are the tree's most common
// powers of two colliding by arithmetic rather than by meaning. One coincidence *was* close
// enough to be confusable and was changed: the token ceiling used to be `1_048_576`, which is
// `tenta_reference::MAX_REFERENCE_ELEMENTS` exactly, and both bound "how many things one
// CPU-grade computation will process". It is `262_144` now, which nothing else in the tree holds.

/// The largest member count this build will accept a declaration of.
///
/// A ceiling on the *declaration*, not the bound itself: a deployment picks its own bound below
/// this, and a configuration that asks for more is refused where it is written rather than where
/// it first allocates.
pub const MEMBER_CEILING: u64 = 4_096;

/// The largest element count this build will accept a declaration of.
pub const ELEMENT_CEILING: u64 = 16_777_216;

/// The largest expert count this build will accept a declaration of.
pub const EXPERT_CEILING: u64 = 65_536;

/// The largest token count this build will accept a declaration of.
pub const TOKEN_CEILING: u64 = 262_144;

/// What a deployment declares a collective may be asked for.
///
/// **There is no `Default` and no `new_unbounded`.** Every field is checked against zero and
/// against its ceiling at construction, so a bound that would admit everything cannot be built and
/// a bound that would admit nothing cannot either.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollectiveLimits {
    max_members: u64,
    max_elements: u64,
    max_experts: u64,
    max_tokens: u64,
}

impl CollectiveLimits {
    /// Builds the bounds, refusing a zero and refusing anything past this build's ceiling.
    pub fn new(
        max_members: u64,
        max_elements: u64,
        max_experts: u64,
        max_tokens: u64,
    ) -> CollectiveResult<Self> {
        check("members", max_members, MEMBER_CEILING)?;
        check("elements", max_elements, ELEMENT_CEILING)?;
        check("experts", max_experts, EXPERT_CEILING)?;
        check("tokens", max_tokens, TOKEN_CEILING)?;
        Ok(Self {
            max_members,
            max_elements,
            max_experts,
            max_tokens,
        })
    }

    #[must_use]
    pub const fn max_members(&self) -> u64 {
        self.max_members
    }

    #[must_use]
    pub const fn max_elements(&self) -> u64 {
        self.max_elements
    }

    #[must_use]
    pub const fn max_experts(&self) -> u64 {
        self.max_experts
    }

    #[must_use]
    pub const fn max_tokens(&self) -> u64 {
        self.max_tokens
    }
}

fn check(field: &'static str, declared: u64, ceiling: u64) -> CollectiveResult<()> {
    if declared == 0 {
        return Err(CollectiveError::new(CollectiveErrorKind::ZeroLimit {
            field,
        }));
    }
    if declared > ceiling {
        return Err(CollectiveError::new(CollectiveErrorKind::LimitTooLarge {
            field,
            declared,
            ceiling,
        }));
    }
    Ok(())
}
