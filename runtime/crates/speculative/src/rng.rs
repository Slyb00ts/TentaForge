// =============================================================================
// File: rng.rs
// Description: The rule that makes the generator's position a function of the token index rather
//              than of how many speculation attempts were made.
// Example: let policy = SpeculationRngPolicy::of(0, 1)?;
// =============================================================================

//! Chapter 25: *"RNG stream consumption on acceptance and rejection is defined
//! deterministically, so that the result in `Deterministic` mode does not depend on the number of
//! speculation attempts"*.
//!
//! The obvious implementation — let the generator advance naturally and rewind it on a rejection —
//! is the one that breaks the first time an optimisation skips the draw for a proposal rejected
//! early. So the rule here is not a rewind. **Each generation position owns a fixed slot of the
//! stream**, and a selection at position `p` draws from slot `p` whatever else happened:
//!
//! ```text
//! counter(position) = base + position * stride
//! ```
//!
//! [`tenta_processors::LogicalRng`] is counter-based, so a draw is a pure function of
//! `(seed, stream, counter)` and seeking into a slot reproduces the draw exactly. Three consequences
//! follow, and all three are what the card asks for:
//!
//! - after `n` committed tokens the counter is `base + n * stride`, whatever the proposal length
//!   and whatever the acceptance rate — that is `rng_consumption_independent_of_attempts`;
//! - a rejected proposal's draws happened *inside slots that later positions re-enter*, so they
//!   leave no trace at all rather than a trace that has to be subtracted;
//! - the path without speculation, which enters position `p`'s slot and takes one draw, and the
//!   path with it, which does the same, cannot disagree about which random value position `p` used.
//!
//! A stride of one **is** natural consumption for a seeded selection, which takes exactly one draw.
//! The stride exists so a selection method that takes more than one is bounded rather than allowed
//! to borrow from the next position: [`SpeculationRngPolicy::check_slot`] refuses an overrun.

use crate::error::{SpeculationRefusal, SpeculationResult};
use tenta_processors::LogicalRng;

/// The widest slot a position may reserve.
pub const MAX_DRAWS_PER_POSITION: u32 = 8;

/// How the generator stream is divided between generation positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeculationRngPolicy {
    base: u64,
    stride: u32,
}

impl SpeculationRngPolicy {
    /// Declares the policy, refusing a slot of zero or one past the ceiling.
    pub const fn of(base: u64, stride: u32) -> SpeculationResult<Self> {
        if stride == 0 || stride > MAX_DRAWS_PER_POSITION {
            return Err(SpeculationRefusal::InvalidRngStride {
                requested: stride,
                limit: MAX_DRAWS_PER_POSITION,
            });
        }
        Ok(Self { base, stride })
    }

    /// The counter the decode loop's first position starts at.
    #[must_use]
    pub const fn base(&self) -> u64 {
        self.base
    }

    #[must_use]
    pub const fn stride(&self) -> u32 {
        self.stride
    }

    /// The counter position `position` starts at.
    pub fn slot_start(&self, position: u64) -> SpeculationResult<u64> {
        position
            .checked_mul(u64::from(self.stride))
            .and_then(|offset| self.base.checked_add(offset))
            .ok_or(SpeculationRefusal::ArithmeticOverflow {
                subject: "the generator slot of a generation position",
            })
    }

    /// Seeks the generator to the start of one position's slot.
    pub fn enter(&self, rng: &mut LogicalRng, position: u64) -> SpeculationResult<()> {
        rng.seek(self.slot_start(position)?);
        Ok(())
    }

    /// Refuses a selection that drew past the slot it was given.
    ///
    /// Checked and not corrected: a selection that needs more randomness than the configured slot
    /// holds is a configuration whose determinism claim is false, and the honest answer is to say
    /// so rather than to widen the slot at run time.
    pub fn check_slot(&self, rng: &LogicalRng, position: u64) -> SpeculationResult<()> {
        let start = self.slot_start(position)?;
        let used = rng.counter().saturating_sub(start);
        if used > u64::from(self.stride) {
            return Err(SpeculationRefusal::RngSlotOverrun {
                position,
                stride: self.stride,
                used,
            });
        }
        Ok(())
    }

    /// Puts the generator at the slot of the next position to be generated.
    ///
    /// This is the one statement of the consumption rule. It is a function of `position` and of
    /// nothing else — not of how many proposals were made, not of how many were rejected, and not
    /// of where the last selection happened to leave the counter.
    pub fn settle(&self, rng: &mut LogicalRng, position: u64) -> SpeculationResult<()> {
        rng.seek(self.slot_start(position)?);
        Ok(())
    }
}
