// =============================================================================
// File: phase.rs
// Description: The phases of one propose/verify cycle, as the list a preemption can land between.
// Example: assert_eq!(SpeculationPhase::SEQUENCE.first(), Some(&SpeculationPhase::Propose));
// =============================================================================

//! A cycle that can be interrupted "anywhere" cannot be tested, because "anywhere" is not a value.
//! These five phases are the points a preemption, a device loss or a cancellation can land
//! between, and [`crate::session::SpeculationSession::cycle_interrupted_after`] takes one — so the
//! card's *"interruption tests in every phase of the cycle"* is a loop over [`SpeculationPhase::SEQUENCE`]
//! rather than five hand-written cases that can quietly stop covering a phase somebody added.

use std::fmt;

/// One phase of the propose/verify cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpeculationPhase {
    /// The providers have proposed and nothing has touched the state.
    Propose,
    /// The draft blocks are appended to the state and nothing is verified.
    ///
    /// This is where speculation is at its most dangerous: the state has grown by tokens no
    /// verification has seen yet.
    DraftAppend,
    /// The target has answered and verification has not started.
    TargetAnswer,
    /// Verification has accepted some prefix and has not finished.
    PartialAcceptance,
    /// Verification finished. Nothing has been committed.
    Verified,
}

impl SpeculationPhase {
    /// Every phase, in the order the cycle passes through them.
    pub const SEQUENCE: &'static [Self] = &[
        Self::Propose,
        Self::DraftAppend,
        Self::TargetAnswer,
        Self::PartialAcceptance,
        Self::Verified,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Propose => "propose",
            Self::DraftAppend => "draft-append",
            Self::TargetAnswer => "target-answer",
            Self::PartialAcceptance => "partial-acceptance",
            Self::Verified => "verified",
        }
    }

    /// Whether a cycle stopped at this phase has anything the commit may take.
    ///
    /// Only [`Self::Verified`] does. Every earlier phase holds draft state that no verification
    /// confirmed, and chapter 21.2 commits exactly what verify accepted.
    #[must_use]
    pub const fn is_committable(self) -> bool {
        matches!(self, Self::Verified)
    }
}

impl fmt::Display for SpeculationPhase {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}
