// =============================================================================
// File: prompt_return.rs
// Description: How a call of prompt rows came back: at its end, or stopped under its budget with nothing committed.
// Example: engine.step_prompts(&runs, &deciding, None)?.whole()?;
// =============================================================================

use super::EngineError;

/// **How a call of prompt rows came back.** A seat moves and a chunk counts only behind one that ended, so whoever makes such
/// a call reads the answer: a word that was dropped took a prompt for written that had stopped on its way.
#[must_use = "a call that stopped has moved no seat"]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PromptReturn {
    Ended,
    /// Nothing is committed, and the same call goes on from where it stands.
    Stopped,
}

impl PromptReturn {
    pub const fn of(stopped: bool) -> Self {
        if stopped { Self::Stopped } else { Self::Ended }
    }

    pub const fn stopped(self) -> bool {
        matches!(self, Self::Stopped)
    }

    /// The end of a call that was given no budget.
    ///
    /// # Errors
    /// It stopped.
    pub fn whole(self) -> Result<(), EngineError> {
        match self {
            Self::Ended => Ok(()),
            Self::Stopped => Err("a prompt call without a budget stopped before its end".into()),
        }
    }
}
