// =============================================================================
// File: termination.rs
// Description: When generation stops: stop tokens, stop strings across token boundaries, a token
//              budget, a wall-clock budget and cancellation.
// Example: let verdict = policy.observe(token, &piece)?;
// =============================================================================

//! Chapter 21.1 lists what a request runtime has to support as part of the generation contract:
//! stop tokens and stop strings *including ones that cross token boundaries*, `max tokens`,
//! `max time` and cancellation.
//!
//! ## The stop string is not scanned twice
//!
//! `tenta_request_runtime::StreamingDetokenizer` already holds back a suffix that could begin a
//! stop string and resolves it on the next token — that is `TF-P02-019`'s contract and this module
//! **drives** it rather than scanning for stop strings a second time. A second scanner would be two
//! places that have to agree about what counts as a stop, which is the shape this tree has been
//! bitten by.
//!
//! So a stop string crossing a token boundary is detected here because it is detected there: the
//! bytes of two tokens land in one buffer and the match is found in the buffer, not in either
//! token.
//!
//! ## The two causes the stream does not name
//!
//! `StopReason` has four variants — a stop string, end-of-sequence, the token budget, and
//! cancellation. Two conditions of chapter 21.1 are not among them: a **wall-clock** budget, and a
//! **configured stop token that is not the end-of-sequence token**. [`TerminationCause`] therefore
//! carries the stream's own reason for the four it names and adds those two, rather than
//! restating the four.

use crate::error::{ProcessorRefusal, ProcessorResult};
use std::time::{Duration, Instant};
use tenta_request_runtime::{StopReason, StreamingDetokenizer, TokenId, TokenPiece};

/// Why generation stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TerminationCause {
    /// A reason the output stream itself names: a stop string, the end-of-sequence token, the
    /// token budget or cancellation.
    Stream(StopReason),
    /// A configured stop token that is not the end-of-sequence token.
    StopToken { token: TokenId },
    /// The wall-clock budget.
    TimeBudget {
        elapsed_micros: u64,
        budget_micros: u64,
    },
}

impl TerminationCause {
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Stream(reason) => reason.as_str(),
            Self::StopToken { .. } => "a configured stop token",
            Self::TimeBudget { .. } => "the time budget",
        }
    }
}

/// Whether generation continues, and what was emitted on the way.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TerminationVerdict {
    /// Keep going. `emitted` is the text that is now safe to send.
    Continue { emitted: String },
    /// Stop. `emitted` is the text produced before the stop; nothing after it is emitted.
    Stop {
        cause: TerminationCause,
        emitted: String,
    },
}

impl TerminationVerdict {
    /// The text this step made safe to emit.
    #[must_use]
    pub fn emitted(&self) -> &str {
        match self {
            Self::Continue { emitted } | Self::Stop { emitted, .. } => emitted,
        }
    }

    #[must_use]
    pub const fn is_stop(&self) -> bool {
        matches!(self, Self::Stop { .. })
    }
}

/// The conditions one request stops on.
///
/// Built through [`Self::new`], which refuses a policy that can never fire: `max_tokens` is
/// required, so a request cannot be admitted with no bound at all and generate for ever. Everything
/// else is optional and narrows it.
pub struct TerminationPolicy {
    stop_tokens: Vec<TokenId>,
    end_of_sequence: TokenId,
    max_tokens: u32,
    wall_clock_micros: Option<u64>,
    detokenizer: StreamingDetokenizer,
    produced: u32,
    started: Instant,
    cancelled: bool,
    finished: Option<TerminationCause>,
}

impl TerminationPolicy {
    /// Builds the policy.
    ///
    /// `max_tokens` of zero is refused for the same reason
    /// `tenta_request_runtime::GenerationParameters::validated` refuses it: a request for no tokens
    /// has no result. An empty stop string is refused by the detokenizer, because every position
    /// begins one.
    pub fn new(
        stop_tokens: Vec<TokenId>,
        end_of_sequence: TokenId,
        max_tokens: u32,
        stop_strings: Vec<String>,
        wall_clock: Option<Duration>,
    ) -> ProcessorResult<Self> {
        if max_tokens == 0 {
            return Err(ProcessorRefusal::UnboundedTermination);
        }
        let wall_clock_micros = match wall_clock {
            None => None,
            Some(budget) => {
                let micros = u64::try_from(budget.as_micros()).map_err(|_| {
                    ProcessorRefusal::BudgetOverflow {
                        subject: "the generation wall-clock budget",
                    }
                })?;
                if micros == 0 {
                    return Err(ProcessorRefusal::BudgetOverflow {
                        subject: "a generation wall-clock budget of zero",
                    });
                }
                Some(micros)
            }
        };
        Ok(Self {
            stop_tokens,
            end_of_sequence,
            max_tokens,
            wall_clock_micros,
            detokenizer: StreamingDetokenizer::new(stop_strings)?,
            produced: 0,
            started: Instant::now(),
            cancelled: false,
            finished: None,
        })
    }

    /// Marks the request cancelled. The next [`Self::observe`] stops.
    ///
    /// Cancellation does not pretend to interrupt work already in flight; it stops the *policy*
    /// from admitting another token, which is the half of cancellation this module owns.
    pub const fn cancel(&mut self) {
        self.cancelled = true;
    }

    /// How many tokens have been accepted.
    #[must_use]
    pub const fn produced(&self) -> u32 {
        self.produced
    }

    /// Why generation stopped, if it has.
    #[must_use]
    pub const fn finished(&self) -> Option<&TerminationCause> {
        self.finished.as_ref()
    }

    /// Everything emitted so far, in order.
    #[must_use]
    pub fn emitted(&self) -> &str {
        self.detokenizer.emitted()
    }

    /// Text decoded and held back because it could still begin a stop string.
    #[must_use]
    pub fn held(&self) -> &str {
        self.detokenizer.held()
    }

    /// Takes one committed token and its vocabulary piece.
    ///
    /// The order of the checks is the contract: cancellation and the clock are checked *before* the
    /// token is added to the stream, because a request that was cancelled must not emit one more
    /// fragment; the stop token and the budget are checked after, because the token that hit the
    /// budget is still part of the answer.
    pub fn observe(
        &mut self,
        token: TokenId,
        piece: &TokenPiece,
    ) -> ProcessorResult<TerminationVerdict> {
        if let Some(cause) = &self.finished {
            return Ok(TerminationVerdict::Stop {
                cause: cause.clone(),
                emitted: String::new(),
            });
        }
        if self.cancelled {
            return self.stop(
                TerminationCause::Stream(StopReason::Cancelled),
                String::new(),
            );
        }
        if let Some(budget) = self.wall_clock_micros {
            let elapsed = u64::try_from(self.started.elapsed().as_micros()).unwrap_or(u64::MAX);
            if elapsed > budget {
                return self.stop(
                    TerminationCause::TimeBudget {
                        elapsed_micros: elapsed,
                        budget_micros: budget,
                    },
                    String::new(),
                );
            }
        }
        if token == self.end_of_sequence {
            let tail = self.detokenizer.finish(StopReason::EndOfSequence)?;
            return self.stop(TerminationCause::Stream(StopReason::EndOfSequence), tail);
        }
        if self.stop_tokens.contains(&token) {
            let tail = self.detokenizer.finish(StopReason::EndOfSequence)?;
            return self.stop(TerminationCause::StopToken { token }, tail);
        }
        // The detokenizer holds a suffix that could begin a stop string and resolves it on a later
        // token. A stop string spanning two tokens is found here for that reason and no other.
        let emitted = self.detokenizer.push(token.get(), piece)?;
        self.produced = self
            .produced
            .checked_add(1)
            .ok_or(ProcessorRefusal::BudgetOverflow {
                subject: "the produced-token counter",
            })?;
        if let Some(StopReason::StopString(matched)) = self.detokenizer.stopped() {
            let cause = TerminationCause::Stream(StopReason::StopString(matched.clone()));
            return self.stop(cause, emitted);
        }
        if self.produced >= self.max_tokens {
            let tail = self.detokenizer.finish(StopReason::TokenBudget)?;
            let mut text = emitted;
            text.push_str(&tail);
            return self.stop(TerminationCause::Stream(StopReason::TokenBudget), text);
        }
        Ok(TerminationVerdict::Continue { emitted })
    }

    fn stop(
        &mut self,
        cause: TerminationCause,
        emitted: String,
    ) -> ProcessorResult<TerminationVerdict> {
        self.finished = Some(cause.clone());
        Ok(TerminationVerdict::Stop { cause, emitted })
    }
}
