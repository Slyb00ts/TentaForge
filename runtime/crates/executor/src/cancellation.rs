// =============================================================================
// File: cancellation.rs
// Description: Cancellation that stops the planning of new work and does not pretend to interrupt
//              a kernel that cannot be interrupted.
// Example: match ticket.cancellation().cancel()? { .. }
// =============================================================================

use crate::error::{ExecutorRefusal, ExecutorResult};
use std::fmt;
use std::sync::{Arc, Mutex};

/// What a cancellation request actually did.
///
/// Two values, and the difference between them is the whole contract: one of them stopped work
/// from being created, and the other did not stop anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CancellationEffect {
    /// The work had not been released to a backend, and now never will be.
    PreventedDispatch,
    /// The work had already been released to a backend. Nothing was interrupted; the ticket will
    /// still reach completion, and its outcome will say that cancellation was asked for.
    WorkAlreadyDispatched,
    /// The operation is the executor's own and irrevocable from the moment it was accepted — a
    /// resource release. Nothing was prevented and nothing was interrupted: the resource is gone,
    /// or will be as soon as the last lease on it does, and no cancellation un-gives it.
    WorkNotCancellable,
}

impl CancellationEffect {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PreventedDispatch => "prevented-dispatch",
            Self::WorkAlreadyDispatched => "work-already-dispatched",
            Self::WorkNotCancellable => "work-not-cancellable",
        }
    }
}

impl fmt::Display for CancellationEffect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Whether the executor may release this work to a backend.
///
/// The answer and the transition are one operation. A caller that could ask and then dispatch
/// would have a window in which a cancellation lands between the two, and the work would be both
/// reported as prevented and actually dispatched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DispatchClaim {
    Granted,
    RefusedByCancellation,
}

#[derive(Debug)]
struct TokenState {
    requested: bool,
    dispatched: bool,
    /// Whether cancelling this work could ever prevent anything. False for the executor's own
    /// irrevocable operations, so that asking to cancel one is answered with what actually
    /// happened rather than with a prevention that did not occur.
    cancellable: bool,
}

/// The cancellation token of a ticket.
///
/// `Clone` shares one state rather than copying it — that is the point of the type, and it is why
/// there is no `Copy`: two independent copies of a token would let one holder observe "not
/// cancelled" while another had already cancelled, and the executor would then dispatch work that
/// a request had withdrawn.
#[derive(Clone, Debug)]
pub struct CancellationToken {
    state: Arc<Mutex<TokenState>>,
}

impl CancellationToken {
    /// A token nobody has cancelled, over work nobody has dispatched.
    #[must_use]
    pub fn open() -> Self {
        Self {
            state: Arc::new(Mutex::new(TokenState {
                requested: false,
                dispatched: false,
                cancellable: true,
            })),
        }
    }

    /// A token over work that cannot be prevented: a resource release, which happens the moment the
    /// executor accepts it or as soon as the last lease on the resource goes.
    ///
    /// Before this existed, a deferred release carried an ordinary token, and when the release
    /// finally happened the ticket reported `CancelledBeforeDispatch` — the executor telling a
    /// request that the release it had just performed had been prevented, which is the exact
    /// confusion between un-dispatched and irrevocably-done work chapter 15 forbids.
    #[must_use]
    pub fn irrevocable() -> Self {
        Self {
            state: Arc::new(Mutex::new(TokenState {
                requested: false,
                dispatched: false,
                cancellable: false,
            })),
        }
    }

    /// Asks for cancellation and says what that achieved.
    ///
    /// Cancelling twice is not an error: the second call reports the same effect the first
    /// achieved. What it never does is change a `WorkAlreadyDispatched` back into a prevention.
    pub fn cancel(&self) -> ExecutorResult<CancellationEffect> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?;
        state.requested = true;
        Ok(if !state.cancellable {
            CancellationEffect::WorkNotCancellable
        } else if state.dispatched {
            CancellationEffect::WorkAlreadyDispatched
        } else {
            CancellationEffect::PreventedDispatch
        })
    }

    /// Whether a cancellation has been asked for.
    pub fn is_cancellation_requested(&self) -> ExecutorResult<bool> {
        let state = self
            .state
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?;
        Ok(state.requested)
    }

    /// Whether the work behind this token was released to a backend.
    pub fn is_dispatched(&self) -> ExecutorResult<bool> {
        let state = self
            .state
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?;
        Ok(state.dispatched)
    }

    /// Whether cancelling this work could prevent anything at all.
    pub fn is_cancellable(&self) -> ExecutorResult<bool> {
        let state = self
            .state
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?;
        Ok(state.cancellable)
    }

    /// Reads the cancellation flag and marks the work dispatched in one step.
    pub(crate) fn claim_dispatch(&self) -> ExecutorResult<DispatchClaim> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?;
        if state.requested {
            return Ok(DispatchClaim::RefusedByCancellation);
        }
        state.dispatched = true;
        Ok(DispatchClaim::Granted)
    }
}
