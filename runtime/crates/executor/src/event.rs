// =============================================================================
// File: event.rs
// Description: The completion event of chapter 15: its status, its outcome, the callback it can
//              carry, and the concrete event the runtime hands out.
// Example: ticket_event.wait(Some(Instant::now() + Duration::from_millis(50)))?
// =============================================================================

use crate::error::{ExecutorRefusal, ExecutorResult, VariantSubject};
use std::fmt;
use std::sync::{Condvar, Mutex};
use std::time::Instant;
use tenta_core_types::RequestId;
use tenta_memory::EventId;
use tenta_telemetry::TraceStage;

/// How a backend operation ended, as the backend reports it.
///
/// Cancellation is not here. Whether a request asked for cancellation is the executor's knowledge,
/// not the backend's, and a backend that could report "cancelled" would be reporting a decision it
/// did not make.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BackendOutcome {
    Succeeded,
    Failed(BackendError),
}

/// What went wrong inside a backend, as data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendError {
    kind: BackendErrorKind,
    code: u64,
}

impl BackendError {
    #[must_use]
    pub const fn new(kind: BackendErrorKind, code: u64) -> Self {
        Self { kind, code }
    }

    #[must_use]
    pub const fn kind(self) -> BackendErrorKind {
        self.kind
    }

    /// The backend's own code, carried opaquely. It is a number, never a string: an error that
    /// repeats untrusted bytes into a log is a way of moving them somewhere they are trusted.
    #[must_use]
    pub const fn code(self) -> u64 {
        self.code
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} ({})", self.kind, self.code)
    }
}

/// The classes of backend failure this contract distinguishes.
///
/// No `Other`. A class nobody named must not be handled as one somebody already handles, because
/// the retry policy branches on exactly this.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum BackendErrorKind {
    /// The device faulted.
    Fault,
    /// The operation did not finish inside the time the backend allows it.
    Timeout,
    /// The backend refused before doing anything.
    Rejected,
    /// The backend lost the operation and cannot say whether it took effect.
    Lost,
    /// A backend resource ran out.
    Exhausted,
    /// The operation was aborted by the device or its driver.
    Aborted,
}

impl BackendErrorKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fault => "fault",
            Self::Timeout => "timeout",
            Self::Rejected => "rejected",
            Self::Lost => "lost",
            Self::Exhausted => "exhausted",
            Self::Aborted => "aborted",
        }
    }
}

impl fmt::Display for BackendErrorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One asynchronous failure, attributed.
///
/// The event is part of the value rather than beside it, and so is the request. There is no path
/// in this crate that produces a failure without both, which is what "an asynchronous error is
/// attributed to an event and propagated to the request" has to mean if it is to be checkable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionFailure {
    event: EventId,
    request: RequestId,
    stage: TraceStage,
    error: BackendError,
}

impl ExecutionFailure {
    pub(crate) const fn attribute(
        event: EventId,
        request: RequestId,
        stage: TraceStage,
        error: BackendError,
    ) -> Self {
        Self {
            event,
            request,
            stage,
            error,
        }
    }

    #[must_use]
    pub const fn event(&self) -> EventId {
        self.event
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    /// Where in the request trace the failure happened.
    #[must_use]
    pub const fn stage(&self) -> TraceStage {
        self.stage
    }

    #[must_use]
    pub const fn error(&self) -> BackendError {
        self.error
    }
}

impl fmt::Display for ExecutionFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} on {} at {}: {}",
            self.request, self.event, self.stage, self.error
        )
    }
}

/// How an event ended.
///
/// The two completions are distinct values, not one value plus a flag. A request that asked for
/// cancellation and got work that had already been dispatched must be able to tell that from work
/// that was never cancelled, and it must not be told the work was stopped when it was not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EventOutcome {
    /// The work ran and finished. Nobody asked for it to stop.
    Completed,
    /// Cancellation was asked for after the work had been irrevocably dispatched. The work ran to
    /// completion anyway, and this says so rather than pretending it was interrupted.
    CompletedAfterCancellationRequest,
    /// Cancellation was asked for before dispatch, and no work was created.
    CancelledBeforeDispatch,
    /// The work failed, and the failure names the event it belongs to.
    Failed(ExecutionFailure),
    /// The work never reached a backend at all: its admission refused after this event existed
    /// but before anything was dispatched. Its own answer is the refusal, not a backend's.
    RefusedBeforeDispatch,
}

impl EventOutcome {
    /// Whether a cancellation request was in force when this outcome was decided.
    #[must_use]
    pub const fn followed_cancellation(&self) -> bool {
        matches!(
            self,
            Self::CompletedAfterCancellationRequest | Self::CancelledBeforeDispatch
        )
    }

    /// Whether the backend ever received the work.
    #[must_use]
    pub const fn reached_backend(&self) -> bool {
        matches!(
            self,
            Self::Completed | Self::CompletedAfterCancellationRequest | Self::Failed(_)
        )
        // `RefusedBeforeDispatch` is the one outcome whose work no backend ever saw.
    }

    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::CompletedAfterCancellationRequest => "completed-after-cancellation-request",
            Self::CancelledBeforeDispatch => "cancelled-before-dispatch",
            Self::Failed(_) => "failed",
            Self::RefusedBeforeDispatch => "refused-before-dispatch",
        }
    }
}

impl fmt::Display for EventOutcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Failed(failure) => write!(formatter, "failed: {failure}"),
            other => formatter.write_str(other.as_str()),
        }
    }
}

/// Where an event is.
///
/// No `Default`, and no `Unknown`. A status nobody set would decode as the first one, and the
/// first one is "no work has been dispatched" — the most dangerous thing to believe wrongly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EventStatus {
    /// Opened, and its work has not been released to a backend.
    NotDispatched,
    /// Released to a backend and not yet settled.
    InFlight,
    /// Settled, once and for all.
    Settled(EventOutcome),
}

impl EventStatus {
    #[must_use]
    pub const fn is_settled(&self) -> bool {
        matches!(self, Self::Settled(_))
    }

    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::NotDispatched => "not-dispatched",
            Self::InFlight => "in-flight",
            Self::Settled(_) => "settled",
        }
    }

    /// Reads a status name out of text, refusing one this build does not know.
    ///
    /// `settled` is refused on purpose: a settled status without its outcome is not a status this
    /// contract has, and admitting it would let a caller learn "settled" and assume "succeeded".
    pub fn parse(text: &str) -> ExecutorResult<Self> {
        match text {
            "not-dispatched" => Ok(Self::NotDispatched),
            "in-flight" => Ok(Self::InFlight),
            _ => Err(ExecutorRefusal::UnknownVariant {
                subject: VariantSubject::EventStatus,
            }),
        }
    }
}

impl fmt::Display for EventStatus {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Settled(outcome) => write!(formatter, "settled({outcome})"),
            other => formatter.write_str(other.as_str()),
        }
    }
}

/// A callback registered against an event.
///
/// `FnOnce`, so it cannot run twice, and it is handed the identity and the outcome rather than
/// reading them back out of anything: a callback that had to look the event up could see a
/// different one.
pub type EventCallback = Box<dyn FnOnce(EventId, &EventOutcome) + Send + 'static>;

/// The completion event of chapter 15.
///
/// Every operation of this executor returns a ticket, and every ticket names one of these. There
/// is no operation without one.
pub trait ExecutionEvent: Send + Sync {
    fn id(&self) -> EventId;

    fn status(&self) -> ExecutorResult<EventStatus>;

    /// Blocks until the event settles, or until the deadline passes.
    ///
    /// The deadline is a process instant because waiting is a process activity. It is not, and
    /// must not be confused with, the durable time the attempt recovery contract runs on.
    fn wait(&self, deadline: Option<Instant>) -> ExecutorResult<EventOutcome>;

    /// Registers a callback. If the event has already settled the callback runs immediately, so
    /// there is no race in which a registration is silently dropped.
    fn add_callback(&self, callback: EventCallback) -> ExecutorResult<()>;
}

struct EventCell {
    status: EventStatus,
    callbacks: Vec<EventCallback>,
}

/// The event the runtime hands out.
///
/// It settles exactly once. The second settle is a refusal rather than a no-op, because a second
/// completion signal would retire a second lease's protection and that lease's own event would
/// then still be outstanding.
pub struct RuntimeEvent {
    id: EventId,
    cell: Mutex<EventCell>,
    settled: Condvar,
}

impl fmt::Debug for RuntimeEvent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "RuntimeEvent({})", self.id)
    }
}

impl RuntimeEvent {
    pub(crate) fn open(id: EventId) -> Self {
        Self {
            id,
            cell: Mutex::new(EventCell {
                status: EventStatus::NotDispatched,
                callbacks: Vec::new(),
            }),
            settled: Condvar::new(),
        }
    }

    pub(crate) fn mark_in_flight(&self) -> ExecutorResult<()> {
        let mut cell = self
            .cell
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?;
        if cell.status.is_settled() {
            return Err(ExecutorRefusal::EventAlreadySettled { event: self.id });
        }
        cell.status = EventStatus::InFlight;
        Ok(())
    }

    /// Settles the event and hands back the callbacks, which the caller runs after dropping every
    /// lock. A callback that ran under the event lock could not observe the event it was told about.
    pub(crate) fn settle(&self, outcome: EventOutcome) -> ExecutorResult<Vec<EventCallback>> {
        let mut cell = self
            .cell
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?;
        if cell.status.is_settled() {
            return Err(ExecutorRefusal::EventAlreadySettled { event: self.id });
        }
        cell.status = EventStatus::Settled(outcome);
        let callbacks = std::mem::take(&mut cell.callbacks);
        drop(cell);
        self.settled.notify_all();
        Ok(callbacks)
    }
}

impl ExecutionEvent for RuntimeEvent {
    fn id(&self) -> EventId {
        self.id
    }

    fn status(&self) -> ExecutorResult<EventStatus> {
        let cell = self
            .cell
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?;
        Ok(cell.status)
    }

    fn wait(&self, deadline: Option<Instant>) -> ExecutorResult<EventOutcome> {
        let mut cell = self
            .cell
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?;
        loop {
            if let EventStatus::Settled(outcome) = cell.status {
                return Ok(outcome);
            }
            match deadline {
                None => {
                    cell = self
                        .settled
                        .wait(cell)
                        .map_err(|_| ExecutorRefusal::StatePoisoned)?;
                }
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(ExecutorRefusal::WaitDeadlineExceeded { event: self.id });
                    }
                    let (guard, timeout) = self
                        .settled
                        .wait_timeout(cell, deadline - now)
                        .map_err(|_| ExecutorRefusal::StatePoisoned)?;
                    cell = guard;
                    if timeout.timed_out()
                        && !cell.status.is_settled()
                        && Instant::now() >= deadline
                    {
                        return Err(ExecutorRefusal::WaitDeadlineExceeded { event: self.id });
                    }
                }
            }
        }
    }

    fn add_callback(&self, callback: EventCallback) -> ExecutorResult<()> {
        let mut cell = self
            .cell
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?;
        if let EventStatus::Settled(outcome) = cell.status {
            drop(cell);
            callback(self.id, &outcome);
            return Ok(());
        }
        cell.callbacks.push(callback);
        Ok(())
    }
}
