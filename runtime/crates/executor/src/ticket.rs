// =============================================================================
// File: ticket.rs
// Description: The execution ticket of chapter 15: one submission intent, one completion event,
//              the leases that protect what it touches, and the token that can cancel it.
// Example: let ticket = port.submit(&plan, request)?;
// =============================================================================

use crate::cancellation::CancellationToken;
use crate::identity::SubmissionIntentId;
use crate::lease::{ResourceLease, StateReadLease};
use std::fmt;
use tenta_memory::EventId;

/// One submitted operation, as the caller holds it.
///
/// The fields are private and there is no public constructor. A ticket is minted by the runtime
/// together with the event it names and the leases it carries; a ticket a caller could assemble
/// would name a completion nothing will signal and leases nothing took.
#[derive(Clone, Debug)]
pub struct ExecutionTicket {
    submission_intent: SubmissionIntentId,
    completion: EventId,
    leases: Vec<ResourceLease>,
    state_read_leases: Vec<StateReadLease>,
    cancellation: CancellationToken,
}

impl ExecutionTicket {
    pub(crate) const fn issue(
        submission_intent: SubmissionIntentId,
        completion: EventId,
        leases: Vec<ResourceLease>,
        state_read_leases: Vec<StateReadLease>,
        cancellation: CancellationToken,
    ) -> Self {
        Self {
            submission_intent,
            completion,
            leases,
            state_read_leases,
            cancellation,
        }
    }

    #[must_use]
    pub const fn submission_intent(&self) -> SubmissionIntentId {
        self.submission_intent
    }

    /// The completion event. Every operation of this executor has one.
    #[must_use]
    pub const fn completion(&self) -> EventId {
        self.completion
    }

    #[must_use]
    pub fn leases(&self) -> &[ResourceLease] {
        &self.leases
    }

    #[must_use]
    pub fn state_read_leases(&self) -> &[StateReadLease] {
        &self.state_read_leases
    }

    #[must_use]
    pub const fn cancellation(&self) -> &CancellationToken {
        &self.cancellation
    }
}

impl fmt::Display for ExecutionTicket {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} completing on {} with {} resource and {} state leases",
            self.submission_intent,
            self.completion,
            self.leases.len(),
            self.state_read_leases.len()
        )
    }
}
