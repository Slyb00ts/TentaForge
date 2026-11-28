// =============================================================================
// File: identity.rs
// Description: The nominal identities this crate owns. Nothing here is a driver handle, a queue
//              index in an ioctl or a device address; those belong to a backend, and no backend is
//              named in this crate.
// Example: let intent = SubmissionIntentId::new(7)?;
// =============================================================================

use crate::error::{ExecutorRefusal, ExecutorResult};
use std::fmt;
use std::num::NonZeroU64;

/// Which identity refused, for the boundaries where the type is no longer carrying the
/// distinction.
///
/// There is no `Unknown` variant and no `Default`. A kind this build does not know is a refusal:
/// a value decoding as "some identity" is exactly what the distinct types exist to prevent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExecutorIdentityKind {
    SubmissionIntent,
    StateReadLease,
    TransportLink,
    BackendOperationKind,
    BackendIncarnation,
    AttemptRecoveryDomain,
    OperationAttempt,
    AttemptInFlightLease,
    RequestSlotLease,
    SecurityScope,
    LogicalState,
}

impl ExecutorIdentityKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SubmissionIntent => "submission-intent",
            Self::StateReadLease => "state-read-lease",
            Self::TransportLink => "transport-link",
            Self::BackendOperationKind => "backend-operation-kind",
            Self::BackendIncarnation => "backend-incarnation",
            Self::AttemptRecoveryDomain => "attempt-recovery-domain",
            Self::OperationAttempt => "operation-attempt",
            Self::AttemptInFlightLease => "attempt-in-flight-lease",
            Self::RequestSlotLease => "request-slot-lease",
            Self::SecurityScope => "security-scope",
            Self::LogicalState => "logical-state",
        }
    }
}

impl fmt::Display for ExecutorIdentityKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

macro_rules! executor_id {
    ($name:ident, $kind:expr, $doc:literal) => {
        #[doc = $doc]
        ///
        /// A nominal type over a non-zero number. It carries no pointer, no device address and no
        /// driver handle.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(NonZeroU64);

        impl $name {
            /// The kind this identity is, for the refusal it produces.
            pub const KIND: ExecutorIdentityKind = $kind;

            /// Builds the identity, refusing zero.
            ///
            /// Zero is the vacant slot: an identity read out of a structure nobody wrote comes
            /// back as zero, and admitting it would let untouched bytes answer as live work.
            pub fn new(raw: u64) -> ExecutorResult<Self> {
                match NonZeroU64::new(raw) {
                    Some(value) => Ok(Self(value)),
                    None => Err(ExecutorRefusal::ZeroIdentity { kind: Self::KIND }),
                }
            }

            #[must_use]
            pub const fn get(self) -> u64 {
                self.0.get()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{}:{}", Self::KIND.as_str(), self.0.get())
            }
        }
    };
}

executor_id!(
    SubmissionIntentId,
    ExecutorIdentityKind::SubmissionIntent,
    "One durable intent to submit. Every ticket names exactly one, and a ticket is the only place \
     the completion event, the resource leases and the state read leases of that intent meet."
);
executor_id!(
    StateReadLeaseId,
    ExecutorIdentityKind::StateReadLease,
    "One pin on a resolved representation, held at least until the completion of the ticket that \
     resolved it."
);
executor_id!(
    TransportLinkId,
    ExecutorIdentityKind::TransportLink,
    "One transport between two execution sites. Not a socket, not a queue pair: an identity the \
     dependency graph can name so a happens-before edge can cross a transport."
);
executor_id!(
    BackendOperationKindId,
    ExecutorIdentityKind::BackendOperationKind,
    "A registered operation kind outside the closed list, carried by `BackendOperationKind::Custom`."
);
executor_id!(
    BackendIncarnationId,
    ExecutorIdentityKind::BackendIncarnation,
    "One incarnation of a backend provider. A restart is a new incarnation, and whether it may \
     answer for the previous one's attempts is a property of the recovery domain, not of the process."
);
executor_id!(
    AttemptRecoveryDomainId,
    ExecutorIdentityKind::AttemptRecoveryDomain,
    "The durable domain an attempt's status lives in. The source of truth for a status is the \
     provider in this domain, not the caller and not the process that started the attempt."
);
executor_id!(
    OperationAttemptId,
    ExecutorIdentityKind::OperationAttempt,
    "One attempt at one operation. A retry is a different attempt of the same idempotency key."
);
executor_id!(
    AttemptInFlightLeaseId,
    ExecutorIdentityKind::AttemptInFlightLease,
    "The lease an `InFlight` status stands on. `InFlight` without one is a refusal."
);

executor_id!(
    RequestSlotLeaseId,
    ExecutorIdentityKind::RequestSlotLease,
    "One occupancy of one request slot. A slot number alone says nothing after a hand-over — it is \
     the same slot, which is exactly the problem — so the lease identity and the slot generation \
     are compared together."
);
