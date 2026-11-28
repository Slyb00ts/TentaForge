// =============================================================================
// File: lib.rs
// Description: The transport layer: where bytes from a socket become data of this process, and
//              where the trust boundary moves with them.
// Example: let mut connection = PortableConnection::connect(address, &config, &mut challenges)?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! `tenta-transport` is chapters 28, 28.1, 28.3 and 30 of the architecture, plus the part of
//! `ARCH-SECURITY` that applies at the network edge. It is the only place in the runtime where a
//! byte somebody else chose becomes a byte this process acts on, so its contract is not the happy
//! path: it is what happens on a break, a delay, a duplicate and a reordering.
//!
//! ## Four rules, each of them a test rather than a paragraph
//!
//! **The two planes are separated by types, not by convention.**
//! [`plane::ControlPayload`]'s only constructor refuses anything over
//! [`frame::MAX_CONTROL_PAYLOAD_BYTES`], so a caller holding a tensor cannot build one — the
//! control plane cannot carry bulk because there is no value that would let it.
//! [`plane::RouteTicket`] has no public constructor at all, so the data plane cannot name a
//! destination the control plane did not decide. Neither restriction can be worked around from
//! outside this crate, and both have a `compile_fail` doctest.
//!
//! **Nothing off the wire is trusted.** Every length, offset and count is range-checked before it
//! is used and every arithmetic on one is checked. [`frame::FrameHeader::decode`] validates the
//! declared payload length *before* the reader reserves anything, which is why a hostile
//! `u32::MAX` costs one comparison rather than four gigabytes.
//!
//! **The layout has one source, and the compiler holds it to that.** [`frame::FrameField`],
//! [`frame::FRAME_FIELDS`] and its length, [`frame::FrameField::width`] and
//! [`frame::FrameField::as_str`] all expand from a single `frame_fields!` list, so a field the enum
//! has is a field the table has; and [`frame::FrameField::offset`] is the only place an offset
//! comes from. The writer, the reader and even the fault-injecting relay go through it, so the pair
//! that this tree has been punished for five times cannot drift.
//!
//! **A refusal is never a default.** An unknown protocol version, frame kind or access class is an
//! error. An unreachable control plane is a declared degradation the caller matches on. There is no
//! `Other`, no `Unknown` and no `Default` in the error taxonomy.
//!
//! ## What is here and what is not
//!
//! The only **implemented** path is [`access::TransportAccessClass::Portable`] — TCP through the
//! standard system API, on real sockets. `DriverDirect`, `SystemLibrary` and `VendorProvider` are
//! classified and probed, and their absence removes a path rather than stopping the process, which
//! is chapter 28.3's rule and is what `missing_transport_library_is_absent_path_not_startup_error`
//! checks. A real verbs adapter is out of P02 entirely.
//!
//! Collectives, communicator lifecycle and membership belong to `TF-P02-026`. The handoff protocol,
//! `HandoffImportCommit`, owner CAS and outbox retransmission belong to `TF-P02-027`. Router and
//! admission decisions belong to `TF-P02-024` and `TF-P02-018`. Nothing here decides any of them.
//!
//! Chapter 30's cross-layer `ErrorClass` enum does not exist anywhere in this workspace.
//! [`error::TransportError`] is shaped to be exactly what its `Transport(..)` arm would hold —
//! retryability, scope, resource invalidation and a preserved cause chain — and this crate does not
//! create a private copy of a seven-arm taxonomy six of whose arms belong to other layers.
//!
//! ## Two compilations that must fail
//!
//! A retry of a non-idempotent operation:
//!
//! ```compile_fail
//! use tenta_transport::transfer::{AtMostOnce, SendRequest};
//!
//! fn retry(request: &SendRequest<AtMostOnce>) {
//!     let _ = request.retry_attempt();
//! }
//! ```
//!
//! And a data plane that decides where traffic goes:
//!
//! ```compile_fail
//! use tenta_transport::frame::TransferIdentity;
//! use tenta_transport::plane::{RouteTicket, TransportNodeId};
//!
//! fn route(identity: TransferIdentity, target: TransportNodeId) -> RouteTicket {
//!     RouteTicket::new(identity, target)
//! }
//! ```

pub mod access;
pub mod auth;
pub mod egress;
pub mod error;
pub mod fault;
pub mod frame;
mod layout;
pub mod plane;
pub mod portable;
pub mod queue;
pub mod registration;
mod rng;
pub mod transfer;

pub use access::{
    ChosenPath, EncryptionInTransit, EncryptionRequirement, PathAbsence, PathAvailability,
    PointToPointTransport, ReceiveRequest, TransportAccessClass, TransportCapabilities,
    TransportPathSet,
};
pub use error::{
    BlockedAddressClass, FailureScope, ResourceInvalidation, Retryability, TransportError,
    TransportErrorKind, TransportResult,
};
pub use frame::{
    BlockChecksum, FrameField, FrameFlags, FrameHeader, FrameKind, HEADER_BYTES, IdempotencyKey,
    MAX_CONTROL_PAYLOAD_BYTES, MAX_FRAME_PAYLOAD_BYTES, MAX_HANDSHAKE_PAYLOAD_BYTES,
    TransferIdentity,
};
pub use plane::{
    ControlDecision, ControlEpoch, ControlGate, ControlMessage, ControlPayload, ControlPlaneHealth,
    DegradationPolicy, DistributedAdmission, FencingToken, LogicalTime, RouteTicket,
    SuspensionReason, TransportNodeId,
};
pub use portable::{
    PortableConfig, PortableConnection, PortableListener, PortableTransport, ReceiveGuard,
};
pub use queue::{BoundedQueue, Completion, CompletionOutcome, CompletionQueue, QueueFill};
pub use registration::{
    BufferRef, LocalKey, MemoryVisibility, Registration, RegistrationId, RegistrationLease,
    RegistrationLeaseId, RegistrationTable, RemoteAccess, RemoteKey, RemotePermissions,
    ScatterGatherEntry, ScatterGatherList, TransferContract, TransferOrdering,
};
pub use transfer::{
    AcceptOutcome, AssemblerLimits, AtMostOnce, Idempotent, OutboundSend, ReceivedPayload,
    SendRequest, SendSemantics, SendSemanticsKind, TransferAssembler, TransportTransferTicket,
};

#[cfg(test)]
mod tests;
