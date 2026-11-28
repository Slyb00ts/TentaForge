// =============================================================================
// File: lib.rs
// Description: The backend-neutral execution contract: events, tickets, leases, happens-before,
//              declared memory visibility, cancellation, and the optional attempt-recovery
//              contract. No vendor appears here.
// Example: let (port, admin) = ExecutionRuntime::open(PlanEpoch::initial());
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

//! `executor` is the contract, not an implementation of one. It owns the shape every backend has
//! to fit through and enforces the parts of that shape that are the executor's own business:
//!
//! - every operation returns a completion event, release included, so there is no work whose end
//!   nobody can wait for;
//! - a resource is not freed while an event still protects it, and a release asked for under a
//!   live lease is deferred and then happens exactly once;
//! - a representation resolved for a submit stays pinned until that submit completes;
//! - dependencies are materialized between queues, devices and transports, and the fences an edge
//!   costs come from the backend's declared visibility model rather than from an assumption;
//! - cancellation stops work being released and never pretends to interrupt work already released;
//! - an asynchronous failure is attributed to an event and reaches the request;
//! - device-wide synchronization is on a different handle from the submission path;
//! - `InFlight` stands on a durable start record, and `Unknown` is never turned into anything.
//!
//! The one thing to know before reading further: nothing in this crate names a vendor, a queue
//! format, a doorbell or an ioctl, and it depends on no backend crate. TF-P02-029 moves the
//! existing KFD/AQL path behind this contract; if that move needs this contract changed, this
//! contract was wrong.

pub mod abi;
pub mod address;
pub mod authorization;
pub mod backend;
pub mod batch;
pub mod bindings;
pub mod cancellation;
mod canonical;
pub mod error;
pub mod event;
pub mod identity;
pub mod lease;
pub mod mutation;
pub mod operation;
pub mod plugin_export;
pub mod provider;
pub mod rebind;
pub mod recovery;
pub mod region;
pub mod runtime;
pub mod site;
pub mod slot;
pub mod store;
pub mod submit;
pub mod ticket;
pub mod time;
pub mod visibility;

pub use abi::{
    BACKEND_OPERATION_KINDS, BackendOperationKindTag, EXECUTION_CONTRACT_VERSION,
    OperationKindEntry, RECOVERY_FUNCTIONS, RecoveryFunction, RecoveryLevelEntry, ReplaySafety,
};
pub use authorization::{SlotAdmission, SlotAuthorization, SlotOperationKind};
pub use backend::{DispatchRequest, ExecutionBackend};
pub use batch::{
    BatchIndex, BatchIndexBinding, BatchIndexEntry, BlockTableSlotBinding, OccupiedBatchIndexEntry,
    RaggedSlotBinding, RequestSlotIndex, VacantBatchIndexEntry, ZeroedSlotBinding,
};
pub use bindings::{
    AdapterRepresentationBinding, BoundField, ExecutionBindings, ExecutionBindingsDraft,
    ExecutionPhase, LogicalStateBinding, LogicalStateRef, ModelSnapshotBinding, RequestSlotBinding,
    ResourceRegion, SecurityContextClaims, SecurityScopeRef,
};
pub use cancellation::{CancellationEffect, CancellationToken};
pub use error::{DurationField, ExecutorRefusal, ExecutorResult, VariantSubject};
pub use event::{
    BackendError, BackendErrorKind, BackendOutcome, EventCallback, EventOutcome, EventStatus,
    ExecutionEvent, ExecutionFailure, RuntimeEvent,
};
pub use identity::{
    AttemptInFlightLeaseId, AttemptRecoveryDomainId, BackendIncarnationId, BackendOperationKindId,
    ExecutorIdentityKind, OperationAttemptId, StateReadLeaseId, SubmissionIntentId,
    TransportLinkId,
};
pub use lease::{ResourceLease, StateReadLease};
pub use mutation::{
    BatchDelta, BatchMutation, BatchMutationKind, BatchMutationProtocol,
    CommittedSafePointAuthority, CommittedSafePointRef,
};
pub use operation::{BackendOperation, ResolvedRepresentation};
pub use provider::{DeduplicatedDispatch, DurableAttemptRecovery};
pub use rebind::{
    BoundExecutable, BoundExecutableSlot, PreparationDeadline, PreparationId, PreparationState,
    PreparedRebind, SlotPublication,
};
pub use recovery::{
    AttemptInFlightLease, AttemptRecoveryCapabilities, AttemptRecoveryLevel,
    AttemptRecoveryOperationCapability, AttemptResolution, AttemptStartRecord,
    AttemptTakeoverSemantics, BackendAttemptRecovery, BackendAttemptStatus, BackendOperationKind,
    OperationAttemptKey, OperationIdempotencyKey, RecoveryDecision, RecoveryDomainPosition,
};
pub use region::{BackendExecutableRegion, ExecutableDescriptor};
pub use runtime::{
    Administration, CompletionSignal, ExecutionEffect, ExecutionRuntime, SubmissionPort,
};
pub use site::{EdgeClass, ExecutionSite, MaterializedEdge, QueueId};
pub use slot::{
    RequestSlotId, RequestSlotLease, SlotGeneration, SlotLeaseState, SlotRegistry, SlotWorkKind,
    ZeroizationProof,
};
pub use store::RecoveryDomainStore;
pub use submit::{
    AuthorizedExecutionContext, AuthorizedSubmission, ResolvedStatePin, StateResolution,
    StateSubmitResolver, SubmitPrecondition, resolve_for_submit,
};
pub use tenta_core_types::ContentAddress;
pub use ticket::ExecutionTicket;
pub use time::{
    DurableRecoveryDeadline, RecoveryDomainCertificate, RecoveryDomainSequence, SecureTimestamp,
};
pub use visibility::{FenceKind, FenceRequirement, FenceSide, MemoryVisibilityModel};

/// A completion cannot be signalled twice, and the compiler is what says so.
///
/// [`CompletionSignal`] is consumed by completing. There is no `Clone`, no `Copy`, and no way to
/// obtain a second one for the same event: the runtime builds exactly one per dispatch and hands
/// it to exactly one backend.
///
/// ```compile_fail
/// use tenta_executor::{BackendOutcome, CompletionSignal};
///
/// fn twice(signal: CompletionSignal) -> Result<(), Box<dyn std::error::Error>> {
///     signal.complete(BackendOutcome::Succeeded)?;
///     signal.complete(BackendOutcome::Succeeded)?;
///     Ok(())
/// }
/// ```
///
/// Nor can one be cloned into a second holder: the type does not implement `Clone` at all.
///
/// ```compile_fail
/// use tenta_executor::CompletionSignal;
///
/// fn requires_clone<T: Clone>(_value: &T) {}
///
/// fn share(signal: &CompletionSignal) {
///     requires_clone(signal);
/// }
/// ```
pub mod a_completion_is_signalled_once {}

/// Durable recovery time cannot be built from the process clock.
///
/// [`SecureTimestamp`] has private fields, no `now`, no `From<std::time::Instant>` and no
/// `From<std::time::SystemTime>`. The only constructor takes a [`RecoveryDomainCertificate`], and
/// the only thing that issues one of those is a [`RecoveryDomainStore`].
///
/// ```compile_fail
/// use std::time::Instant;
/// use tenta_executor::SecureTimestamp;
///
/// fn requires_conversion<T: From<Instant>>() {}
///
/// fn from_process_clock() {
///     requires_conversion::<SecureTimestamp>();
/// }
/// ```
///
/// The fields are not reachable either, so a literal cannot stand in for the constructor.
///
/// ```compile_fail
/// use tenta_executor::{AttemptRecoveryDomainId, SecureTimestamp};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let forged = SecureTimestamp {
///     domain: AttemptRecoveryDomainId::new(1)?,
///     micros_since_domain_epoch: 0,
/// };
/// # Ok(())
/// # }
/// ```
pub mod recovery_time_is_not_process_time {}

/// Device-wide synchronization is not on the submission path.
///
/// [`SubmissionPort`] has no method that synchronizes a device, drains a queue or waits for one to
/// go idle, and no accessor that hands back the [`Administration`] handle that does.
///
/// ```compile_fail
/// use tenta_core_types::{DeviceId, PlanEpoch};
/// use tenta_executor::ExecutionRuntime;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let (port, _admin) = ExecutionRuntime::open(PlanEpoch::initial());
/// port.synchronize_device(DeviceId::new(1)?)?;
/// # Ok(())
/// # }
/// ```
///
/// ```compile_fail
/// use tenta_core_types::PlanEpoch;
/// use tenta_executor::{Administration, ExecutionRuntime};
///
/// fn escalate() -> Administration {
///     let (port, _admin) = ExecutionRuntime::open(PlanEpoch::initial());
///     port.administration()
/// }
/// ```
pub mod device_sync_is_administrative {}

/// A lease and a ticket are minted by the executor, not assembled by a caller.
///
/// [`ResourceLease`] and [`ExecutionTicket`] have private fields and no public constructor. A
/// value a caller could build would be a claim that a resource is protected and that a completion
/// is coming, and both claims are exactly what the ledger exists to answer instead.
///
/// ```compile_fail
/// use tenta_executor::ResourceLease;
/// use tenta_memory::{BufferId, EventId, ResourceId};
/// use tenta_tensor::AccessMode;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let forged = ResourceLease {
///     resource: ResourceId::Buffer(BufferId::new(1)?),
///     access: AccessMode::ReadOnly,
///     valid_until: EventId::new(1)?,
/// };
/// # Ok(())
/// # }
/// ```
pub mod leases_come_from_the_ledger {}

#[cfg(test)]
mod tests;
