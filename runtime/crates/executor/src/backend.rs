// =============================================================================
// File: backend.rs
// Description: The boundary a backend implements. Nothing here names a vendor, a queue format, a
//              doorbell or an ioctl; the direction is core-defines, backend-implements.
// Example: impl ExecutionBackend for MyAdapter { .. }
// =============================================================================

use crate::error::ExecutorResult;
use crate::identity::SubmissionIntentId;
use crate::operation::BackendOperation;
use crate::recovery::{AttemptRecoveryCapabilities, BackendAttemptRecovery};
use crate::runtime::CompletionSignal;
use crate::site::MaterializedEdge;
use crate::visibility::{FenceSide, MemoryVisibilityModel};
use std::fmt;
use tenta_core_types::{DeviceId, PlanEpoch};
use tenta_device::ExecutionConcurrencyCapabilities;
use tenta_memory::EventId;

/// One unit of work, as the backend receives it.
///
/// The completion event is part of it, and the signal that settles it is a separate value handed
/// over with it. A backend cannot complete work it was not given, and it cannot complete the same
/// work twice, because the signal is consumed by completing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchRequest {
    intent: SubmissionIntentId,
    completion: EventId,
    epoch: PlanEpoch,
    operation: BackendOperation,
}

impl DispatchRequest {
    pub(crate) const fn build(
        intent: SubmissionIntentId,
        completion: EventId,
        epoch: PlanEpoch,
        operation: BackendOperation,
    ) -> Self {
        Self {
            intent,
            completion,
            epoch,
            operation,
        }
    }

    #[must_use]
    pub const fn intent(&self) -> SubmissionIntentId {
        self.intent
    }

    #[must_use]
    pub const fn completion(&self) -> EventId {
        self.completion
    }

    /// The published plan epoch this work was released under.
    #[must_use]
    pub const fn epoch(&self) -> PlanEpoch {
        self.epoch
    }

    #[must_use]
    pub const fn operation(&self) -> &BackendOperation {
        &self.operation
    }
}

impl fmt::Display for DispatchRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} completing on {} at epoch {}",
            self.intent, self.completion, self.epoch
        )
    }
}

/// What a backend has to offer before the executor will release work to it.
///
/// [`ExecutionBackend::concurrency`] hands back `ExecutionConcurrencyCapabilities` from
/// `tenta-device`, which invariant 32 makes the only source of truth about concurrency. This trait
/// deliberately adds no second flag beside it: the executor reads the limits off that value and
/// enforces them, and a backend that wants more in flight says so there.
pub trait ExecutionBackend: Send + Sync {
    fn device(&self) -> DeviceId;

    /// The version of this execution contract the backend was built against.
    fn contract_version(&self) -> u32;

    fn concurrency(&self) -> &ExecutionConcurrencyCapabilities;

    /// When a write becomes visible, and what it costs to make it so.
    fn visibility(&self) -> &MemoryVisibilityModel;

    /// What the backend guarantees about attempts across a crash. `None` is a legal answer and
    /// does not disqualify the backend.
    fn attempt_recovery(&self) -> Option<AttemptRecoveryCapabilities>;

    /// The recovery provider, present exactly when the backend declares a durable level.
    fn recovery_provider(&self) -> Option<&dyn BackendAttemptRecovery>;

    /// Emits the fences the executor worked out from this backend's own declared model. The edge
    /// carries them; the backend does not decide them again here.
    fn emit_fence(&self, edge: &MaterializedEdge, side: FenceSide) -> ExecutorResult<()>;

    /// Takes the work and the one signal that can complete it.
    fn dispatch(&self, work: DispatchRequest, signal: CompletionSignal) -> ExecutorResult<()>;

    /// Waits for the whole device to go idle.
    ///
    /// This is an administrative and diagnostic operation. It is reachable from
    /// [`crate::runtime::Administration`] and from nowhere on the submission path.
    fn synchronize(&self) -> ExecutorResult<()>;
}
