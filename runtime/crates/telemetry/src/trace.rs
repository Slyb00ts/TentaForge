// =============================================================================
// File: trace.rs
// Description: The request trace of `ARCH-OBSERVABILITY` as a typed chain of stages, and an
//              identifier derived from identities rather than from anything a tenant typed.
// Example: let trace = RequestTrace::accepted(TraceId::of(request, 0));
// =============================================================================

use crate::error::{TelemetryError, TelemetryResult};
use std::fmt;
use tenta_core_types::RequestId;

/// One stage of the request trace.
///
/// The chain is the one written in `ARCH-OBSERVABILITY`. Every stage is a value of this type, so a
/// stage cannot be misspelled into a new one, and there is no `Default`: a span whose stage nobody
/// set must not decode as the first stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TraceStage {
    Accepted,
    Preprocess,
    CacheLookup,
    Admission,
    PrefillQueue,
    PrefillExecution,
    StateTransfer,
    StatefulStepQueue,
    PrefillChunk,
    Decode,
    SolverStep,
    StepCommit,
    Emit,
    CachePublish,
    ResourceRelease,
}

impl TraceStage {
    pub const ALL: [Self; 15] = [
        Self::Accepted,
        Self::Preprocess,
        Self::CacheLookup,
        Self::Admission,
        Self::PrefillQueue,
        Self::PrefillExecution,
        Self::StateTransfer,
        Self::StatefulStepQueue,
        Self::PrefillChunk,
        Self::Decode,
        Self::SolverStep,
        Self::StepCommit,
        Self::Emit,
        Self::CachePublish,
        Self::ResourceRelease,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Preprocess => "preprocess",
            Self::CacheLookup => "cache-lookup",
            Self::Admission => "admission",
            Self::PrefillQueue => "prefill-queue",
            Self::PrefillExecution => "prefill-execution",
            Self::StateTransfer => "state-transfer",
            Self::StatefulStepQueue => "stateful-step-queue",
            Self::PrefillChunk => "prefill-chunk",
            Self::Decode => "decode",
            Self::SolverStep => "solver-step",
            Self::StepCommit => "step-commit",
            Self::Emit => "emit",
            Self::CachePublish => "cache-publish",
            Self::ResourceRelease => "resource-release",
        }
    }

    /// The stages that may follow this one.
    ///
    /// Three of them are alternatives rather than a sequence — a stateful step is a prefill chunk,
    /// a decode or a solver iteration — and emission either loops back for the next step or
    /// finishes the request. That shape is why this is a successor set and not an index.
    #[must_use]
    pub const fn successors(self) -> &'static [Self] {
        match self {
            Self::Accepted => &[Self::Preprocess],
            Self::Preprocess => &[Self::CacheLookup],
            Self::CacheLookup => &[Self::Admission],
            Self::Admission => &[Self::PrefillQueue],
            Self::PrefillQueue => &[Self::PrefillExecution],
            Self::PrefillExecution => &[Self::StateTransfer],
            Self::StateTransfer => &[Self::StatefulStepQueue],
            Self::StatefulStepQueue => &[Self::PrefillChunk, Self::Decode, Self::SolverStep],
            Self::PrefillChunk | Self::Decode | Self::SolverStep => &[Self::StepCommit],
            Self::StepCommit => &[Self::Emit],
            Self::Emit => &[Self::StatefulStepQueue, Self::CachePublish],
            Self::CachePublish => &[Self::ResourceRelease],
            Self::ResourceRelease => &[],
        }
    }

    /// Whether this stage may follow `previous`.
    #[must_use]
    pub fn follows(self, previous: Self) -> bool {
        previous.successors().contains(&self)
    }
}

impl fmt::Display for TraceStage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The identifier of one request trace.
///
/// Sixteen bytes derived from a request identity and a span number. That is the whole of the type:
/// one constructor whose parameters are numbers the runtime assigned, and one rendering. There is
/// no `From<&str>`, no `new(text)`, no `Deref`, no `parse` and no way to read the bytes back out,
/// so there is no channel through which anything a tenant sent could enter an identifier or leave
/// one. An earlier version had `parse` and `as_bytes`, which between them accepted any thirty-two
/// hexadecimal digits and handed them back — enough to carry a tenant slug through a trace — and
/// neither had a consumer, because this crate has no export boundary.
///
/// ```compile_fail
/// use tenta_telemetry::trace::TraceId;
///
/// let identifier: TraceId = "summarise the attached medical report".into();
/// ```
///
/// ```compile_fail
/// use tenta_core_types::RequestId;
/// use tenta_telemetry::trace::TraceId;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let smuggled = TraceId::parse("trace:6163_6d652d6865616c7468")?;
/// let bytes = TraceId::of(RequestId::new(1)?, 0).as_bytes();
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TraceId([u8; 16]);

impl TraceId {
    /// Derives the identifier from a request identity and a span number.
    ///
    /// Both inputs are numbers the runtime assigned. Nothing a tenant sent reaches this function,
    /// so nothing a tenant sent can reach a log line that carries the result.
    #[must_use]
    pub const fn of(request: RequestId, span: u32) -> Self {
        let high = mix(request.get());
        let low = mix(request.get() ^ ((span as u64) << 32) ^ 0x9e37_79b9);
        Self((((high as u128) << 64) | (low as u128)).to_be_bytes())
    }
}

/// A deterministic 64-bit mix. Not a cryptographic hash and not claimed to be one: it exists so
/// that the identifier is derived from identities rather than being one of them in disguise.
const fn mix(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

impl fmt::Display for TraceId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("trace:")?;
        for byte in &self.0 {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// One request's position in the trace chain.
///
/// The trace advances by entering a stage, and entering one that does not follow the current stage
/// is a refusal carrying both. The chain is therefore checked rather than remembered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestTrace {
    id: TraceId,
    stage: TraceStage,
}

impl RequestTrace {
    /// Opens a trace at the first stage of the chain.
    #[must_use]
    pub const fn accepted(id: TraceId) -> Self {
        Self {
            id,
            stage: TraceStage::Accepted,
        }
    }

    #[must_use]
    pub const fn id(&self) -> TraceId {
        self.id
    }

    #[must_use]
    pub const fn stage(&self) -> TraceStage {
        self.stage
    }

    /// Advances to `next`, refusing a stage that does not follow the current one.
    pub fn enter(&mut self, next: TraceStage) -> TelemetryResult<()> {
        if next.follows(self.stage) {
            self.stage = next;
            Ok(())
        } else {
            Err(TelemetryError::StageOutOfOrder {
                from: self.stage,
                to: next,
            })
        }
    }
}

impl fmt::Display for RequestTrace {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} at {}", self.id, self.stage)
    }
}
