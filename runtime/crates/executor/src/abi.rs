// =============================================================================
// File: abi.rs
// Description: The one list. Operation kinds, their replay safety, and the recovery functions each
//              level requires — written once here and read by everything that needs them, including
//              the plugin ABI of TF-P02-011.
// Example: AttemptRecoveryLevel::DurableAttemptQuery.required_functions()
// =============================================================================

use crate::error::{ExecutorRefusal, ExecutorResult, VariantSubject};
use std::fmt;

/// The version of this execution contract.
///
/// A backend declares the version it was built against and a mismatch is refused at registration.
/// TF-P02-011 carries the same number across the C boundary; the version is the thing both sides
/// compare, so it lives here and not in two places.
pub const EXECUTION_CONTRACT_VERSION: u32 = 1;

/// The discriminant of an operation kind, with no payload.
///
/// It exists so a table can be written over the kinds without carrying a `Custom` identity into a
/// constant. `BackendOperationKind` is the value; this is its tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum BackendOperationKindTag {
    Submit,
    Copy,
    StateAppend,
    StateImport,
    ExecuteRegion,
    Collective,
    Custom,
}

/// Whether replaying an operation can be assumed to be harmless.
///
/// There is no `Unknown` and no `Default`. Where this contract cannot know — a registered custom
/// kind — the answer is the cautious one, stated as such in the table below.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ReplaySafety {
    /// Running it twice leaves the same state as running it once.
    ReplaySafe,
    /// Running it twice may leave a second effect. Without a dedupe level, it is not retried.
    NotReplaySafe,
}

impl ReplaySafety {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReplaySafe => "replay-safe",
            Self::NotReplaySafe => "not-replay-safe",
        }
    }

    pub fn parse(text: &str) -> ExecutorResult<Self> {
        match text {
            "replay-safe" => Ok(Self::ReplaySafe),
            "not-replay-safe" => Ok(Self::NotReplaySafe),
            _ => Err(ExecutorRefusal::UnknownVariant {
                subject: VariantSubject::ReplaySafety,
            }),
        }
    }
}

impl fmt::Display for ReplaySafety {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One row of the operation-kind table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperationKindEntry {
    tag: BackendOperationKindTag,
    name: &'static str,
    replay: ReplaySafety,
}

impl OperationKindEntry {
    #[must_use]
    pub const fn tag(&self) -> BackendOperationKindTag {
        self.tag
    }

    /// The name this kind has wherever it crosses a boundary — the ABI of TF-P02-011 included.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    #[must_use]
    pub const fn replay(&self) -> ReplaySafety {
        self.replay
    }
}

/// Every operation kind, its wire name and its replay safety.
///
/// This tree has paid five times for two lists that "were supposed to agree". There is one list.
/// The enum, the ABI names and the retry policy all read it, and a structural test fails if the
/// enum's variants and this table stop being the same set.
///
/// Only `Copy` is replay-safe, and that is a deliberate reading of "the executor picks recovery by
/// the replay safety of the specific operation": a copy writes a destination with bytes that do not
/// depend on the destination's previous contents. Everything else — a submit, an append, an import,
/// a region with declared effects, a collective, and every custom kind — advances something, so the
/// cautious answer is the only honest one until an ADR says otherwise for a named operation.
pub const BACKEND_OPERATION_KINDS: [OperationKindEntry; 7] = [
    OperationKindEntry {
        tag: BackendOperationKindTag::Submit,
        name: "Submit",
        replay: ReplaySafety::NotReplaySafe,
    },
    OperationKindEntry {
        tag: BackendOperationKindTag::Copy,
        name: "Copy",
        replay: ReplaySafety::ReplaySafe,
    },
    OperationKindEntry {
        tag: BackendOperationKindTag::StateAppend,
        name: "StateAppend",
        replay: ReplaySafety::NotReplaySafe,
    },
    OperationKindEntry {
        tag: BackendOperationKindTag::StateImport,
        name: "StateImport",
        replay: ReplaySafety::NotReplaySafe,
    },
    OperationKindEntry {
        tag: BackendOperationKindTag::ExecuteRegion,
        name: "ExecuteRegion",
        replay: ReplaySafety::NotReplaySafe,
    },
    OperationKindEntry {
        tag: BackendOperationKindTag::Collective,
        name: "Collective",
        replay: ReplaySafety::NotReplaySafe,
    },
    OperationKindEntry {
        tag: BackendOperationKindTag::Custom,
        name: "Custom",
        replay: ReplaySafety::NotReplaySafe,
    },
];

/// The functions a recovery provider can be required to offer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum RecoveryFunction {
    RecoveryPosition,
    QueryAttempt,
    DispatchDeduplicated,
}

impl RecoveryFunction {
    /// The name this function has on the trait and across the ABI.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::RecoveryPosition => "recovery_position",
            Self::QueryAttempt => "query_attempt",
            Self::DispatchDeduplicated => "dispatch_deduplicated",
        }
    }
}

impl fmt::Display for RecoveryFunction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// One row of the level table: what a level is called, and what it obliges a provider to offer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoveryLevelEntry {
    name: &'static str,
    required: &'static [RecoveryFunction],
}

impl RecoveryLevelEntry {
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    #[must_use]
    pub const fn required(&self) -> &'static [RecoveryFunction] {
        self.required
    }
}

/// What each recovery level requires, in the order the levels are declared.
///
/// `query_attempt` is required for both durable levels; `dispatch_deduplicated` only for the level
/// that names dedupe. That asymmetry is the contract of chapter 15 and it is written once.
pub const RECOVERY_FUNCTIONS: [RecoveryLevelEntry; 3] = [
    RecoveryLevelEntry {
        name: "None",
        required: &[],
    },
    RecoveryLevelEntry {
        name: "DurableAttemptQuery",
        required: &[
            RecoveryFunction::RecoveryPosition,
            RecoveryFunction::QueryAttempt,
        ],
    },
    RecoveryLevelEntry {
        name: "DurableAttemptQueryAndDedupe",
        required: &[
            RecoveryFunction::RecoveryPosition,
            RecoveryFunction::QueryAttempt,
            RecoveryFunction::DispatchDeduplicated,
        ],
    },
];
