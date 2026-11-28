// =============================================================================
// File: version.rs
// Description: Monotonic versions and epochs with an explicit order and a checked successor.
// Example: let next = StateVersion::initial().successor()?;
// =============================================================================

use crate::error::{CoreError, CoreResult};
use std::fmt;

/// Which counter refused, so a caller can tell the exhausted one from the others without parsing
/// a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CounterKind {
    StateVersion,
    WriterEpoch,
    PlanEpoch,
    BindingGeneration,
    RevocationEpoch,
    TensorVersion,
}

impl CounterKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StateVersion => "state version",
            Self::WriterEpoch => "writer epoch",
            Self::PlanEpoch => "plan epoch",
            Self::BindingGeneration => "binding generation",
            Self::RevocationEpoch => "revocation epoch",
            Self::TensorVersion => "tensor version",
        }
    }
}

impl fmt::Display for CounterKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

macro_rules! counter {
    ($name:ident, $kind:expr, $doc:literal) => {
        #[doc = $doc]
        ///
        /// The order is the numeric one and it is total, because a comparison between two values
        /// of this counter decides whether a publication is stale.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(u64);

        impl $name {
            /// Which counter this is, for the refusal it produces when exhausted.
            pub const KIND: CounterKind = $kind;

            /// The value a counter starts at.
            pub const INITIAL: Self = Self(0);

            #[must_use]
            pub const fn initial() -> Self {
                Self::INITIAL
            }

            /// Takes a counter as it was read back from a durable record.
            ///
            /// Any value is a legal counter — the rule this type enforces is about advancing one,
            /// not about which numbers exist.
            #[must_use]
            pub const fn from_raw(raw: u64) -> Self {
                Self(raw)
            }

            #[must_use]
            pub const fn get(self) -> u64 {
                self.0
            }

            /// The next value, refusing at the maximum.
            ///
            /// Wrapping would republish a value that has already been published, and every CAS in
            /// the system that compares this counter would then accept a stale writer as fresh.
            pub fn successor(self) -> CoreResult<Self> {
                match self.0.checked_add(1) {
                    Some(next) => Ok(Self(next)),
                    None => Err(CoreError::CounterExhausted {
                        counter: Self::KIND,
                        at: self.0,
                    }),
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{}", self.0)
            }
        }
    };
}

counter!(
    StateVersion,
    CounterKind::StateVersion,
    "The published version of one logical state. Publishing the next version is what a step \
     commit does atomically with its payload."
);
counter!(
    WriterEpoch,
    CounterKind::WriterEpoch,
    "The fencing epoch of a writer. A submit checks the version and this together, so a writer \
     fenced out cannot publish behind the one that replaced it."
);
counter!(
    PlanEpoch,
    CounterKind::PlanEpoch,
    "The published execution plan. An executor runs exactly one epoch; a change of shape class, \
     variant, placement, partitioning or transfer topology publishes a new one."
);
counter!(
    BindingGeneration,
    CounterKind::BindingGeneration,
    "The composition of a batch within one plan epoch. Changing which slots are occupied advances \
     this and nothing else."
);
counter!(
    TensorVersion,
    CounterKind::TensorVersion,
    "The version of a tensor's contents, for the places that publish weights without republishing \
     the plan that reads them."
);

/// What a step commit's acknowledgement is worth.
///
/// It lives here rather than beside the transaction because three layers need to name it and none
/// of them may own it: `tenta-state` carries it on a numerical transition, `tenta-telemetry` splits
/// a latency by it, and `tenta-request-runtime` pins it in a request record and enforces it. Three
/// definitions of one ordered enum is how the two halves of a rule drift apart.
///
/// `Ord` comes from the declaration order and the order is the contract:
/// `Ephemeral < DurableLocal < DurableReplicated`. What each class actually guarantees is stated by
/// `ARCH-STEP-COMMIT` and enforced by `tenta-request-runtime`.
///
/// It is deliberately **not** `#[non_exhaustive]`. The set is closed by the architecture, and every
/// consumer has to say something different for each class — a metric bucket, a store, a fsync. A
/// wildcard arm forced on a consumer in another crate is exactly how one of them would end up
/// treating an unknown class as the weakest one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StepDurabilityClass {
    /// An in-memory store. No resumption after the loss of the process.
    Ephemeral,
    /// Acknowledged after the local write-ahead log and the recovery payload reach the medium.
    DurableLocal,
    /// Acknowledged after a quorum has committed the entry and its payloads.
    DurableReplicated,
}

impl StepDurabilityClass {
    /// Every class, weakest first. The order is the one `Ord` uses.
    pub const ALL: [Self; 3] = [Self::Ephemeral, Self::DurableLocal, Self::DurableReplicated];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ephemeral => "ephemeral",
            Self::DurableLocal => "durable-local",
            Self::DurableReplicated => "durable-replicated",
        }
    }

    /// The wire code: the index in [`Self::ALL`].
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Ephemeral => 0,
            Self::DurableLocal => 1,
            Self::DurableReplicated => 2,
        }
    }

    /// The class a wire code names, or nothing.
    ///
    /// Nothing rather than a default. A record written by a build that knew a class this one does
    /// not is a record to stop on: falling back to `Ephemeral` would be a decoder silently
    /// downgrading a durability guarantee.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Ephemeral),
            1 => Some(Self::DurableLocal),
            2 => Some(Self::DurableReplicated),
            _ => None,
        }
    }

    /// Whether this class survives the loss of the process.
    #[must_use]
    pub const fn survives_process_loss(self) -> bool {
        matches!(self, Self::DurableLocal | Self::DurableReplicated)
    }
}

impl fmt::Display for StepDurabilityClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}
