// =============================================================================
// File: identity.rs
// Description: The identities this transaction is written in, and the one token that is linear.
// Example: let id = StepCommitId::new(3)?;
// =============================================================================

use crate::error::{StepCommitRefusal, StepCommitResult};
use std::fmt;

/// Declares an identity that refuses zero.
///
/// Zero is the vacant slot everywhere in this tree, so no identity may be it.
macro_rules! identity {
    ($(#[$meta:meta])* $name:ident, $label:literal) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(std::num::NonZeroU64);

        impl $name {
            pub fn new(raw: u64) -> StepCommitResult<Self> {
                std::num::NonZeroU64::new(raw)
                    .map(Self)
                    .ok_or(StepCommitRefusal::ZeroIdentity { subject: $label })
            }

            #[must_use]
            pub const fn get(self) -> u64 {
                self.0.get()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{} {}", $label, self.0.get())
            }
        }
    };
}

// `StepCommitId` and `StepCommitAnchor` are `tenta-core-types`'. They are named by a numerical
// transition in `tenta-state` as well as by the transaction here, and one definition is the point:
// two crates each holding "their own" idea of what a commit is anchored to is the shape this tree
// has already been bitten by.
pub use tenta_core_types::{StepCommitAnchor, StepCommitId};

identity! {
    /// The position of one logical output in a request's stream.
    OutputSequence, "output sequence"
}

identity! {
    /// The version of the durability service-level agreement a downgrade was consented under.
    DurabilitySlaVersion, "durability sla version"
}

impl OutputSequence {
    /// The next sequence. Strictly monotonic, and overflow is a refusal rather than a wrap.
    pub fn successor(self) -> StepCommitResult<Self> {
        Self::new(
            self.get()
                .checked_add(1)
                .ok_or(StepCommitRefusal::SequenceExhausted)?,
        )
    }
}

/// A token identifier, as it appears in a committed decode payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TokenId(u32);

impl TokenId {
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for TokenId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "token {}", self.0)
    }
}

/// Which stateful workload a step belongs to.
///
/// A maintenance commit carries the kind of the workload it is suspended between, which is why
/// this is separate from the payload variant: a safe point taken during maintenance still has to
/// say what is going to resume.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum StatefulWorkloadKind {
    Decode,
    PrefillChunk,
    Solver,
    /// **A request's last commit, carrying only the text its stream still held** (owner decision of
    /// 2026-11-20: a request that ends with no step left to ride, a capacity end, commits its tail like the
    /// other ends): it publishes the next version of the same state with no device effect and no token, and
    /// nothing may follow it.
    Flush,
}

impl StatefulWorkloadKind {
    pub const ALL: &'static [Self] = &[Self::Decode, Self::PrefillChunk, Self::Solver, Self::Flush];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::PrefillChunk => "prefill chunk",
            Self::Solver => "solver",
            Self::Flush => "flush",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Decode => 0,
            Self::PrefillChunk => 1,
            Self::Solver => 2,
            Self::Flush => 3,
        }
    }

    /// The kind a wire code names, or nothing. An unknown code is never a default.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Decode),
            1 => Some(Self::PrefillChunk),
            2 => Some(Self::Solver),
            3 => Some(Self::Flush),
            _ => None,
        }
    }
}

impl fmt::Display for StatefulWorkloadKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

// The authorisation a commit is made under is `tenta-security`'s. `TF-P02-016` carried a
// placeholder here and its own documentation said `TF-P02-018` would own what one is; it does, so
// this crate names that one. The property `TF-P02-016` enforced — that a binding is linear and
// cannot cover two commits — is the same property, now enforced by its owner.
pub use tenta_security::AdmissionBinding;
