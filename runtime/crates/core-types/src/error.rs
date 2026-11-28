// =============================================================================
// File: error.rs
// Description: The core refusal type, its result alias, and the structured `Unsupported` value.
// Example: CapabilitySet::default().require(&capability)?
// =============================================================================

use crate::capability::CapabilityId;
use crate::hash::SchemaId;
use crate::identity::IdentityKind;
use crate::version::CounterKind;
use std::error::Error;
use std::fmt;

/// Every refusal this crate can produce.
///
/// The enum is `#[non_exhaustive]` so a consumer outside the workspace still has to write a
/// wildcard arm, and it deliberately has no `Other`, no `Unknown` and no `Default`: a refusal
/// nobody has named yet must not decode as a refusal somebody already handles.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CoreError {
    /// Zero is the vacant slot. An identity read out of a buffer that was never written comes
    /// back as zero, and admitting it would let a vacant entry answer as a live request.
    ZeroIdentity { kind: IdentityKind },
    /// The text carried one identity kind where another was required. This is the textual half of
    /// the rule the type system enforces in code.
    IdentityKindMismatch {
        expected: IdentityKind,
        found: IdentityKind,
    },
    /// A kind this build does not know. The input is not echoed: an error that repeats untrusted
    /// bytes back into a log is a way of moving them somewhere they are trusted.
    UnknownIdentityKind,
    /// The text was the right kind and still not an identity — no separator, an empty body, or a
    /// number that does not fit.
    MalformedIdentity { kind: IdentityKind },
    /// A monotonic counter reached its maximum. Wrapping would republish a version that has
    /// already been published, so the successor refuses instead.
    CounterExhausted { counter: CounterKind, at: u64 },
    /// Two content hashes from different domains were compared. Their inequality is not evidence
    /// of different content, so the comparison itself is the defect.
    HashDomainMismatch { expected: SchemaId, found: SchemaId },
    /// A schema name outside the canonical charset. The name is half of what separates one hash
    /// domain from another, so a name nobody can reproduce is not a domain.
    MalformedSchemaName,
    /// A capability segment that is not canonical — empty, or outside the closed charset. Two
    /// spellings of one capability would make a set answer "no" to something it holds.
    MalformedCapabilitySegment,
    /// A capability the caller needs was not declared.
    Unsupported(Unsupported),
}

/// The result every fallible entry point of this crate returns.
pub type CoreResult<T> = Result<T, CoreError>;

/// A capability answer. `Err` is not a failure of the call; it is the answer.
pub type Supported<T> = Result<T, Unsupported>;

/// Lack of support as a value: local, returnable, and carrying its reason as data.
///
/// A planner picks another representation, lowering or device by matching on `subject` and
/// `reason`. Nothing here is a human-readable sentence, because a sentence cannot be matched on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unsupported {
    subject: UnsupportedSubject,
    reason: UnsupportedReason,
}

impl Unsupported {
    #[must_use]
    pub const fn new(subject: UnsupportedSubject, reason: UnsupportedReason) -> Self {
        Self { subject, reason }
    }

    #[must_use]
    pub const fn subject(&self) -> &UnsupportedSubject {
        &self.subject
    }

    #[must_use]
    pub const fn reason(&self) -> &UnsupportedReason {
        &self.reason
    }
}

/// What was asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnsupportedSubject {
    Capability(CapabilityId),
}

/// Why the answer is no. Adding a reason is a source change in every planner that matches on it,
/// which is the point: a new reason must not fall into an existing branch.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnsupportedReason {
    /// The capability was never declared. Undeclared is "no", never "probably".
    NotDeclared,
    /// A capability of that name and namespace is declared at a different version. Both versions
    /// are carried so the caller can decide whether to lower to the older one.
    VersionMismatch { required: u32, declared: u32 },
}

impl fmt::Display for CoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroIdentity { kind } => {
                write!(
                    formatter,
                    "{kind} identity is zero, which is the vacant slot"
                )
            }
            Self::IdentityKindMismatch { expected, found } => {
                write!(
                    formatter,
                    "expected a {expected} identity, found a {found} one"
                )
            }
            Self::UnknownIdentityKind => formatter.write_str("unknown identity kind"),
            Self::MalformedIdentity { kind } => {
                write!(formatter, "malformed {kind} identity")
            }
            Self::CounterExhausted { counter, at } => {
                write!(formatter, "{counter} is exhausted at {at}")
            }
            Self::HashDomainMismatch { expected, found } => {
                write!(
                    formatter,
                    "content hashes of different domains compared: {expected} against {found}"
                )
            }
            Self::MalformedSchemaName => formatter.write_str("schema name is not canonical"),
            Self::MalformedCapabilitySegment => {
                formatter.write_str("capability segment is not canonical")
            }
            Self::Unsupported(unsupported) => write!(formatter, "{unsupported}"),
        }
    }
}

impl fmt::Display for Unsupported {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (&self.subject, &self.reason) {
            (UnsupportedSubject::Capability(id), UnsupportedReason::NotDeclared) => {
                write!(formatter, "capability {id} is not declared")
            }
            (
                UnsupportedSubject::Capability(id),
                UnsupportedReason::VersionMismatch { required, declared },
            ) => write!(
                formatter,
                "capability {id} is declared at version {declared}, not {required}"
            ),
        }
    }
}

impl Error for CoreError {}

impl From<Unsupported> for CoreError {
    fn from(unsupported: Unsupported) -> Self {
        Self::Unsupported(unsupported)
    }
}
