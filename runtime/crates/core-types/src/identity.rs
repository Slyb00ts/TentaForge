// =============================================================================
// File: identity.rs
// Description: The nominal identities of the core. Distinct types, checked construction, no
//              conversion between them.
// Example: let request = RequestId::parse("request:17")?;
// =============================================================================

use crate::error::{CoreError, CoreResult};
use crate::hash::ContentHash;
use std::fmt;
use std::num::NonZeroU64;

/// The kinds an identity can have, used where an identity crosses a text or byte boundary and
/// its type is therefore no longer carrying the distinction.
///
/// There is no `Unknown` variant. Parsing a kind this build does not know is a refusal, because
/// a value that decodes as "some identity" is exactly the confusion the types exist to prevent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IdentityKind {
    Request,
    Tenant,
    SecurityContext,
    Step,
    StepCommit,
    Device,
    PhysicalDevice,
    MemorySpace,
    Tensor,
}

impl IdentityKind {
    /// Every kind there is. It is the list [`Self::parse`] reads, so the names exist once — as
    /// [`Self::as_str`]'s table — instead of once for writing and once for reading.
    pub const ALL: [Self; 9] = [
        Self::Request,
        Self::Tenant,
        Self::SecurityContext,
        Self::Step,
        Self::StepCommit,
        Self::Device,
        Self::PhysicalDevice,
        Self::MemorySpace,
        Self::Tensor,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Request => "request",
            Self::Tenant => "tenant",
            Self::SecurityContext => "security-context",
            Self::Step => "step",
            Self::StepCommit => "step-commit",
            Self::Device => "device",
            Self::PhysicalDevice => "physical-device",
            Self::MemorySpace => "memory-space",
            Self::Tensor => "tensor",
        }
    }

    /// Reads a kind out of untrusted text. Unknown is an error, never a default.
    ///
    /// The names are not spelled a second time here. Reading walks [`Self::ALL`] and compares
    /// against [`Self::as_str`], so a name cannot be changed for writing and left unchanged for
    /// reading — the pair that would otherwise have to be remembered is one table.
    pub fn parse(text: &str) -> CoreResult<Self> {
        match Self::ALL.iter().copied().find(|kind| kind.as_str() == text) {
            Some(kind) => Ok(kind),
            None => Err(CoreError::UnknownIdentityKind),
        }
    }
}

impl fmt::Display for IdentityKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Whether the body of an identity is the canonical decimal spelling of its number.
///
/// No sign, no leading zero, digits only. `Display` emits exactly one spelling per identity, and
/// this is the predicate that makes `parse` accept exactly that one back.
pub(crate) fn is_canonical_decimal(body: &str) -> bool {
    let canonical_leading_zero = body == "0";
    !body.is_empty()
        && body.bytes().all(|byte| byte.is_ascii_digit())
        && (canonical_leading_zero || !body.starts_with('0'))
}

macro_rules! identity {
    ($name:ident, $kind:expr, $doc:literal) => {
        #[doc = $doc]
        ///
        /// A nominal type over a non-zero number. It carries no pointer, no address and no
        /// device handle: physical location is not semantics, so nothing here can leak one.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(NonZeroU64);

        impl $name {
            /// The kind this identity is, for the boundaries where the type is not available.
            pub const KIND: IdentityKind = $kind;

            /// Builds the identity, refusing zero.
            ///
            /// Zero is the vacant slot: a batch index entry that carries no request, a buffer
            /// nobody wrote. Admitting it would let untouched memory answer as a live identity.
            pub fn new(raw: u64) -> CoreResult<Self> {
                match NonZeroU64::new(raw) {
                    Some(value) => Ok(Self(value)),
                    None => Err(CoreError::ZeroIdentity { kind: Self::KIND }),
                }
            }

            #[must_use]
            pub const fn get(self) -> u64 {
                self.0.get()
            }

            /// Reads the identity out of eight big-endian bytes, refusing an all-zero run.
            pub fn from_be_bytes(bytes: [u8; 8]) -> CoreResult<Self> {
                Self::new(u64::from_be_bytes(bytes))
            }

            #[must_use]
            pub const fn to_be_bytes(self) -> [u8; 8] {
                self.0.get().to_be_bytes()
            }

            /// Reads the identity out of `kind:number`.
            ///
            /// The kind has to be this identity's own kind. That is the same rule the compiler
            /// enforces between the types, applied where the types no longer exist.
            ///
            /// The body has to be the canonical decimal spelling — the one [`fmt::Display`]
            /// emits. `u64`'s own parser accepts `+17` and `0017` as well, and three spellings of
            /// one identity is the same defect the closed charset keeps out of a capability
            /// segment: a consumer that keys on the text would hold one identity under three keys.
            pub fn parse(text: &str) -> CoreResult<Self> {
                let Some((kind, body)) = text.split_once(':') else {
                    return Err(CoreError::MalformedIdentity { kind: Self::KIND });
                };
                let kind = IdentityKind::parse(kind)?;
                if kind != Self::KIND {
                    return Err(CoreError::IdentityKindMismatch {
                        expected: Self::KIND,
                        found: kind,
                    });
                }
                if !$crate::identity::is_canonical_decimal(body) {
                    return Err(CoreError::MalformedIdentity { kind: Self::KIND });
                }
                let raw = body
                    .parse::<u64>()
                    .map_err(|_| CoreError::MalformedIdentity { kind: Self::KIND })?;
                Self::new(raw)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{}:{}", Self::KIND.as_str(), self.0.get())
            }
        }
    };
}

identity!(
    RequestId,
    IdentityKind::Request,
    "One admitted request, from admission to its terminal result."
);
identity!(
    TenantId,
    IdentityKind::Tenant,
    "The owner of data, memory and cache. Preserved across every handle resolution."
);
identity!(
    SecurityContextId,
    IdentityKind::SecurityContext,
    "The authorization context admission and revocation linearize against. Distinct from the \
     tenant: one tenant has many contexts, and a context is what an admission is consumed in."
);
identity!(
    StepId,
    IdentityKind::Step,
    "One stateful step — a decode token, a prefill chunk, a solver iteration — as it appears in a \
     commit chain."
);
identity!(
    DeviceId,
    IdentityKind::Device,
    "One adapter. Two adapters can lead to the same hardware, so this is not what resources are \
     accounted against."
);
identity!(
    PhysicalDeviceId,
    IdentityKind::PhysicalDevice,
    "One piece of hardware. Resources, limits and telemetry are accounted per this identity, \
     however many adapters reach it."
);
identity!(
    MemorySpaceId,
    IdentityKind::MemorySpace,
    "One memory space. A tier is a classification bound to a space; the name of a tier implies no \
     access, no performance and no durability on its own."
);
identity!(
    TensorId,
    IdentityKind::Tensor,
    "One tensor within a graph or plan."
);
identity!(
    StepCommitId,
    IdentityKind::StepCommit,
    "One step commit, and the idempotency key of the transaction that produced it. The two are \
     one value on purpose: a retry that reuses the identifier is idempotent, and the same anchor \
     under a different identifier is a conflict."
);

/// The identities do not interconvert, and the proof is a compilation that must fail.
///
/// ```compile_fail
/// use tenta_core_types::identity::{SecurityContextId, TenantId};
///
/// fn authorize(_context: SecurityContextId) {}
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let tenant = TenantId::new(7)?;
/// authorize(tenant);
/// # Ok(())
/// # }
/// ```
///
/// The same holds for every other pair: there is no `From`, no `Into`, no `Deref` and no shared
/// trait that would make one identity stand in for another.
///
/// ```compile_fail
/// use tenta_core_types::identity::{DeviceId, PhysicalDeviceId};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let adapter = DeviceId::new(1)?;
/// let hardware: PhysicalDeviceId = adapter;
/// # Ok(())
/// # }
/// ```
pub mod identity_types_do_not_interconvert {}

/// Where a step commit is anchored: at the beginning of a request, or behind a named commit.
///
/// It lives here for the same reason [`crate::StepDurabilityClass`] does — `tenta-state` carries
/// one on a numerical transition and `tenta-request-runtime` verifies one, and neither may own the
/// definition. What an anchor *means* is `ARCH-STEP-COMMIT`'s and is enforced by
/// `tenta-request-runtime`: `Genesis` is legal only for a request with no head, and `Previous` is
/// legal only when both the identifier and the hash name the current head.
///
/// Two variants and no third, and no `Default`. An anchor that could be absent is a commit that
/// could be written against nothing.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StepCommitAnchor {
    /// The first commit of a request. The hash binds the immutable admission record, the model
    /// snapshot and the request input, so two requests cannot share a genesis.
    Genesis {
        request: RequestId,
        genesis_hash: ContentHash,
    },
    /// A commit behind another one. Both halves are checked: an identifier alone would let a
    /// commit anchor to a head whose content had been replaced.
    Previous {
        commit: StepCommitId,
        commit_hash: ContentHash,
    },
}

impl StepCommitAnchor {
    /// The hash this anchor carries, whichever variant it is.
    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        match self {
            Self::Genesis { genesis_hash, .. } => genesis_hash,
            Self::Previous { commit_hash, .. } => commit_hash,
        }
    }

    /// The commit this anchor names, or nothing for a genesis.
    #[must_use]
    pub const fn commit(&self) -> Option<StepCommitId> {
        match self {
            Self::Genesis { .. } => None,
            Self::Previous { commit, .. } => Some(*commit),
        }
    }

    /// Which variant this is, for a refusal that has to say so.
    #[must_use]
    pub const fn is_genesis(&self) -> bool {
        matches!(self, Self::Genesis { .. })
    }
}

impl fmt::Display for StepCommitAnchor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Genesis { request, .. } => {
                write!(formatter, "genesis of request {}", request.get())
            }
            Self::Previous { commit, .. } => {
                write!(formatter, "after step commit {}", commit.get())
            }
        }
    }
}
