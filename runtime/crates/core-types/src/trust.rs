// =============================================================================
// File: trust.rs
// Description: The time an expiry decision may be made on, and the epoch a revocation is current as
//              of.
// Example: let now = clock.now().ok_or(CoreError::NoSecureTime)?;
// =============================================================================

//! Two crates need to decide whether something has expired: `tenta-kernels` expires an artifact
//! signature, and `tenta-security` expires a credential. They need the same guarantee — that the
//! answer does not come from the process's wall clock — and `TF-P02-018` found the vocabulary
//! already written in one of them.
//!
//! It lives here now, which is the same move `StepDurabilityClass` and `StepCommitAnchor` made:
//! a type two layers must agree about is a type neither of them owns.
//!
//! ## What is deliberately absent
//!
//! There is no `SecureTimestamp::now()`, no `From<std::time::SystemTime>` and no
//! `From<std::time::Instant>`. A type that could be built from the process clock would make the
//! distinction between "a clock" and "a clock we are willing to expire against" a convention, and
//! conventions are what this tree keeps finding broken. The only source is [`SecureClock`], and it
//! is allowed to answer that it does not know.
//!
//! Note what this is *not*: `tenta-executor`'s `SecureTimestamp` is an offset inside a durable
//! recovery domain, attested by a certificate that domain issued. That is a different question —
//! "how far into this domain's life did it happen" rather than "what time is it" — and the two
//! stay separate.

use std::fmt;

/// A point in time from a source the runtime is willing to make an expiry decision on.
///
/// Seconds since the Unix epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SecureTimestamp(u64);

impl SecureTimestamp {
    #[must_use]
    pub const fn from_seconds(seconds: u64) -> Self {
        Self(seconds)
    }

    #[must_use]
    pub const fn seconds(self) -> u64 {
        self.0
    }

    /// Whether this instant is at or after another. The comparison an expiry is decided by.
    #[must_use]
    pub const fn is_at_or_after(self, other: Self) -> bool {
        self.0 >= other.0
    }
}

impl fmt::Display for SecureTimestamp {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}s", self.0)
    }
}

/// A clock the runtime is willing to expire against.
///
/// `None` is a legal and expected answer: a machine with no trusted time source has none, and every
/// caller refuses rather than falling back to the process clock.
pub trait SecureClock: fmt::Debug {
    fn now(&self) -> Option<SecureTimestamp>;
}

/// A clock that has no time.
///
/// Not a stub: this is the machine that has not been given one, and it exists so the refusal that
/// machine gets can be exercised.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoSecureClock;

impl SecureClock for NoSecureClock {
    fn now(&self) -> Option<SecureTimestamp> {
        None
    }
}

/// A clock whose time an operator provisioned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProvisionedClock(SecureTimestamp);

impl ProvisionedClock {
    #[must_use]
    pub const fn at(now: SecureTimestamp) -> Self {
        Self(now)
    }
}

impl SecureClock for ProvisionedClock {
    fn now(&self) -> Option<SecureTimestamp> {
        Some(self.0)
    }
}

/// The revocation epoch a piece of revocation information is current as of.
///
/// It is the linearisation point of a revocation: publishing the next epoch is what makes every
/// admission that has not yet been written stale. A caller holding an older epoch holds a fact
/// about the past.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RevocationEpoch(u64);

impl RevocationEpoch {
    #[must_use]
    pub const fn new(epoch: u64) -> Self {
        Self(epoch)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// The next epoch. Overflow is a refusal rather than a wrap: a wrapped epoch would make a
    /// revoked context look current.
    pub fn successor(self) -> crate::error::CoreResult<Self> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(crate::error::CoreError::CounterExhausted {
                counter: crate::version::CounterKind::RevocationEpoch,
                at: self.0,
            })
    }
}

impl fmt::Display for RevocationEpoch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}
