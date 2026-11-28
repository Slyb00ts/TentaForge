// =============================================================================
// File: time.rs
// Description: Durable recovery time. Nothing here can be built from a process clock, and this
//              module names neither `Instant` nor `SystemTime`.
// Example: let deadline = DurableRecoveryDeadline::at(started_at.checked_add(budget)?);
// =============================================================================

use crate::error::{ExecutorRefusal, ExecutorResult};
use crate::identity::AttemptRecoveryDomainId;
use crate::store::RecoveryDomainStore;
use std::fmt;
use std::time::Duration;
use tenta_core_types::ContentHash;

/// The monotonic position of a recovery domain.
///
/// It advances in the domain, not in a process. A restarted incarnation reads it back out of the
/// store; it does not start counting again.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecoveryDomainSequence(u64);

impl RecoveryDomainSequence {
    pub const INITIAL: Self = Self(0);

    #[must_use]
    pub const fn initial() -> Self {
        Self::INITIAL
    }

    /// Takes a sequence as it was read back out of a durable store.
    #[must_use]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// The next position, refusing at the maximum rather than wrapping. A wrapped sequence would
    /// make a stale observation compare as fresh, which is the whole thing the sequence is for.
    pub fn successor(self) -> ExecutorResult<Self> {
        match self.0.checked_add(1) {
            Some(next) => Ok(Self(next)),
            None => Err(ExecutorRefusal::RecoverySequenceExhausted { at: self.0 }),
        }
    }
}

impl fmt::Display for RecoveryDomainSequence {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// A recovery domain's attestation of its own position.
///
/// The only constructor takes a store and reads the domain identity off it, so the domain a
/// certificate names is the domain of the thing that issued it and never a field a caller filled
/// in. That is the same reason [`crate::lease::StateReadLedger`] answers the invalidation question
/// instead of the caller answering it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveryDomainCertificate {
    domain: AttemptRecoveryDomainId,
    sequence: RecoveryDomainSequence,
    attestation: ContentHash,
}

impl RecoveryDomainCertificate {
    /// Issued by a store, for its own domain.
    #[must_use]
    pub fn issue<S: RecoveryDomainStore + ?Sized>(
        store: &S,
        sequence: RecoveryDomainSequence,
        attestation: ContentHash,
    ) -> Self {
        Self {
            domain: store.domain(),
            sequence,
            attestation,
        }
    }

    #[must_use]
    pub const fn domain(&self) -> AttemptRecoveryDomainId {
        self.domain
    }

    #[must_use]
    pub const fn sequence(&self) -> RecoveryDomainSequence {
        self.sequence
    }

    /// What the store signed or quorum-agreed. This crate does not verify it; the store's own
    /// class of durability decides what it is worth, and TF-P02-027 owns that store.
    #[must_use]
    pub const fn attestation(&self) -> &ContentHash {
        &self.attestation
    }
}

impl fmt::Display for RecoveryDomainCertificate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}@{}", self.domain, self.sequence)
    }
}

/// A point in a recovery domain's own time.
///
/// There is no `now`, no `From<Instant>`, no `From<SystemTime>` and no arithmetic against any of
/// them, and the only way to obtain one is to hold a certificate a store issued.
///
/// Be precise about what that proves and what it does not. The *domain* is attested: it is read off
/// the certificate and a caller cannot write it. The *instant* is not — `micros_since_domain_epoch`
/// is an argument, because the store implementation is the thing that knows where its own clock is
/// and it lives outside this crate (`TF-P02-027`). So a holder of a certificate can mint a
/// timestamp of its choosing inside that domain.
///
/// What closes the gap is not this type but where the guard reads from:
/// [`crate::provider::DurableAttemptRecovery`] takes the observed time from `store.position()` on
/// every query and has no entry point accepting one from its caller. That is the rule — a guard
/// that read a caller's timestamp would be answering the question with the question — and
/// `deadline_comes_from_recovery_domain_not_process_clock` checks both halves: the process clock
/// moves and the answer does not, the domain's clock moves and it does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SecureTimestamp {
    domain: AttemptRecoveryDomainId,
    micros_since_domain_epoch: u64,
}

impl SecureTimestamp {
    /// Reads a time out of a domain certificate.
    #[must_use]
    pub const fn attested(
        certificate: &RecoveryDomainCertificate,
        micros_since_domain_epoch: u64,
    ) -> Self {
        Self {
            domain: certificate.domain,
            micros_since_domain_epoch,
        }
    }

    #[must_use]
    pub const fn domain(self) -> AttemptRecoveryDomainId {
        self.domain
    }

    #[must_use]
    pub const fn micros_since_domain_epoch(self) -> u64 {
        self.micros_since_domain_epoch
    }

    /// Adds a budget, refusing an overflow rather than wrapping into the past.
    pub fn checked_add(self, budget: Duration) -> ExecutorResult<Self> {
        let micros = u64::try_from(budget.as_micros())
            .map_err(|_| ExecutorRefusal::RecoveryDeadlineOverflow)?;
        let sum = self
            .micros_since_domain_epoch
            .checked_add(micros)
            .ok_or(ExecutorRefusal::RecoveryDeadlineOverflow)?;
        Ok(Self {
            domain: self.domain,
            micros_since_domain_epoch: sum,
        })
    }

    /// Compares two times, refusing a comparison across domains.
    ///
    /// `PartialOrd` answers by the tuple, which is what a map key needs and the wrong answer to
    /// the question a caller is usually asking. Two domains' clocks have no common origin, so an
    /// ordering between them is not evidence about anything.
    pub fn is_at_or_after(self, other: Self) -> ExecutorResult<bool> {
        if self.domain != other.domain {
            return Err(ExecutorRefusal::RecoveryCertificateForeign {
                expected: other.domain,
                found: self.domain,
            });
        }
        Ok(self.micros_since_domain_epoch >= other.micros_since_domain_epoch)
    }
}

impl fmt::Display for SecureTimestamp {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}+{}us",
            self.domain, self.micros_since_domain_epoch
        )
    }
}

/// A deadline in a recovery domain's time.
///
/// It wraps a [`SecureTimestamp`] and nothing else, so it inherits the property that matters: a
/// deadline cannot be derived from the process clock because the time it is made of cannot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DurableRecoveryDeadline(SecureTimestamp);

impl DurableRecoveryDeadline {
    #[must_use]
    pub const fn at(timestamp: SecureTimestamp) -> Self {
        Self(timestamp)
    }

    #[must_use]
    pub const fn timestamp(self) -> SecureTimestamp {
        self.0
    }

    /// Whether `observed` is at or past this deadline, refusing a comparison across domains.
    pub fn has_passed(self, observed: SecureTimestamp) -> ExecutorResult<bool> {
        observed.is_at_or_after(self.0)
    }
}

impl fmt::Display for DurableRecoveryDeadline {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}
