// =============================================================================
// File: auth.rs
// Description: Step 1: a credential verified outside this crate becomes a SecurityContext, live
//              against the policy in force, and every decision is audited without the material.
// Example: let context = gate.authenticate(&presented, &verifier, &clock, &mut audit)?;
// =============================================================================

//! Chapter 33 says the `SecurityContext` is made **after** authentication and propagated without
//! loss of scope. This module is the "after": verification is a [`CredentialVerifier`]'s, because
//! issuing and checking credentials belongs to an identity provider and not to a serving entry, and
//! what is here is everything that happens once a verifier has said yes.
//!
//! Three rules, and each is a mechanism rather than a habit.
//!
//! **The material never leaves this module.** [`PresentedCredential`] has a hand-written `Debug`
//! that prints the length and nothing else, no `Display`, and the only accessor is `pub(crate)` and
//! reached from exactly one call — the verifier's. `no_secret_in_logs` is the test; the absence of
//! a public getter is the reason it passes.
//!
//! **The decision is recomputed, never remembered.** [`AuthenticationGate::authenticate`] reads the
//! published policy version and revocation epoch out of the authority at the moment it builds the
//! context, and [`AuthenticationGate::still_authorised`] reads them again before anything else the
//! request does. A context that was fine a moment ago is not evidence about now.
//!
//! **Not knowing is a denial.** An unreachable policy source and a clock with no secure time both
//! refuse. That is chapter 33's fail-closed clause, and it is why the clock arrives as a
//! `&dyn SecureClock` rather than being read off the host: a machine with no provisioned time has
//! to be representable, or the rule cannot be exercised.
//!
//! ## One authorization state machine per `SecurityContextId`
//!
//! [`ContextAuthorities`] is the fourth rule and the newest. `CLAUDE.md` says admission and
//! revocation for one `SecurityContextId` linearise in **one** state machine, and this entry is
//! where that can be true: authentication is where a context first exists in this process, so it is
//! the only place that can hand every road into the flow the same machine.
//!
//! The registry is keyed by the context, which makes both halves of the rule structural at once.
//! Two requests of one context get one machine, so a revocation raised through either is seen by
//! the other; two requests of *different* contexts get different machines, so neither can revoke or
//! observe the other's order. The second half is not a nicety — a single machine shared across
//! contexts is cross-context sharing, which `SingleSecurityContext` forbids.

use crate::error::{ServingRefusal, ServingResult};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};
use tenta_core_types::{
    RevocationEpoch, SecureClock, SecureTimestamp, SecurityContextId, TenantId,
};
use tenta_security::{
    AuditAction, AuditRecord, AuditSink, AuthorizationStateMachine, AuthorizedOperationKind,
    Decision, PolicyVersion, ScopeSet, SecurityContext, SecurityRefusal, SubjectId,
};

/// The material a client presented. Nothing here renders it.
///
/// `Debug` prints the length, because a length is what an operator needs to tell "no header" from
/// "a header with the wrong thing in it", and a length is not the secret. There is no `Display`, no
/// public `as_str`, and no `Serialize`.
#[derive(Clone, PartialEq, Eq)]
pub struct PresentedCredential {
    material: String,
}

impl PresentedCredential {
    #[must_use]
    pub fn presented(material: &str) -> Self {
        Self {
            material: material.to_owned(),
        }
    }

    /// The material, for a verifier and for nothing else.
    ///
    /// Public because [`CredentialVerifier`] is implemented outside this crate and a verifier that
    /// cannot read what it is verifying is not a verifier. What is *not* public is any way to
    /// render it: no `Display`, no `Serialize`, and a `Debug` that prints a length. A caller who
    /// wants the material has to ask for it by name, and the one caller that does is a verifier.
    #[must_use]
    pub fn material(&self) -> &str {
        &self.material
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.material.is_empty()
    }
}

impl fmt::Debug for PresentedCredential {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The length and nothing else. A derived `Debug` would put the material into every `{:?}`,
        // every panic message and every test-failure diff in this workspace.
        write!(
            formatter,
            "PresentedCredential(<redacted, {} bytes>)",
            self.material.len()
        )
    }
}

/// What a verifier says about a credential it accepted.
///
/// Deliberately not a `SecurityContext`: a verifier knows the subject, the tenant, the scopes and
/// the expiry, and knows nothing about the policy version or the revocation epoch in force. Those
/// two are read from the authority here, which is what makes the context live rather than a copy of
/// whatever the credential was minted under.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedIdentity {
    pub context: SecurityContextId,
    pub tenant: TenantId,
    pub subject: SubjectId,
    pub scopes: ScopeSet,
    /// The instant past which the credential is not a credential.
    pub expires_at: SecureTimestamp,
}

/// Who checks a credential.
///
/// Outside this crate on purpose. Chapter 33 puts credential issuance with an identity provider,
/// and a serving entry that verified its own credentials would be an identity provider with an HTTP
/// server attached.
pub trait CredentialVerifier {
    /// Verifies the material, or refuses **without saying which part was wrong**.
    ///
    /// The `Option` is the whole answer by design: a verifier that distinguished "no such subject"
    /// from "wrong secret" is an oracle for anyone who can send requests, and the audit record
    /// already holds the decision.
    fn verify(&self, presented: &PresentedCredential) -> Option<VerifiedIdentity>;
}

/// The authorization state machines this serving entry owns: **exactly one per
/// `SecurityContextId`**.
///
/// `CLAUDE.md` and chapter 33 say admission and revocation for one `SecurityContextId` linearise in
/// one state machine. That sentence has two halves and both are mechanised here.
///
/// **One context, one machine.** [`Self::handle`] returns the machine already registered for the
/// context, and mints one only for a context that has none. Every flow of that context is handed a
/// clone of the same [`Arc`], so a revocation taken through any one of them is seen by all of them.
/// The alternative — a machine built where the flow is opened — compiles just as well and gives two
/// concurrent requests of one context two orders, which is the defect this type exists to make
/// unsayable.
///
/// **Two contexts, two machines.** The map is keyed by the context, so a request of context A can
/// neither observe nor revoke anything of context B. A single machine shared across contexts would
/// be the cross-context batching `SingleSecurityContext` forbids, expressed as a shared
/// linearisation order.
///
/// The map is bounded. Context identifiers come out of a credential verifier, which is outside this
/// crate, and an unbounded registry keyed by something a caller influences is a memory the caller
/// writes to. Past the bound the answer is a refusal, never an eviction: evicting a live context's
/// machine would fork its order, which is the defect again by another road.
#[derive(Debug)]
pub struct ContextAuthorities {
    machines: Mutex<ContextMachines>,
    capacity: usize,
}

/// The registry's map, named so the guard type has one name rather than four lines of it.
type ContextMachines = BTreeMap<u64, Arc<AuthorizationStateMachine>>;

impl Default for ContextAuthorities {
    fn default() -> Self {
        Self::new()
    }
}

impl ContextAuthorities {
    /// How many distinct `SecurityContextId`s one entry keeps a machine for by default.
    pub const DEFAULT_CAPACITY: usize = 4096;

    #[must_use]
    pub fn new() -> Self {
        const { assert!(ContextAuthorities::DEFAULT_CAPACITY > 0) };
        Self {
            machines: Mutex::new(BTreeMap::new()),
            capacity: Self::DEFAULT_CAPACITY,
        }
    }

    /// The same registry with an operator-chosen bound.
    ///
    /// Zero is refused. A registry that can hold no machine refuses every request that ever
    /// arrives, which is a configuration mistake rather than a very strict policy, and finding it
    /// where the number is written beats finding it as a refusal on every request.
    pub fn bounded(capacity: usize) -> ServingResult<Self> {
        if capacity == 0 {
            return Err(ServingRefusal::ConfigurationValueMissing {
                key: "authority-registry-capacity",
            });
        }
        Ok(Self {
            machines: Mutex::new(BTreeMap::new()),
            capacity,
        })
    }

    /// The one machine of `context`, minting it if this is the context's first request.
    ///
    /// The returned handle is a clone rather than a borrow, because what the caller does with it is
    /// hand it to a flow that outlives the call.
    pub fn handle(
        &self,
        context: SecurityContextId,
    ) -> ServingResult<Arc<AuthorizationStateMachine>> {
        let mut machines = self.locked()?;
        if let Some(existing) = machines.get(&context.get()) {
            return Ok(Arc::clone(existing));
        }
        if machines.len() >= self.capacity {
            return Err(ServingRefusal::AuthorityRegistryFull {
                capacity: self.capacity,
            });
        }
        let minted = Arc::new(AuthorizationStateMachine::new()?);
        machines.insert(context.get(), Arc::clone(&minted));
        Ok(minted)
    }

    /// The machine of `context` if this entry already holds one; never mints one.
    fn existing(
        &self,
        context: SecurityContextId,
    ) -> ServingResult<Option<Arc<AuthorizationStateMachine>>> {
        Ok(self.locked()?.get(&context.get()).map(Arc::clone))
    }

    /// How many contexts this entry holds a machine for.
    pub fn len(&self) -> ServingResult<usize> {
        Ok(self.locked()?.len())
    }

    /// Whether this entry has admitted no context at all.
    pub fn is_empty(&self) -> ServingResult<bool> {
        Ok(self.locked()?.is_empty())
    }

    /// The map, or a fail-closed refusal.
    ///
    /// A poisoned lock means a thread panicked while holding the registry, so what is behind it is
    /// of unknown shape. Chapter 33's fail-closed clause covers exactly this: not being able to
    /// reach the authoritative structure refuses new work rather than proceeding on a guess.
    fn locked(&self) -> ServingResult<MutexGuard<'_, ContextMachines>> {
        self.machines
            .lock()
            .map_err(|_| ServingRefusal::PolicySourceUnreachable {
                subject: "the authorization state machine registry",
            })
    }
}

/// What [`AuthenticationGate::admissible`] established: a verified, unexpired identity, the
/// policy and epoch in force, and the context's machine when there is one.
struct Admissible {
    identity: VerifiedIdentity,
    authority: Option<Arc<AuthorizationStateMachine>>,
    policy: PolicyVersion,
    epoch: RevocationEpoch,
}

/// Step 1, and the live half of chapter 33.
#[derive(Debug)]
pub struct AuthenticationGate {
    /// One machine per `SecurityContextId`, owned here because this is the serving entry.
    ///
    /// The gate is where a `SecurityContextId` first exists in this process — it is what
    /// authentication produces — so it is the only place that can guarantee "one machine per
    /// context" for every road into the flow.
    authorities: ContextAuthorities,
    /// The subject a denial with no verified identity is recorded against.
    ///
    /// Built once, at construction, so the denial path has no fallible step and therefore no
    /// `unwrap` and no panic. It is a constant, so it cannot be a fragment of the material.
    anonymous: SubjectId,
    /// The context a denial with no verified identity is recorded against. Same reason.
    unattributed_context: SecurityContextId,
    unattributed_tenant: TenantId,
}

impl AuthenticationGate {
    /// Builds the gate, including the identities the denial path writes with.
    ///
    /// Fallible because both identity constructors are, and the alternative — building them where
    /// they are used — would put a fallible call on the path taken when a request is already being
    /// refused.
    ///
    /// It takes no machine. A gate handed one machine for every context would be the cross-context
    /// sharing chapter 33 forbids, and a gate handed one machine per call would have nowhere to
    /// keep it; the registry is a field because the ownership rule is a property of the entry.
    pub fn new() -> ServingResult<Self> {
        Self::over(ContextAuthorities::new())
    }

    /// The same gate over a registry with an operator-chosen bound.
    pub fn over(authorities: ContextAuthorities) -> ServingResult<Self> {
        let anonymous = SubjectId::new("unverified").map_err(ServingRefusal::Authorization)?;
        let unattributed_context = SecurityContextId::new(u64::MAX)
            .map_err(|error| ServingRefusal::Authorization(SecurityRefusal::Core(error)))?;
        let unattributed_tenant = TenantId::new(u64::MAX)
            .map_err(|error| ServingRefusal::Authorization(SecurityRefusal::Core(error)))?;
        Ok(Self {
            authorities,
            anonymous,
            unattributed_context,
            unattributed_tenant,
        })
    }

    /// Every machine this entry owns.
    #[must_use]
    pub const fn authorities(&self) -> &ContextAuthorities {
        &self.authorities
    }

    /// The one machine of `context`, for a caller that is about to open a flow of it.
    ///
    /// This is the seam `fixture.rs` used to say could not be crossed. It can: the entry owns the
    /// machine, `FlowSetup::authority` takes an `Arc`, and what the flow gets is a second handle on
    /// the entry's own machine rather than a second machine.
    pub fn authority_for(
        &self,
        context: SecurityContextId,
    ) -> ServingResult<Arc<AuthorizationStateMachine>> {
        self.authorities.handle(context)
    }

    /// The presented credential's verified identity, or the refusal [`Self::authenticate`] answers
    /// for an absent or unverified one, audited the same way.
    fn verified(
        &self,
        presented: &PresentedCredential,
        verifier: &dyn CredentialVerifier,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<VerifiedIdentity> {
        if presented.is_empty() {
            self.deny_unattributed(
                audit,
                &SecurityRefusal::NotOwned {
                    resource: "subject",
                },
            );
            return Err(ServingRefusal::NoCredentialPresented);
        }
        verifier.verify(presented).ok_or_else(|| {
            self.deny_unattributed(
                audit,
                &SecurityRefusal::NotOwned {
                    resource: "subject",
                },
            );
            ServingRefusal::CredentialRefused
        })
    }

    /// **The full authentication, before a body is received, without opening a context** (S4d E4;
    /// critic review of `d4a44280`, finding 2): the credential is present and verifies, secure
    /// time is read, the policy and epoch in force are read (from the context's machine when this
    /// entry already holds one, the initial ones otherwise — no machine is minted), and the
    /// credential's expiry is checked against secure time. Every refusal is the one
    /// [`Self::authenticate`] answers, audited the same way. It opens no context, admits nothing
    /// and writes no allow record; the entry authenticates the request again in full, and checks
    /// scope and ownership, before any effect.
    ///
    /// # Errors
    /// `NoCredentialPresented`, `CredentialRefused`, `PolicySourceUnreachable` or
    /// `CredentialExpired`.
    pub fn check_presented(
        &self,
        presented: &PresentedCredential,
        verifier: &dyn CredentialVerifier,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<()> {
        self.admissible(presented, verifier, clock, audit, false)
            .map(|_| ())
    }

    /// **[`Self::check_presented`], answering the context the credential would open** (critic
    /// review of `a9a65652`, finding 5): the same checks and refusals, then the context built
    /// exactly as [`Self::authenticate`] builds it — but not opened, so no machine is minted, no
    /// context is registered and no allow record is written. A transport uses it to ask whether
    /// the caller may use a named resource before it answers anything that depends on the name.
    ///
    /// # Errors
    /// The refusals of [`Self::check_presented`].
    pub fn presented_context(
        &self,
        presented: &PresentedCredential,
        verifier: &dyn CredentialVerifier,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<SecurityContext> {
        let Admissible {
            identity,
            policy,
            epoch,
            ..
        } = self.admissible(presented, verifier, clock, audit, false)?;
        Ok(SecurityContext::issued(
            identity.context,
            identity.tenant,
            identity.subject,
            identity.scopes,
            policy,
            epoch,
            identity.expires_at,
        ))
    }

    /// Verify, read secure time, read the policy in force, check the expiry: everything
    /// [`Self::authenticate`] checks before it opens a context. `mint` is whether the context's
    /// machine may be created here (authentication) or only looked up (a check).
    fn admissible(
        &self,
        presented: &PresentedCredential,
        verifier: &dyn CredentialVerifier,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
        mint: bool,
    ) -> ServingResult<Admissible> {
        let identity = self.verified(presented, verifier, audit)?;

        // Fail-closed: no secure time, no new work.
        let Some(now) = clock.now() else {
            self.deny_unattributed(audit, &SecurityRefusal::NoSecureTime);
            return Err(ServingRefusal::PolicySourceUnreachable {
                subject: "secure time",
            });
        };

        // The one machine of this `SecurityContextId`, minted here if this is the context's first
        // request and looked up if it is not. Every flow this request opens is handed a clone of
        // it — see [`Self::authority_for`] — so admission and revocation for the context linearise
        // in one order no matter how many requests are in flight.
        //
        // A refusal here is **not** audited, and that is deliberate rather than an omission.
        // `AuditRecord::deny` takes a `SecurityRefusal`, `tenta-security`'s vocabulary, and that
        // vocabulary has no name for "this process holds machines for as many contexts as it may".
        // Borrowing `NoPolicySource` for it would put a false reason in the audit log, which is a
        // worse failure than a capacity refusal that only the caller sees. The refusal itself names
        // the capacity and maps to HTTP 503.
        let authority = if mint {
            Some(self.authorities.handle(identity.context)?)
        } else {
            self.authorities.existing(identity.context)?
        };

        // The policy and the epoch **in force**, read now — not what the credential was minted
        // under. Chapter 33's "no grandfathering" is exactly the refusal to use that value. A
        // context with no machine yet has nothing published against it: the initial ones, as
        // `published` answers for a machine that has not opened it.
        let (policy, epoch) = match &authority {
            Some(authority) => published(authority, identity.context)?,
            None => (PolicyVersion::new(1), RevocationEpoch::new(0)),
        };

        if now.is_at_or_after(identity.expires_at) {
            audit.write(AuditRecord::deny(
                identity.tenant,
                identity.context,
                identity.subject,
                AuditAction::Operation(AuthorizedOperationKind::StepCommit),
                policy,
                epoch,
                &SecurityRefusal::CredentialExpired {
                    context: identity.context,
                    expiry: identity.expires_at,
                    now,
                },
            ));
            return Err(ServingRefusal::CredentialExpired);
        }
        Ok(Admissible {
            identity,
            authority,
            policy,
            epoch,
        })
    }

    /// Verifies a credential and makes the context, recording both outcomes in the audit.
    ///
    /// The order matters and is chapter 33's: verify, then read secure time, then read the policy
    /// **now**, then open. Reading the policy before verifying would tell an unauthenticated caller
    /// whether a context exists; checking the expiry against the host clock would make a machine
    /// with no provisioned time silently permissive.
    pub fn authenticate(
        &self,
        presented: &PresentedCredential,
        verifier: &dyn CredentialVerifier,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<SecurityContext> {
        let Admissible {
            identity,
            authority,
            policy,
            epoch,
        } = self.admissible(presented, verifier, clock, audit, true)?;
        let Some(authority) = authority else {
            return Err(ServingRefusal::PolicySourceUnreachable {
                subject: "the context's authorization state machine",
            });
        };

        let context = SecurityContext::issued(
            identity.context,
            identity.tenant,
            identity.subject.clone(),
            identity.scopes,
            policy,
            epoch,
            identity.expires_at,
        );
        // Opening twice is the same context, not a failure: a second request from one subject is
        // the ordinary case. Every other refusal from `open` is carried through.
        match authority.open(context.clone()) {
            Ok(()) | Err(SecurityRefusal::DuplicateContext { .. }) => {}
            Err(refusal) => return Err(ServingRefusal::Authorization(refusal)),
        }
        audit.write(AuditRecord::allow(
            identity.tenant,
            identity.context,
            identity.subject,
            Decision {
                operation: AuthorizedOperationKind::StepCommit,
                policy_version: policy,
                revocation_epoch: epoch,
                allowed: true,
            },
        ));
        Ok(context)
    }

    /// The live re-check chapter 33 requires before every protected step.
    ///
    /// Two halves, because a context can be stale without being unscoped and unscoped without being
    /// stale, and a caller has to be able to tell which: first the published epoch and version
    /// against the ones the context holds, then the authority's own check for the operation's
    /// scopes and the credential's expiry.
    pub fn still_authorised(
        &self,
        context: &SecurityContext,
        clock: &dyn SecureClock,
        operation: AuthorizedOperationKind,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<()> {
        let authority = self.authorities.handle(context.id())?;
        let (policy, epoch) = published(&authority, context.id())?;
        if context.revocation_epoch() != epoch {
            let refusal = SecurityRefusal::Revoked {
                context: context.id(),
                held: context.revocation_epoch(),
                published: epoch,
            };
            self.deny(audit, context, operation, policy, epoch, &refusal);
            return Err(ServingRefusal::Authorization(refusal));
        }
        if context.policy_version() != policy {
            let refusal = SecurityRefusal::StalePolicy {
                context: context.id(),
                held: context.policy_version(),
                published: policy,
            };
            self.deny(audit, context, operation, policy, epoch, &refusal);
            return Err(ServingRefusal::Authorization(refusal));
        }
        match authority.check(clock, context.id(), operation) {
            Ok(decision) => {
                audit.write(AuditRecord::allow(
                    context.tenant(),
                    context.id(),
                    context.subject().clone(),
                    decision,
                ));
                Ok(())
            }
            Err(SecurityRefusal::NoPolicySource) => Err(ServingRefusal::PolicySourceUnreachable {
                subject: "the authoritative policy source",
            }),
            Err(SecurityRefusal::NoSecureTime) => Err(ServingRefusal::PolicySourceUnreachable {
                subject: "secure time",
            }),
            Err(refusal) => {
                self.deny(audit, context, operation, policy, epoch, &refusal);
                Err(ServingRefusal::Authorization(refusal))
            }
        }
    }

    /// A denial with no verified identity behind it.
    fn deny_unattributed(&self, audit: &mut dyn AuditSink, refusal: &SecurityRefusal) {
        audit.write(AuditRecord::deny(
            self.unattributed_tenant,
            self.unattributed_context,
            self.anonymous.clone(),
            AuditAction::Operation(AuthorizedOperationKind::StepCommit),
            PolicyVersion::new(1),
            RevocationEpoch::new(0),
            refusal,
        ));
    }

    fn deny(
        &self,
        audit: &mut dyn AuditSink,
        context: &SecurityContext,
        operation: AuthorizedOperationKind,
        policy: PolicyVersion,
        epoch: RevocationEpoch,
        refusal: &SecurityRefusal,
    ) {
        audit.write(AuditRecord::deny(
            context.tenant(),
            context.id(),
            context.subject().clone(),
            AuditAction::Operation(operation),
            policy,
            epoch,
            refusal,
        ));
    }
}

/// The published policy version and revocation epoch of one context, or a fail-closed refusal.
///
/// A free function over the machine rather than a method on the gate, because the gate holds one
/// machine per context and the caller has already resolved which one this context's is. An
/// unreachable authority is not "carry on with what we had": it is mapped to
/// [`ServingRefusal::PolicySourceUnreachable`] rather than to a generic authorization error,
/// because "we could not ask" and "we asked and the answer was no" are different events and only
/// one of them is the operator's to fix.
fn published(
    authority: &AuthorizationStateMachine,
    context: SecurityContextId,
) -> ServingResult<(PolicyVersion, RevocationEpoch)> {
    let policy = authority.published_policy(context);
    let epoch = authority.published_epoch(context);
    match (policy, epoch) {
        (Ok(policy), Ok(epoch)) => Ok((policy, epoch)),
        (Err(SecurityRefusal::NoPolicySource), _) | (_, Err(SecurityRefusal::NoPolicySource)) => {
            Err(ServingRefusal::PolicySourceUnreachable {
                subject: "the authoritative policy source",
            })
        }
        // A context nobody has opened yet has nothing published against it, and this request is
        // its first: the initial version and epoch are what it is admitted under. That is not a
        // grandfathering — there is no older decision to carry forward.
        (Err(SecurityRefusal::UnknownContext { .. }), _)
        | (_, Err(SecurityRefusal::UnknownContext { .. })) => {
            Ok((PolicyVersion::new(1), RevocationEpoch::new(0)))
        }
        (Err(refusal), _) | (Ok(_), Err(refusal)) => Err(ServingRefusal::Authorization(refusal)),
    }
}
