// =============================================================================
// File: error.rs
// Description: Every refusal of the authorization layer. Each one names what was refused and why.
// Example: authority.admit(request)? // Err(SecurityRefusal::Revoked { .. })
// =============================================================================

use crate::context::PolicyVersion;
use crate::operation::AuthorizedOperationKind;
use std::error::Error;
use std::fmt;
use tenta_core_types::{CoreError, RevocationEpoch, SecureTimestamp, SecurityContextId};

/// Every refusal this crate can produce.
///
/// There is no variant that means "probably fine" and none that means "could not tell". A check
/// that cannot reach its authority refuses — [`Self::NoPolicySource`] and [`Self::NoSecureTime`]
/// are the two shapes that takes, and both are denials.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SecurityRefusal {
    Core(CoreError),

    /// The authoritative policy source could not be reached. New work and recovery both refuse.
    NoPolicySource,
    /// The machine has no clock it is willing to expire against.
    NoSecureTime,
    /// The credential behind the context has expired.
    CredentialExpired {
        context: SecurityContextId,
        expiry: SecureTimestamp,
        now: SecureTimestamp,
    },
    /// The context was revoked: the published epoch has moved past the one it holds.
    Revoked {
        context: SecurityContextId,
        held: RevocationEpoch,
        published: RevocationEpoch,
    },
    /// The context's policy version is not the published one. There is no grandfathering: the
    /// decision is recomputed, and a decision computed under an older policy is not a decision.
    StalePolicy {
        context: SecurityContextId,
        held: PolicyVersion,
        published: PolicyVersion,
    },
    /// The subject does not hold a scope the operation requires.
    ScopeMissing {
        context: SecurityContextId,
        operation: AuthorizedOperationKind,
        scope: &'static str,
    },
    /// The subject does not hold the scope resolving that class of resource requires.
    ScopeMissingForResource {
        context: SecurityContextId,
        class: crate::context::ResourceClass,
        scope: &'static str,
    },
    /// The resource belongs to another tenant.
    NotOwned {
        resource: &'static str,
    },

    /// A readmit candidate that is not the same credential re-evaluated at the published version.
    ///
    /// Authorization here is live and has no policy source of its own: the only thing a readmit
    /// recomputes is the version and the epoch in force. Scopes and a credential expiry are what a
    /// credential *is*, and a candidate carrying different ones is a new credential — which is
    /// issuance, and issuance is out of this crate's scope. Refused rather than installed.
    ReadmitChangesCredential {
        field: &'static str,
    },

    /// A context nobody opened.
    UnknownContext {
        context: SecurityContextId,
    },
    /// A second context under one identity.
    DuplicateContext {
        context: SecurityContextId,
    },

    /// The token was already consumed. The linear type stops a second *use*; this stops a second
    /// *presentation* of a value that was reconstructed from a record.
    AdmissionAlreadyConsumed {
        admission: u64,
    },
    /// The token names another operation kind than the one being performed.
    AdmissionForAnotherOperation {
        expected: AuthorizedOperationKind,
        found: AuthorizedOperationKind,
    },
    /// The token's payload hash is not the hash of the body it is being presented with.
    AdmissionPayloadMismatch {
        admission: u64,
    },
    /// The token's subject is not the subject of the operation.
    AdmissionSubjectMismatch {
        admission: u64,
    },
    /// The token names an attempt other than the one being made.
    AdmissionAttemptMismatch {
        admission: u64,
    },
    /// The token expires after the credential it was issued under.
    AdmissionOutlivesCredential {
        admission: SecureTimestamp,
        credential: SecureTimestamp,
    },
    /// A token nobody issued.
    UnknownAdmission {
        admission: u64,
    },
    /// The token itself has expired, measured against secure time at the moment of consumption.
    AdmissionExpired {
        admission: u64,
        expiry: SecureTimestamp,
        now: SecureTimestamp,
    },
    /// The immutable handoff claims of the intent are not the ones the token was issued over.
    HandoffClaimsMismatch {
        admission: u64,
    },
    /// A handoff operation offered without the immutable claims it must name, or a non-handoff
    /// operation carrying claims it has no business naming.
    HandoffClaimsMisplaced {
        operation: AuthorizedOperationKind,
        present: bool,
    },
    /// A consumption journal record that could not be read back the way it was written.
    JournalUnreadable {
        detail: String,
    },
    /// A store whose consumptions must outlive the process was asked to consume with no durable
    /// medium behind it. Refused before anything is spent.
    ConsumptionWouldNotSurvive {
        store: &'static str,
    },
    /// An administrative path presented the identity of the request whose resources it reclaims.
    AdministrativeIdentityReuse {
        request: u64,
    },
    /// An administrative operation offered a token minted for something else.
    NotAnAdministrativeOperation {
        operation: AuthorizedOperationKind,
    },

    /// The store this operation kind belongs to is not the one it was presented to.
    WrongOperationStore {
        operation: AuthorizedOperationKind,
        expected: &'static str,
        found: &'static str,
    },
    /// The store stopped between the check and the write. The harness's fault injection.
    StoreInterrupted {
        after: usize,
    },

    /// A batch holding two security contexts under a mode that forbids it.
    IsolationWouldMixContexts {
        mode: tenta_device::isolation::ExecutionIsolationMode,
        first: SecurityContextId,
        second: SecurityContextId,
    },
    /// Cross-tenant batching without the capability and the policy that admit it.
    CrossTenantBatchingNotDeclared,
    /// Per-slot isolation named by an adapter that did not make one of its four guarantees.
    IsolationGuaranteeMissing {
        guarantee: String,
    },
    /// Managed bindings holding more than one request, token or context.
    ManagedBindingsAreNotSingular {
        subject: &'static str,
    },

    /// A buffer handed on without being overwritten.
    NotZeroizedBeforeReassignment {
        buffer: u64,
    },

    /// A checkpoint format whose deserialization executes code.
    ExecutableDeserializationRefused {
        format: crate::checkpoint::CheckpointFormat,
    },
    /// A converted checkpoint carrying a type the allowlist does not admit.
    ConvertedTypeNotOnAllowlist {
        name: String,
    },

    /// A maintenance payload holding a transition that no token covers.
    TransitionWithoutAdmission {
        transitions: usize,
        tokens: usize,
    },
    /// Two operations offered one token.
    OneTokenForTwoOperations {
        first: AuthorizedOperationKind,
        second: AuthorizedOperationKind,
    },
}

/// The result every fallible entry point of this crate returns.
pub type SecurityResult<T> = Result<T, SecurityRefusal>;

impl From<CoreError> for SecurityRefusal {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl fmt::Display for SecurityRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(error) => write!(formatter, "{error}"),
            Self::NoPolicySource => formatter.write_str(
                "the authoritative policy source is unreachable, so nothing is admitted",
            ),
            Self::NoSecureTime => formatter.write_str(
                "this machine has no clock it may expire against, so nothing is admitted",
            ),
            Self::CredentialExpired {
                context,
                expiry,
                now,
            } => write!(
                formatter,
                "context {}'s credential expired at {expiry} and it is {now}",
                context.get()
            ),
            Self::Revoked {
                context,
                held,
                published,
            } => write!(
                formatter,
                "context {} holds revocation epoch {held} and {published} is published",
                context.get()
            ),
            Self::StalePolicy {
                context,
                held,
                published,
            } => write!(
                formatter,
                "context {} was admitted under policy {held} and {published} is published",
                context.get()
            ),
            Self::ScopeMissing {
                context,
                operation,
                scope,
            } => write!(
                formatter,
                "context {} needs the {scope} scope for {operation}",
                context.get()
            ),
            Self::ScopeMissingForResource {
                context,
                class,
                scope,
            } => write!(
                formatter,
                "context {} needs the {scope} scope to resolve a {class}",
                context.get()
            ),
            Self::NotOwned { resource } => {
                write!(formatter, "the {resource} belongs to another tenant")
            }
            Self::UnknownContext { context } => {
                write!(formatter, "context {} was never opened", context.get())
            }
            Self::DuplicateContext { context } => {
                write!(formatter, "context {} is already open", context.get())
            }
            Self::AdmissionAlreadyConsumed { admission } => {
                write!(formatter, "admission {admission} was already consumed")
            }
            Self::AdmissionForAnotherOperation { expected, found } => write!(
                formatter,
                "this is a {found} admission and a {expected} one belongs here"
            ),
            Self::AdmissionPayloadMismatch { admission } => write!(
                formatter,
                "admission {admission} was issued for another body than the one presented"
            ),
            Self::AdmissionSubjectMismatch { admission } => write!(
                formatter,
                "admission {admission} names another request, slot, tenant or context"
            ),
            Self::AdmissionAttemptMismatch { admission } => {
                write!(formatter, "admission {admission} names another attempt")
            }
            Self::AdmissionOutlivesCredential {
                admission,
                credential,
            } => write!(
                formatter,
                "the admission expires at {admission} and the credential at {credential}"
            ),
            Self::UnknownAdmission { admission } => {
                write!(formatter, "admission {admission} was never issued")
            }
            Self::WrongOperationStore {
                operation,
                expected,
                found,
            } => write!(
                formatter,
                "{operation} is consumed by {expected} and was offered to {found}"
            ),
            Self::AdmissionExpired {
                admission,
                expiry,
                now,
            } => write!(
                formatter,
                "admission {admission} expired at {expiry} and it is now {now}"
            ),
            Self::HandoffClaimsMismatch { admission } => write!(
                formatter,
                "admission {admission} was issued over different immutable handoff claims"
            ),
            Self::HandoffClaimsMisplaced { operation, present } => write!(
                formatter,
                "{operation} {} immutable handoff claims",
                if *present {
                    "must not carry"
                } else {
                    "must carry"
                }
            ),
            Self::ReadmitChangesCredential { field } => write!(
                formatter,
                "a readmit recomputes the decision, it does not install a candidate whose {field} \
                 differ from the credential the context was opened with"
            ),
            Self::JournalUnreadable { detail } => write!(
                formatter,
                "the consumption journal could not be read back: {detail}"
            ),
            Self::ConsumptionWouldNotSurvive { store } => write!(
                formatter,
                "{store} must be able to answer for this consumption after a restart, and it has \
                 no durable ledger"
            ),
            Self::AdministrativeIdentityReuse { request } => write!(
                formatter,
                "reclaiming the resources of request {request} may not be done under that \
                 request's own identity"
            ),
            Self::NotAnAdministrativeOperation { operation } => write!(
                formatter,
                "an administrative reclaim needs its own token and {operation} is not one"
            ),
            Self::StoreInterrupted { after } => {
                write!(formatter, "the store stopped after {after} operations")
            }
            Self::IsolationWouldMixContexts {
                mode,
                first,
                second,
            } => write!(
                formatter,
                "{mode} does not execute contexts {} and {} together",
                first.get(),
                second.get()
            ),
            Self::IsolationGuaranteeMissing { guarantee } => write!(
                formatter,
                "per-slot isolation needs {guarantee}, which the adapter did not declare"
            ),
            Self::CrossTenantBatchingNotDeclared => formatter.write_str(
                "batching two tenants needs a declared capability and an explicit policy",
            ),
            Self::ManagedBindingsAreNotSingular { subject } => write!(
                formatter,
                "managed bindings hold exactly one of each and a second {subject} was offered"
            ),
            Self::NotZeroizedBeforeReassignment { buffer } => write!(
                formatter,
                "buffer {buffer} was handed to another tenant without being overwritten"
            ),
            Self::ExecutableDeserializationRefused { format } => write!(
                formatter,
                "{format} deserialization executes code and is never performed; convert it in an \
                 isolated process with a data allowlist"
            ),
            Self::ConvertedTypeNotOnAllowlist { name } => write!(
                formatter,
                "the converted checkpoint carries `{name}`, which the data allowlist does not admit"
            ),
            Self::TransitionWithoutAdmission {
                transitions,
                tokens,
            } => write!(
                formatter,
                "the maintenance payload holds {transitions} transitions and {tokens} tokens, and \
                 the commit's own token does not stand in for the difference"
            ),
            Self::OneTokenForTwoOperations { first, second } => write!(
                formatter,
                "one token cannot cover both {first} and {second}"
            ),
        }
    }
}

impl Error for SecurityRefusal {}
