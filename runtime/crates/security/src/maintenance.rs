// =============================================================================
// File: maintenance.rs
// Description: One token per numerical representation transition, and a commit token that is not
//              one of them.
// Example: AuthorizedMaintenance::of(&hashes, authorizations)?
// =============================================================================

//! Chapter 33 says a maintenance payload's transitions each carry their **own** token, and that the
//! commit's general token does not stand in for them. Both halves of that are enforced here rather
//! than described.
//!
//! A [`TransitionAuthorization`] cannot be built from a commit token: its constructor calls
//! [`crate::AdmissionBinding::authorizes`] with
//! [`AuthorizedOperationKind::NumericalRepresentationTransition`], so a token issued for anything
//! else is refused before the value exists. And [`AuthorizedMaintenance::of`] takes the payload's
//! transitions beside the authorizations and refuses a payload with more transitions than tokens —
//! which is the shape a caller reaches for when it wants the commit's token to cover the rest.

use crate::admission::{AdmissionBinding, AdmissionSubject};
use crate::error::{SecurityRefusal, SecurityResult};
use crate::operation::AuthorizedOperationKind;
use tenta_core_types::ContentHash;
use tenta_executor::identity::OperationAttemptId;

/// One transition and the token that authorises exactly it.
#[derive(Debug)]
pub struct TransitionAuthorization {
    payload_hash: ContentHash,
    admission: AdmissionBinding,
}

impl TransitionAuthorization {
    /// Binds a token to one transition body, refusing a token for any other operation.
    ///
    /// The payload hash is the transition's whole canonical body without its authorization field —
    /// [`crate::payload_hash`] computes it — so a token that matches the commit but not this
    /// transition is refused here.
    pub fn of(
        payload_hash: ContentHash,
        subject: AdmissionSubject,
        attempt: OperationAttemptId,
        admission: AdmissionBinding,
    ) -> SecurityResult<Self> {
        admission.authorizes(
            AuthorizedOperationKind::NumericalRepresentationTransition,
            subject,
            &payload_hash,
            attempt,
        )?;
        Ok(Self {
            payload_hash,
            admission,
        })
    }

    #[must_use]
    pub const fn payload_hash(&self) -> &ContentHash {
        &self.payload_hash
    }

    /// Takes the token out, which is what consuming it in the commit store does.
    #[must_use]
    pub fn into_admission(self) -> AdmissionBinding {
        self.admission
    }
}

/// A maintenance payload every transition of which has its own token.
#[derive(Debug)]
pub struct AuthorizedMaintenance {
    transitions: Vec<TransitionAuthorization>,
}

impl AuthorizedMaintenance {
    /// Pairs the payload's transitions with their authorizations.
    ///
    /// `payload` is the transitions the commit actually carries, in order. A payload with a
    /// transition nobody authorised is refused — the commit's own token is not in this function's
    /// signature, so there is nothing here for it to stand in as.
    pub fn of(
        payload: &[ContentHash],
        transitions: Vec<TransitionAuthorization>,
    ) -> SecurityResult<Self> {
        if payload.len() != transitions.len() {
            return Err(SecurityRefusal::TransitionWithoutAdmission {
                transitions: payload.len(),
                tokens: transitions.len(),
            });
        }
        for (expected, held) in payload.iter().zip(transitions.iter()) {
            if expected != held.payload_hash() {
                return Err(SecurityRefusal::AdmissionPayloadMismatch {
                    admission: held.admission.id().get(),
                });
            }
        }
        Ok(Self { transitions })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.transitions.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.transitions.is_empty()
    }

    /// The tokens, in payload order, for the store that consumes them.
    #[must_use]
    pub fn into_admissions(self) -> Vec<AdmissionBinding> {
        self.transitions
            .into_iter()
            .map(TransitionAuthorization::into_admission)
            .collect()
    }
}
