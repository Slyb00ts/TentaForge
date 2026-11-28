// =============================================================================
// File: authorization.rs
// Description: What a slot-scoped admission token proves, and the projection a real one arrives
//              through. The executor names the shape; `tenta-security` mints the value.
// Example: let admission = SlotAdmission::project(&token)?;  // token: &AdmissionBinding
// =============================================================================

//! Chapter 22 counts admissions per slot **and per operation kind**: `bind_admissions` carries one
//! `Slot` token of kind `Bind` per `Occupied` (`ARCHITECTURE.md:2763`), and
//! `AuthorizedExecutionContext.admissions` carries one of kind `Submit` per executed `Occupied`
//! and none for a `Vacant` (`:2771`). Two vectors, two kinds, one counting rule.
//!
//! Before this module the executor's admission carried a bare number and no operation kind at all,
//! so the two vectors were the same type with the same contents and "the submit vector covers the
//! occupied entries" was a sentence about the bind vector wearing the word *submit*.
//!
//! ## Why the kind is a trait and not a dependency
//!
//! The real token is `tenta_security::AdmissionBinding`, and this crate cannot name it:
//! `tenta-security` **already depends on `tenta-executor`** (`crates/security/Cargo.toml`), because
//! `AdmissionSubject::Slot` names this crate's [`RequestSlotId`] and [`SlotGeneration`]. An edge
//! back would be a cycle, and Cargo would refuse the workspace.
//!
//! So the dependency is inverted at the type level instead, which is the direction this crate
//! states in its own header: core defines, the layer that has the value implements.
//! [`SlotAuthorization`] is the projection a token has to answer, and `tenta-security` implements
//! it for `AdmissionBinding` with an exhaustive match over `AuthorizedOperationKind` — so a
//! thirteenth operation kind added there is a compile error there, not a silent `Submit` here.
//!
//! [`SlotAdmission::project`] is then the only door a real token comes through, and it refuses a
//! token that is not slot-scoped and one whose operation is not one of the four slot kinds.

use crate::error::{ExecutorRefusal, ExecutorResult};
use crate::slot::{RequestSlotId, SlotGeneration};
use std::fmt;
use tenta_core_types::{RequestId, SecurityContextId, TenantId};

/// The four operations chapter 33 scopes to one request slot.
///
/// A projection of `tenta_security::AuthorizedOperationKind`, not a second authority: the twelve
/// kinds live there, four of them name a slot, and this is that four. The mapping is written once,
/// in `tenta-security`, as an exhaustive match, and
/// `slot_operation_projection_is_total_over_every_operation_kind` walks
/// `AuthorizedOperationKind::ALL` so a new kind cannot be forgotten on the way here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum SlotOperationKind {
    /// Binding an executable to a batch. One per `Occupied`, at bind time.
    Bind,
    /// One device submit. One per executed `Occupied`, at submit time.
    Submit,
    /// The first half of a rebind, covering exactly the slots the delta touches.
    PrepareRebind,
    /// The second half. A separate attempt, so a separate token.
    PublishRebind,
}

impl SlotOperationKind {
    pub const ALL: &'static [Self] = &[
        Self::Bind,
        Self::Submit,
        Self::PrepareRebind,
        Self::PublishRebind,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bind => "bind",
            Self::Submit => "submit",
            Self::PrepareRebind => "prepare rebind",
            Self::PublishRebind => "publish rebind",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Bind => 0,
            Self::Submit => 1,
            Self::PrepareRebind => 2,
            Self::PublishRebind => 3,
        }
    }

    /// The kind a wire code names, or nothing. Never a default.
    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }
}

impl fmt::Display for SlotOperationKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What a real admission token has to be able to answer before this crate will carry it.
///
/// Implemented by `tenta_security::AdmissionBinding`. Every method is a question the token already
/// has an answer to; nothing here asks it to be re-signed, re-checked or re-issued, because
/// whether a token is live is `tenta-security`'s to decide and this crate is in no position to
/// second-guess it.
///
/// [`Self::operation`] answers `None` for the eight kinds that are not slot-scoped, which is what
/// makes "a step commit token authorising a submit" a refusal at the boundary rather than a
/// coincidence of two numbers.
pub trait SlotAuthorization {
    /// The identity the authority recorded. Carried so a refusal can name the token.
    fn admission_id(&self) -> u64;

    /// The slot operation this token authorises, or nothing if it authorises something else.
    fn operation(&self) -> Option<SlotOperationKind>;

    /// The slot and generation the token's subject names, or nothing if the subject is not a slot.
    fn subject_slot(&self) -> Option<(RequestSlotId, SlotGeneration)>;

    fn subject_request(&self) -> RequestId;

    fn subject_tenant(&self) -> TenantId;

    fn subject_context(&self) -> SecurityContextId;
}

/// One admission token, as this crate carries it.
///
/// `TF-P02-018` owns what a token means and `tenta-security` owns whether one is live. What is
/// enforced here is the counting rule of `ARCHITECTURE.md:2763` and `:2771`: exactly one per
/// occupied entry **of the operation kind the vector is for**, none for a vacant one, and each
/// one's claims — request, tenant, context *and slot generation* — are the slot's.
///
/// The token is moved rather than copied — there is no `Clone` — so the same authorisation cannot
/// cover two slots.
#[derive(Debug, PartialEq, Eq)]
pub struct SlotAdmission {
    kind: SlotOperationKind,
    slot: RequestSlotId,
    generation: SlotGeneration,
    request: RequestId,
    tenant: TenantId,
    context: SecurityContextId,
    token: u64,
}

impl SlotAdmission {
    /// The executor's own constructor, for the number that names a token.
    ///
    /// The operation kind and the slot generation are parameters and have no default: a value of
    /// this type that does not say which operation it authorises is exactly what let the bind
    /// vector stand in for the submit vector.
    #[must_use]
    pub const fn issue(
        kind: SlotOperationKind,
        slot: RequestSlotId,
        generation: SlotGeneration,
        request: RequestId,
        tenant: TenantId,
        context: SecurityContextId,
        token: u64,
    ) -> Self {
        Self {
            kind,
            slot,
            generation,
            request,
            tenant,
            context,
            token,
        }
    }

    /// The one door a real token comes through.
    ///
    /// Two refusals, and both are the token being about something else rather than the token being
    /// invalid: a kind outside the four slot operations, and a subject that names no slot. Neither
    /// is a judgement about whether the token is live — that answer belongs to the authority that
    /// minted it.
    pub fn project(token: &impl SlotAuthorization) -> ExecutorResult<Self> {
        let Some(kind) = token.operation() else {
            return Err(ExecutorRefusal::AdmissionIsNotASlotOperation {
                admission: token.admission_id(),
            });
        };
        let Some((slot, generation)) = token.subject_slot() else {
            return Err(ExecutorRefusal::AdmissionSubjectIsNotASlot {
                admission: token.admission_id(),
            });
        };
        Ok(Self {
            kind,
            slot,
            generation,
            request: token.subject_request(),
            tenant: token.subject_tenant(),
            context: token.subject_context(),
            token: token.admission_id(),
        })
    }

    #[must_use]
    pub const fn kind(&self) -> SlotOperationKind {
        self.kind
    }

    #[must_use]
    pub const fn slot(&self) -> RequestSlotId {
        self.slot
    }

    /// The slot generation the token's subject names.
    ///
    /// Compared with the binding's, because a slot number alone says nothing after a hand-over: it
    /// is the same slot, which is exactly the problem chapter 22 raises the generation against.
    #[must_use]
    pub const fn generation(&self) -> SlotGeneration {
        self.generation
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }

    #[must_use]
    pub const fn context(&self) -> SecurityContextId {
        self.context
    }

    #[must_use]
    pub const fn token(&self) -> u64 {
        self.token
    }

    /// Whether this token's claims are exactly one slot binding's.
    pub(crate) fn covers(
        &self,
        slot: RequestSlotId,
        generation: SlotGeneration,
        request: RequestId,
        tenant: TenantId,
        context: SecurityContextId,
    ) -> ExecutorResult<()> {
        if self.slot != slot
            || self.generation != generation
            || self.request != request
            || self.tenant != tenant
            || self.context != context
        {
            return Err(ExecutorRefusal::AdmissionClaimsDoNotMatchSlot { slot: slot.get() });
        }
        Ok(())
    }
}

impl fmt::Display for SlotAdmission {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "admission {} for {} on slot {} at generation {}",
            self.token,
            self.kind,
            self.slot.get(),
            self.generation.get()
        )
    }
}
