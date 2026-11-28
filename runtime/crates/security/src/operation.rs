// =============================================================================
// File: operation.rs
// Description: What may be authorized, which scopes it needs, and which store consumes its token.
// Example: AuthorizedOperationKind::StepCommit.authoritative_store()
// =============================================================================

//! Chapter 33 lists the operations that need a token and, separately, which store consumes each
//! one. Two lists that have to agree are two lists that eventually do not, so they are one table
//! here: [`AuthorizedOperationKind::authoritative_store`] and
//! [`AuthorizedOperationKind::required_scopes`] are exhaustive matches over the same enum, with no
//! wildcard arm, and `operation_kind_store_table_covers_every_variant` walks
//! [`AuthorizedOperationKind::ALL`] to catch a variant added to the enum and forgotten in the list.
//!
//! The store matters because chapter 33 is precise about what atomicity is promised. Consuming the
//! token and writing the immutable `OperationIntent` are atomic **locally, in the store that owns
//! the operation** — and explicitly not atomic with an external device or network dispatch. A
//! token offered to the wrong store is refused rather than consumed there, because a token consumed
//! in the wrong ledger is a token nothing can find on recovery.

use crate::context::Scope;
use std::fmt;

/// Which store is authoritative for one kind of operation.
///
/// A named set rather than a string: the store an operation belongs to is a fact about the
/// architecture, and a caller that could name one by string could name the wrong one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum AuthoritativeStore {
    /// The binding registry, for `bind`.
    BindingRegistry,
    /// The submission journal, for a device submit.
    SubmissionJournal,
    /// The preparation and generation registry, for both halves of a rebind.
    PreparationRegistry,
    /// The step commit store, for state import, commit, outbox dispatch and recovery.
    StepCommitStore,
    /// The control plane's ownership store, for publishing a handoff.
    OwnershipStore,
}

impl AuthoritativeStore {
    pub const ALL: &'static [Self] = &[
        Self::BindingRegistry,
        Self::SubmissionJournal,
        Self::PreparationRegistry,
        Self::StepCommitStore,
        Self::OwnershipStore,
    ];

    /// Whether a consumption this store records must survive the loss of the process.
    ///
    /// Deliberately **not** the same answer for all five, because they are not the same kind of
    /// thing, and chapter 33 says which is which rather than leaving it to symmetry.
    ///
    /// Durable, because the chapter says the record is read again after a crash:
    ///
    /// - the **submission journal** — "every submit starts from a durable `SubmissionIntent::Resolving`",
    ///   and recovery treats a `Dispatched` with no completion as ambiguous by reading it back;
    /// - the **step commit store** — commits, durability classes, the outbox cursor and recovery
    ///   itself; a retry "first reads the intent" and rebuilds the original attempt key from it;
    /// - the **ownership store** — the handoff import commit and the owner CAS are durable
    ///   control-plane facts, and a forgotten `HandoffPublish` is a request with two owners.
    ///
    /// Process-local, because what they index does not outlive the process that built it:
    ///
    /// - the **binding registry** — a restarted process has no bound executables, so a consumption
    ///   naming one is meaningless to read back; a full rebind in a `CommittedSafePoint` is what
    ///   happens instead;
    /// - the **preparation registry** — a prepared rebind candidate that a crash orphans is
    ///   aborted and collected, not resumed, and the generation CAS it would publish is a CAS on a
    ///   `BoundExecutableSlot` that no longer exists.
    ///
    /// Both of the kinds [`AuthorizedOperationKind::is_replay_safe`] admits — `Bind` and
    /// `PrepareRebind` — land in the process-local stores, which is not a coincidence: losing the
    /// record of an operation that may simply be performed again is survivable. `PublishRebind`
    /// lands there too and is *not* replay-safe, and it is the case worth stating rather than
    /// smoothing over: what it must not do twice is publish a binding generation onto a live
    /// `BoundExecutableSlot`, and the deduplication that stops it therefore only has to last as
    /// long as that slot does. A restart destroys the slot and the question with it.
    #[must_use]
    pub const fn requires_durable_consumption(self) -> bool {
        match self {
            Self::SubmissionJournal | Self::StepCommitStore | Self::OwnershipStore => true,
            Self::BindingRegistry | Self::PreparationRegistry => false,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BindingRegistry => "the binding registry",
            Self::SubmissionJournal => "the submission journal",
            Self::PreparationRegistry => "the preparation registry",
            Self::StepCommitStore => "the step commit store",
            Self::OwnershipStore => "the ownership store",
        }
    }
}

impl fmt::Display for AuthoritativeStore {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Everything that needs a token before it happens.
///
/// Chapter 33's list, closed. A kind this build does not know is a refusal rather than a default,
/// and there is no `Other`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum AuthorizedOperationKind {
    /// Binding an executable to a batch.
    Bind,
    /// One device submit.
    Submit,
    /// The first half of a rebind.
    PrepareRebind,
    /// The second half. A separate attempt, so a separate token.
    PublishRebind,
    /// A step commit.
    StepCommit,
    /// A change of durability class.
    DurabilityTransition,
    /// One numerical representation transition inside a maintenance payload. Every transition
    /// carries its own, and the commit's token does not stand in for them.
    NumericalRepresentationTransition,
    /// Importing state during a handoff.
    StateImport,
    /// Publishing a handoff. A separate operation from the import, so a separate token.
    HandoffPublish,
    /// One attempt to dispatch the outbox.
    OutboxDispatch,
    /// One attempt at recovery.
    Recovery,
    /// Reclaiming or deleting the resources of a request whose context is no longer valid.
    ///
    /// Chapter 33 requires this to be its own audited path rather than a continuation of the dead
    /// request: it takes its own token, needs the administrative scope, and refuses to be presented
    /// under the request's own identity. [`crate::administrative`] is where that refusal lives.
    AdministrativeReclaim,
}

impl AuthorizedOperationKind {
    pub const ALL: &'static [Self] = &[
        Self::Bind,
        Self::Submit,
        Self::PrepareRebind,
        Self::PublishRebind,
        Self::StepCommit,
        Self::DurabilityTransition,
        Self::NumericalRepresentationTransition,
        Self::StateImport,
        Self::HandoffPublish,
        Self::OutboxDispatch,
        Self::Recovery,
        Self::AdministrativeReclaim,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bind => "bind",
            Self::Submit => "submit",
            Self::PrepareRebind => "prepare rebind",
            Self::PublishRebind => "publish rebind",
            Self::StepCommit => "step commit",
            Self::DurabilityTransition => "durability transition",
            Self::NumericalRepresentationTransition => "numerical representation transition",
            Self::StateImport => "state import",
            Self::HandoffPublish => "handoff publish",
            Self::OutboxDispatch => "outbox dispatch",
            Self::Recovery => "recovery",
            Self::AdministrativeReclaim => "administrative reclaim",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Bind => 0,
            Self::Submit => 1,
            Self::PrepareRebind => 2,
            Self::PublishRebind => 3,
            Self::StepCommit => 4,
            Self::DurabilityTransition => 5,
            Self::NumericalRepresentationTransition => 6,
            Self::StateImport => 7,
            Self::HandoffPublish => 8,
            Self::OutboxDispatch => 9,
            Self::Recovery => 10,
            Self::AdministrativeReclaim => 11,
        }
    }

    /// The kind a wire code names, or nothing. Never a default.
    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }

    /// Which store consumes this operation's token, atomically with its intent.
    ///
    /// Exhaustive, no wildcard: a kind added to the enum without a store does not compile.
    #[must_use]
    pub const fn authoritative_store(self) -> AuthoritativeStore {
        match self {
            Self::Bind => AuthoritativeStore::BindingRegistry,
            Self::Submit => AuthoritativeStore::SubmissionJournal,
            Self::PrepareRebind | Self::PublishRebind => AuthoritativeStore::PreparationRegistry,
            Self::StepCommit
            | Self::DurabilityTransition
            | Self::NumericalRepresentationTransition
            | Self::StateImport
            | Self::OutboxDispatch
            | Self::Recovery => AuthoritativeStore::StepCommitStore,
            // The reclaim is a control-plane act on a request's resources, so the control plane's
            // ownership store is what consumes its token — never the dead request's own ledger.
            Self::HandoffPublish | Self::AdministrativeReclaim => {
                AuthoritativeStore::OwnershipStore
            }
        }
    }

    /// The scopes a subject needs before this operation is admitted.
    #[must_use]
    pub const fn required_scopes(self) -> &'static [Scope] {
        match self {
            Self::Bind | Self::Submit | Self::PrepareRebind | Self::PublishRebind => {
                &[Scope::Inference, Scope::ModelRead]
            }
            Self::StepCommit | Self::DurabilityTransition => &[Scope::Inference],
            Self::NumericalRepresentationTransition => &[Scope::Inference, Scope::CacheWrite],
            Self::StateImport => &[Scope::StateImport],
            Self::HandoffPublish => &[Scope::HandoffPublish],
            Self::OutboxDispatch => &[Scope::Inference],
            Self::Recovery => &[Scope::Inference],
            Self::AdministrativeReclaim => &[Scope::Administration],
        }
    }

    /// Whether a physical redispatch without deduplication is safe for this kind.
    ///
    /// Chapter 33 allows it only where the operation is explicitly replay-safe. Everything that
    /// publishes a version, an output or an ownership change is not.
    #[must_use]
    pub const fn is_replay_safe(self) -> bool {
        matches!(self, Self::Bind | Self::PrepareRebind)
    }
}

impl fmt::Display for AuthorizedOperationKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}
