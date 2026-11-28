// =============================================================================
// File: residency.rs
// Description: The closed residency state machine of a state block, its one transition table, and
//              the placement publication that goes through a generation compare-and-swap.
// Example: placement.transition(next, identity, &context)?
// =============================================================================

use crate::backing::EvictionBacking;
use crate::error::{MemoryRefusal, MemoryResult};
use crate::identity::{
    ContentGeneration, LogicalStateBlockId, ReplicaSetGeneration, StateReplicaId, TransferId,
};
use crate::lease::LeaseObservation;
use std::fmt;
use tenta_core_types::{ContentHash, MemorySpaceId, SchemaId, WriterEpoch};
use tenta_device::state::StateTierKind;

/// Where one block of state is, in the life of one content generation.
///
/// The variants that name a transfer carry it, so "loading" without something to wait on cannot be
/// written down. The variants are closed: a residency this build does not know is not a residency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StateBlockResidency {
    /// Capacity is admitted and nothing is in it yet.
    Reserved,
    /// A copy is arriving.
    Loading { transfer: TransferId },
    /// Sealed and verified, with a complete content identity.
    Clean,
    /// Being written by the one authoritative writer of this generation.
    Dirty { writer_epoch: WriterEpoch },
    /// A copy is being written to a colder tier.
    WritingBack { transfer: TransferId },
    /// The copy is on its way out.
    Evicting { transfer: TransferId },
    /// The copy is gone. A later load starts a new placement, not a return from here.
    Evicted,
    /// A newer content generation exists elsewhere; these bytes are still valid, just not current.
    Stale,
    /// The preparation failed and will not be completed.
    Failed,
    /// The preparation was abandoned.
    Cancelled,
    /// The content of this generation is not trustworthy. Terminal.
    Corrupt,
}

impl StateBlockResidency {
    /// One representative value of every residency, in the order of [`ResidencyKind::ALL`].
    ///
    /// The corpus of transition tests is enumerated over **this**, not over the erased alphabet.
    /// That distinction is the point: `ResidencyKind` is what a residency's rules are looked up
    /// by, so a corpus written over `ResidencyKind` tests the alphabet and says nothing about a
    /// residency whose `kind()` erases it into somebody else's letter.
    pub const ALL: [Self; ResidencyKind::COUNT] = [
        Self::Reserved,
        Self::Loading {
            transfer: TransferId::ONE,
        },
        Self::Clean,
        Self::Dirty {
            writer_epoch: WriterEpoch::INITIAL,
        },
        Self::WritingBack {
            transfer: TransferId::ONE,
        },
        Self::Evicting {
            transfer: TransferId::ONE,
        },
        Self::Evicted,
        Self::Stale,
        Self::Failed,
        Self::Cancelled,
        Self::Corrupt,
    ];

    /// The representative of this value's own kind.
    ///
    /// `canonical(v) == v` for every `v` in [`Self::ALL`] exactly when `kind` is injective over
    /// `ALL` and `ALL` is ordered by [`ResidencyKind::index`]. A residency whose `kind()` returned
    /// another letter would canonicalise to that letter's representative and not to itself.
    #[must_use]
    pub fn canonical(self) -> Option<Self> {
        Self::ALL.get(self.kind().index()).copied()
    }

    /// The variant without its payload, which is what the transition table is written over.
    #[must_use]
    pub const fn kind(self) -> ResidencyKind {
        match self {
            Self::Reserved => ResidencyKind::Reserved,
            Self::Loading { .. } => ResidencyKind::Loading,
            Self::Clean => ResidencyKind::Clean,
            Self::Dirty { .. } => ResidencyKind::Dirty,
            Self::WritingBack { .. } => ResidencyKind::WritingBack,
            Self::Evicting { .. } => ResidencyKind::Evicting,
            Self::Evicted => ResidencyKind::Evicted,
            Self::Stale => ResidencyKind::Stale,
            Self::Failed => ResidencyKind::Failed,
            Self::Cancelled => ResidencyKind::Cancelled,
            Self::Corrupt => ResidencyKind::Corrupt,
        }
    }
}

/// The residency variants without their payloads.
///
/// This enum is the alphabet of [`RESIDENCY_TRANSITIONS`]. `ALL` is checked against the exhaustive
/// match in [`ResidencyKind::index`], so a variant added to either without the other stops the
/// crate compiling rather than quietly acquiring no rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ResidencyKind {
    Reserved,
    Loading,
    Clean,
    Dirty,
    WritingBack,
    Evicting,
    Evicted,
    Stale,
    Failed,
    Cancelled,
    Corrupt,
}

impl ResidencyKind {
    /// How many residency kinds there are, taken from the last arm of [`Self::index`].
    ///
    /// Written this way so the length of [`Self::ALL`] is not a literal somebody can leave behind:
    /// it is `index(Corrupt) + 1`, and `Corrupt` is the last arm of the index match.
    pub const COUNT: usize = Self::Corrupt.index() + 1;

    /// Every residency kind, in one place.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Reserved,
        Self::Loading,
        Self::Clean,
        Self::Dirty,
        Self::WritingBack,
        Self::Evicting,
        Self::Evicted,
        Self::Stale,
        Self::Failed,
        Self::Cancelled,
        Self::Corrupt,
    ];

    /// The position of this kind in [`Self::ALL`].
    ///
    /// The match has no wildcard arm on purpose, and [`Self::COUNT`] is read off its last arm, so
    /// a variant added to the enum has to be given an index and the array has to grow with it.
    #[must_use]
    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Reserved => 0,
            Self::Loading => 1,
            Self::Clean => 2,
            Self::Dirty => 3,
            Self::WritingBack => 4,
            Self::Evicting => 5,
            Self::Evicted => 6,
            Self::Stale => 7,
            Self::Failed => 8,
            Self::Cancelled => 9,
            Self::Corrupt => 10,
        }
    }

    /// The next kind in the enumeration order, cycling back to the first.
    ///
    /// **This is an enumeration order, not a transition.** It exists so that
    /// [`Self::ALL`] can be *checked* rather than trusted: walking this cycle from `Reserved`
    /// visits every variant the compiler knows about, and the completeness test compares that walk
    /// to `ALL`. A variant added to the enum has to be given an arm here — the match has no
    /// wildcard — and the natural way of giving it one puts it into the walk, at which point the
    /// walk no longer equals `ALL` and the test fails.
    #[must_use]
    // Compiled in every build so that adding a variant fails `cargo build`, not only `cargo test`.
    // Its only *reader* is the completeness test, which is the point of it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) const fn next_in_enumeration(self) -> Self {
        match self {
            Self::Reserved => Self::Loading,
            Self::Loading => Self::Clean,
            Self::Clean => Self::Dirty,
            Self::Dirty => Self::WritingBack,
            Self::WritingBack => Self::Evicting,
            Self::Evicting => Self::Evicted,
            Self::Evicted => Self::Stale,
            Self::Stale => Self::Failed,
            Self::Failed => Self::Cancelled,
            Self::Cancelled => Self::Corrupt,
            Self::Corrupt => Self::Reserved,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reserved => "Reserved",
            Self::Loading => "Loading",
            Self::Clean => "Clean",
            Self::Dirty => "Dirty",
            Self::WritingBack => "WritingBack",
            Self::Evicting => "Evicting",
            Self::Evicted => "Evicted",
            Self::Stale => "Stale",
            Self::Failed => "Failed",
            Self::Cancelled => "Cancelled",
            Self::Corrupt => "Corrupt",
        }
    }
}

impl fmt::Display for ResidencyKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A condition a legal transition still has to satisfy.
///
/// Guards live in the table beside the pair they apply to, so there is one place that says both
/// *which* transitions exist and *when* they are allowed. The alternative — a table of pairs plus
/// a hand-written validator with the conditions in it — is two lists again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TransitionGuard {
    /// The replica must be the authoritative writer of this generation, at the epoch the target
    /// residency names. A read-only replica never satisfies this.
    AuthoritativeWriter,
    /// The target content identity must be `Sealed`, with all three hashes present, in their
    /// domains and non-empty. `Clean` is never inferred from a file being there or a transport
    /// acknowledging a write.
    SealedIdentity,
    /// Cancelling an eviction returns to the previously verified state only for the *same* content
    /// generation, which the placement carries.
    SameContentGeneration,
    /// The last exact copy needs a backing rule that proves exactness or a deterministic recompute.
    ExactBackingOrRecompute,
    /// Nothing may still be reading or writing the bytes.
    NoActiveLease,
}

impl TransitionGuard {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AuthoritativeWriter => "the authoritative writer",
            Self::SealedIdentity => "a sealed content identity",
            Self::SameContentGeneration => "the same content generation",
            Self::ExactBackingOrRecompute => "exact backing or a deterministic recompute",
            Self::NoActiveLease => "no active lease",
        }
    }
}

impl fmt::Display for TransitionGuard {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One legal transition and everything that has to hold for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidencyTransition {
    pub from: ResidencyKind,
    pub to: ResidencyKind,
    pub guards: &'static [TransitionGuard],
}

/// **The** table of legal residency transitions.
///
/// Everything downstream is read out of this constant: the validator scans it, the completeness
/// test reads it, and the illegal-pair corpus is its complement over `ResidencyKind::ALL`. There
/// is no second list of transitions anywhere in the crate, which is the point — this tree has paid
/// five times for two places that were supposed to agree.
///
/// The shape follows chapter 16: a writable block goes `Reserved → Dirty → Clean`, a copy goes
/// `Reserved → Loading`/`WritingBack → Clean`, `Clean → Stale`, `Clean`/`Stale → Evicting →
/// Evicted`, a cancelled eviction returns to the previously verified state, and `Corrupt` is
/// terminal. `Evicted`, `Failed` and `Cancelled` are terminal for this content generation as well:
/// a later load is a new placement, not a return.
pub const RESIDENCY_TRANSITIONS: &[ResidencyTransition] = &[
    // Opening a writable generation.
    transition(
        ResidencyKind::Reserved,
        ResidencyKind::Dirty,
        &[TransitionGuard::AuthoritativeWriter],
    ),
    // Copying a sealed block in, or writing one back.
    transition(ResidencyKind::Reserved, ResidencyKind::Loading, &[]),
    transition(ResidencyKind::Reserved, ResidencyKind::WritingBack, &[]),
    transition(ResidencyKind::Reserved, ResidencyKind::Failed, &[]),
    transition(ResidencyKind::Reserved, ResidencyKind::Cancelled, &[]),
    transition(ResidencyKind::Reserved, ResidencyKind::Corrupt, &[]),
    transition(
        ResidencyKind::Loading,
        ResidencyKind::Clean,
        &[TransitionGuard::SealedIdentity],
    ),
    transition(ResidencyKind::Loading, ResidencyKind::Failed, &[]),
    transition(ResidencyKind::Loading, ResidencyKind::Cancelled, &[]),
    transition(ResidencyKind::Loading, ResidencyKind::Corrupt, &[]),
    transition(
        ResidencyKind::WritingBack,
        ResidencyKind::Clean,
        &[TransitionGuard::SealedIdentity],
    ),
    transition(ResidencyKind::WritingBack, ResidencyKind::Failed, &[]),
    transition(ResidencyKind::WritingBack, ResidencyKind::Cancelled, &[]),
    transition(ResidencyKind::WritingBack, ResidencyKind::Corrupt, &[]),
    // Sealing the writable generation.
    transition(
        ResidencyKind::Dirty,
        ResidencyKind::Clean,
        &[
            TransitionGuard::AuthoritativeWriter,
            TransitionGuard::SealedIdentity,
        ],
    ),
    transition(ResidencyKind::Dirty, ResidencyKind::Failed, &[]),
    transition(ResidencyKind::Dirty, ResidencyKind::Cancelled, &[]),
    transition(ResidencyKind::Dirty, ResidencyKind::Corrupt, &[]),
    // Ageing and eviction.
    transition(ResidencyKind::Clean, ResidencyKind::Stale, &[]),
    transition(
        ResidencyKind::Clean,
        ResidencyKind::Evicting,
        &[
            TransitionGuard::ExactBackingOrRecompute,
            TransitionGuard::NoActiveLease,
        ],
    ),
    transition(ResidencyKind::Clean, ResidencyKind::Corrupt, &[]),
    transition(
        ResidencyKind::Stale,
        ResidencyKind::Evicting,
        &[
            TransitionGuard::ExactBackingOrRecompute,
            TransitionGuard::NoActiveLease,
        ],
    ),
    transition(ResidencyKind::Stale, ResidencyKind::Corrupt, &[]),
    transition(
        ResidencyKind::Evicting,
        ResidencyKind::Evicted,
        &[TransitionGuard::NoActiveLease],
    ),
    // Cancelling an eviction returns to the state it left, for the same generation only.
    transition(
        ResidencyKind::Evicting,
        ResidencyKind::Clean,
        &[
            TransitionGuard::SameContentGeneration,
            TransitionGuard::SealedIdentity,
        ],
    ),
    transition(
        ResidencyKind::Evicting,
        ResidencyKind::Stale,
        &[TransitionGuard::SameContentGeneration],
    ),
    transition(ResidencyKind::Evicting, ResidencyKind::Failed, &[]),
    transition(ResidencyKind::Evicting, ResidencyKind::Corrupt, &[]),
];

const fn transition(
    from: ResidencyKind,
    to: ResidencyKind,
    guards: &'static [TransitionGuard],
) -> ResidencyTransition {
    ResidencyTransition { from, to, guards }
}

/// The table entry for a pair, or nothing if the pair is not in the table.
#[must_use]
pub fn lookup(from: ResidencyKind, to: ResidencyKind) -> Option<&'static ResidencyTransition> {
    RESIDENCY_TRANSITIONS
        .iter()
        .find(|entry| entry.from == from && entry.to == to)
}

/// Whether a state block content identity is a claim or a result.
///
/// `Preparing` may carry hashes already known from a sealed source; it does not thereby become a
/// result. `Sealed` is the only variant that can stand behind `Clean`, and building one is checked.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExpectedContentIdentity {
    Preparing {
        expected_content_hash: Option<ContentHash>,
        expected_checksum: Option<ContentHash>,
    },
    Sealed {
        content_hash: ContentHash,
        checksum: ContentHash,
        object_set_hash: ContentHash,
    },
}

/// Which part of a seal was missing or wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SealComponent {
    ContentHash,
    Checksum,
    ObjectSetHash,
}

impl SealComponent {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ContentHash => "content hash",
            Self::Checksum => "checksum",
            Self::ObjectSetHash => "object-set hash",
        }
    }

    /// The hash domain this component is taken in. Three components, three domains: a checksum
    /// handed in where the content hash belongs is a different claim, and comparing them would be
    /// the defect `ContentHash::try_equals` exists to stop.
    fn domain(self) -> MemoryResult<SchemaId> {
        let name = match self {
            Self::ContentHash => "state-block-content",
            Self::Checksum => "state-block-checksum",
            Self::ObjectSetHash => "state-block-object-set",
        };
        SchemaId::new(name, 1).map_err(MemoryRefusal::Core)
    }
}

impl fmt::Display for SealComponent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl ExpectedContentIdentity {
    /// A preparation that knows nothing yet.
    #[must_use]
    pub const fn preparing() -> Self {
        Self::Preparing {
            expected_content_hash: None,
            expected_checksum: None,
        }
    }

    /// Builds a seal, refusing an incomplete one.
    ///
    /// Three things are checked, and each is a way a `Clean` block has been produced without
    /// content behind it: a hash taken in the wrong domain, an all-zero digest that nobody
    /// computed, and — structurally, by the variant taking three values — a seal with a component
    /// missing.
    pub fn seal(
        content_hash: ContentHash,
        checksum: ContentHash,
        object_set_hash: ContentHash,
    ) -> MemoryResult<Self> {
        check_component(&content_hash, SealComponent::ContentHash)?;
        check_component(&checksum, SealComponent::Checksum)?;
        check_component(&object_set_hash, SealComponent::ObjectSetHash)?;
        Ok(Self::Sealed {
            content_hash,
            checksum,
            object_set_hash,
        })
    }

    #[must_use]
    pub const fn is_sealed(&self) -> bool {
        matches!(self, Self::Sealed { .. })
    }
}

fn check_component(hash: &ContentHash, component: SealComponent) -> MemoryResult<()> {
    if hash.domain() != &component.domain()? {
        return Err(MemoryRefusal::IncompleteSeal { component });
    }
    if hash.digest() == &[0_u8; 32] {
        // A digest of zeroes is what a buffer nobody wrote hashes to in a record, not what a
        // hasher produces. Treating it as a hash is how an unwritten block becomes `Clean`.
        return Err(MemoryRefusal::IncompleteSeal { component });
    }
    Ok(())
}

/// Where one replica of one state block sits, and in what condition.
///
/// It carries no address. Which tier and which space are a classification and an identity; what
/// the bytes mean is not here at all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateBlockPlacement {
    block: LogicalStateBlockId,
    replica: StateReplicaId,
    set_generation: ReplicaSetGeneration,
    content_generation: ContentGeneration,
    tier: StateTierKind,
    memory_space: MemorySpaceId,
    residency: StateBlockResidency,
    content_identity: ExpectedContentIdentity,
}

/// What the state machine needs to know that is not in the placement itself.
///
/// Two of the three facts are the caller's to state — who the authoritative writer is, and what
/// stands behind the bytes if they go away. The third is not: whether a lease still protects the
/// bytes is something the [`LeaseLedger`] knows and a caller does not, so the field is a
/// [`LeaseObservation`], which only the ledger can produce. There is no constructor that takes a
/// bare boolean, which is why a caller cannot claim a resource is free.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransitionContext {
    authoritative_writer: Option<(StateReplicaId, WriterEpoch)>,
    lease: LeaseObservation,
    backing: EvictionBacking,
}

impl TransitionContext {
    /// Builds the context around an observation the ledger made.
    #[must_use]
    pub const fn observed(
        authoritative_writer: Option<(StateReplicaId, WriterEpoch)>,
        lease: LeaseObservation,
        backing: EvictionBacking,
    ) -> Self {
        Self {
            authoritative_writer,
            lease,
            backing,
        }
    }

    /// The context for a placement with no writer and nothing standing behind it, over an
    /// observation the ledger made.
    #[must_use]
    pub const fn immutable(lease: LeaseObservation) -> Self {
        Self::observed(None, lease, EvictionBacking::not_the_last_copy())
    }

    #[must_use]
    pub const fn lease(&self) -> LeaseObservation {
        self.lease
    }

    #[must_use]
    pub const fn backing(&self) -> &EvictionBacking {
        &self.backing
    }
}

/// Whether the epoch a residency names, if it names one, is this writer's epoch.
///
/// The match is exhaustive with no wildcard: a residency that grows an epoch has to be given an
/// arm here, and the arm is where somebody has to decide whether the epoch is compared. The
/// wildcard this replaced is how `Dirty -> Clean` came to be sealed by a fenced-out writer.
const fn epoch_agrees(residency: StateBlockResidency, epoch: WriterEpoch) -> bool {
    match residency {
        StateBlockResidency::Dirty { writer_epoch } => writer_epoch.get() == epoch.get(),
        StateBlockResidency::Reserved
        | StateBlockResidency::Loading { .. }
        | StateBlockResidency::Clean
        | StateBlockResidency::WritingBack { .. }
        | StateBlockResidency::Evicting { .. }
        | StateBlockResidency::Evicted
        | StateBlockResidency::Stale
        | StateBlockResidency::Failed
        | StateBlockResidency::Cancelled
        | StateBlockResidency::Corrupt => true,
    }
}

impl StateBlockPlacement {
    /// A freshly admitted placement: capacity reserved, nothing in it, nothing claimed about it.
    ///
    /// The tier and the space are checked against each other by the caller that has the tier
    /// registry; this constructor takes both because a placement without either is not a placement.
    #[must_use]
    pub fn reserved(
        block: LogicalStateBlockId,
        replica: StateReplicaId,
        set_generation: ReplicaSetGeneration,
        content_generation: ContentGeneration,
        tier: StateTierKind,
        memory_space: MemorySpaceId,
    ) -> Self {
        Self {
            block,
            replica,
            set_generation,
            content_generation,
            tier,
            memory_space,
            residency: StateBlockResidency::Reserved,
            content_identity: ExpectedContentIdentity::preparing(),
        }
    }

    #[must_use]
    pub const fn block(&self) -> LogicalStateBlockId {
        self.block
    }

    #[must_use]
    pub const fn replica(&self) -> StateReplicaId {
        self.replica
    }

    #[must_use]
    pub const fn set_generation(&self) -> ReplicaSetGeneration {
        self.set_generation
    }

    #[must_use]
    pub const fn content_generation(&self) -> ContentGeneration {
        self.content_generation
    }

    #[must_use]
    pub const fn tier(&self) -> StateTierKind {
        self.tier
    }

    #[must_use]
    pub const fn memory_space(&self) -> MemorySpaceId {
        self.memory_space
    }

    #[must_use]
    pub const fn residency(&self) -> StateBlockResidency {
        self.residency
    }

    #[must_use]
    pub const fn content_identity(&self) -> &ExpectedContentIdentity {
        &self.content_identity
    }

    /// Moves this placement to another residency, or refuses.
    ///
    /// Three refusals in order: the pair is not in the table, a guard of the table entry is not
    /// satisfied, or the transition tried to change something only a publication may change.
    pub fn transition(
        &self,
        next: StateBlockResidency,
        identity: ExpectedContentIdentity,
        context: &TransitionContext,
    ) -> MemoryResult<Self> {
        let from = self.residency.kind();
        let to = next.kind();
        let entry =
            lookup(from, to).ok_or(MemoryRefusal::IllegalResidencyTransition { from, to })?;
        for guard in entry.guards {
            self.check_guard(*guard, next, &identity, context)
                .map_err(|guard| MemoryRefusal::TransitionGuardUnsatisfied { from, to, guard })?;
        }
        Ok(Self {
            block: self.block,
            replica: self.replica,
            set_generation: self.set_generation,
            content_generation: self.content_generation,
            tier: self.tier,
            memory_space: self.memory_space,
            residency: next,
            content_identity: identity,
        })
    }

    fn check_guard(
        &self,
        guard: TransitionGuard,
        next: StateBlockResidency,
        identity: &ExpectedContentIdentity,
        context: &TransitionContext,
    ) -> Result<(), TransitionGuard> {
        let satisfied = match guard {
            TransitionGuard::AuthoritativeWriter => match context.authoritative_writer {
                // The writer must be *this* replica, and every epoch in sight must be the epoch it
                // is fenced at — the one the placement is already at as well as the one the target
                // names. Checking only the target lets a writer that has been fenced out seal the
                // bytes it wrote under the epoch it no longer owns: `Dirty { epoch 0 } -> Clean`
                // names no epoch in its target, so a target-only check waves it through.
                Some((writer, epoch)) => {
                    writer == self.replica
                        && epoch_agrees(self.residency, epoch)
                        && epoch_agrees(next, epoch)
                }
                None => false,
            },
            TransitionGuard::SealedIdentity => identity.is_sealed(),
            TransitionGuard::SameContentGeneration => {
                // The placement carries the generation and a transition may not change it, so
                // this holds by construction; it is stated in the table because cancelling an
                // eviction is exactly where a caller would want to substitute another generation,
                // and the reader of the table should see the rule rather than infer it.
                true
            }
            TransitionGuard::ExactBackingOrRecompute => context.backing.admit().is_ok(),
            TransitionGuard::NoActiveLease => !context.lease.is_leased(),
        };
        if satisfied { Ok(()) } else { Err(guard) }
    }

    /// The eviction refusal in the shape a caller can act on, naming the block and the replica.
    ///
    /// [`Self::transition`] refuses an unbacked eviction as an unsatisfied guard, which says which
    /// rule was broken; this says which copy it was about.
    pub fn require_eviction_backing(&self, backing: &EvictionBacking) -> MemoryResult<()> {
        backing
            .admit()
            .map_err(|refusal| MemoryRefusal::LastExactCopyEviction {
                block: self.block,
                replica: self.replica,
                backing: refusal,
            })
    }

    /// The same placement in a newer replica-set generation, for publication.
    ///
    /// A generation is never advanced by a transition; it is advanced here, on the way into the
    /// compare-and-swap, and the swap compares the value the candidate was built from.
    ///
    /// It is `pub(crate)`, and that is the rule rather than a visibility habit. A public value
    /// transform that advanced a generation gave any caller a candidate placement to substitute for
    /// the published one, and `TF-P02-014`'s `lease_blocks_eviction_and_generation_change` could
    /// only prove its eviction half because this half was "a pure value transform that cannot
    /// refuse". It cannot refuse and it no longer has to: the only way to advance a generation is
    /// [`crate::MemoryManager::publish_placement`], which builds the [`TransitionContext`] from its
    /// own ledger, looks the pair up in [`RESIDENCY_TRANSITIONS`], and therefore refuses — without
    /// advancing anything — every transition chapter 16 guards with `NoActiveLease`.
    ///
    /// `crates/memory/src/lib.rs` carries the `compile_fail` doctest that pins the visibility.
    pub(crate) fn with_next_set_generation(&self) -> MemoryResult<Self> {
        Ok(Self {
            set_generation: self.set_generation.successor()?,
            ..self.clone()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backing::{ReplicaExactness, StateBackingRule};
    use crate::identity::BufferId;
    use crate::lease::LeaseLedger;
    use std::collections::BTreeSet;
    use tenta_tensor::AccessMode;

    fn block() -> LogicalStateBlockId {
        LogicalStateBlockId::new(1).expect("non-zero")
    }

    fn replica(raw: u64) -> StateReplicaId {
        StateReplicaId::new(raw).expect("non-zero")
    }

    fn space() -> MemorySpaceId {
        MemorySpaceId::new(1).expect("non-zero")
    }

    fn transfer() -> TransferId {
        TransferId::new(1).expect("non-zero")
    }

    fn buffer() -> BufferId {
        BufferId::new(1).expect("non-zero")
    }

    /// A ledger holding one buffer, so an observation can be made of something real.
    fn ledger() -> LeaseLedger {
        let mut ledger = LeaseLedger::new();
        ledger
            .record_buffer(buffer(), space(), 4096, None)
            .expect("a fresh buffer");
        ledger
    }

    /// The same ledger with a lease on the buffer, so `NoActiveLease` has something to refuse.
    fn leased_ledger() -> LeaseLedger {
        let mut ledger = ledger();
        ledger
            .take_lease(buffer(), AccessMode::ReadOnly, &[])
            .expect("a lease");
        ledger
    }

    fn unleased() -> LeaseObservation {
        ledger().observe(buffer()).expect("a recorded buffer")
    }

    fn leased() -> LeaseObservation {
        leased_ledger()
            .observe(buffer())
            .expect("a recorded buffer")
    }

    fn hash(component: SealComponent, byte: u8) -> ContentHash {
        ContentHash::new(
            component.domain().expect("a canonical domain"),
            [byte.max(1); 32],
        )
    }

    fn sealed() -> ExpectedContentIdentity {
        ExpectedContentIdentity::seal(
            hash(SealComponent::ContentHash, 1),
            hash(SealComponent::Checksum, 2),
            hash(SealComponent::ObjectSetHash, 3),
        )
        .expect("a complete seal")
    }

    fn placement() -> StateBlockPlacement {
        StateBlockPlacement::reserved(
            block(),
            replica(1),
            ReplicaSetGeneration::initial(),
            ContentGeneration::initial(),
            StateTierKind::DeviceLocal,
            space(),
        )
    }

    fn writer_context() -> TransitionContext {
        TransitionContext::observed(
            Some((replica(1), WriterEpoch::initial())),
            unleased(),
            EvictionBacking::not_the_last_copy(),
        )
    }

    /// A context in which every guard is satisfiable, so a refusal in the corpus below is always
    /// about the table and never about a condition the test forgot to arrange.
    fn permissive_context() -> TransitionContext {
        TransitionContext::observed(
            Some((replica(1), WriterEpoch::initial())),
            unleased(),
            EvictionBacking::last_exact_copy(Some(StateBackingRule::Replica {
                replica: replica(2),
                content_generation: ContentGeneration::initial(),
                exactness: ReplicaExactness::Exact,
                verified: true,
            })),
        )
    }

    /// A placement already in a given residency, built only through legal transitions so the
    /// fixtures cannot smuggle in a state the machine would not produce.
    fn placed(kind: ResidencyKind) -> StateBlockPlacement {
        let start = placement();
        let writer = writer_context();
        let immutable = TransitionContext::immutable(unleased());
        let step = |from: &StateBlockPlacement, next, identity, context: &TransitionContext| {
            from.transition(next, identity, context)
                .expect("a legal transition in a fixture")
        };
        match kind {
            ResidencyKind::Reserved => start,
            ResidencyKind::Loading => step(
                &start,
                StateBlockResidency::Loading {
                    transfer: transfer(),
                },
                ExpectedContentIdentity::preparing(),
                &immutable,
            ),
            ResidencyKind::WritingBack => step(
                &start,
                StateBlockResidency::WritingBack {
                    transfer: transfer(),
                },
                ExpectedContentIdentity::preparing(),
                &immutable,
            ),
            ResidencyKind::Dirty => step(
                &start,
                StateBlockResidency::Dirty {
                    writer_epoch: WriterEpoch::initial(),
                },
                ExpectedContentIdentity::preparing(),
                &writer,
            ),
            ResidencyKind::Clean => step(
                &placed(ResidencyKind::Loading),
                StateBlockResidency::Clean,
                sealed(),
                &immutable,
            ),
            ResidencyKind::Stale => step(
                &placed(ResidencyKind::Clean),
                StateBlockResidency::Stale,
                sealed(),
                &immutable,
            ),
            ResidencyKind::Evicting => step(
                &placed(ResidencyKind::Stale),
                StateBlockResidency::Evicting {
                    transfer: transfer(),
                },
                sealed(),
                &immutable,
            ),
            ResidencyKind::Evicted => step(
                &placed(ResidencyKind::Evicting),
                StateBlockResidency::Evicted,
                sealed(),
                &immutable,
            ),
            ResidencyKind::Failed => step(
                &start,
                StateBlockResidency::Failed,
                ExpectedContentIdentity::preparing(),
                &immutable,
            ),
            ResidencyKind::Cancelled => step(
                &start,
                StateBlockResidency::Cancelled,
                ExpectedContentIdentity::preparing(),
                &immutable,
            ),
            ResidencyKind::Corrupt => step(
                &start,
                StateBlockResidency::Corrupt,
                ExpectedContentIdentity::preparing(),
                &immutable,
            ),
        }
    }

    #[test]
    fn residency_transition_table_is_single_source() {
        // `ResidencyKind::ALL` is ordered by `index`, whose last arm is where `COUNT` comes from,
        // so the array cannot be a stale literal.
        let mut kinds = BTreeSet::new();
        for (position, kind) in ResidencyKind::ALL.into_iter().enumerate() {
            assert_eq!(kind.index(), position, "{kind} is out of place in ALL");
            assert!(kinds.insert(kind), "{kind} appears twice in ALL");
        }
        assert_eq!(kinds.len(), ResidencyKind::COUNT);

        // Walking the enumeration cycle has to visit exactly `ALL`, and the successor function has
        // to be injective over it — otherwise a variant can be given an arm that points at an
        // existing letter's successor and stay outside the walk.
        let mut walked = Vec::new();
        let mut successors = BTreeSet::new();
        let mut current = ResidencyKind::Reserved;
        loop {
            walked.push(current);
            assert!(
                walked.len() <= 64,
                "the enumeration cycle does not return to its start"
            );
            let next = current.next_in_enumeration();
            assert!(
                successors.insert(next),
                "{next} is the successor of two kinds, so the cycle is not a permutation"
            );
            current = next;
            if current == ResidencyKind::Reserved {
                break;
            }
        }
        assert_eq!(
            walked.as_slice(),
            ResidencyKind::ALL.as_slice(),
            "ALL and the enumeration cycle disagree about which residencies exist"
        );

        // `kind` has to be injective over the *residency values*, not merely total. A residency
        // whose `kind()` returned `Clean` would inherit every rule `Clean` has, and a corpus
        // written over the alphabet would never notice.
        assert_eq!(StateBlockResidency::ALL.len(), ResidencyKind::COUNT);
        let mut erased = BTreeSet::new();
        for residency in StateBlockResidency::ALL {
            assert!(
                erased.insert(residency.kind()),
                "two residencies erase to {}",
                residency.kind()
            );
            assert_eq!(
                residency.canonical(),
                Some(residency),
                "{residency:?} does not canonicalise to itself"
            );
        }
        assert_eq!(erased, kinds);

        // Every kind appears in the table, no pair appears twice, and `lookup` is the table.
        for entry in RESIDENCY_TRANSITIONS {
            assert!(kinds.contains(&entry.from));
            assert!(kinds.contains(&entry.to));
        }
        for kind in ResidencyKind::ALL {
            let mentioned = RESIDENCY_TRANSITIONS
                .iter()
                .any(|entry| entry.from == kind || entry.to == kind);
            assert!(mentioned, "{kind} has no entry in the transition table");
        }
        for from in ResidencyKind::ALL {
            for to in ResidencyKind::ALL {
                let rows = RESIDENCY_TRANSITIONS
                    .iter()
                    .filter(|entry| entry.from == from && entry.to == to)
                    .count();
                assert!(rows <= 1, "{from} to {to} appears {rows} times");
                assert_eq!(rows == 1, lookup(from, to).is_some());
            }
        }
    }

    /// The variant names declared in this file, read out of the source.
    ///
    /// The crate already reads its own `Cargo.toml` to hold a boundary it cannot express in the
    /// type system; this is the same move for the same reason. Rust has no stable way to enumerate
    /// an enum's variants, so every in-language check — an exhaustive match, a walk of the
    /// enumeration cycle, an injectivity assertion — can only see variants something already
    /// reaches. A variant added to `ResidencyKind` with an index of its own and a natural
    /// `Quarantined => Reserved` successor is reached by nothing and is invisible to all of them.
    /// Reading the declaration is the only check that sees it.
    fn declared_variants(enum_name: &str) -> Vec<String> {
        let source =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/residency.rs"))
                .expect("the crate can read its own source");
        let header = format!("pub enum {enum_name} {{");
        let start = source
            .find(&header)
            .map(|at| at + header.len())
            .unwrap_or_else(|| panic!("{enum_name} is declared in this file"));
        let body = source
            .get(start..)
            .and_then(|rest| rest.find("\n}").map(|end| &rest[..end]))
            .expect("the declaration is closed");
        body.lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with("///") && !line.starts_with('#'))
            .filter_map(|line| {
                let name: String = line
                    .chars()
                    .take_while(|character| character.is_ascii_alphanumeric())
                    .collect();
                let rest = line.get(name.len()..).unwrap_or("").trim_start();
                let is_variant = !name.is_empty()
                    && name.starts_with(|first: char| first.is_ascii_uppercase())
                    && (rest.starts_with(',') || rest.starts_with('{') || rest.is_empty());
                is_variant.then_some(name)
            })
            .collect()
    }

    #[test]
    fn every_declared_variant_is_in_all() {
        // Both enums, read from the declaration rather than from anything that walks them. A
        // variant added to either and left out of `ALL` fails here, whatever arms it was given.
        let listed: Vec<String> = ResidencyKind::ALL
            .into_iter()
            .map(|kind| kind.as_str().to_owned())
            .collect();
        assert_eq!(
            declared_variants("ResidencyKind"),
            listed,
            "a ResidencyKind variant is declared and not in ALL, or in another order"
        );
        assert_eq!(
            declared_variants("StateBlockResidency"),
            listed,
            "a StateBlockResidency variant is declared and not in ALL, or in another order"
        );
        // And the sanity check that the parser is reading something: eleven names, not zero.
        assert_eq!(listed.len(), ResidencyKind::COUNT);
        assert!(listed.contains(&"Corrupt".to_owned()));
    }

    #[test]
    fn illegal_residency_transitions_rejected() {
        // Every pair of *residency values*, not of letters. Every pair outside the table is a
        // refusal naming both ends; the count of accepted pairs equals the size of the table.
        let context = permissive_context();
        let mut accepted = 0_usize;
        let mut refused = 0_usize;
        for from in StateBlockResidency::ALL {
            for to in StateBlockResidency::ALL {
                let start = placed(from.kind());
                let result = start.transition(to, sealed(), &context);
                match lookup(from.kind(), to.kind()) {
                    Some(_) => {
                        let moved = result.unwrap_or_else(|refusal| {
                            panic!("{from:?} to {to:?} is in the table and refused: {refusal}")
                        });
                        assert_eq!(moved.residency(), to);
                        accepted += 1;
                    }
                    None => {
                        assert_eq!(
                            result,
                            Err(MemoryRefusal::IllegalResidencyTransition {
                                from: from.kind(),
                                to: to.kind()
                            }),
                            "{from:?} to {to:?} is not in the table"
                        );
                        refused += 1;
                    }
                }
            }
        }
        assert_eq!(accepted, RESIDENCY_TRANSITIONS.len());
        assert_eq!(
            accepted + refused,
            ResidencyKind::COUNT * ResidencyKind::COUNT
        );
    }

    #[test]
    fn clean_requires_sealed_identity() {
        let loading = placed(ResidencyKind::Loading);
        let context = TransitionContext::immutable(unleased());

        // A preparation, even one that already knows the hashes from a sealed source, is not a
        // result.
        let optimistic = ExpectedContentIdentity::Preparing {
            expected_content_hash: Some(hash(SealComponent::ContentHash, 1)),
            expected_checksum: Some(hash(SealComponent::Checksum, 2)),
        };
        assert_eq!(
            loading.transition(StateBlockResidency::Clean, optimistic, &context),
            Err(MemoryRefusal::TransitionGuardUnsatisfied {
                from: ResidencyKind::Loading,
                to: ResidencyKind::Clean,
                guard: TransitionGuard::SealedIdentity,
            })
        );

        // A seal cannot even be built out of incomplete hashes: a component in the wrong domain
        // and a digest nobody computed are both refused before a placement sees them.
        assert_eq!(
            ExpectedContentIdentity::seal(
                hash(SealComponent::Checksum, 1),
                hash(SealComponent::Checksum, 2),
                hash(SealComponent::ObjectSetHash, 3),
            ),
            Err(MemoryRefusal::IncompleteSeal {
                component: SealComponent::ContentHash
            })
        );
        let empty = ContentHash::new(
            SealComponent::Checksum.domain().expect("canonical"),
            [0_u8; 32],
        );
        assert_eq!(
            ExpectedContentIdentity::seal(
                hash(SealComponent::ContentHash, 1),
                empty,
                hash(SealComponent::ObjectSetHash, 3),
            ),
            Err(MemoryRefusal::IncompleteSeal {
                component: SealComponent::Checksum
            })
        );

        let clean = loading
            .transition(StateBlockResidency::Clean, sealed(), &context)
            .expect("a sealed identity");
        assert!(clean.content_identity().is_sealed());
    }

    #[test]
    fn read_only_replica_never_dirty() {
        let reserved = placement();
        let epoch = WriterEpoch::initial();
        let dirty = StateBlockResidency::Dirty {
            writer_epoch: epoch,
        };

        // No writer at all: a sealed immutable set.
        assert_eq!(
            reserved.transition(
                dirty,
                ExpectedContentIdentity::preparing(),
                &TransitionContext::immutable(unleased())
            ),
            Err(MemoryRefusal::TransitionGuardUnsatisfied {
                from: ResidencyKind::Reserved,
                to: ResidencyKind::Dirty,
                guard: TransitionGuard::AuthoritativeWriter,
            })
        );

        // A writer exists, and it is another replica. This is the read-only replica case: the
        // bytes are there, somebody is writing, and it is not this copy.
        let elsewhere = TransitionContext::observed(
            Some((replica(2), epoch)),
            unleased(),
            EvictionBacking::not_the_last_copy(),
        );
        assert!(matches!(
            reserved.transition(dirty, ExpectedContentIdentity::preparing(), &elsewhere),
            Err(MemoryRefusal::TransitionGuardUnsatisfied {
                guard: TransitionGuard::AuthoritativeWriter,
                ..
            })
        ));

        // The right replica at the wrong epoch is a fenced-out writer, and it is refused too.
        let fenced = TransitionContext::observed(
            Some((replica(1), epoch.successor().expect("a successor"))),
            unleased(),
            EvictionBacking::not_the_last_copy(),
        );
        assert!(matches!(
            reserved.transition(dirty, ExpectedContentIdentity::preparing(), &fenced),
            Err(MemoryRefusal::TransitionGuardUnsatisfied {
                guard: TransitionGuard::AuthoritativeWriter,
                ..
            })
        ));

        assert!(
            reserved
                .transition(
                    dirty,
                    ExpectedContentIdentity::preparing(),
                    &writer_context()
                )
                .is_ok()
        );
    }

    #[test]
    fn a_fenced_writer_cannot_seal_its_own_dirty_bytes() {
        // The second row of the same guard, which a target-only epoch check waves through:
        // `Dirty -> Clean` names no epoch in its *target*, so the epoch that has to be compared is
        // the one the placement is already at.
        let dirty = placed(ResidencyKind::Dirty);
        assert_eq!(
            dirty.residency(),
            StateBlockResidency::Dirty {
                writer_epoch: WriterEpoch::initial()
            }
        );

        let fenced = TransitionContext::observed(
            Some((
                replica(1),
                WriterEpoch::initial().successor().expect("next"),
            )),
            unleased(),
            EvictionBacking::not_the_last_copy(),
        );
        assert_eq!(
            dirty.transition(StateBlockResidency::Clean, sealed(), &fenced),
            Err(MemoryRefusal::TransitionGuardUnsatisfied {
                from: ResidencyKind::Dirty,
                to: ResidencyKind::Clean,
                guard: TransitionGuard::AuthoritativeWriter,
            }),
            "a writer fenced out at epoch 1 sealed bytes it wrote at epoch 0"
        );

        // The writer that still owns the generation seals them.
        assert!(
            dirty
                .transition(StateBlockResidency::Clean, sealed(), &writer_context())
                .is_ok()
        );
    }

    #[test]
    fn corrupt_is_terminal() {
        let corrupt = placed(ResidencyKind::Corrupt);
        let context = permissive_context();
        for to in StateBlockResidency::ALL {
            assert_eq!(
                corrupt.transition(to, sealed(), &context),
                Err(MemoryRefusal::IllegalResidencyTransition {
                    from: ResidencyKind::Corrupt,
                    to: to.kind()
                }),
                "Corrupt must not transition to {:?}",
                to
            );
        }
    }

    #[test]
    fn eviction_of_the_last_exact_copy_is_refused_without_backing() {
        let clean = placed(ResidencyKind::Clean);
        let evicting = StateBlockResidency::Evicting {
            transfer: transfer(),
        };
        let no_rule =
            TransitionContext::observed(None, unleased(), EvictionBacking::last_exact_copy(None));
        assert_eq!(
            clean.transition(evicting, sealed(), &no_rule),
            Err(MemoryRefusal::TransitionGuardUnsatisfied {
                from: ResidencyKind::Clean,
                to: ResidencyKind::Evicting,
                guard: TransitionGuard::ExactBackingOrRecompute,
            })
        );
        assert_eq!(
            clean.require_eviction_backing(no_rule.backing()),
            Err(MemoryRefusal::LastExactCopyEviction {
                block: block(),
                replica: replica(1),
                backing: crate::backing::BackingRefusal::NoRule,
            })
        );

        // A lease the *ledger* reports is a separate refusal, and a backing rule does not override
        // it: invariant 60 and invariant 61 are two rules, not one. The observation comes from a
        // ledger that really holds a lease — there is no way to write `lease_active: false`.
        let leased_context = TransitionContext::observed(
            Some((replica(1), WriterEpoch::initial())),
            leased(),
            EvictionBacking::last_exact_copy(Some(StateBackingRule::Recompute {
                descriptor: hash(SealComponent::ContentHash, 5),
                deterministic: true,
            })),
        );
        assert!(leased_context.lease().is_leased());
        assert_eq!(
            clean.transition(evicting, sealed(), &leased_context),
            Err(MemoryRefusal::TransitionGuardUnsatisfied {
                from: ResidencyKind::Clean,
                to: ResidencyKind::Evicting,
                guard: TransitionGuard::NoActiveLease,
            })
        );
    }

    #[test]
    fn an_observation_can_only_come_from_a_ledger_that_knows_the_buffer() {
        let ledger = ledger();
        let ghost = BufferId::new(9).expect("non-zero");
        assert_eq!(
            ledger.observe(ghost),
            Err(MemoryRefusal::Unknown {
                subject: crate::error::Subject::Buffer(ghost)
            }),
            "an unknown buffer must not answer 'nothing holds it'"
        );
        assert!(!ledger.observe(buffer()).expect("recorded").is_leased());
        assert!(leased().is_leased());
    }

    #[test]
    fn a_transition_changes_the_residency_and_nothing_else() {
        let reserved = placement();
        let loading = reserved
            .transition(
                StateBlockResidency::Loading {
                    transfer: transfer(),
                },
                ExpectedContentIdentity::preparing(),
                &TransitionContext::immutable(unleased()),
            )
            .expect("legal");
        assert_eq!(loading.block(), reserved.block());
        assert_eq!(loading.replica(), reserved.replica());
        assert_eq!(loading.tier(), reserved.tier());
        assert_eq!(loading.memory_space(), reserved.memory_space());
        assert_eq!(loading.content_generation(), reserved.content_generation());
        assert_eq!(loading.set_generation(), reserved.set_generation());

        // Advancing the generation is a publication, and it is a separate call.
        let next = loading.with_next_set_generation().expect("a successor");
        assert_eq!(next.set_generation().get(), 1);
        assert_eq!(next.content_generation(), loading.content_generation());
    }
}
