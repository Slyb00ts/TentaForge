// =============================================================================
// File: representation.rs
// Description: The physical side of one logical state, and the registry that maps layouts,
//              versions, encodings, lineage and locations onto it.
// Example: registry.lookup(&description)?
// =============================================================================

use crate::canonical::CanonicalWriter;
use crate::encoding::lineage::NumericalLineageRoot;
use crate::error::{StateRefusal, StateResult, VariantSubject};
use crate::identity::StateId;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tenta_core_types::{ContentHash, StateVersion};
use tenta_device::state::{StateEncodingPhase, StateLayoutClass};
use tenta_memory::{
    LogicalStateBlockId, RepresentationGeneration, RepresentationId, ResidencyKind,
};

/// How one representation is laid out.
///
/// The class is `tenta-device`'s — blocked, contiguous or paged — and the block size is what makes
/// two representations of one class different. A registry that compared only the class would answer
/// a lookup for 16-block paging with a 256-block representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateLayout {
    class: StateLayoutClass,
    block_positions: u32,
}

impl StateLayout {
    /// A layout, refusing a block that holds no positions.
    pub fn new(class: StateLayoutClass, block_positions: u32) -> StateResult<Self> {
        if block_positions == 0 {
            return Err(StateRefusal::UnknownVariant {
                subject: VariantSubject::StateLayout,
            });
        }
        Ok(Self {
            class,
            block_positions,
        })
    }

    #[must_use]
    pub const fn class(self) -> StateLayoutClass {
        self.class
    }

    /// How many logical positions one block holds.
    #[must_use]
    pub const fn block_positions(self) -> u32 {
        self.block_positions
    }

    pub(crate) fn encode(self, writer: &mut CanonicalWriter) {
        writer.text(match self.class {
            StateLayoutClass::Blocked => "blocked",
            StateLayoutClass::Contiguous => "contiguous",
            StateLayoutClass::Paged => "paged",
            // `StateLayoutClass` is `#[non_exhaustive]` and belongs to another crate. A class this
            // build does not know is written as itself rather than folded into a known name: two
            // unknown classes must not encode as one, and neither may collide with a known one.
            other => return writer.text(&format!("unknown-layout-class({other:?})")),
        });
        writer.u32(self.block_positions);
    }
}

impl fmt::Display for StateLayout {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?}/{}", self.class, self.block_positions)
    }
}

/// Where one block of a representation lives.
///
/// The block identity and the residency come from `tenta-memory`: this crate does not keep a second
/// notion of where memory is, it keeps which logical state a memory block belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalBlockRef {
    block: LogicalStateBlockId,
    residency: ResidencyKind,
}

impl PhysicalBlockRef {
    #[must_use]
    pub const fn new(block: LogicalStateBlockId, residency: ResidencyKind) -> Self {
        Self { block, residency }
    }

    #[must_use]
    pub const fn block(self) -> LogicalStateBlockId {
        self.block
    }

    #[must_use]
    pub const fn residency(self) -> ResidencyKind {
        self.residency
    }
}

/// What identifies a representation, apart from its blocks.
///
/// Split out from [`StateRepresentation`] so a lookup has something to compare that does not include
/// the block list: two representations of one state at one version in one layout and one encoding
/// *are* the same representation, whichever addresses their blocks happen to have today. That is
/// also why relocation changes the generation and not this.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepresentationDescription {
    logical: StateId,
    version: StateVersion,
    layout: StateLayout,
    encoding_map: ContentHash,
    encoding_phase: StateEncodingPhase,
    numerical_lineage_root: NumericalLineageRoot,
}

impl RepresentationDescription {
    #[must_use]
    pub const fn new(
        logical: StateId,
        version: StateVersion,
        layout: StateLayout,
        encoding_map: ContentHash,
        encoding_phase: StateEncodingPhase,
        numerical_lineage_root: NumericalLineageRoot,
    ) -> Self {
        Self {
            logical,
            version,
            layout,
            encoding_map,
            encoding_phase,
            numerical_lineage_root,
        }
    }

    #[must_use]
    pub const fn logical(&self) -> StateId {
        self.logical
    }

    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    #[must_use]
    pub const fn layout(&self) -> StateLayout {
        self.layout
    }

    #[must_use]
    pub const fn encoding_map(&self) -> &ContentHash {
        &self.encoding_map
    }

    #[must_use]
    pub const fn encoding_phase(&self) -> StateEncodingPhase {
        self.encoding_phase
    }

    #[must_use]
    pub const fn numerical_lineage_root(&self) -> &NumericalLineageRoot {
        &self.numerical_lineage_root
    }

    /// The same description for a child of a fork.
    ///
    /// Everything but the logical identity and the version is carried over: a fork's child is the
    /// same bytes in the same layout under the same encoding, which is what makes copy-on-write
    /// possible at all.
    #[must_use]
    pub fn clone_for_fork(&self, child: &crate::handle::LogicalStateHandle) -> Self {
        Self {
            logical: child.id(),
            version: child.version(),
            layout: self.layout,
            encoding_map: self.encoding_map.clone(),
            encoding_phase: self.encoding_phase,
            numerical_lineage_root: self.numerical_lineage_root.clone(),
        }
    }

    /// The canonical digest of this description.
    ///
    /// A bucket, never a proof: [`RepresentationRegistry::lookup`] compares the whole description
    /// after the hit, and a digest holding another description is a finding rather than a
    /// substitution. This is the same rule the kernel registry follows, for the same reason.
    pub fn digest(&self) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("representation-description");
        writer.u64(self.logical.get());
        writer.u64(self.version.get());
        self.layout.encode(&mut writer);
        writer.digest(&self.encoding_map);
        writer.text(match self.encoding_phase {
            StateEncodingPhase::AtRest => "at-rest",
            StateEncodingPhase::InFlight => "in-flight",
            StateEncodingPhase::InUse => "in-use",
            other => return Err(unknown_phase(other)),
        });
        writer.digest(self.numerical_lineage_root.hash());
        writer.hash(crate::canonical::schema("state-representation", 1)?)
    }
}

fn unknown_phase(_phase: StateEncodingPhase) -> StateRefusal {
    StateRefusal::UnknownVariant {
        subject: VariantSubject::StateLayout,
    }
}

/// One physical representation of one logical state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateRepresentation {
    id: RepresentationId,
    description: RepresentationDescription,
    generation: RepresentationGeneration,
    blocks: Vec<PhysicalBlockRef>,
}

impl StateRepresentation {
    /// Builds a representation, refusing one with no blocks for a non-empty state.
    pub(crate) fn new(
        id: RepresentationId,
        description: RepresentationDescription,
        generation: RepresentationGeneration,
        blocks: Vec<PhysicalBlockRef>,
    ) -> Self {
        Self {
            id,
            description,
            generation,
            blocks,
        }
    }

    #[must_use]
    pub const fn id(&self) -> RepresentationId {
        self.id
    }

    #[must_use]
    pub const fn description(&self) -> &RepresentationDescription {
        &self.description
    }

    /// Which incarnation of the physical placement this is.
    ///
    /// Chapter 17: physical location is not semantics. An exact relocation moves the blocks and
    /// advances this; it does not touch the version or the lineage, and nothing that reads the
    /// state's meaning reads this number.
    #[must_use]
    pub const fn generation(&self) -> RepresentationGeneration {
        self.generation
    }

    #[must_use]
    pub fn blocks(&self) -> &[PhysicalBlockRef] {
        &self.blocks
    }

    /// The same representation after an exact relocation.
    pub(crate) fn relocated(
        &self,
        generation: RepresentationGeneration,
        blocks: Vec<PhysicalBlockRef>,
    ) -> Self {
        Self {
            id: self.id,
            description: self.description.clone(),
            generation,
            blocks,
        }
    }
}

/// A claim on one description's slot, held while the physical half of an operation runs.
///
/// The registry decides whether a description may come into existence, or stop existing, *before*
/// the backend allocates or frees anything for it, and the decision is this value. While a claim
/// stands the description is invisible to [`RepresentationRegistry::representations_of`] and
/// refused by [`RepresentationRegistry::register`], [`RepresentationRegistry::lookup`],
/// [`RepresentationRegistry::relocate`] and [`RepresentationRegistry::remove`] — which is exactly
/// what the description was while the release that removed it held the runtime lock.
///
/// It carries no representation and it is not `Clone`: what it is, is the right to finish one
/// operation on one key. Exactly one of [`RepresentationRegistry::fulfil_registration`],
/// [`RepresentationRegistry::fulfil_release`] and [`RepresentationRegistry::abandon`] consumes it,
/// and all three are infallible — the last of them is what gives the slot back on every refusal the
/// physical half can produce, and a fallible give-back would have to choose between hiding its own
/// refusal and reporting it in place of the one that stopped the operation.
#[derive(Debug)]
#[must_use = "a claim that is neither fulfilled nor abandoned holds its description for ever"]
pub struct RegistryClaim {
    key: Vec<u8>,
}

/// Every representation of one logical state.
///
/// The map chapter 17 asks for — layouts, versions, encodings, lineage and locations — with one
/// rule: a lookup compares the whole canonical description, not the digest it was filed under.
#[derive(Clone, Debug, Default)]
pub struct RepresentationRegistry {
    entries: BTreeMap<Vec<u8>, StateRepresentation>,
    /// The descriptions an operation is in flight against.
    ///
    /// Never a representation, only a key: a claim taken for a registration names a slot nothing
    /// has filled yet, and a claim taken for a release names one whose entry is still here because
    /// the backend has not yet said it is gone.
    claims: BTreeSet<Vec<u8>>,
}

impl RepresentationRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a representation, refusing a second one under the same description.
    pub fn register(&mut self, representation: StateRepresentation) -> StateResult<()> {
        let key = Self::key(representation.description())?;
        self.unclaimed(&key, representation.description().logical())?;
        if let Some(existing) = self.entries.get(&key) {
            if existing.description() == representation.description() {
                return Err(StateRefusal::DuplicateRepresentation {
                    id: representation.description().logical(),
                });
            }
            return Err(StateRefusal::RepresentationDigestCollision {
                id: representation.description().logical(),
            });
        }
        self.entries.insert(key, representation);
        Ok(())
    }

    /// The representation matching a description exactly, or a refusal.
    ///
    /// After the digest hit the whole description is compared. A digest that holds a different
    /// description is [`StateRefusal::RepresentationDigestCollision`] — a finding, because it means
    /// two descriptions collided and the answer to "which one is this" is not "either".
    pub fn lookup(
        &self,
        description: &RepresentationDescription,
    ) -> StateResult<&StateRepresentation> {
        let key = Self::key(description)?;
        self.unclaimed(&key, description.logical())?;
        let entry = self
            .entries
            .get(&key)
            .ok_or(StateRefusal::UnknownRepresentation {
                id: description.logical(),
            })?;
        if entry.description() != description {
            return Err(StateRefusal::RepresentationDigestCollision {
                id: description.logical(),
            });
        }
        Ok(entry)
    }

    /// Replaces a representation with its relocated form. The description must be identical: an
    /// exact relocation is exact, and a description that moved is a different representation.
    pub fn relocate(
        &mut self,
        description: &RepresentationDescription,
        generation: RepresentationGeneration,
        blocks: Vec<PhysicalBlockRef>,
    ) -> StateResult<()> {
        let key = Self::key(description)?;
        self.unclaimed(&key, description.logical())?;
        let entry = self
            .entries
            .get(&key)
            .ok_or(StateRefusal::UnknownRepresentation {
                id: description.logical(),
            })?;
        if entry.description() != description {
            return Err(StateRefusal::RepresentationDigestCollision {
                id: description.logical(),
            });
        }
        let relocated = entry.relocated(generation, blocks);
        self.entries.insert(key, relocated);
        Ok(())
    }

    /// Forgets a representation.
    pub fn remove(&mut self, description: &RepresentationDescription) -> StateResult<()> {
        let key = Self::key(description)?;
        self.unclaimed(&key, description.logical())?;
        self.entries
            .remove(&key)
            .map(|_| ())
            .ok_or(StateRefusal::UnknownRepresentation {
                id: description.logical(),
            })
    }

    /// Every representation registered for one logical state, in canonical order.
    ///
    /// A description with a claim in flight is not one of them. That is what makes a release safe
    /// to decide before the backend has run: the moment the claim is taken the representation stops
    /// being resolvable, relocatable and releasable — the state it was in the instant after the old
    /// code removed it — while the entry itself stays, so an abandoned claim gives it back whole.
    #[must_use]
    pub fn representations_of(&self, logical: StateId) -> Vec<&StateRepresentation> {
        self.entries
            .iter()
            .filter(|(key, entry)| {
                entry.description().logical() == logical && !self.claims.contains(*key)
            })
            .map(|(_, entry)| entry)
            .collect()
    }

    /// Decides a registration before anything is materialised for it.
    ///
    /// Every refusal a registration can produce is produced here — the description is what the
    /// registry files under and what it refuses on, and it is known from the spec and the logical
    /// handle before a backend is asked for a single block. So the backend allocates *after* the
    /// decision instead of before it, and there is no window in which an allocation exists that a
    /// refusal will strand.
    pub fn claim_registration(
        &mut self,
        description: &RepresentationDescription,
    ) -> StateResult<RegistryClaim> {
        let key = Self::key(description)?;
        let logical = description.logical();
        self.unclaimed(&key, logical)?;
        if let Some(existing) = self.entries.get(&key) {
            if existing.description() == description {
                return Err(StateRefusal::DuplicateRepresentation { id: logical });
            }
            return Err(StateRefusal::RepresentationDigestCollision { id: logical });
        }
        self.claims.insert(key.clone());
        Ok(RegistryClaim { key })
    }

    /// Files what the backend materialised into the slot the claim holds.
    ///
    /// It cannot fail: the key was decided when the claim was taken, and the caller has compared
    /// the description the backend answered with against the one it claimed. A fallible finish
    /// would put the leak back — the allocation would exist and the registration that names it
    /// would not.
    pub fn fulfil_registration(
        &mut self,
        claim: RegistryClaim,
        representation: StateRepresentation,
    ) {
        self.claims.remove(&claim.key);
        self.entries.insert(claim.key, representation);
    }

    /// Decides a release before the backend frees anything.
    ///
    /// The entry stays where it is. What the claim removes is the description's *visibility*, which
    /// is the half of a release that can be taken back; the entry is removed by
    /// [`Self::fulfil_release`], after the backend has said the physical representation is gone.
    pub fn claim_release(
        &mut self,
        description: &RepresentationDescription,
    ) -> StateResult<RegistryClaim> {
        let key = Self::key(description)?;
        let logical = description.logical();
        self.unclaimed(&key, logical)?;
        let entry = self
            .entries
            .get(&key)
            .ok_or(StateRefusal::UnknownRepresentation { id: logical })?;
        if entry.description() != description {
            return Err(StateRefusal::RepresentationDigestCollision { id: logical });
        }
        self.claims.insert(key.clone());
        Ok(RegistryClaim { key })
    }

    /// Forgets a representation the backend has confirmed it freed. It cannot fail.
    pub fn fulfil_release(&mut self, claim: RegistryClaim) {
        self.claims.remove(&claim.key);
        self.entries.remove(&claim.key);
    }

    /// Gives a claimed description back, unchanged.
    ///
    /// The one operation on this type that runs on the error path, and the signature is what says
    /// it cannot add a refusal of its own: it removes a key from a set held in this process. There
    /// is no second party to refuse, nothing to allocate and nothing in flight.
    pub fn abandon(&mut self, claim: RegistryClaim) {
        self.claims.remove(&claim.key);
    }

    /// How many descriptions have an operation in flight against them.
    #[must_use]
    pub fn claims_in_flight(&self) -> usize {
        self.claims.len()
    }

    fn unclaimed(&self, key: &[u8], logical: StateId) -> StateResult<()> {
        if self.claims.contains(key) {
            return Err(StateRefusal::RepresentationClaimInFlight { id: logical });
        }
        Ok(())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn key(description: &RepresentationDescription) -> StateResult<Vec<u8>> {
        Ok(description.digest()?.digest().to_vec())
    }
}
