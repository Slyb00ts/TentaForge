// =============================================================================
// File: versions.rs
// Description: The two sets a handoff is verified against, and the one function that writes them.
// Example: let set = StateVersionSet::seal(entries)?; set.check_hash()?;
// =============================================================================

//! Chapter 29 asks for two independent sets and is exact about both.
//!
//! [`StateVersionSet`] has **exactly one entry per imported `StateId`**, is canonically sorted by
//! that identity, and binds the version, the writer epoch, the content hash, the lineage root, the
//! error contract and the encoding-map root. A missing entry, a duplicate entry or a mismatch in
//! any field refuses the whole verify, the whole import and the compare-and-swap — not the entry.
//!
//! [`StateRepresentationActivationSet`] is the target's own, built after exact materialization, and
//! is verified independently: placement, state kind, top-level representation generation,
//! block-replica-set root and manifest hash, one entry per imported state.
//!
//! ## One canonical function, and a test that fails when the two ends drift
//!
//! [`StateVersionSet::write_canonical`] is the only place a version set becomes bytes. The sender
//! seals with it and the receiver re-derives with it, so there is no pair of implementations to
//! keep in step. `canonical_state_version_set_serialization_matches_single_source_function` writes
//! a *second*, deliberately divergent encoder and shows that a hash taken with it is refused — the
//! test this tree has been punished five times for not having.

use crate::canonical::domain;
use crate::error::{
    ActivationField, HandoffError, HandoffErrorKind, HandoffResult, VersionSetField,
};
use tenta_core_types::{ContentHash, MemorySpaceId, StateVersion, WriterEpoch};
use tenta_memory::RepresentationGeneration;
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_state::identity::StateTypeId;
use tenta_state::{NumericalLineageRoot, StateErrorContractId, StateId, StateKind};

/// The largest set this build will read from an untrusted peer.
///
/// A bound before an allocation, not after: the decoder compares the declared count against this
/// before it reserves anything, so a hostile `u64::MAX` costs one comparison.
///
/// It shares a value with [`crate::outbox::MAX_PENDING_OUTBOX_RECORDS`] and
/// [`crate::body::MAX_BODY_REFERENCES`] today and is **not** the same limit: one bounds how many
/// states a request holds, one how many committed outbox records can be unacknowledged, one how
/// many manifests and recovery records a body names. Three quantities that happen to agree are
/// three constants; folding them into one would tie a change in any of them to the other two.
pub const MAX_STATE_SET_ENTRIES: u64 = 4_096;

/// One state, as the source committed it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateVersionSetEntry {
    state: StateId,
    version: StateVersion,
    writer_epoch: WriterEpoch,
    state_hash: ContentHash,
    numerical_lineage_root: NumericalLineageRoot,
    error_contract: StateErrorContractId,
    encoding_map_root: ContentHash,
}

impl StateVersionSetEntry {
    #[must_use]
    pub const fn new(
        state: StateId,
        version: StateVersion,
        writer_epoch: WriterEpoch,
        state_hash: ContentHash,
        numerical_lineage_root: NumericalLineageRoot,
        error_contract: StateErrorContractId,
        encoding_map_root: ContentHash,
    ) -> Self {
        Self {
            state,
            version,
            writer_epoch,
            state_hash,
            numerical_lineage_root,
            error_contract,
            encoding_map_root,
        }
    }

    #[must_use]
    pub const fn state(&self) -> StateId {
        self.state
    }

    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    #[must_use]
    pub const fn writer_epoch(&self) -> WriterEpoch {
        self.writer_epoch
    }

    #[must_use]
    pub const fn state_hash(&self) -> &ContentHash {
        &self.state_hash
    }

    #[must_use]
    pub const fn numerical_lineage_root(&self) -> &NumericalLineageRoot {
        &self.numerical_lineage_root
    }

    #[must_use]
    pub const fn error_contract(&self) -> StateErrorContractId {
        self.error_contract
    }

    #[must_use]
    pub const fn encoding_map_root(&self) -> &ContentHash {
        &self.encoding_map_root
    }

    /// Which field of this entry differs from `other`, or nothing.
    ///
    /// It answers the *first* field in chapter 29's own order rather than a boolean, because a
    /// refusal that could only say "different" would be a refusal nobody can act on. The order is
    /// [`VersionSetField::ALL`], read off one list.
    #[must_use]
    pub fn first_difference(&self, other: &Self) -> Option<VersionSetField> {
        for field in VersionSetField::ALL {
            let same = match field {
                VersionSetField::Version => self.version == other.version,
                VersionSetField::WriterEpoch => self.writer_epoch == other.writer_epoch,
                VersionSetField::StateHash => self.state_hash == other.state_hash,
                VersionSetField::NumericalLineageRoot => {
                    self.numerical_lineage_root == other.numerical_lineage_root
                }
                VersionSetField::ErrorContract => self.error_contract == other.error_contract,
                VersionSetField::EncodingMapRoot => {
                    self.encoding_map_root == other.encoding_map_root
                }
            };
            if !same {
                return Some(field);
            }
        }
        None
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.u64(self.state.get());
        writer.u64(self.version.get());
        writer.u64(self.writer_epoch.get());
        writer.digest(&self.state_hash);
        writer.digest(self.numerical_lineage_root.hash());
        writer.u64(self.error_contract.get());
        writer.digest(&self.encoding_map_root);
    }
}

/// The complete set of states a handoff carries.
///
/// Sealed: sorted by `StateId`, no identity twice, and the canonical hash is computed here and
/// nowhere else. There is no constructor that takes a hash somebody else calculated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateVersionSet {
    entries: Vec<StateVersionSetEntry>,
    canonical_hash: ContentHash,
}

impl StateVersionSet {
    /// Seals a set: sorts, refuses an empty one and a duplicated identity, and hashes.
    pub fn seal(mut entries: Vec<StateVersionSetEntry>) -> HandoffResult<Self> {
        if entries.is_empty() {
            return Err(HandoffError::new(HandoffErrorKind::EmptyStateVersionSet));
        }
        if entries.len() as u64 > MAX_STATE_SET_ENTRIES {
            return Err(HandoffError::new(
                HandoffErrorKind::StateVersionSetTooLarge {
                    count: entries.len() as u64,
                    limit: MAX_STATE_SET_ENTRIES,
                },
            ));
        }
        entries.sort_by_key(|entry| entry.state.get());
        for pair in entries.windows(2) {
            let [left, right] = pair else { continue };
            if left.state == right.state {
                return Err(HandoffError::new(
                    HandoffErrorKind::DuplicateStateInVersionSet { state: left.state },
                ));
            }
        }
        let canonical_hash = Self::hash_of(&entries)?;
        Ok(Self {
            entries,
            canonical_hash,
        })
    }

    /// The **one** canonical encoding. Sender and receiver both call it; there is no second one.
    pub fn write_canonical(entries: &[StateVersionSetEntry], writer: &mut CanonicalWriter) {
        writer.text("handoff-state-version-set");
        writer.list(entries.len());
        for entry in entries {
            entry.write_canonical(writer);
        }
    }

    fn hash_of(entries: &[StateVersionSetEntry]) -> HandoffResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        Self::write_canonical(entries, &mut writer);
        Ok(writer.hash(domain("handoff-state-version-set", 1)?)?)
    }

    /// Takes a set that arrived from a peer, with the hash it claims, and refuses a hash that is
    /// not the one this build computes over those entries.
    pub fn from_wire(
        entries: Vec<StateVersionSetEntry>,
        claimed: ContentHash,
    ) -> HandoffResult<Self> {
        let sealed = Self::seal(entries)?;
        if sealed.canonical_hash != claimed {
            return Err(HandoffError::new(
                HandoffErrorKind::StateVersionSetHashMismatch,
            ));
        }
        Ok(sealed)
    }

    #[must_use]
    pub fn entries(&self) -> &[StateVersionSetEntry] {
        &self.entries
    }

    #[must_use]
    pub const fn canonical_hash(&self) -> &ContentHash {
        &self.canonical_hash
    }

    /// Recomputes the hash from the entries and refuses a disagreement.
    pub fn check_hash(&self) -> HandoffResult<()> {
        if Self::hash_of(&self.entries)? != self.canonical_hash {
            return Err(HandoffError::new(
                HandoffErrorKind::StateVersionSetHashMismatch,
            ));
        }
        Ok(())
    }

    /// The entry for one state, or a refusal naming it.
    pub fn entry(&self, state: StateId) -> HandoffResult<&StateVersionSetEntry> {
        self.entries
            .iter()
            .find(|entry| entry.state == state)
            .ok_or_else(|| {
                HandoffError::new(HandoffErrorKind::StateVersionSetEntryMissing { state })
            })
    }

    /// Completeness: exactly one entry per state the handoff imports, and no entry for anything
    /// else. A missing or an extra identity refuses the whole set.
    pub fn check_covers_exactly(&self, imported: &[StateId]) -> HandoffResult<()> {
        for state in imported {
            self.entry(*state)?;
        }
        for entry in &self.entries {
            if !imported.contains(&entry.state) {
                return Err(HandoffError::new(
                    HandoffErrorKind::StateVersionSetEntryUnexpected { state: entry.state },
                ));
            }
        }
        Ok(())
    }

    /// Whether this is the same set as `other`, entry by entry and field by field.
    ///
    /// The comparison the final delta is closed against: the delta is for exactly the set the old
    /// writer reported, and "exactly" is every clause of every entry.
    pub fn check_same_set(&self, other: &Self) -> HandoffResult<()> {
        for entry in &self.entries {
            let theirs = other.entry(entry.state)?;
            if let Some(field) = entry.first_difference(theirs) {
                return Err(HandoffError::new(
                    HandoffErrorKind::StateVersionSetEntryMismatch {
                        state: entry.state,
                        field,
                    },
                ));
            }
        }
        for entry in &other.entries {
            if self.entry(entry.state).is_err() {
                return Err(HandoffError::new(
                    HandoffErrorKind::StateVersionSetEntryUnexpected { state: entry.state },
                ));
            }
        }
        Ok(())
    }

    /// The projection chapter 29 requires the safe point's logical versions to be, exactly.
    #[must_use]
    pub fn logical_versions_projection(&self) -> Vec<(StateId, StateVersion)> {
        self.entries
            .iter()
            .map(|entry| (entry.state, entry.version))
            .collect()
    }

    /// The projection chapter 29 requires the safe point's numerical lineages to be, exactly.
    #[must_use]
    pub fn numerical_lineages_projection(&self) -> Vec<(StateId, NumericalLineageRoot)> {
        self.entries
            .iter()
            .map(|entry| (entry.state, entry.numerical_lineage_root.clone()))
            .collect()
    }
}

/// One state, as the target activated it after exact materialization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateRepresentationActivationEntry {
    state: StateId,
    placement: MemorySpaceId,
    state_kind: StateKind,
    representation_generation: RepresentationGeneration,
    block_replica_set_root: ContentHash,
    representation_manifest_hash: ContentHash,
}

impl StateRepresentationActivationEntry {
    #[must_use]
    pub const fn new(
        state: StateId,
        placement: MemorySpaceId,
        state_kind: StateKind,
        representation_generation: RepresentationGeneration,
        block_replica_set_root: ContentHash,
        representation_manifest_hash: ContentHash,
    ) -> Self {
        Self {
            state,
            placement,
            state_kind,
            representation_generation,
            block_replica_set_root,
            representation_manifest_hash,
        }
    }

    #[must_use]
    pub const fn state(&self) -> StateId {
        self.state
    }

    #[must_use]
    pub const fn placement(&self) -> MemorySpaceId {
        self.placement
    }

    #[must_use]
    pub const fn state_kind(&self) -> StateKind {
        self.state_kind
    }

    #[must_use]
    pub const fn representation_generation(&self) -> RepresentationGeneration {
        self.representation_generation
    }

    #[must_use]
    pub const fn block_replica_set_root(&self) -> &ContentHash {
        &self.block_replica_set_root
    }

    #[must_use]
    pub const fn representation_manifest_hash(&self) -> &ContentHash {
        &self.representation_manifest_hash
    }

    /// Which field differs from `other`, in [`ActivationField::ALL`]'s order, or nothing.
    #[must_use]
    pub fn first_difference(&self, other: &Self) -> Option<ActivationField> {
        for field in ActivationField::ALL {
            let same = match field {
                ActivationField::Placement => self.placement == other.placement,
                ActivationField::StateKind => self.state_kind == other.state_kind,
                ActivationField::RepresentationGeneration => {
                    self.representation_generation == other.representation_generation
                }
                ActivationField::BlockReplicaSetRoot => {
                    self.block_replica_set_root == other.block_replica_set_root
                }
                ActivationField::RepresentationManifestHash => {
                    self.representation_manifest_hash == other.representation_manifest_hash
                }
            };
            if !same {
                return Some(field);
            }
        }
        None
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.u64(self.state.get());
        writer.u64(self.placement.get());
        write_state_kind(self.state_kind, writer);
        writer.u64(self.representation_generation.get());
        writer.digest(&self.block_replica_set_root);
        writer.digest(&self.representation_manifest_hash);
    }
}

/// The tag a registered custom kind is written under, wherever it is written.
pub(crate) const STATE_KIND_CUSTOM_TAG: &str = "custom";

/// The tag a named kind is written under, wherever it is written.
pub(crate) const STATE_KIND_NAMED_TAG: &str = "named";

/// A state kind as canonical bytes.
///
/// `StateKind::Custom` carries a registered identity and is deliberately not parseable from text in
/// `tenta-state`, so the encoding tags which of the two it is rather than folding both into a name.
pub(crate) fn write_state_kind(kind: StateKind, writer: &mut CanonicalWriter) {
    match kind {
        StateKind::Custom(id) => {
            writer.text(STATE_KIND_CUSTOM_TAG);
            writer.u64(id.get());
        }
        // Every named kind writes its own name, which `StateKind::as_str` already fixes and which
        // `StateKind::parse` reads back. `Custom` is the only variant that needs more than a name,
        // and it is handled above; the arm below cannot reach it.
        other => {
            writer.text(STATE_KIND_NAMED_TAG);
            writer.text(other.as_str());
        }
    }
}

/// Reads a state kind back from the wire. `Custom` needs its registered identity; a named kind is
/// whatever `StateKind::parse` admits, and nothing else.
pub(crate) fn read_state_kind(tag: &str, name: &str, custom: u64) -> HandoffResult<StateKind> {
    if tag == STATE_KIND_CUSTOM_TAG {
        return Ok(StateKind::Custom(StateTypeId::new(custom)?));
    }
    if tag == STATE_KIND_NAMED_TAG {
        return Ok(StateKind::parse(name)?);
    }
    Err(HandoffError::new(HandoffErrorKind::WireMalformedText))
}

/// The target's activation set: one entry per imported state, verified independently of the
/// version set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateRepresentationActivationSet {
    entries: Vec<StateRepresentationActivationEntry>,
    canonical_root: ContentHash,
}

impl StateRepresentationActivationSet {
    /// Seals a set: sorts, refuses a duplicate identity, and computes the root here.
    pub fn seal(mut entries: Vec<StateRepresentationActivationEntry>) -> HandoffResult<Self> {
        if entries.len() as u64 > MAX_STATE_SET_ENTRIES {
            return Err(HandoffError::new(
                HandoffErrorKind::StateVersionSetTooLarge {
                    count: entries.len() as u64,
                    limit: MAX_STATE_SET_ENTRIES,
                },
            ));
        }
        entries.sort_by_key(|entry| entry.state.get());
        for pair in entries.windows(2) {
            let [left, right] = pair else { continue };
            if left.state == right.state {
                return Err(HandoffError::new(
                    HandoffErrorKind::DuplicateStateInActivationSet { state: left.state },
                ));
            }
        }
        let canonical_root = Self::root_of(&entries)?;
        Ok(Self {
            entries,
            canonical_root,
        })
    }

    /// The one canonical encoding of an activation set.
    pub fn write_canonical(
        entries: &[StateRepresentationActivationEntry],
        writer: &mut CanonicalWriter,
    ) {
        writer.text("handoff-activation-set");
        writer.list(entries.len());
        for entry in entries {
            entry.write_canonical(writer);
        }
    }

    fn root_of(entries: &[StateRepresentationActivationEntry]) -> HandoffResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        Self::write_canonical(entries, &mut writer);
        Ok(writer.hash(domain("handoff-activation-set", 1)?)?)
    }

    /// Takes a set from a peer with the root it claims, refusing a root this build does not derive.
    pub fn from_wire(
        entries: Vec<StateRepresentationActivationEntry>,
        claimed: ContentHash,
    ) -> HandoffResult<Self> {
        let sealed = Self::seal(entries)?;
        if sealed.canonical_root != claimed {
            return Err(HandoffError::new(
                HandoffErrorKind::ActivationSetRootMismatch,
            ));
        }
        Ok(sealed)
    }

    #[must_use]
    pub fn entries(&self) -> &[StateRepresentationActivationEntry] {
        &self.entries
    }

    #[must_use]
    pub const fn canonical_root(&self) -> &ContentHash {
        &self.canonical_root
    }

    pub fn check_root(&self) -> HandoffResult<()> {
        if Self::root_of(&self.entries)? != self.canonical_root {
            return Err(HandoffError::new(
                HandoffErrorKind::ActivationSetRootMismatch,
            ));
        }
        Ok(())
    }

    pub fn entry(&self, state: StateId) -> HandoffResult<&StateRepresentationActivationEntry> {
        self.entries
            .iter()
            .find(|entry| entry.state == state)
            .ok_or_else(|| HandoffError::new(HandoffErrorKind::ActivationSetEntryMissing { state }))
    }

    /// One entry per imported state and no other, matching the version set's identities exactly.
    pub fn check_covers_exactly(&self, versions: &StateVersionSet) -> HandoffResult<()> {
        for entry in versions.entries() {
            self.entry(entry.state())?;
        }
        for entry in &self.entries {
            if versions.entry(entry.state).is_err() {
                return Err(HandoffError::new(
                    HandoffErrorKind::ActivationSetEntryUnexpected { state: entry.state },
                ));
            }
        }
        Ok(())
    }

    /// Compares this set against what the target expects to have materialized.
    pub fn check_matches(&self, expected: &Self) -> HandoffResult<()> {
        for entry in &self.entries {
            let theirs = expected.entry(entry.state)?;
            if let Some(field) = entry.first_difference(theirs) {
                return Err(HandoffError::new(
                    HandoffErrorKind::ActivationSetEntryMismatch {
                        state: entry.state,
                        field,
                    },
                ));
            }
        }
        for entry in &expected.entries {
            if self.entry(entry.state).is_err() {
                return Err(HandoffError::new(
                    HandoffErrorKind::ActivationSetEntryMissing { state: entry.state },
                ));
            }
        }
        Ok(())
    }
}
