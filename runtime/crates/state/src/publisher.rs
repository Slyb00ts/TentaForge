// =============================================================================
// File: publisher.rs
// Description: The one place a version becomes published, behind one trait, so TF-P02-016 can
//              replace the store without changing a single call site.
// Example: publisher.compare_and_publish(state, expected, record)?
// =============================================================================

//! Step five of chapter 17.2: the global State Runtime publishes the next version with an atomic
//! compare-and-swap. Step six: a failed CAS invalidates the write, and a backend never publishes.
//!
//! For request state the publication is physically the same `StepCommitStore` entry as the step
//! commit — chapter 21.2 — and that store is `TF-P02-016`'s. So the CAS lives behind
//! [`VersionPublisher`] with one in-memory implementation here, and the calls that use it are
//! written against the trait. When the step-commit store arrives it replaces the implementation,
//! not the call sites.
//!
//! [`InMemoryVersionStore`] is not a placeholder in the sense of "not real". It is atomic under
//! contention and the race test drives eight threads through it a thousand times. What it is not is
//! *durable*: nothing here survives the process, which is the half `TF-P02-016` owns.

use crate::canonical::CanonicalWriter;
use crate::error::{StateRefusal, StateResult};
use crate::identity::{StateId, StateRange};
use crate::window::WindowShift;
use std::collections::BTreeMap;
use std::sync::Mutex;
use tenta_core_types::{ContentHash, StateVersion, WriterEpoch};

/// The numerical half of a published record.
///
/// Chapter 17.3 lists what a maintenance commit publishes: the map root, the lineage root, the
/// fingerprint, the error contract and the representation generation — *without* changing the
/// logical version. So those five travel together in one value, and the generation is here rather
/// than beside the record because a reader that saw a new map root with an old generation could not
/// tell which of the two it was looking at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumericalStamp {
    generation: u64,
    encoding_map_root: ContentHash,
    lineage_root: ContentHash,
    fingerprint: ContentHash,
    error_contract: Option<u64>,
}

impl NumericalStamp {
    #[must_use]
    pub const fn new(
        generation: u64,
        encoding_map_root: ContentHash,
        lineage_root: ContentHash,
        fingerprint: ContentHash,
        error_contract: Option<u64>,
    ) -> Self {
        Self {
            generation,
            encoding_map_root,
            lineage_root,
            fingerprint,
            error_contract,
        }
    }

    /// Which incarnation of the numerical representation this is. A maintenance commit advances it;
    /// a version publication carries it forward unchanged.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub const fn encoding_map_root(&self) -> &ContentHash {
        &self.encoding_map_root
    }

    #[must_use]
    pub const fn lineage_root(&self) -> &ContentHash {
        &self.lineage_root
    }

    #[must_use]
    pub const fn fingerprint(&self) -> &ContentHash {
        &self.fingerprint
    }

    #[must_use]
    pub const fn error_contract(&self) -> Option<u64> {
        self.error_contract
    }

    /// The same stamp one generation on, with new numerics.
    pub fn advanced(
        &self,
        encoding_map_root: ContentHash,
        lineage_root: ContentHash,
        fingerprint: ContentHash,
        error_contract: Option<u64>,
    ) -> StateResult<Self> {
        let generation = self
            .generation
            .checked_add(1)
            .ok_or(StateRefusal::RangeOverflow {
                at: self.generation,
            })?;
        Ok(Self {
            generation,
            encoding_map_root,
            lineage_root,
            fingerprint,
            error_contract,
        })
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.u64(self.generation);
        writer.digest(&self.encoding_map_root);
        writer.digest(&self.lineage_root);
        writer.digest(&self.fingerprint);
        match self.error_contract {
            Some(id) => {
                writer.text("error-contract");
                writer.u64(id);
            }
            None => writer.text("exact"),
        }
    }
}

/// What one published version says about the state.
///
/// Everything a reader needs to know it has a *complete* version: the range it covers, the content
/// it holds, the window it was under and the writer that produced it. A record missing any of these
/// would let a reader see a version whose meaning depends on something published separately.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublicationRecord {
    version: StateVersion,
    range: StateRange,
    content: ContentHash,
    window: WindowShift,
    writer: WriterEpoch,
    numerics: NumericalStamp,
}

impl PublicationRecord {
    /// A record whose numbers are exact and whose numerical generation is the first one.
    ///
    /// Most publications are this: an append moves the version and does not touch the numerics. The
    /// exact stamp is computed rather than taken, so a caller cannot publish a version claiming a
    /// lineage it does not have.
    pub fn exact(
        version: StateVersion,
        range: StateRange,
        content: ContentHash,
        window: WindowShift,
        writer: WriterEpoch,
    ) -> StateResult<Self> {
        let empty = crate::encoding::lineage::NumericalLineage::exact();
        Ok(Self {
            version,
            range,
            content,
            window,
            writer,
            numerics: NumericalStamp::new(
                0,
                empty.root()?.hash().clone(),
                empty.root()?.hash().clone(),
                empty.fingerprint()?.hash().clone(),
                None,
            ),
        })
    }

    #[must_use]
    pub const fn new(
        version: StateVersion,
        range: StateRange,
        content: ContentHash,
        window: WindowShift,
        writer: WriterEpoch,
        numerics: NumericalStamp,
    ) -> Self {
        Self {
            version,
            range,
            content,
            window,
            writer,
            numerics,
        }
    }

    /// The same record at the next version, carrying the numerics forward unchanged.
    ///
    /// This is what an append does: the numbers a state holds do not change their encoding because
    /// more of them arrived.
    #[must_use]
    pub fn at_next_version(
        &self,
        version: StateVersion,
        range: StateRange,
        content: ContentHash,
        window: WindowShift,
        writer: WriterEpoch,
    ) -> Self {
        Self {
            version,
            range,
            content,
            window,
            writer,
            numerics: self.numerics.clone(),
        }
    }

    /// The numerical half: the generation, the map root, the lineage root, the fingerprint and the
    /// error contract.
    #[must_use]
    pub const fn numerics(&self) -> &NumericalStamp {
        &self.numerics
    }

    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    #[must_use]
    pub const fn range(&self) -> StateRange {
        self.range
    }

    #[must_use]
    pub const fn content(&self) -> &ContentHash {
        &self.content
    }

    #[must_use]
    pub const fn window(&self) -> WindowShift {
        self.window
    }

    #[must_use]
    pub const fn writer(&self) -> WriterEpoch {
        self.writer
    }

    /// The digest of the whole record, for a reader that wants to compare two observations.
    pub fn digest(&self) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("publication-record");
        writer.u64(self.version.get());
        writer.u64(self.range.start());
        writer.u64(self.range.end());
        writer.digest(&self.content);
        writer.u64(self.window.evicted_before());
        writer.u64(self.window.shifted_by());
        writer.u64(self.window.generation());
        writer.u64(self.writer.get());
        self.numerics.encode(&mut writer);
        writer.hash(crate::canonical::schema("state-publication", 1)?)
    }
}

/// The one thing that publishes a version.
///
/// `compare_and_publish` is the whole interface: there is no `set`, no `force` and no `publish`
/// that does not take an expected version. A store that offered one would offer a way to publish
/// over a version somebody else published.
pub trait VersionPublisher: Send + Sync {
    /// Creates the genesis record of a state, refusing a second creation.
    fn create(&self, state: StateId, genesis: PublicationRecord) -> StateResult<StateVersion>;

    /// The published record of a state, whole.
    fn published(&self, state: StateId) -> StateResult<PublicationRecord>;

    /// Publishes the next version if and only if the expected one is still the published one.
    ///
    /// The returned version is the one that is now published. A caller that lost gets
    /// [`StateRefusal::LostPublicationRace`] carrying both versions — never a success that means
    /// "somebody else did it".
    fn compare_and_publish(
        &self,
        state: StateId,
        expected: StateVersion,
        next: PublicationRecord,
    ) -> StateResult<StateVersion>;

    /// Publishes a *maintenance* record: the same logical version, the next numerical generation.
    ///
    /// The second of the two publications chapter 17.3 distinguishes. An append moves the version
    /// and carries the numerics forward; a maintenance commit moves the numerics and leaves the
    /// version exactly where it is. They are separate methods because they are separate rules — a
    /// single "publish" taking both would let a caller do one while meaning the other.
    ///
    /// The compare is on the pair: the version *and* the generation. Comparing the version alone
    /// would let two maintenance commits at one version both succeed.
    fn compare_and_maintain(
        &self,
        state: StateId,
        expected_version: StateVersion,
        expected_generation: u64,
        next: PublicationRecord,
    ) -> StateResult<u64>;

    /// Forgets a state.
    fn forget(&self, state: StateId) -> StateResult<()>;
}

/// A publisher in memory, atomic under contention.
#[derive(Debug, Default)]
pub struct InMemoryVersionStore {
    states: Mutex<BTreeMap<u64, PublicationRecord>>,
}

impl InMemoryVersionStore {
    #[must_use]
    pub fn new() -> Self {
        Self {
            states: Mutex::new(BTreeMap::new()),
        }
    }

    /// How many states this store holds.
    pub fn len(&self) -> StateResult<usize> {
        Ok(self.lock()?.len())
    }

    pub fn is_empty(&self) -> StateResult<bool> {
        Ok(self.lock()?.is_empty())
    }

    fn lock(&self) -> StateResult<std::sync::MutexGuard<'_, BTreeMap<u64, PublicationRecord>>> {
        match self.states.lock() {
            Ok(guard) => Ok(guard),
            // A poisoned lock means a thread panicked holding it. The map is a `BTreeMap` of
            // whole records — a panic cannot have left half a record in it, because a record is
            // inserted as one value — so recovering is sound and refusing every subsequent
            // publication would turn one panic into a permanently unwritable state.
            Err(poisoned) => Ok(poisoned.into_inner()),
        }
    }
}

impl VersionPublisher for InMemoryVersionStore {
    fn create(&self, state: StateId, genesis: PublicationRecord) -> StateResult<StateVersion> {
        let mut states = self.lock()?;
        if states.contains_key(&state.get()) {
            return Err(StateRefusal::DuplicateRepresentation { id: state });
        }
        let version = genesis.version();
        states.insert(state.get(), genesis);
        Ok(version)
    }

    fn published(&self, state: StateId) -> StateResult<PublicationRecord> {
        let states = self.lock()?;
        states
            .get(&state.get())
            .cloned()
            .ok_or(StateRefusal::UnknownState { id: state })
    }

    fn compare_and_publish(
        &self,
        state: StateId,
        expected: StateVersion,
        next: PublicationRecord,
    ) -> StateResult<StateVersion> {
        // The comparison and the write are under one lock, which is what makes a reader see either
        // the whole old record or the whole new one. Splitting them — read, decide, write — is the
        // shape that lets two writers both decide they won.
        let mut states = self.lock()?;
        let current = states
            .get(&state.get())
            .ok_or(StateRefusal::UnknownState { id: state })?;
        if current.version() != expected {
            return Err(StateRefusal::LostPublicationRace {
                expected,
                published: current.version(),
            });
        }
        let version = next.version();
        states.insert(state.get(), next);
        Ok(version)
    }

    fn compare_and_maintain(
        &self,
        state: StateId,
        expected_version: StateVersion,
        expected_generation: u64,
        next: PublicationRecord,
    ) -> StateResult<u64> {
        let mut states = self.lock()?;
        let current = states
            .get(&state.get())
            .ok_or(StateRefusal::UnknownState { id: state })?;
        if current.version() != expected_version {
            return Err(StateRefusal::LostPublicationRace {
                expected: expected_version,
                published: current.version(),
            });
        }
        if current.numerics().generation() != expected_generation {
            return Err(StateRefusal::LostMaintenanceRace {
                expected: expected_generation,
                published: current.numerics().generation(),
            });
        }
        // The logical version may not move here. A maintenance commit that changed it would be an
        // append wearing a maintenance commit's name, and everything bound to the state would be
        // looking at another version without a rebind.
        if next.version() != expected_version {
            return Err(StateRefusal::MaintenanceChangedVersion {
                expected: expected_version,
                observed: next.version(),
            });
        }
        let generation = next.numerics().generation();
        states.insert(state.get(), next);
        Ok(generation)
    }

    fn forget(&self, state: StateId) -> StateResult<()> {
        let mut states = self.lock()?;
        states
            .remove(&state.get())
            .map(|_| ())
            .ok_or(StateRefusal::UnknownState { id: state })
    }
}
