// =============================================================================
// File: gc.rs
// Description: What must be absent before an object set may be deleted. Seven classes, each refused
//              on its own.
// Example: collector.admit_delete(object_set)?
// =============================================================================

//! Chapter 17.4 lists the conditions in one sentence and the sentence is the whole design: the
//! collector begins removing a primary, its sidecars and its dependencies only after there are no
//! logical refs, no representation refs, no copy-on-write refs, no replica-set leases, no
//! provisional refs, no committed checkpoint or handoff refs, and no active durability proof.
//!
//! Seven classes, refused one at a time and each by name. A collector that answered "still
//! referenced" would leave an operator with nothing to clear; the class is what tells them what to
//! look for.

use crate::error::{StateRefusal, StateResult};
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::ContentHash;

/// One kind of reference that keeps an object set alive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ReferenceClass {
    Logical,
    Representation,
    CopyOnWrite,
    ReplicaSetLease,
    Provisional,
    CommittedCheckpoint,
    DurabilityProof,
}

impl ReferenceClass {
    /// Every class, in the order the collector checks them — which is the order chapter 17.4 lists
    /// them in, and the order an operator would clear them in.
    pub const ALL: [Self; 7] = [
        Self::Logical,
        Self::Representation,
        Self::CopyOnWrite,
        Self::ReplicaSetLease,
        Self::Provisional,
        Self::CommittedCheckpoint,
        Self::DurabilityProof,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Logical => "logical",
            Self::Representation => "representation",
            Self::CopyOnWrite => "copy-on-write",
            Self::ReplicaSetLease => "replica-set lease",
            Self::Provisional => "provisional",
            Self::CommittedCheckpoint => "committed checkpoint or handoff",
            Self::DurabilityProof => "active durability proof",
        }
    }
}

impl fmt::Display for ReferenceClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// How many references of each class an object set has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReferenceCounts {
    counts: [usize; 7],
}

impl ReferenceCounts {
    #[must_use]
    pub const fn none() -> Self {
        Self { counts: [0; 7] }
    }

    #[must_use]
    pub fn get(&self, class: ReferenceClass) -> usize {
        self.counts.get(Self::index(class)).copied().unwrap_or(0)
    }

    #[must_use]
    pub fn with(mut self, class: ReferenceClass, count: usize) -> Self {
        if let Some(slot) = self.counts.get_mut(Self::index(class)) {
            *slot = count;
        }
        self
    }

    /// The first class that is still holding, in the checking order.
    #[must_use]
    pub fn first_held(&self) -> Option<ReferenceClass> {
        ReferenceClass::ALL
            .into_iter()
            .find(|class| self.get(*class) > 0)
    }

    const fn index(class: ReferenceClass) -> usize {
        match class {
            ReferenceClass::Logical => 0,
            ReferenceClass::Representation => 1,
            ReferenceClass::CopyOnWrite => 2,
            ReferenceClass::ReplicaSetLease => 3,
            ReferenceClass::Provisional => 4,
            ReferenceClass::CommittedCheckpoint => 5,
            ReferenceClass::DurabilityProof => 6,
        }
    }
}

/// What the collector knows about, and what it is allowed to remove.
///
/// It works on whole object sets, never on a primary alone: chapter 17.4 makes the set the unit of
/// garbage collection for the same reason it makes it the unit of publication, and a collector that
/// could remove a sidecar would produce a primary nothing can decode.
#[derive(Clone, Debug, Default)]
pub struct GarbageCollector {
    sets: BTreeMap<Vec<u8>, TrackedObjectSet>,
}

/// What the collector holds for one object set: its reference counts, and the names its bytes live
/// under.
///
/// The names are the half that was missing. Chapter 17.4's sentence is about *beginning to remove
/// the primary, the sidecars and the dependencies*, and a collector that held only counts could
/// prove a bookkeeping entry disappeared and nothing about the storage.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrackedObjectSet {
    counts: ReferenceCounts,
    objects: Vec<String>,
}

impl TrackedObjectSet {
    /// An object set with its reference counts and the names of every object in it.
    #[must_use]
    pub fn new(counts: ReferenceCounts, objects: Vec<String>) -> Self {
        Self { counts, objects }
    }

    #[must_use]
    pub const fn counts(&self) -> &ReferenceCounts {
        &self.counts
    }

    /// The names of the primary, the sidecars and the dependencies, in order.
    #[must_use]
    pub fn objects(&self) -> &[String] {
        &self.objects
    }
}

impl GarbageCollector {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records what an object set is referenced by, and which objects it is made of.
    pub fn track(&mut self, object_set: &ContentHash, tracked: TrackedObjectSet) {
        self.sets.insert(object_set.digest().to_vec(), tracked);
    }

    /// Adds one reference of a class.
    pub fn reference(
        &mut self,
        object_set: &ContentHash,
        class: ReferenceClass,
    ) -> StateResult<()> {
        let tracked = self
            .sets
            .get_mut(object_set.digest().as_slice())
            .ok_or(StateRefusal::UnknownObjectSet)?;
        let current = tracked.counts.get(class);
        tracked.counts = tracked.counts.with(class, current.saturating_add(1));
        Ok(())
    }

    /// Drops one reference of a class.
    pub fn unreference(
        &mut self,
        object_set: &ContentHash,
        class: ReferenceClass,
    ) -> StateResult<()> {
        let tracked = self
            .sets
            .get_mut(object_set.digest().as_slice())
            .ok_or(StateRefusal::UnknownObjectSet)?;
        let current = tracked.counts.get(class);
        tracked.counts = tracked.counts.with(class, current.saturating_sub(1));
        Ok(())
    }

    /// Admits a deletion, or names the class that stops it.
    pub fn admit_delete(&self, object_set: &ContentHash) -> StateResult<()> {
        let tracked = self
            .sets
            .get(object_set.digest().as_slice())
            .ok_or(StateRefusal::UnknownObjectSet)?;
        match tracked.counts.first_held() {
            Some(class) => Err(StateRefusal::ObjectSetStillReferenced { class }),
            None => Ok(()),
        }
    }

    /// Deletes an object set from the medium, refusing while anything still holds it.
    ///
    /// The whole set at once — primary, sidecars and dependencies — because that is the unit, and
    /// through the store, because a bookkeeping entry disappearing is not a deletion. The order is
    /// deliberate: the objects go first and the entry goes last, so a crash in the middle leaves an
    /// entry naming objects that are already gone — which the next collection is idempotent about —
    /// rather than objects nothing names any more.
    pub fn delete<S: crate::tiering::persistent::BlockStore>(
        &mut self,
        store: &mut S,
        object_set: &ContentHash,
    ) -> StateResult<()> {
        self.admit_delete(object_set)?;
        let names = self
            .sets
            .get(object_set.digest().as_slice())
            .map(|tracked| tracked.objects.clone())
            .unwrap_or_default();
        for name in &names {
            store.remove(name)?;
        }
        self.sets.remove(object_set.digest().as_slice());
        Ok(())
    }

    /// What the collector holds for one object set.
    #[must_use]
    pub fn tracked_set(&self, object_set: &ContentHash) -> Option<&TrackedObjectSet> {
        self.sets.get(object_set.digest().as_slice())
    }

    #[must_use]
    pub fn tracked(&self) -> usize {
        self.sets.len()
    }
}
