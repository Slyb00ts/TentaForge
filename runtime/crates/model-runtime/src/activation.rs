// =============================================================================
// File: activation.rs
// Description: Hot replacement by snapshot isolation: a request finishes on the version it pinned,
//              and a new one gets the new version after an atomic publication.
// Example: let snapshot = registry.resolve(&id)?; registry.publish(next)?;
// =============================================================================

//! > Hot replacement uses snapshot isolation: existing requests finish on the pinned model
//! > version, and new ones receive the new version after atomic publication.
//!
//! A snapshot is an `Arc<ActivatedBundle>` taken out of the registry under a read lock. Publication
//! replaces the map entry under a write lock. Neither the bundle nor the snapshot is ever mutated,
//! so "partially published" is not a state that exists: a reader either took the old `Arc` or the
//! new one, and whichever it took stays alive and unchanged for as long as it holds it.
//!
//! That is a stronger claim than "the swap is quick", so `hot_replacement_snapshot_isolation` tests
//! it as a race rather than as a sequence: readers loop while a publisher publishes, and each
//! snapshot is checked for internal agreement between its version, its manifest and its
//! fingerprint — the three things a half-published model would disagree about.

use crate::compatibility::BundleFingerprint;
use crate::error::{ModelRuntimeRefusal, ModelRuntimeResult};
use crate::loader::ActivatedBundle;
use crate::manifest::ModelBundleVersion;
use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};
use tenta_plan::ModelBundleId;

/// One request's pinned view of a model.
///
/// Cloning it is cheap and does not re-resolve: a request that took a snapshot at admission uses
/// the same one for every step, which is what "existing requests finish on the pinned version"
/// means once it is in the types.
#[derive(Clone, Debug)]
pub struct ModelSnapshot {
    bundle: Arc<ActivatedBundle>,
    publication: u64,
}

impl ModelSnapshot {
    #[must_use]
    pub fn bundle(&self) -> &ActivatedBundle {
        &self.bundle
    }

    #[must_use]
    pub fn version(&self) -> ModelBundleVersion {
        self.bundle.manifest().version
    }

    #[must_use]
    pub fn fingerprint(&self) -> &BundleFingerprint {
        self.bundle.fingerprint()
    }

    /// Which publication this snapshot came from. Monotonic per registry.
    #[must_use]
    pub const fn publication(&self) -> u64 {
        self.publication
    }

    /// Whether this snapshot's three identities agree with each other.
    ///
    /// A snapshot that had been assembled from two publications would fail this. It is a method
    /// rather than a test helper because the race test has to ask it from several threads, and a
    /// check that lives in the test is a check the registry does not have to keep passing.
    pub fn is_internally_consistent(&self) -> ModelRuntimeResult<bool> {
        let recomputed = self.bundle.manifest().fingerprint()?;
        self.bundle.fingerprint().still_covers(&recomputed)
    }
}

#[derive(Debug)]
struct Published {
    bundle: Arc<ActivatedBundle>,
    publication: u64,
}

/// The models a deployment is serving, and the only place a version is replaced.
#[derive(Debug, Default)]
pub struct ModelRegistry {
    published: RwLock<BTreeMap<ModelBundleId, Published>>,
    publications: RwLock<u64>,
}

impl ModelRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Publishes a version, atomically.
    ///
    /// The write lock is taken once and released once, and what happens under it is a single map
    /// insert of an already-built `Arc`. There is no window in which the entry names the new
    /// version and holds the old bundle.
    pub fn publish(&self, bundle: ActivatedBundle) -> ModelRuntimeResult<ModelSnapshot> {
        let id = bundle.manifest().id.clone();
        let version = bundle.manifest().version;
        let mut counter = self
            .publications
            .write()
            .map_err(|_| ModelRuntimeRefusal::RegistryPoisoned)?;
        let mut published = self
            .published
            .write()
            .map_err(|_| ModelRuntimeRefusal::RegistryPoisoned)?;
        if let Some(current) = published.get(&id)
            && current.bundle.manifest().version == version
        {
            return Err(ModelRuntimeRefusal::DuplicateModelVersion {
                model: id.as_str().to_owned(),
                version: version.get(),
            });
        }
        *counter = counter.saturating_add(1);
        let entry = Published {
            bundle: Arc::new(bundle),
            publication: *counter,
        };
        let snapshot = ModelSnapshot {
            bundle: Arc::clone(&entry.bundle),
            publication: entry.publication,
        };
        published.insert(id, entry);
        Ok(snapshot)
    }

    /// Pins the current version of a model.
    pub fn resolve(&self, id: &ModelBundleId) -> ModelRuntimeResult<ModelSnapshot> {
        let published = self
            .published
            .read()
            .map_err(|_| ModelRuntimeRefusal::RegistryPoisoned)?;
        let entry = published
            .get(id)
            .ok_or_else(|| ModelRuntimeRefusal::UnknownModel {
                model: id.as_str().to_owned(),
            })?;
        Ok(ModelSnapshot {
            bundle: Arc::clone(&entry.bundle),
            publication: entry.publication,
        })
    }

    /// How many models are published.
    pub fn len(&self) -> ModelRuntimeResult<usize> {
        Ok(self
            .published
            .read()
            .map_err(|_| ModelRuntimeRefusal::RegistryPoisoned)?
            .len())
    }

    /// Whether nothing is published.
    pub fn is_empty(&self) -> ModelRuntimeResult<bool> {
        Ok(self.len()? == 0)
    }

    /// Retires a model. A snapshot already taken keeps working: the `Arc` outlives the entry.
    pub fn retire(&self, id: &ModelBundleId) -> ModelRuntimeResult<()> {
        let mut published = self
            .published
            .write()
            .map_err(|_| ModelRuntimeRefusal::RegistryPoisoned)?;
        published
            .remove(id)
            .ok_or_else(|| ModelRuntimeRefusal::UnknownModel {
                model: id.as_str().to_owned(),
            })?;
        Ok(())
    }
}
