// =============================================================================
// File: key.rs
// Description: A cache key, built only from the dependencies its class declares.
// Example: CacheKeyBuilder::for_class(CacheClass::StateKv).with(KeyDependency::Weights, digest)?
// =============================================================================

use crate::canonical::{CanonicalWriter, schema};
use crate::class::{CacheClass, KeyDependency};
use crate::error::{CacheRefusal, CacheResult};
use std::collections::BTreeMap;
use tenta_core_types::ContentHash;

/// The version of the key encoding. Part of every key, so a change of the encoding itself is a
/// change of every key rather than a silent reinterpretation of the old ones.
pub const CACHE_KEY_SCHEMA_VERSION: u32 = 1;

/// A finished key: which class it belongs to, and the digest of exactly that class's dependencies.
///
/// There is no way to build one except through [`CacheKeyBuilder::finish`], and no way to reach
/// [`CacheKeyBuilder::finish`] with a wrong dependency set.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CacheKey {
    class: CacheClass,
    digest: ContentHash,
}

impl CacheKey {
    #[must_use]
    pub const fn class(&self) -> CacheClass {
        self.class
    }

    /// The digest. It is a bucket and never a proof: a hit on it is followed by comparing whatever
    /// the entry itself carries, which is what [`crate::namespace`] does before it returns a value.
    #[must_use]
    pub const fn digest(&self) -> &ContentHash {
        &self.digest
    }
}

/// Collects the dependencies of one class's key.
///
/// It refuses three things and each of them is a real failure seen in caches:
///
/// - a **missing** dependency, which produces a hit on an entry computed under something else;
/// - a **foreign** dependency, which invalidates entries that did not need it;
/// - a **duplicate**, which is a caller that thinks it is overriding and is in fact contradicting
///   itself.
#[derive(Clone, Debug)]
pub struct CacheKeyBuilder {
    class: CacheClass,
    supplied: BTreeMap<u32, (KeyDependency, ContentHash)>,
}

impl CacheKeyBuilder {
    #[must_use]
    pub const fn for_class(class: CacheClass) -> Self {
        Self {
            class,
            supplied: BTreeMap::new(),
        }
    }

    /// Names one dependency and its digest.
    pub fn with(mut self, dependency: KeyDependency, digest: ContentHash) -> CacheResult<Self> {
        if !self.class.admits(dependency) {
            return Err(CacheRefusal::ForeignKeyDependency {
                class: self.class,
                dependency,
            });
        }
        if self
            .supplied
            .insert(dependency.code(), (dependency, digest))
            .is_some()
        {
            return Err(CacheRefusal::DuplicateKeyDependency { dependency });
        }
        Ok(self)
    }

    /// Finishes the key, refusing one that is not complete.
    ///
    /// The dependencies are written in the class's declared order rather than the order they were
    /// supplied, so two callers that build the same key in different orders get the same digest —
    /// and a caller that reorders its own code does not invalidate its cache.
    pub fn finish(self) -> CacheResult<CacheKey> {
        let mut writer = CanonicalWriter::new();
        writer.u32(CACHE_KEY_SCHEMA_VERSION);
        writer.text(self.class.as_str());
        for dependency in self.class.dependencies() {
            let (_, digest) = self.supplied.get(&dependency.code()).ok_or(
                CacheRefusal::MissingKeyDependency {
                    class: self.class,
                    dependency: *dependency,
                },
            )?;
            writer.u32(dependency.code());
            writer.digest(digest);
        }
        let digest = writer.hash(schema(self.class.domain(), CACHE_KEY_SCHEMA_VERSION)?)?;
        Ok(CacheKey {
            class: self.class,
            digest,
        })
    }
}
