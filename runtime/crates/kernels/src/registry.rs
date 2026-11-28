// =============================================================================
// File: registry.rs
// Description: The kernel registry: exact-key registration, exact-key lookup, and nothing else.
// Example: registry.select(&key)?
// =============================================================================

//! Two rules, and both are structural.
//!
//! **Registration reads the key off the kernel.** [`KernelRegistry::register`] takes a kernel and
//! calls `descriptor().key()`; there is no parameter for a key beside it. A kernel filed under a key
//! its own descriptor disagrees with cannot exist, so no later lookup can find a kernel whose
//! identity is not the one it was filed under.
//!
//! **The conflict check happens before the write.** The entry is not inserted and then examined;
//! the map is consulted, and only a miss inserts. A registration this registry refused leaves the
//! registry exactly as it was, which the tests check by count and by content rather than by reading
//! the return value.
//!
//! There is no `select_nearest`, no `select_or`, no `select_with_fallback` and no method taking
//! anything less than a whole [`KernelKey`]. A miss is `UnsupportedKernel` carrying the key and the
//! reason.

use crate::error::{KernelRefusal, KernelResult, UnsupportedKernelReason};
use crate::kernel::{Kernel, KernelDescriptor};
use crate::key::KernelKey;
use std::collections::BTreeMap;
use std::sync::Arc;
use tenta_core_types::ContentHash;

/// One registered kernel.
#[derive(Clone)]
pub struct RegisteredKernel {
    kernel: Arc<dyn Kernel>,
}

impl RegisteredKernel {
    #[must_use]
    pub fn kernel(&self) -> &dyn Kernel {
        self.kernel.as_ref()
    }

    #[must_use]
    pub fn descriptor(&self) -> &KernelDescriptor {
        self.kernel.descriptor()
    }

    #[must_use]
    pub fn key(&self) -> &KernelKey {
        self.kernel.descriptor().key()
    }
}

impl std::fmt::Debug for RegisteredKernel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "RegisteredKernel({})", self.descriptor())
    }
}

/// Every kernel this runtime can dispatch, filed by the exact ten-field key.
#[derive(Clone, Debug, Default)]
pub struct KernelRegistry {
    entries: BTreeMap<ContentHash, RegisteredKernel>,
}

impl KernelRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Registers a kernel under the key its own descriptor carries.
    ///
    /// Refuses a second kernel under the same key without touching the first. Registration is not
    /// an update: there is no `replace`, and a registry entry is immutable once written, which is
    /// `tenta-quant`'s discipline for the same reason — a mutable entry makes every identity that
    /// was resolved before the change a lie.
    pub fn register(&mut self, kernel: Arc<dyn Kernel>) -> KernelResult<()> {
        let key = kernel.descriptor().key().clone();
        let digest = key.identity()?;
        // Consulted before anything is written. The previous shape of this function inserted and
        // then reported the conflict, which installed the entry it had just refused.
        if let Some(existing) = self.entries.get(&digest) {
            return Err(KernelRefusal::DuplicateKernel {
                key: Box::new(existing.key().clone()),
            });
        }
        self.entries.insert(digest, RegisteredKernel { kernel });
        Ok(())
    }

    /// The exact kernel for this exact key.
    ///
    /// The digest is a bucket, never a proof: after the hit the whole key is compared field by
    /// field, and a digest that holds another key is a [`KernelRefusal::KeyDigestCollision`] — a
    /// finding, not a substitution. A hash lookup that returned the bucket's occupant would be the
    /// approximate match this card forbids, arrived at by arithmetic instead of by heuristic.
    pub fn select(&self, key: &KernelKey) -> KernelResult<&RegisteredKernel> {
        let digest = key.identity()?;
        let Some(entry) = self.entries.get(&digest) else {
            return Err(KernelRefusal::UnsupportedKernel {
                key: Box::new(key.clone()),
                reason: UnsupportedKernelReason::NoRegisteredVariant,
            });
        };
        if entry.key() != key {
            return Err(KernelRefusal::KeyDigestCollision { digest });
        }
        Ok(entry)
    }

    /// How many kernels are registered. A refused registration does not change it.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Every registered kernel, in digest order.
    pub fn iter(&self) -> impl Iterator<Item = &RegisteredKernel> {
        self.entries.values()
    }

    /// The set a chooser is allowed to choose from for one key.
    ///
    /// Exactly zero or one element, because the key is the identity: this is not a candidate list a
    /// heuristic ranks, it is the answer or the absence of one. It exists so that `tenta-autotune`
    /// has something to check a chosen candidate against — a variant outside the legal set the
    /// registry produced is refused there rather than trusted.
    pub fn legal_candidates(&self, key: &KernelKey) -> KernelResult<Vec<&RegisteredKernel>> {
        match self.select(key) {
            Ok(entry) => Ok(vec![entry]),
            Err(KernelRefusal::UnsupportedKernel { .. }) => Ok(Vec::new()),
            Err(other) => Err(other),
        }
    }
}
