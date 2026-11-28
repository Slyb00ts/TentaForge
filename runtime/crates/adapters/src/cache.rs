// =============================================================================
// File: cache.rs
// Description: Adapters as a per-request resource: hot load, placement, leases, and an unload that
//              does not take the bytes out from under a request in flight.
// Example: let lease = cache.lease(&id)?; /* ... */ cache.release(lease)?;
// =============================================================================

//! > Adapters are a per-request resource, with hot load/unload, cache, placement and snapshot
//! > isolation. ... Unload does not remove data that has active leases.
//!
//! The last clause is the one worth designing for, because the tempting implementation is to check
//! a counter and then free. Here the payload is behind an `Arc`, a lease holds one, and unload on a
//! leased adapter moves it to [`AdapterResidencyState::Draining`] instead of freeing anything: new
//! leases are refused, existing ones keep reading the same bytes, and the zeroization happens when
//! the last lease is handed back.
//!
//! Snapshot isolation follows from the same shape. A lease is a pinned view; loading a new adapter
//! under a new identity does not touch it, and unloading the old one cannot reach it.

use crate::adapter::{AdapterDescriptor, AdapterFingerprint};
use crate::error::{AdapterRefusal, AdapterResidencyState, AdapterResult};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, Mutex};
use tenta_core_types::{ContentHash, DeviceId, SchemaId};
use tenta_model_runtime::{ActivatedBundle, ComponentId};

/// The largest adapter payload this cache will hold.
///
/// A bound on untrusted input, stated once. An adapter is a low-rank delta; a hundred megabytes of
/// one is not an adapter.
pub const MAX_ADAPTER_BYTES: usize = 128 * 1024 * 1024;

/// Where an adapter's weights live.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AdapterPlacement {
    /// In the device's own memory, beside the model.
    DeviceLocal(DeviceId),
    /// In pinned host memory, staged per use.
    HostPinned,
}

impl AdapterPlacement {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeviceLocal(_) => "device-local",
            Self::HostPinned => "host-pinned",
        }
    }
}

impl fmt::Display for AdapterPlacement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeviceLocal(device) => write!(formatter, "device-local:{device}"),
            Self::HostPinned => formatter.write_str("host-pinned"),
        }
    }
}

/// The bytes of one loaded adapter.
///
/// The `Mutex` is not for sharing writes — nothing writes an adapter after it is loaded — but so
/// that zeroization can overwrite the buffer in place, through every `Arc` that points at it. A
/// test can therefore hold a handle across an unload and read what is actually there.
#[derive(Debug)]
pub struct AdapterPayload {
    bytes: Mutex<Vec<u8>>,
    length: usize,
}

impl AdapterPayload {
    fn holding(bytes: Vec<u8>) -> Self {
        let length = bytes.len();
        Self {
            bytes: Mutex::new(bytes),
            length,
        }
    }

    /// A copy of the bytes as they are now.
    pub fn read(&self) -> AdapterResult<Vec<u8>> {
        let bytes = self
            .bytes
            .lock()
            .map_err(|_| AdapterRefusal::PayloadPoisoned)?;
        Ok(bytes.clone())
    }

    /// The length, which zeroization does not change: a released adapter is zeros, not absence.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.length
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Whether every byte is zero.
    ///
    /// Reads the bytes rather than a flag. A zeroization proof that consulted a boolean would pass
    /// for an implementation that set the boolean and freed nothing.
    pub fn is_zeroized(&self) -> AdapterResult<bool> {
        let bytes = self
            .bytes
            .lock()
            .map_err(|_| AdapterRefusal::PayloadPoisoned)?;
        Ok(bytes.iter().all(|byte| *byte == 0))
    }

    fn zeroize(&self) -> AdapterResult<()> {
        let mut bytes = self
            .bytes
            .lock()
            .map_err(|_| AdapterRefusal::PayloadPoisoned)?;
        for byte in bytes.iter_mut() {
            *byte = 0;
        }
        Ok(())
    }
}

/// The identity of one lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AdapterLeaseId(u64);

impl AdapterLeaseId {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for AdapterLeaseId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "adapter-lease:{}", self.0)
    }
}

/// One request's hold on one adapter.
///
/// It carries the payload by `Arc`, so what it reads cannot be freed while it exists, and it is
/// handed back to the cache explicitly. There is no `Drop` that releases it: a lease that released
/// itself when a caller dropped it would make "the request is still running" and "the value is
/// still in scope" the same statement, and they are not.
///
/// It is `Clone` so one request can carry the same hold through its own stages. What the cache
/// tracks is the *identity*, and handing one identity back twice is refused — which is the ABA
/// protection, and is a stronger property than making the value unclonable would have been.
#[derive(Clone, Debug)]
pub struct AdapterLease {
    id: AdapterLeaseId,
    component: ComponentId,
    fingerprint: AdapterFingerprint,
    placement: AdapterPlacement,
    payload: Arc<AdapterPayload>,
}

impl AdapterLease {
    #[must_use]
    pub const fn id(&self) -> AdapterLeaseId {
        self.id
    }

    #[must_use]
    pub const fn component(&self) -> &ComponentId {
        &self.component
    }

    #[must_use]
    pub const fn fingerprint(&self) -> &AdapterFingerprint {
        &self.fingerprint
    }

    #[must_use]
    pub const fn placement(&self) -> AdapterPlacement {
        self.placement
    }

    /// The payload this lease pins.
    #[must_use]
    pub fn payload(&self) -> Arc<AdapterPayload> {
        Arc::clone(&self.payload)
    }
}

/// What an unload did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnloadOutcome {
    /// Nothing held it; the bytes were zeroized and the entry is gone.
    Released,
    /// Leases are still out. The entry is draining: no new leases, same bytes for the ones that
    /// exist, and the release happens when the last one is handed back.
    Deferred { active_leases: usize },
}

/// Where a loaded adapter's bytes come from.
///
/// The trait is the seam so that a load can refuse *before* it reads anything: `admit_into` runs
/// against the descriptor and the bundle alone, and only then is this touched.
///
/// It has one method, and that is the fix for a finding. It used to have two — `artifact_hash` and
/// `read` — and [`AdapterCache::load`] checked the *first* against the signature and then cached
/// what the *second* returned. Both come from the same caller-supplied object, so the check was a
/// caller comparing its own declaration against the signature while the bytes it handed over were
/// never hashed at all. A source could declare the signed hash and return anything. There is now
/// nothing to declare: the bytes are the only thing this trait produces, and they are what is
/// hashed.
pub trait AdapterWeightSource {
    /// The bytes.
    fn read(&self) -> AdapterResult<Vec<u8>>;
}

/// The content hash of an adapter's bytes, in the domain the signed descriptor names.
///
/// The rule is the one the rest of this tree already uses for an artifact hash — see
/// `GgufWeightSource::of`, which builds `ContentHash::new(domain, document.sha256())`: the digest is
/// SHA-256 over the artifact's bytes and the domain is a tag on it, not part of the pre-image. The
/// domain is taken from the signed descriptor rather than chosen here, so a descriptor whose weight
/// hash was taken under some other rule makes `try_equals` *refuse the comparison* instead of
/// answering "different bytes".
#[must_use]
pub fn adapter_weights_hash(domain: SchemaId, bytes: &[u8]) -> ContentHash {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest: [u8; 32] = hasher.finalize().into();
    ContentHash::new(domain, digest)
}

#[derive(Debug)]
struct Entry {
    descriptor: AdapterDescriptor,
    fingerprint: AdapterFingerprint,
    placement: AdapterPlacement,
    payload: Arc<AdapterPayload>,
    state: AdapterResidencyState,
    leases: BTreeSet<AdapterLeaseId>,
}

/// The adapters resident on one deployment.
#[derive(Debug, Default)]
pub struct AdapterCache {
    entries: BTreeMap<ComponentId, Entry>,
    next_lease: u64,
}

impl AdapterCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Hot-loads an adapter that is a node of the verified bundle's signed DAG.
    ///
    /// The membership check runs first and touches nothing but the descriptor and the bundle. An
    /// adapter that is not in the signature is refused before a byte of its weights is read, which
    /// `adapter_outside_signed_dag_is_refused` proves by counting the source's calls.
    ///
    /// Then the bytes are read and *hashed*, and it is that digest which is held against the signed
    /// weight hash. What is cached is what was hashed: there is no second declaration by the caller
    /// standing in for the content, which is what
    /// `adapter_load_hashes_the_bytes_it_caches_not_a_declaration` pins.
    pub fn load(
        &mut self,
        bundle: &ActivatedBundle,
        descriptor: AdapterDescriptor,
        placement: AdapterPlacement,
        source: &dyn AdapterWeightSource,
    ) -> AdapterResult<AdapterFingerprint> {
        descriptor.admit_into(bundle)?;
        let component = descriptor.component().clone();
        if self.entries.contains_key(&component) {
            return Err(AdapterRefusal::AlreadyResident {
                component: component.to_string(),
            });
        }

        // The bytes, then the bound, then the hash *of those bytes* against the hash the signature
        // covers. In that order: nothing is hashed that is not also what gets cached, and nothing
        // oversized is hashed at all. `descriptor.weights()` has already been checked against the
        // signed component's artifact hash by `admit_into`, so the chain is complete —
        // bytes → digest → descriptor → signature — with no link a caller supplies twice.
        let bytes = source.read()?;
        if bytes.is_empty() || bytes.len() > MAX_ADAPTER_BYTES {
            return Err(AdapterRefusal::WeightsDoNotMatchSignature {
                component: component.to_string(),
            });
        }
        let measured = adapter_weights_hash(descriptor.weights().domain().clone(), &bytes);
        let same = descriptor
            .weights()
            .try_equals(&measured)
            .map_err(|error| {
                AdapterRefusal::from(tenta_model_runtime::ModelRuntimeRefusal::Core(error))
            })?;
        if !same {
            return Err(AdapterRefusal::WeightsDoNotMatchSignature {
                component: component.to_string(),
            });
        }

        // The fingerprint of one adapter is the fingerprint of the one-element composition, so
        // there is one rule for both and a stack of one cannot disagree with the adapter in it.
        let fingerprint =
            crate::adapter::AdapterComposition::ordered(vec![descriptor.clone()])?.fingerprint()?;
        self.entries.insert(
            component,
            Entry {
                descriptor,
                fingerprint: fingerprint.clone(),
                placement,
                payload: Arc::new(AdapterPayload::holding(bytes)),
                state: AdapterResidencyState::Resident,
                leases: BTreeSet::new(),
            },
        );
        Ok(fingerprint)
    }

    /// Takes a lease, refusing one on a draining or absent adapter.
    pub fn lease(&mut self, component: &ComponentId) -> AdapterResult<AdapterLease> {
        let next = self.next_lease.saturating_add(1);
        let entry = self
            .entries
            .get_mut(component)
            .ok_or_else(|| AdapterRefusal::NotResident {
                component: component.to_string(),
            })?;
        if !entry.state.admits_new_leases() {
            return Err(AdapterRefusal::Draining {
                component: component.to_string(),
            });
        }
        self.next_lease = next;
        let id = AdapterLeaseId(next);
        entry.leases.insert(id);
        Ok(AdapterLease {
            id,
            component: component.clone(),
            fingerprint: entry.fingerprint.clone(),
            placement: entry.placement,
            payload: Arc::clone(&entry.payload),
        })
    }

    /// Hands a lease back, completing a deferred unload if it was the last one.
    pub fn release(&mut self, lease: AdapterLease) -> AdapterResult<()> {
        let entry =
            self.entries
                .get_mut(&lease.component)
                .ok_or_else(|| AdapterRefusal::NotResident {
                    component: lease.component.to_string(),
                })?;
        if !entry.leases.remove(&lease.id) {
            return Err(AdapterRefusal::UnknownLease {
                lease: lease.id.get(),
            });
        }
        if entry.state == AdapterResidencyState::Draining && entry.leases.is_empty() {
            entry.payload.zeroize()?;
            self.entries.remove(&lease.component);
        }
        Ok(())
    }

    /// Unloads an adapter, or defers the unload while leases are out.
    ///
    /// Chapter 26: "Unload does not remove data that has active leases." The deferred branch does
    /// not zeroize, does not remove the entry and does not touch the payload — a request in flight
    /// keeps reading exactly what it was reading.
    pub fn unload(&mut self, component: &ComponentId) -> AdapterResult<UnloadOutcome> {
        let entry = self
            .entries
            .get_mut(component)
            .ok_or_else(|| AdapterRefusal::NotResident {
                component: component.to_string(),
            })?;
        if entry.leases.is_empty() {
            entry.payload.zeroize()?;
            self.entries.remove(component);
            return Ok(UnloadOutcome::Released);
        }
        entry.state = AdapterResidencyState::Draining;
        Ok(UnloadOutcome::Deferred {
            active_leases: entry.leases.len(),
        })
    }

    /// Where an adapter is in its lifecycle.
    pub fn state_of(&self, component: &ComponentId) -> AdapterResult<AdapterResidencyState> {
        self.entries
            .get(component)
            .map(|entry| entry.state)
            .ok_or_else(|| AdapterRefusal::NotResident {
                component: component.to_string(),
            })
    }

    /// How many leases are out on an adapter.
    pub fn active_leases(&self, component: &ComponentId) -> AdapterResult<usize> {
        self.entries
            .get(component)
            .map(|entry| entry.leases.len())
            .ok_or_else(|| AdapterRefusal::NotResident {
                component: component.to_string(),
            })
    }

    /// The descriptor an adapter was loaded from.
    pub fn descriptor(&self, component: &ComponentId) -> AdapterResult<&AdapterDescriptor> {
        self.entries
            .get(component)
            .map(|entry| &entry.descriptor)
            .ok_or_else(|| AdapterRefusal::NotResident {
                component: component.to_string(),
            })
    }

    /// Every resident adapter, in identity order.
    pub fn resident(&self) -> impl Iterator<Item = &ComponentId> {
        self.entries.keys()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
