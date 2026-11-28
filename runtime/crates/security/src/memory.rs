// =============================================================================
// File: memory.rs
// Description: Tenant namespaces that do not leak presence, and buffers that are overwritten before
//              they change hands.
// Example: pool.reassign(buffer, other_tenant)?
// =============================================================================

//! Two of chapter 33's memory requirements, and both are about what a second tenant can learn.
//!
//! **A namespace does not leak presence.** The authorisation is decided before the map is touched,
//! so "you may not look here" and "there is nothing here" are not distinguishable by the answer or
//! by how long it took.
//!
//! **A buffer is overwritten before it changes hands.** [`TenantBufferPool::reassign`] does the
//! overwrite itself rather than accepting a caller's word that it happened, and it will not hand on
//! a buffer that was not released first. The order is enforced by the API, which is chapter 33's
//! wording: zeroization precedes reassignment.
//!
//! The same policy covers host staging, page cache, crash dumps, swap and temporary transcode
//! buffers. This crate holds the rule and the primitive; the tiers that own those buffers call it.

use crate::error::{SecurityRefusal, SecurityResult};
use std::collections::BTreeMap;
use tenta_core_types::TenantId;

/// A tenant's own namespace, keyed by whatever the caller keys entries with.
#[derive(Debug, Default)]
pub struct TenantNamespace<V> {
    entries: BTreeMap<(u64, String), V>,
}

impl<V> TenantNamespace<V> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Writes into a tenant's own namespace.
    pub fn insert(&mut self, tenant: TenantId, key: &str, value: V) {
        self.entries.insert((tenant.get(), key.to_owned()), value);
    }

    /// Reads from the asking tenant's own namespace.
    ///
    /// The holder is **not** an argument. A lookup that took one could be asked about another
    /// tenant's entry, and then the answer — a refusal for an entry that exists against nothing for
    /// an entry that does not — would itself be the presence channel the separation exists to
    /// close. Resolving the namespace from the asker instead makes another tenant's entry
    /// indistinguishable from an absent one, which is the property, not a check of it.
    pub fn get(&self, asking: TenantId, key: &str) -> Option<&V> {
        self.entries.get(&(asking.get(), key.to_owned()))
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

/// What a buffer is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BufferState {
    Held(u64),
    Released(u64),
    Free,
}

/// Buffers that change hands between tenants.
#[derive(Debug)]
pub struct TenantBufferPool {
    bytes: usize,
    buffers: BTreeMap<u64, (BufferState, Vec<u8>)>,
}

impl TenantBufferPool {
    /// A pool of `count` buffers of `bytes` each.
    #[must_use]
    pub fn new(count: u64, bytes: usize) -> Self {
        let mut buffers = BTreeMap::new();
        for index in 0..count {
            buffers.insert(index, (BufferState::Free, vec![0; bytes]));
        }
        Self { bytes, buffers }
    }

    /// Hands a free buffer to a tenant.
    pub fn assign(&mut self, buffer: u64, tenant: TenantId) -> SecurityResult<()> {
        let Some((state, _)) = self.buffers.get_mut(&buffer) else {
            return Err(SecurityRefusal::NotZeroizedBeforeReassignment { buffer });
        };
        if !matches!(state, BufferState::Free) {
            return Err(SecurityRefusal::NotZeroizedBeforeReassignment { buffer });
        }
        *state = BufferState::Held(tenant.get());
        Ok(())
    }

    /// Writes into a buffer on behalf of the tenant holding it.
    pub fn write(
        &mut self,
        buffer: u64,
        tenant: TenantId,
        offset: usize,
        bytes: &[u8],
    ) -> SecurityResult<()> {
        let limit = self.bytes;
        let Some((state, storage)) = self.buffers.get_mut(&buffer) else {
            return Err(SecurityRefusal::NotZeroizedBeforeReassignment { buffer });
        };
        if *state != BufferState::Held(tenant.get()) {
            return Err(SecurityRefusal::NotOwned { resource: "buffer" });
        }
        let end = offset
            .checked_add(bytes.len())
            .ok_or(SecurityRefusal::NotOwned { resource: "buffer" })?;
        if end > limit {
            return Err(SecurityRefusal::NotOwned { resource: "buffer" });
        }
        let Some(target) = storage.get_mut(offset..end) else {
            return Err(SecurityRefusal::NotOwned { resource: "buffer" });
        };
        target.copy_from_slice(bytes);
        Ok(())
    }

    /// Gives a buffer back. It is not free yet: it still holds the tenant's bytes.
    pub fn release(&mut self, buffer: u64, tenant: TenantId) -> SecurityResult<()> {
        let Some((state, _)) = self.buffers.get_mut(&buffer) else {
            return Err(SecurityRefusal::NotZeroizedBeforeReassignment { buffer });
        };
        if *state != BufferState::Held(tenant.get()) {
            return Err(SecurityRefusal::NotOwned { resource: "buffer" });
        }
        *state = BufferState::Released(tenant.get());
        Ok(())
    }

    /// Overwrites a released buffer and hands it to another tenant.
    ///
    /// The overwrite happens here, not before the call and not on trust. A buffer that was not
    /// released is refused: there is no path that hands on bytes somebody is still holding.
    pub fn reassign(&mut self, buffer: u64, next: TenantId) -> SecurityResult<()> {
        let Some((state, storage)) = self.buffers.get_mut(&buffer) else {
            return Err(SecurityRefusal::NotZeroizedBeforeReassignment { buffer });
        };
        let BufferState::Released(_) = *state else {
            return Err(SecurityRefusal::NotZeroizedBeforeReassignment { buffer });
        };
        storage.iter_mut().for_each(|byte| *byte = 0);
        *state = BufferState::Held(next.get());
        Ok(())
    }

    /// What a buffer holds, for the test that looks rather than trusting a flag.
    pub fn contents(&self, buffer: u64, tenant: TenantId) -> SecurityResult<&[u8]> {
        let Some((state, storage)) = self.buffers.get(&buffer) else {
            return Err(SecurityRefusal::NotZeroizedBeforeReassignment { buffer });
        };
        if *state != BufferState::Held(tenant.get()) {
            return Err(SecurityRefusal::NotOwned { resource: "buffer" });
        }
        Ok(storage)
    }
}
