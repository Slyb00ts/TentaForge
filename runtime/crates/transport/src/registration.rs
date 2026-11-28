// =============================================================================
// File: registration.rs
// Description: Memory registration: pin budget, local and remote keys with permission ranges,
//              leases bound to a fencing token, and a publication that is whole or absent.
// Example: let registration = table.register(buffer, access)?;
// =============================================================================

use crate::error::{TransportError, TransportErrorKind, TransportResult};
use crate::plane::{FencingToken, LogicalTime};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

/// A buffer this node offers to the network.
///
/// It carries a logical identifier and a length, and **no pointer and no device address**: physical
/// location is not semantics, and a registration that carried one would leak an address across a
/// trust boundary in the one place where the other side is untrusted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferRef {
    id: u64,
    bytes: u64,
}

impl BufferRef {
    /// Builds the reference. Zero is the vacant slot; a zero-length buffer is refused because a
    /// registration nobody can address is a pin budget charge with no purpose.
    pub fn new(id: u64, bytes: u64) -> TransportResult<Self> {
        if id == 0 {
            return Err(TransportError::new(TransportErrorKind::ZeroIdentityField {
                field: "buffer",
            }));
        }
        if bytes == 0 {
            return Err(TransportError::new(TransportErrorKind::RegionOutOfBounds {
                offset: 0,
                length: 0,
                registered: 0,
            }));
        }
        Ok(Self { id, bytes })
    }

    #[must_use]
    pub const fn id(self) -> u64 {
        self.id
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.bytes
    }
}

/// What the far end is allowed to do with a registered region.
///
/// `ARCH-SECURITY` asks for the least RDMA privilege that works. There is no `All`: a caller that
/// wants both has to say both.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RemotePermissions {
    pub remote_read: bool,
    pub remote_write: bool,
    pub remote_atomic: bool,
}

impl RemotePermissions {
    #[must_use]
    pub const fn read_only() -> Self {
        Self {
            remote_read: true,
            remote_write: false,
            remote_atomic: false,
        }
    }

    /// Whether this permission set covers everything `needed` asks for.
    #[must_use]
    pub const fn covers(self, needed: Self) -> bool {
        (!needed.remote_read || self.remote_read)
            && (!needed.remote_write || self.remote_write)
            && (!needed.remote_atomic || self.remote_atomic)
    }

    const fn code(self) -> u8 {
        (self.remote_read as u8)
            | ((self.remote_write as u8) << 1)
            | ((self.remote_atomic as u8) << 2)
    }
}

/// What a registration grants, and over which part of the buffer.
///
/// The range is part of the grant, not of the request: a remote key that addresses the whole buffer
/// when only a window was meant is the RDMA version of a wildcard permission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemoteAccess {
    pub permissions: RemotePermissions,
    pub offset: u64,
    pub length: u64,
}

impl RemoteAccess {
    /// Checks the window against the buffer with checked arithmetic. `offset + length` is exactly
    /// the pair that wraps.
    pub fn validate(self, buffer: BufferRef) -> TransportResult<()> {
        let end = self
            .offset
            .checked_add(self.length)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
        if self.length == 0 || end > buffer.bytes() {
            return Err(TransportError::new(TransportErrorKind::RegionOutOfBounds {
                offset: self.offset,
                length: self.length,
                registered: buffer.bytes(),
            }));
        }
        Ok(())
    }
}

/// The key this node uses locally. Never sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalKey(u64);

/// The key the far end presents. Sent, and therefore checked on arrival against the permissions and
/// the range it was minted for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RemoteKey(u64);

impl LocalKey {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl RemoteKey {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Reads a key a peer sent. The value is untrusted by construction — this is exactly the
    /// number an attacker chooses — and it authorises nothing until
    /// [`Registration::authorize`] has compared it with the key that was actually minted.
    #[must_use]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }
}

/// The identity of one registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegistrationId(u64);

impl RegistrationId {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Names a registration by number, for a lookup. It grants nothing: an identifier is not a
    /// capability here, and every operation still goes through [`Registration::authorize`].
    #[must_use]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }
}

/// The identity of one lease on a memory **registration**.
///
/// Not `LeaseId`: `tenta_memory::host::LeaseId` already holds that name for a host allocation — the
/// key of a `BTreeMap<LeaseId, Vec<u8>>` inside one `HostPageable` allocator. This one names a
/// lease that keeps a *network* registration from being released while a transfer is using it
/// (invariant 13). Two different things, so two names. (Corrected 2026-08-24: the rename that
/// produced this type also rewrote the prose justifying it, leaving a sentence that distinguished
/// the name from itself.)
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegistrationLeaseId(u64);

impl RegistrationLeaseId {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// One published registration.
///
/// Every field is set before the record exists, and the record is put into the table behind one
/// `Arc`. A reader either sees the whole record or does not see it at all — there is no moment at
/// which the keys are in and the permissions are not. `seal` makes that checkable rather than
/// argued: it is a digest of every other field, and [`Registration::is_whole`] recomputes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Registration {
    id: RegistrationId,
    buffer: BufferRef,
    access: RemoteAccess,
    local_key: LocalKey,
    remote_key: RemoteKey,
    seal: [u8; 32],
}

impl Registration {
    fn seal_of(
        id: RegistrationId,
        buffer: BufferRef,
        access: RemoteAccess,
        local_key: LocalKey,
        remote_key: RemoteKey,
    ) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"tenta-transport-registration-v1\0");
        hasher.update(id.0.to_be_bytes());
        hasher.update(buffer.id().to_be_bytes());
        hasher.update(buffer.bytes().to_be_bytes());
        hasher.update(access.offset.to_be_bytes());
        hasher.update(access.length.to_be_bytes());
        hasher.update([access.permissions.code()]);
        hasher.update(local_key.0.to_be_bytes());
        hasher.update(remote_key.0.to_be_bytes());
        hasher.finalize().into()
    }

    /// Whether every field of the record agrees with the seal taken when it was built.
    ///
    /// A half-published record — keys minted, permissions not yet copied in — would fail this. It
    /// is what `registration_publish_is_atomic_under_race` asserts on every observation it makes.
    #[must_use]
    pub fn is_whole(&self) -> bool {
        Self::seal_of(
            self.id,
            self.buffer,
            self.access,
            self.local_key,
            self.remote_key,
        ) == self.seal
    }

    #[must_use]
    pub const fn id(&self) -> RegistrationId {
        self.id
    }

    #[must_use]
    pub const fn buffer(&self) -> BufferRef {
        self.buffer
    }

    #[must_use]
    pub const fn access(&self) -> RemoteAccess {
        self.access
    }

    #[must_use]
    pub const fn local_key(&self) -> LocalKey {
        self.local_key
    }

    #[must_use]
    pub const fn remote_key(&self) -> RemoteKey {
        self.remote_key
    }

    /// Checks an incoming remote operation against what was actually granted.
    ///
    /// Three separate refusals, in order: the key, the permission, the range. A caller holding the
    /// right key for the wrong window is refused by the third.
    pub fn authorize(
        &self,
        key: RemoteKey,
        needed: RemotePermissions,
        offset: u64,
        length: u64,
    ) -> TransportResult<()> {
        if key != self.remote_key {
            return Err(TransportError::new(
                TransportErrorKind::PermissionNotGranted,
            ));
        }
        if !self.access.permissions.covers(needed) {
            return Err(TransportError::new(
                TransportErrorKind::PermissionNotGranted,
            ));
        }
        let end = offset
            .checked_add(length)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
        let granted_end = self
            .access
            .offset
            .checked_add(self.access.length)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
        if length == 0 || offset < self.access.offset || end > granted_end {
            return Err(TransportError::new(TransportErrorKind::RegionOutOfBounds {
                offset,
                length,
                registered: self.access.length,
            }));
        }
        Ok(())
    }
}

/// A live lease on a registration.
///
/// Its deadline is logical, and its authority is the fencing token. Invariant 13: while one of
/// these exists in the table, the registration is not released.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegistrationLease {
    id: RegistrationLeaseId,
    registration: RegistrationId,
    fencing: FencingToken,
    deadline: LogicalTime,
}

impl RegistrationLease {
    #[must_use]
    pub const fn id(&self) -> RegistrationLeaseId {
        self.id
    }

    #[must_use]
    pub const fn registration(&self) -> RegistrationId {
        self.registration
    }

    #[must_use]
    pub const fn fencing(&self) -> FencingToken {
        self.fencing
    }

    #[must_use]
    pub const fn deadline(&self) -> LogicalTime {
        self.deadline
    }
}

/// What happened to a registration when its leases expired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SweepReport {
    pub leases_expired: usize,
    pub registrations_invalidated: usize,
    pub pin_bytes_returned: u64,
}

#[derive(Debug)]
struct TableInner {
    next_id: u64,
    registrations: BTreeMap<RegistrationId, Arc<Registration>>,
    invalidated: BTreeMap<RegistrationId, ()>,
    leases: BTreeMap<RegistrationLeaseId, RegistrationLease>,
    pinned: u64,
}

/// The registration table, its pin budget and its leases.
///
/// One lock covers all four, on purpose: "is this registration still leased" and "may it be
/// released" have to be one decision, and two locks would be the pair this tree keeps paying for.
#[derive(Debug)]
pub struct RegistrationTable {
    budget: u64,
    inner: Mutex<TableInner>,
}

impl RegistrationTable {
    #[must_use]
    pub fn new(pin_budget_bytes: u64) -> Self {
        Self {
            budget: pin_budget_bytes,
            inner: Mutex::new(TableInner {
                next_id: 1,
                registrations: BTreeMap::new(),
                invalidated: BTreeMap::new(),
                leases: BTreeMap::new(),
                pinned: 0,
            }),
        }
    }

    /// Takes the table's lock, recovering from poisoning rather than panicking.
    ///
    /// Corrected 2026-08-24: this comment used to promise a refusal, which a `-> MutexGuard` cannot
    /// express and the body never attempted. What the body does is recover the inner value, and
    /// that is defensible *here* for a reason worth writing down: every mutation under this lock is
    /// checked arithmetic plus one `BTreeMap` operation, and [`Registration`] is built whole before
    /// it is inserted, so there is no partially updated record for a recovered guard to observe.
    /// The only unwind source left is an allocation failure, which aborts rather than unwinds under
    /// this workspace's profile.
    fn lock(&self) -> std::sync::MutexGuard<'_, TableInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[must_use]
    pub fn pinned_bytes(&self) -> u64 {
        self.lock().pinned
    }

    #[must_use]
    pub const fn pin_budget_bytes(&self) -> u64 {
        self.budget
    }

    #[must_use]
    pub fn live_lease_count(&self) -> usize {
        self.lock().leases.len()
    }

    /// Whether the pin charge equals the sum of what is registered, taken under one lock.
    ///
    /// This is the atomicity a concurrent reader can actually falsify. [`Registration::is_whole`]
    /// cannot: the record is immutable and published complete, so it is whole for every value that
    /// can exist, with or without a race. The pin charge is different — it is a second piece of
    /// state that has to move in the same critical section as the insertion, and an implementation
    /// that published the record and then charged the budget would be observable here.
    #[must_use]
    pub fn pin_accounting_is_consistent(&self) -> bool {
        let inner = self.lock();
        let charged: u64 = inner
            .registrations
            .values()
            .map(|record| record.access.length)
            .sum();
        charged == inner.pinned
    }

    /// Registers a region, charging the pin budget.
    ///
    /// The record is built completely and then published under one lock. Nothing is inserted and
    /// then filled in.
    pub fn register(
        &self,
        buffer: BufferRef,
        access: RemoteAccess,
    ) -> TransportResult<Arc<Registration>> {
        access.validate(buffer)?;
        let mut inner = self.lock();
        let remaining = self.budget.saturating_sub(inner.pinned);
        if access.length > remaining {
            return Err(TransportError::new(
                TransportErrorKind::PinBudgetExhausted {
                    requested: access.length,
                    remaining,
                },
            ));
        }
        let raw = inner.next_id;
        inner.next_id = raw
            .checked_add(1)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
        let id = RegistrationId(raw);
        // The two keys are distinct values on purpose: presenting the local key remotely must not
        // authorise anything.
        let local_key = LocalKey(raw.wrapping_mul(2).wrapping_add(1));
        let remote_key = RemoteKey(raw.wrapping_mul(2).wrapping_add(2));
        let record = Arc::new(Registration {
            id,
            buffer,
            access,
            local_key,
            remote_key,
            seal: Registration::seal_of(id, buffer, access, local_key, remote_key),
        });
        inner.pinned = inner
            .pinned
            .checked_add(access.length)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
        inner.registrations.insert(id, Arc::clone(&record));
        Ok(record)
    }

    /// Looks a registration up. An invalidated one is a distinct refusal from an absent one,
    /// because the caller's recovery differs.
    pub fn lookup(&self, id: RegistrationId) -> TransportResult<Arc<Registration>> {
        let inner = self.lock();
        if inner.invalidated.contains_key(&id) {
            return Err(TransportError::new(
                TransportErrorKind::RegistrationInvalidated,
            ));
        }
        inner
            .registrations
            .get(&id)
            .map(Arc::clone)
            .ok_or_else(|| TransportError::new(TransportErrorKind::RegistrationNotFound))
    }

    /// Takes a lease. The registration is now protected by invariant 13.
    pub fn acquire_lease(
        &self,
        registration: RegistrationId,
        fencing: FencingToken,
        deadline: LogicalTime,
    ) -> TransportResult<RegistrationLease> {
        let mut inner = self.lock();
        if inner.invalidated.contains_key(&registration) {
            return Err(TransportError::new(
                TransportErrorKind::RegistrationInvalidated,
            ));
        }
        if !inner.registrations.contains_key(&registration) {
            return Err(TransportError::new(
                TransportErrorKind::RegistrationNotFound,
            ));
        }
        let raw = inner.next_id;
        inner.next_id = raw
            .checked_add(1)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
        let lease = RegistrationLease {
            id: RegistrationLeaseId(raw),
            registration,
            fencing,
            deadline,
        };
        inner.leases.insert(lease.id, lease);
        Ok(lease)
    }

    /// Checks a lease is still live at `now`, and hands back the token it holds.
    ///
    /// **Liveness only.** Whether the lease's [`RegistrationLease::fencing`] token has been fenced
    /// is the control gate's decision, not this table's — the table has no gate and no epoch of its
    /// own — so the caller checks it: see
    /// [`crate::portable::PortableConnection::receive_transfer_guarded`], which passes the returned
    /// token to [`crate::plane::ControlGate::check_not_fenced`] before it reads a byte. Corrected
    /// 2026-08-24: this comment used to claim a fence check the body does not perform.
    pub fn check_lease(
        &self,
        lease: RegistrationLeaseId,
        now: LogicalTime,
    ) -> TransportResult<RegistrationLease> {
        let inner = self.lock();
        let held = inner.leases.get(&lease).copied().ok_or_else(|| {
            TransportError::new(TransportErrorKind::LeaseExpired {
                lease: lease.get(),
                deadline: 0,
                now: now.get(),
            })
        })?;
        if now >= held.deadline {
            return Err(TransportError::new(TransportErrorKind::LeaseExpired {
                lease: lease.get(),
                deadline: held.deadline.get(),
                now: now.get(),
            }));
        }
        Ok(held)
    }

    /// Gives a lease back.
    pub fn release_lease(&self, lease: RegistrationLeaseId) -> TransportResult<()> {
        let mut inner = self.lock();
        inner.leases.remove(&lease).map(|_| ()).ok_or_else(|| {
            TransportError::new(TransportErrorKind::LeaseExpired {
                lease: lease.get(),
                deadline: 0,
                now: 0,
            })
        })
    }

    /// Releases a registration and returns its pin charge.
    ///
    /// **Invariant 13.** A registration under a live lease is not released: the refusal names how
    /// many leases still hold it. Nothing is torn down "optimistically" and repaired later.
    pub fn release_registration(&self, id: RegistrationId) -> TransportResult<u64> {
        let mut inner = self.lock();
        let outstanding = inner
            .leases
            .values()
            .filter(|lease| lease.registration == id)
            .count();
        if outstanding > 0 {
            return Err(TransportError::new(
                TransportErrorKind::ResourceStillLeased { outstanding },
            ));
        }
        let record = inner
            .registrations
            .remove(&id)
            .ok_or_else(|| TransportError::new(TransportErrorKind::RegistrationNotFound))?;
        let returned = record.access.length;
        inner.pinned = inner.pinned.saturating_sub(returned);
        inner.invalidated.insert(id, ());
        Ok(returned)
    }

    /// Expires leases whose deadline has passed and invalidates the registrations they held.
    ///
    /// Chapter 28.3: safe invalidation of registrations after lease expiry. Expiry is what triggers
    /// this; the fencing token on the lease is what stops the old holder's writes, and the two are
    /// deliberately separate mechanisms — see `ARCH-DISTRIBUTED-RUNTIME` chapter 30 on clocks.
    pub fn sweep_expired(&self, now: LogicalTime) -> SweepReport {
        let mut inner = self.lock();
        let expired: Vec<RegistrationLease> = inner
            .leases
            .values()
            .filter(|lease| now >= lease.deadline)
            .copied()
            .collect();
        let mut invalidated = 0_usize;
        let mut returned = 0_u64;
        for lease in &expired {
            inner.leases.remove(&lease.id);
        }
        for lease in &expired {
            let still_leased = inner
                .leases
                .values()
                .any(|other| other.registration == lease.registration);
            if still_leased || inner.invalidated.contains_key(&lease.registration) {
                continue;
            }
            if let Some(record) = inner.registrations.remove(&lease.registration) {
                returned = returned.saturating_add(record.access.length);
                inner.pinned = inner.pinned.saturating_sub(record.access.length);
                inner.invalidated.insert(lease.registration, ());
                invalidated += 1;
            }
        }
        SweepReport {
            leases_expired: expired.len(),
            registrations_invalidated: invalidated,
            pin_bytes_returned: returned,
        }
    }
}

/// One entry of a scatter-gather list: a window inside one registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScatterGatherEntry {
    pub registration: RegistrationId,
    pub key: RemoteKey,
    pub offset: u64,
    pub length: u64,
}

/// A validated scatter-gather list.
///
/// It cannot be built out of unchecked entries: [`ScatterGatherList::build`] authorises every entry
/// against its registration first, so a list that exists is a list every entry of which was in
/// range and permitted at the moment it was built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScatterGatherList {
    entries: Vec<ScatterGatherEntry>,
    total_bytes: u64,
}

impl ScatterGatherList {
    /// Builds the list, refusing at the first entry that is not authorised.
    pub fn build(
        table: &RegistrationTable,
        needed: RemotePermissions,
        entries: Vec<ScatterGatherEntry>,
    ) -> TransportResult<Self> {
        if entries.is_empty() {
            return Err(TransportError::new(TransportErrorKind::RegionOutOfBounds {
                offset: 0,
                length: 0,
                registered: 0,
            }));
        }
        let mut total_bytes = 0_u64;
        for entry in &entries {
            let record = table.lookup(entry.registration)?;
            record.authorize(entry.key, needed, entry.offset, entry.length)?;
            total_bytes = total_bytes
                .checked_add(entry.length)
                .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
        }
        Ok(Self {
            entries,
            total_bytes,
        })
    }

    #[must_use]
    pub fn entries(&self) -> &[ScatterGatherEntry] {
        &self.entries
    }

    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }
}

/// How a transfer orders itself against the ones before it.
///
/// Named `TransferOrdering` and not `Ordering`: `std::sync::atomic::Ordering` is a different thing
/// and one name for two things is how a reader ends up believing the wrong guarantee.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferOrdering {
    /// May complete in any order relative to other unordered transfers on the same connection.
    Unordered,
    /// Completes only after every transfer issued before it on the same connection.
    Fenced,
}

/// When the far end may read what was written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryVisibility {
    /// Visible to the remote reader once the completion for this transfer is reaped.
    AfterCompletion,
    /// Visible only after a subsequent fenced transfer completes. The stronger guarantee, and the
    /// one a state handoff needs.
    AfterFence,
}

/// The contract a transfer declares about ordering and visibility. Both halves are required; there
/// is no default, because "whatever the adapter does" is exactly the answer that differs between
/// adapters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransferContract {
    pub ordering: TransferOrdering,
    pub visibility: MemoryVisibility,
}
