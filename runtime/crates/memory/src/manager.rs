// =============================================================================
// File: manager.rs
// Description: The memory manager contract of chapter 16 and the runtime that implements it over
//              registered spaces, admitted budgets, leases and one backend per space.
// Example: manager.allocate(AllocationRequest { .. })?
// =============================================================================

use crate::admission::{AdmissionControl, MemoryReservation, ReservationRequest};
use crate::backing::EvictionBacking;
use crate::error::{ArithmeticSite, MemoryRefusal, MemoryResult, SizeSubject, Subject};
use crate::host::{HostMemory, LeaseId};
use crate::identity::{
    BufferId, BufferLeaseId, EventId, LogicalStateBlockId, ReplicaSetGeneration,
    RepresentationGeneration, RepresentationId, ReservationId, StateReplicaId,
};
use crate::lease::{
    BufferLease, LeaseLedger, StagingPlan, TransferCost, TransferKind, TransferTicket,
};
use crate::paging::ResourceClass;
use crate::representation::{
    CoherenceState, PhysicalRepresentation, PhysicalShard, RepresentationSlot,
};
use crate::residency::{
    ExpectedContentIdentity, StateBlockPlacement, StateBlockResidency, TransitionContext,
};
use crate::space::{MemorySpaceDescriptor, MemorySpaceRegistry};
use crate::tier::{CrossTierReplicaPolicy, StateTierPolicy, TierDataMovement, TierRegistry};
use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU64;
use std::sync::Mutex;
use tenta_core_types::{MemorySpaceId, WriterEpoch};
use tenta_device::state::AlignmentRequirement;
use tenta_device::state::StateTierKind;
use tenta_tensor::AccessMode;

/// What a caller wants allocated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocationRequest {
    pub space: MemorySpaceId,
    pub class: ResourceClass,
    pub bytes: NonZeroU64,
    pub alignment: AlignmentRequirement,
    /// The reservation this allocation charges, if it holds one. `None` charges the unreserved
    /// capacity, which is refused if it would eat into somebody's reservation.
    pub reservation: Option<ReservationId>,
    pub access: AccessMode,
    /// The events that must complete before the lease may be released.
    pub protecting_events: Vec<EventId>,
}

/// Where a representation is being moved to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryTarget {
    pub tier: StateTierKind,
    pub space: MemorySpaceId,
}

/// How a move is to be done and out of whose budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MovePolicy {
    pub kind: TransferKind,
    /// The reservation the whole cost — payload and staging — is admitted against. There is no
    /// variant of this type without one: a move whose cost is not in somebody's plan is the
    /// hidden page-in chapter 42 forbids.
    pub reservation: ReservationId,
    pub staging: StagingPlan,
    pub access: AccessMode,
}

/// What a caller wants a recorded placement to become.
///
/// Deliberately not a whole placement: the manager builds the next one out of the recorded one, so
/// there is nothing here that could name a different block, replica, generation, tier or space.
/// Relabelling a placement is not refused — it cannot be expressed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlacementIntent {
    pub next: StateBlockResidency,
    pub identity: ExpectedContentIdentity,
    /// The one replica allowed to write this generation and the epoch it is fenced at.
    pub authoritative_writer: Option<(StateReplicaId, WriterEpoch)>,
    /// What stands behind the bytes if they go away. Whether a lease still protects them is not
    /// here: the manager asks its own ledger.
    pub backing: EvictionBacking,
}

/// What the manager can be asked about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResourceId {
    Buffer(BufferId),
    Representation(RepresentationId),
    StateBlock {
        block: LogicalStateBlockId,
        replica: StateReplicaId,
    },
}

/// Where a resource is and what is holding it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidencyInfo {
    pub resource: ResourceId,
    pub tier: StateTierKind,
    pub memory_space: MemorySpaceId,
    pub bytes: u64,
    pub leases: Vec<BufferLeaseId>,
    pub coherence: Option<CoherenceState>,
    pub residency: Option<StateBlockResidency>,
}

/// The memory manager of chapter 16.
///
/// `residency` returns a result rather than a bare value, which is the one departure from the
/// chapter's signature and it is deliberate: a resource nobody registered has no residency, and
/// answering with a default would be the unknown-variant defect in a different costume.
pub trait MemoryManager: Send + Sync {
    fn allocate(&self, request: AllocationRequest) -> MemoryResult<BufferLease>;

    fn move_representation(
        &self,
        representation: RepresentationId,
        target: MemoryTarget,
        policy: MovePolicy,
    ) -> MemoryResult<TransferTicket>;

    fn residency(&self, resource: ResourceId) -> MemoryResult<ResidencyInfo>;

    fn reserve(&self, request: ReservationRequest) -> MemoryResult<MemoryReservation>;
}

/// One backend that actually hands out bytes in one space.
///
/// The trait is what lets the P01 host pool become the allocator of one host-pageable space rather
/// than the runtime's whole idea of memory. It is deliberately small: identity, allocate, release,
/// and how much is out. Everything else — admission, leases, tiers, transfers — is above it.
pub trait SpaceAllocator: fmt::Debug + Send {
    fn space(&self) -> MemorySpaceId;

    /// Takes bytes under an identity the manager assigned.
    fn allocate(
        &mut self,
        buffer: BufferId,
        bytes: NonZeroU64,
        alignment: AlignmentRequirement,
    ) -> MemoryResult<()>;

    fn release(&mut self, buffer: BufferId) -> MemoryResult<u64>;
}

/// The P01 bounded host pool, as the allocator of one `HostPageable` space.
///
/// Its limit semantics are unchanged: the pool refuses at its own limit exactly as it did, and its
/// own tests still say so. What changed is who asks it — admission control refuses first, so the
/// pool's limit is now the second line rather than the only one.
#[derive(Debug)]
pub struct HostPageablePool {
    space: MemorySpaceId,
    memory: HostMemory,
    buffers: BTreeMap<BufferId, (LeaseId, u64)>,
}

impl HostPageablePool {
    /// Opens a host pool of `limit` bytes for one space.
    pub fn new(space: MemorySpaceId, limit: usize) -> MemoryResult<Self> {
        Ok(Self {
            space,
            memory: HostMemory::new(limit)?,
            buffers: BTreeMap::new(),
        })
    }

    /// The bytes of a buffer, for the callers that actually read and write them.
    pub fn read(&self, buffer: BufferId) -> MemoryResult<&[u8]> {
        let (lease, _) = self.buffers.get(&buffer).ok_or(MemoryRefusal::Unknown {
            subject: Subject::Buffer(buffer),
        })?;
        Ok(self.memory.read(*lease)?)
    }

    /// Writes into a buffer at an offset, with the host pool's own bounds check.
    pub fn write(&mut self, buffer: BufferId, offset: usize, source: &[u8]) -> MemoryResult<()> {
        let (lease, _) = self.buffers.get(&buffer).ok_or(MemoryRefusal::Unknown {
            subject: Subject::Buffer(buffer),
        })?;
        Ok(self.memory.write(*lease, offset, source)?)
    }
}

impl SpaceAllocator for HostPageablePool {
    fn space(&self) -> MemorySpaceId {
        self.space
    }

    fn allocate(
        &mut self,
        buffer: BufferId,
        bytes: NonZeroU64,
        _alignment: AlignmentRequirement,
    ) -> MemoryResult<()> {
        // The host pool allocates a `Vec<u8>`; it cannot honour an alignment stronger than the
        // allocator's own, and it does not pretend to. The manager has already refused any request
        // whose alignment the *space* does not declare, which is the check that is meaningful
        // here — this backend's space declares no kernel access at all.
        let size = usize::try_from(bytes.get()).map_err(|_| MemoryRefusal::Overflow {
            site: ArithmeticSite::ByteLength,
        })?;
        let lease = self.memory.allocate(size)?;
        self.buffers.insert(buffer, (lease, bytes.get()));
        Ok(())
    }

    fn release(&mut self, buffer: BufferId) -> MemoryResult<u64> {
        let (lease, bytes) = self.buffers.remove(&buffer).ok_or(MemoryRefusal::Unknown {
            subject: Subject::Buffer(buffer),
        })?;
        self.memory.release(lease)?;
        Ok(bytes)
    }
}

/// The allocation path, taken with the lock already held.
///
/// Both [`MemoryManager::allocate`] and [`MemoryManager::move_representation`] go through this, and
/// the second is why it exists: taking the lock twice inside one move opened a window in which a
/// concurrent caller could observe the leases and the event of a move that had not finished
/// deciding whether it was going to happen.
fn allocate_locked(
    state: &mut ManagerState,
    request: &AllocationRequest,
) -> MemoryResult<BufferLease> {
    let descriptor = state.spaces.get(request.space)?;
    if request.alignment.0 == 0 || !request.alignment.0.is_power_of_two() {
        return Err(MemoryRefusal::AlignmentNotPowerOfTwo {
            alignment: request.alignment.0,
        });
    }
    // A space whose kernels need 256-byte alignment does not become weaker because a caller asked
    // for 64. The requirement is read off the space's declaration, not off the request.
    if let Some(required) = descriptor.kernel_alignment()
        && request.alignment.0 < required
    {
        return Err(MemoryRefusal::AlignmentBelowSpaceRequirement {
            space: request.space,
            required,
            requested: request.alignment.0,
        });
    }
    if !state.pools.contains_key(&request.space) {
        return Err(MemoryRefusal::Unknown {
            subject: Subject::Space(request.space),
        });
    }
    // The class of the request and the class the reservation was admitted for have to agree. They
    // are two fields naming the same thing, and without this comparison a reservation admitted for
    // weights is spendable on state — which is the whole reason admission distinguishes them.
    if let Some(id) = request.reservation {
        let held = state.admission.reservation(id)?;
        if held.class() != request.class {
            return Err(MemoryRefusal::ResourceClassMismatch {
                reservation: id,
                expected: request.class,
                found: held.class(),
            });
        }
    }

    // Admission first. Nothing is allocated until the budget says the request can be served
    // without taking somebody else's reservation.
    state
        .admission
        .charge(request.space, request.bytes, request.reservation)?;

    let next = state
        .next_buffer
        .checked_add(1)
        .ok_or(MemoryRefusal::Overflow {
            site: ArithmeticSite::IdentityCounter,
        })?;
    let buffer = BufferId::new(next)?;
    let space = request.space;
    let bytes = request.bytes;
    let reservation = request.reservation;

    let allocated = state
        .pools
        .get_mut(&space)
        .ok_or(MemoryRefusal::Unknown {
            subject: Subject::Space(space),
        })
        .and_then(|pool| pool.allocate(buffer, bytes, request.alignment));
    if let Err(refusal) = allocated {
        // The backend refused after admission said yes. Give the budget back, or the space would
        // leak capacity every time a pool hit its own limit first.
        state.admission.refund(space, bytes.get(), reservation)?;
        return Err(refusal);
    }
    state.next_buffer = next;
    state
        .ledger
        .record_buffer(buffer, space, bytes.get(), reservation)?;
    state
        .charges
        .insert(buffer, (space, bytes.get(), reservation));
    state
        .ledger
        .take_lease(buffer, request.access, &request.protecting_events)
}

/// Everything a partially-issued move has already done, so the unwind knows what to give back.
#[derive(Debug)]
struct MoveProgress {
    event: EventId,
    source_lease: Option<BufferLease>,
    target_lease: Option<BufferLease>,
    staged: u64,
}

/// The already-checked inputs of one move, carried as a struct because there are a dozen of them
/// and a dozen positional arguments is its own kind of defect.
struct IssueMove {
    representation: RepresentationId,
    target: MemoryTarget,
    policy: MovePolicy,
    source_space: MemorySpaceId,
    source_buffer: BufferId,
    target_bytes: NonZeroU64,
    alignment: AlignmentRequirement,
    payload_bytes: u64,
    staging_bytes: u64,
    admitted: u64,
    generation: RepresentationGeneration,
    current: PhysicalRepresentation,
}

/// Reads what a move needs off the published representation, changing nothing.
fn resolve_move_source(
    state: &ManagerState,
    representation: RepresentationId,
) -> MemoryResult<(
    MemorySpaceId,
    u64,
    RepresentationGeneration,
    PhysicalRepresentation,
)> {
    let slot = state
        .representations
        .get(&representation)
        .ok_or(MemoryRefusal::Unknown {
            subject: Subject::Representation(representation),
        })?;
    let published = slot.read()?;
    let current = published.representation();
    let first = current.shards().first().ok_or(MemoryRefusal::Unknown {
        subject: Subject::Representation(representation),
    })?;
    Ok((
        first.memory_space,
        current.layout().byte_length,
        published.generation(),
        current.clone(),
    ))
}

/// The side-effecting half of a move. Every `?` here is unwound by [`unwind_move`].
fn issue_move(
    state: &mut ManagerState,
    progress: &mut MoveProgress,
    input: IssueMove,
) -> MemoryResult<TransferTicket> {
    let source_lease =
        state
            .ledger
            .take_lease(input.source_buffer, AccessMode::ReadOnly, &[progress.event])?;
    progress.source_lease = Some(source_lease.clone());

    // The staging half of the admitted cost is charged now and refunded when the ticket completes
    // or is abandoned. Charging it is what stops a second staged move from admitting against
    // bytes the first one is already using.
    if input.staging_bytes > 0 {
        let staging = NonZeroU64::new(input.staging_bytes).ok_or(MemoryRefusal::ZeroSize {
            subject: SizeSubject::Transfer,
        })?;
        state
            .admission
            .charge(input.target.space, staging, Some(input.policy.reservation))?;
        progress.staged = input.staging_bytes;
    }

    let target_lease = allocate_locked(
        state,
        &AllocationRequest {
            space: input.target.space,
            class: state
                .admission
                .reservation(input.policy.reservation)?
                .class(),
            bytes: input.target_bytes,
            alignment: input.alignment,
            reservation: Some(input.policy.reservation),
            access: input.policy.access,
            protecting_events: vec![progress.event],
        },
    )?;
    progress.target_lease = Some(target_lease.clone());

    let ticket = state.ledger.issue_transfer(
        input.policy.kind,
        input.source_space,
        input.target.space,
        source_lease.id(),
        target_lease.id(),
        progress.event,
        TransferCost {
            payload_bytes: input.payload_bytes,
            staging: input.policy.staging,
            reservation: input.policy.reservation,
            admitted_bytes: input.admitted,
        },
    )?;

    // The representation is republished as `Migrating` at the generation it was read from, so a
    // reader that looks while the copy is in flight sees a complete value saying so. Losing this
    // compare-and-swap means somebody else published first, and the whole move unwinds.
    let migrating = input.current.with_coherence(
        CoherenceState::Migrating {
            ticket: ticket.id(),
        },
        &state.spaces,
    )?;
    let slot = state
        .representations
        .get(&input.representation)
        .ok_or(MemoryRefusal::Unknown {
            subject: Subject::Representation(input.representation),
        })?;
    slot.publish(input.generation, migrating)?;
    Ok(ticket)
}

/// Gives back everything a failed move had taken.
///
/// Deliberately infallible in effect: an unwind that could itself refuse would leave the leak it
/// exists to prevent. Each step is attempted and its own refusal ignored, because the only way a
/// step can refuse here is if it never happened.
fn unwind_move(
    state: &mut ManagerState,
    progress: &MoveProgress,
    target_space: MemorySpaceId,
    reservation: ReservationId,
) {
    if let Some(lease) = &progress.target_lease {
        let _ = undo_allocation(state, lease);
    }
    if progress.staged > 0 {
        let _ = state
            .admission
            .refund(target_space, progress.staged, Some(reservation));
    }
    if let Some(lease) = &progress.source_lease {
        let _ = state.ledger.force_release_lease(lease.id());
    }
    let _ = state.ledger.abandon_event(progress.event);
}

/// Undoes an allocation made moments ago by an operation that is now failing.
fn undo_allocation(state: &mut ManagerState, lease: &BufferLease) -> MemoryResult<()> {
    let buffer = lease.buffer();
    state.ledger.force_release_lease(lease.id())?;
    state.ledger.release_buffer(buffer)?;
    let (space, bytes, reservation) =
        state
            .charges
            .remove(&buffer)
            .ok_or(MemoryRefusal::Unknown {
                subject: Subject::Buffer(buffer),
            })?;
    if let Some(pool) = state.pools.get_mut(&space) {
        pool.release(buffer)?;
    }
    state.admission.refund(space, bytes, reservation)
}

#[derive(Debug)]
struct ManagerState {
    spaces: MemorySpaceRegistry,
    tiers: TierRegistry,
    admission: AdmissionControl,
    state_policy: StateTierPolicy,
    ledger: LeaseLedger,
    pools: BTreeMap<MemorySpaceId, Box<dyn SpaceAllocator>>,
    representations: BTreeMap<RepresentationId, RepresentationSlot>,
    representation_buffers: BTreeMap<RepresentationId, BufferId>,
    placements: BTreeMap<(LogicalStateBlockId, StateReplicaId), StateBlockPlacement>,
    placement_buffers: BTreeMap<(LogicalStateBlockId, StateReplicaId), BufferId>,
    charges: BTreeMap<BufferId, (MemorySpaceId, u64, Option<ReservationId>)>,
    next_buffer: u64,
}

/// The memory runtime: spaces, tiers, budgets, leases and one backend per space.
#[derive(Debug)]
pub struct RuntimeMemoryManager {
    state: Mutex<ManagerState>,
}

impl RuntimeMemoryManager {
    /// Opens a manager over registered spaces, tiers and the state tier policy it will enforce.
    ///
    /// The policy is required rather than installable, and that is the point: a manager that could
    /// be opened without one would place state blocks wherever it was asked to until somebody
    /// remembered to hand it a policy. `record_placement` consults it on every placement.
    pub fn new(
        spaces: MemorySpaceRegistry,
        tiers: TierRegistry,
        state_policy: StateTierPolicy,
    ) -> MemoryResult<Self> {
        let admission = AdmissionControl::over(&spaces)?;
        Ok(Self {
            state: Mutex::new(ManagerState {
                spaces,
                tiers,
                admission,
                state_policy,
                ledger: LeaseLedger::new(),
                pools: BTreeMap::new(),
                representations: BTreeMap::new(),
                representation_buffers: BTreeMap::new(),
                placements: BTreeMap::new(),
                placement_buffers: BTreeMap::new(),
                charges: BTreeMap::new(),
                next_buffer: 0,
            }),
        })
    }

    fn locked(&self) -> MemoryResult<std::sync::MutexGuard<'_, ManagerState>> {
        // Poison is a refusal, not something to absorb. `allocate` runs charge, backend, record
        // and lease under one lock, so a panic between the charge and the record leaves capacity
        // committed to a buffer that does not exist. Answering as if nothing had happened loses
        // those bytes silently and for ever, which is worse than refusing every later call.
        //
        // `RepresentationSlot` is the opposite case and keeps absorbing poison: a whole `Arc` is
        // swapped there, so a panicking publisher leaves the previous complete value in place.
        self.state.lock().map_err(|_| MemoryRefusal::StatePoisoned)
    }

    /// Panics while holding the lock, so the refusal above has a test that reaches it.
    ///
    /// There is no honest way to poison a `Mutex` from outside the type that owns it, and a
    /// fail-closed path nothing exercises is a path that can be deleted without a failure.
    #[cfg(test)]
    fn poison_for_test(&self) {
        let _guard = self.state.lock().expect("not poisoned yet");
        panic!("deliberate panic while holding the manager's lock, to poison it");
    }

    /// Installs the backend that hands out bytes in one space.
    pub fn install_pool(&self, pool: Box<dyn SpaceAllocator>) -> MemoryResult<()> {
        let mut state = self.locked()?;
        let space = pool.space();
        state.spaces.get(space)?;
        if state.pools.contains_key(&space) {
            return Err(MemoryRefusal::Duplicate {
                subject: Subject::Space(space),
            });
        }
        state.pools.insert(space, pool);
        Ok(())
    }

    /// Opens an event a lease can wait on.
    pub fn open_event(&self) -> MemoryResult<EventId> {
        self.locked()?.ledger.open_event()
    }

    /// Signals that an event has completed.
    pub fn complete_event(&self, event: EventId) -> MemoryResult<()> {
        self.locked()?.ledger.complete_event(event)
    }

    /// Releases a lease, refusing while any of its events is outstanding.
    pub fn release_lease(&self, lease: BufferLeaseId) -> MemoryResult<()> {
        self.locked()?.ledger.release_lease(lease)
    }

    /// Releases a buffer, refusing while a lease still holds it, and refunding what it cost.
    pub fn release_buffer(&self, buffer: BufferId) -> MemoryResult<()> {
        let mut state = self.locked()?;
        // The refusal comes first and nothing is refunded on it: a refused release must leave the
        // budget exactly as it was, or a caller could free a buffer by asking twice.
        state.ledger.release_buffer(buffer)?;
        let (space, bytes, reservation) =
            state
                .charges
                .remove(&buffer)
                .ok_or(MemoryRefusal::Unknown {
                    subject: Subject::Buffer(buffer),
                })?;
        let pool = state.pools.get_mut(&space).ok_or(MemoryRefusal::Unknown {
            subject: Subject::Space(space),
        })?;
        pool.release(buffer)?;
        state.admission.refund(space, bytes, reservation)
    }

    /// Registers a representation and the buffer holding it.
    pub fn register_representation(
        &self,
        representation: PhysicalRepresentation,
        buffer: BufferId,
    ) -> MemoryResult<RepresentationGeneration> {
        let mut state = self.locked()?;
        let id = representation.id();
        if state.representations.contains_key(&id) {
            return Err(MemoryRefusal::Duplicate {
                subject: Subject::Representation(id),
            });
        }
        state.ledger.buffer_charge(buffer)?;
        let slot = RepresentationSlot::new(representation);
        let generation = slot.read()?.generation();
        state.representations.insert(id, slot);
        state.representation_buffers.insert(id, buffer);
        Ok(generation)
    }

    /// The published representation as it stands.
    pub fn published_representation(
        &self,
        representation: RepresentationId,
    ) -> MemoryResult<(RepresentationGeneration, PhysicalRepresentation)> {
        let state = self.locked()?;
        let slot = state
            .representations
            .get(&representation)
            .ok_or(MemoryRefusal::Unknown {
                subject: Subject::Representation(representation),
            })?;
        let published = slot.read()?;
        Ok((published.generation(), published.representation().clone()))
    }

    /// Records a placement and the buffer that holds its bytes.
    ///
    /// The buffer is required rather than optional: it is what the ledger is asked about when a
    /// transition needs to know whether anything still protects the bytes, and a placement with no
    /// buffer would have to be given a fabricated answer.
    pub fn record_placement(
        &self,
        placement: StateBlockPlacement,
        buffer: BufferId,
    ) -> MemoryResult<()> {
        let mut state = self.locked()?;
        // The policy is consulted before anything is recorded. It used to be validated at
        // construction and then read by nothing at all, which made a placement into a forbidden
        // tier refused by nobody.
        state.state_policy.require_allowed(placement.tier())?;
        state
            .tiers
            .get(placement.tier())?
            .require_contains(placement.memory_space())?;
        let (space, _, _) = state.ledger.buffer_charge(buffer)?;
        if space != placement.memory_space() {
            return Err(MemoryRefusal::SpaceMismatch {
                expected: placement.memory_space(),
                found: space,
            });
        }
        let key = (placement.block(), placement.replica());
        if state.placements.contains_key(&key) {
            return Err(MemoryRefusal::Duplicate {
                subject: Subject::Placement {
                    block: key.0,
                    replica: key.1,
                },
            });
        }
        // The cross-tier replica policy, counted over the placements this manager holds for the
        // block. Nothing consulted it before: a policy of `Single` did not stop a second replica.
        let allowed_replicas = match state.state_policy.replica_policy() {
            CrossTierReplicaPolicy::Single => 1,
            CrossTierReplicaPolicy::AtMost { replicas } => replicas.get(),
        };
        let existing = u64::try_from(
            state
                .placements
                .keys()
                .filter(|(block, _)| *block == key.0)
                .count(),
        )
        .map_err(|_| MemoryRefusal::Overflow {
            site: ArithmeticSite::ReplicaCount,
        })?;
        if existing >= allowed_replicas {
            return Err(MemoryRefusal::StateTierPolicyViolated {
                block: key.0,
                allowed_replicas,
                found_replicas: existing.saturating_add(1),
            });
        }
        state.placements.insert(key, placement);
        state.placement_buffers.insert(key, buffer);
        Ok(())
    }

    /// Moves a recorded placement to another residency and publishes it, or refuses.
    ///
    /// This is the only integrated path, and it does three things a caller cannot do for itself:
    ///
    /// - it looks the transition up in [`crate::residency::RESIDENCY_TRANSITIONS`], so a residency
    ///   pair outside the table is refused here and not merely in a unit test of the placement;
    /// - it builds the [`TransitionContext`] from **its own** ledger, so `NoActiveLease` is decided
    ///   by the party that knows rather than by whoever is asking;
    /// - it advances the generation itself, so there is no candidate to substitute — a publication
    ///   moves a placement forward and cannot replace it with another one.
    ///
    /// The loser of a race gets [`MemoryRefusal::PublicationStale`] carrying both generations.
    pub fn publish_placement(
        &self,
        block: LogicalStateBlockId,
        replica: StateReplicaId,
        expected: ReplicaSetGeneration,
        intent: PlacementIntent,
    ) -> MemoryResult<ReplicaSetGeneration> {
        let mut state = self.locked()?;
        let key = (block, replica);
        let current = state
            .placements
            .get(&key)
            .cloned()
            .ok_or(MemoryRefusal::Unknown {
                subject: Subject::Placement { block, replica },
            })?;
        if current.set_generation() != expected {
            return Err(MemoryRefusal::PublicationStale {
                expected: expected.get(),
                observed: current.set_generation().get(),
            });
        }
        let buffer = *state
            .placement_buffers
            .get(&key)
            .ok_or(MemoryRefusal::Unknown {
                subject: Subject::Placement { block, replica },
            })?;
        let observation = state.ledger.observe(buffer)?;
        let context =
            TransitionContext::observed(intent.authoritative_writer, observation, intent.backing);
        let moved = current.transition(intent.next, intent.identity, &context)?;
        let published = moved.with_next_set_generation()?;
        let generation = published.set_generation();
        state.placements.insert(key, published);
        Ok(generation)
    }

    /// The placement as recorded.
    pub fn placement(
        &self,
        block: LogicalStateBlockId,
        replica: StateReplicaId,
    ) -> MemoryResult<StateBlockPlacement> {
        let state = self.locked()?;
        state
            .placements
            .get(&(block, replica))
            .cloned()
            .ok_or(MemoryRefusal::Unknown {
                subject: Subject::Placement { block, replica },
            })
    }

    /// Finishes a transfer: publishes the moved representation, then retires its event, then
    /// releases what the ticket held.
    ///
    /// The order is the fix for a real bug. Completing the event first made a lost compare-and-swap
    /// unrecoverable: the event was retired, the call returned `Err`, nothing was released, and a
    /// retry got `EventAlreadyCompleted` for ever. The publication is the only fallible step that
    /// can lose a race, so it goes first and nothing is retired until it has won.
    pub fn complete_transfer(
        &self,
        ticket: &TransferTicket,
        representation: RepresentationId,
        expected: RepresentationGeneration,
        moved: PhysicalRepresentation,
    ) -> MemoryResult<RepresentationGeneration> {
        let mut state = self.locked()?;
        let generation = {
            let slot =
                state
                    .representations
                    .get(&representation)
                    .ok_or(MemoryRefusal::Unknown {
                        subject: Subject::Representation(representation),
                    })?;
            slot.publish(expected, moved)?
        };
        state.ledger.complete_event(ticket.event())?;
        state.ledger.release_lease(ticket.source_lease())?;
        state.ledger.release_lease(ticket.target_lease())?;
        // The staging half of the admitted cost was charged when the ticket was issued and is
        // given back now that nothing is staged any more. The payload half stays charged: it is
        // the target buffer, which still exists.
        let staging = ticket.cost().staging.bytes();
        if staging > 0 {
            state
                .admission
                .refund(ticket.target(), staging, Some(ticket.cost().reservation))?;
        }
        Ok(generation)
    }

    /// Abandons a transfer that will not be completed, giving back everything it held.
    ///
    /// Without this a caller that decides not to finish a move has no way to release the leases:
    /// the ordinary release refuses while the event is outstanding, and the event is never coming.
    pub fn abandon_transfer(&self, ticket: &TransferTicket) -> MemoryResult<()> {
        let mut state = self.locked()?;
        state.ledger.abandon_event(ticket.event())?;
        state.ledger.force_release_lease(ticket.source_lease())?;
        state.ledger.force_release_lease(ticket.target_lease())?;
        let staging = ticket.cost().staging.bytes();
        if staging > 0 {
            state
                .admission
                .refund(ticket.target(), staging, Some(ticket.cost().reservation))?;
        }
        Ok(())
    }

    /// Carves a space into its three pools against this manager's own admission control.
    ///
    /// This is the only carving that binds: [`crate::allocator::SpacePools::carve`] charges whatever admission
    /// control it is handed, and the one that matters is the manager's. The bytes the pools hold
    /// stop being available to [`MemoryManager::allocate`] the moment this returns, so the space's
    /// capacity is spent once rather than twice.
    pub fn carve_pools(
        &self,
        space: MemorySpaceId,
        blocks: Vec<crate::allocator::BlockAllocator>,
        arena_bytes: u64,
        weight_bytes: u64,
        region: crate::identity::ExecutionRegionId,
    ) -> MemoryResult<crate::allocator::SpacePools> {
        let mut state = self.locked()?;
        let descriptor = state.spaces.get(space)?.clone();
        crate::allocator::SpacePools::carve(
            &descriptor,
            &mut state.admission,
            blocks,
            arena_bytes,
            weight_bytes,
            region,
        )
    }

    /// What it costs to move data in or out of a tier, derived from the spaces behind it.
    ///
    /// The manager takes the tier registry by value, so without this the derivation would be
    /// unreachable from the only object a planner is given. It refuses exactly as the tier does:
    /// a space that declared no bandwidth or latency is named, and nothing is invented for it.
    pub fn tier_data_movement(&self, tier: StateTierKind) -> MemoryResult<TierDataMovement> {
        let state = self.locked()?;
        state.tiers.get(tier)?.data_movement(&state.spaces)
    }

    /// The descriptor of a space, for callers that want to read a property off it.
    pub fn space(&self, space: MemorySpaceId) -> MemoryResult<MemorySpaceDescriptor> {
        Ok(self.locked()?.spaces.get(space)?.clone())
    }

    /// How much of a space is available to a caller holding no reservation.
    pub fn unreserved_available(&self, space: MemorySpaceId) -> MemoryResult<u64> {
        self.locked()?.admission.unreserved_available(space)
    }

    /// What is left of one reservation, which is how a caller sees whether a failed operation gave
    /// back what it had charged.
    pub fn reservation_remaining(&self, reservation: ReservationId) -> MemoryResult<u64> {
        Ok(self
            .locked()?
            .admission
            .reservation(reservation)?
            .remaining())
    }
}

impl MemoryManager for RuntimeMemoryManager {
    fn allocate(&self, request: AllocationRequest) -> MemoryResult<BufferLease> {
        let mut state = self.locked()?;
        allocate_locked(&mut state, &request)
    }

    fn move_representation(
        &self,
        representation: RepresentationId,
        target: MemoryTarget,
        policy: MovePolicy,
    ) -> MemoryResult<TransferTicket> {
        // One critical section, start to finish. The lock was previously dropped in the middle so
        // that the public `allocate` could be reused, which widened a window that already leaked:
        // a failure after the source lease was taken left that lease alive with its id known to
        // nobody, and the source buffer could never be released again.
        let mut state = self.locked()?;
        let (source_space, payload_bytes, generation, current) =
            resolve_move_source(&state, representation)?;

        // --- checks, none of which changes anything ---------------------------------------
        let tier = state.tiers.get(target.tier)?;
        tier.require_contains(target.space)?;
        tier.admit_transfer(payload_bytes)?;
        // The target allocation is aligned the way the *tier* states, which construction already
        // compared against every space behind it.
        let alignment = tier.alignment();

        let held = state.admission.reservation(policy.reservation)?;
        if held.space() != target.space {
            return Err(MemoryRefusal::ReservationSpaceMismatch {
                reservation: policy.reservation,
                expected: target.space,
                found: held.space(),
            });
        }
        let staging_bytes = policy.staging.bytes();
        let admitted = payload_bytes
            .checked_add(staging_bytes)
            .ok_or(MemoryRefusal::Overflow {
                site: ArithmeticSite::TransferCost,
            })?;
        // Payload and staging are admitted together against the one reservation, and both are
        // charged below. Admitting the sum and charging only the payload — which is what this did
        // before — let two staged moves each pass a check neither of them was paying for.
        state
            .admission
            .admit_against(policy.reservation, admitted)?;

        let source_buffer =
            *state
                .representation_buffers
                .get(&representation)
                .ok_or(MemoryRefusal::Unknown {
                    subject: Subject::Representation(representation),
                })?;
        let target_bytes = NonZeroU64::new(payload_bytes).ok_or(MemoryRefusal::ZeroSize {
            subject: SizeSubject::Transfer,
        })?;

        // --- side effects, each with its unwind -------------------------------------------
        let event = state.ledger.open_event()?;
        let mut progress = MoveProgress {
            event,
            source_lease: None,
            target_lease: None,
            staged: 0,
        };
        let outcome = issue_move(
            &mut state,
            &mut progress,
            IssueMove {
                representation,
                target,
                policy,
                source_space,
                source_buffer,
                target_bytes,
                alignment,
                payload_bytes,
                staging_bytes,
                admitted,
                generation,
                current,
            },
        );
        match outcome {
            Ok(ticket) => Ok(ticket),
            Err(refusal) => {
                unwind_move(&mut state, &progress, target.space, policy.reservation);
                Err(refusal)
            }
        }
    }

    fn residency(&self, resource: ResourceId) -> MemoryResult<ResidencyInfo> {
        let state = self.locked()?;
        match resource {
            ResourceId::Buffer(buffer) => {
                let (space, bytes, _) = state.ledger.buffer_charge(buffer)?;
                let tier = state.tiers.tier_of(space)?;
                Ok(ResidencyInfo {
                    resource,
                    tier,
                    memory_space: space,
                    bytes,
                    leases: state.ledger.leases_for(buffer),
                    coherence: None,
                    residency: None,
                })
            }
            ResourceId::Representation(id) => {
                let slot = state
                    .representations
                    .get(&id)
                    .ok_or(MemoryRefusal::Unknown {
                        subject: Subject::Representation(id),
                    })?;
                let published = slot.read()?;
                let current = published.representation();
                let first: &PhysicalShard =
                    current.shards().first().ok_or(MemoryRefusal::Unknown {
                        subject: Subject::Representation(id),
                    })?;
                let buffer = state.representation_buffers.get(&id).copied();
                Ok(ResidencyInfo {
                    resource,
                    tier: first.tier,
                    memory_space: first.memory_space,
                    bytes: current.layout().byte_length,
                    leases: buffer
                        .map(|buffer| state.ledger.leases_for(buffer))
                        .unwrap_or_default(),
                    coherence: Some(current.coherence()),
                    residency: None,
                })
            }
            ResourceId::StateBlock { block, replica } => {
                let key = (block, replica);
                let placement = state.placements.get(&key).ok_or(MemoryRefusal::Unknown {
                    subject: Subject::Placement { block, replica },
                })?;
                // Answered off the same ledger `publish_placement` decides an eviction against.
                // A literal `bytes: 0` with an empty lease list used to stand here, which told a
                // caller asking "may this block go?" that nothing was holding it while the
                // publication path — reading the same ledger — refused for exactly that reason.
                let buffer = *state
                    .placement_buffers
                    .get(&key)
                    .ok_or(MemoryRefusal::Unknown {
                        subject: Subject::Placement { block, replica },
                    })?;
                let (_, bytes, _) = state.ledger.buffer_charge(buffer)?;
                Ok(ResidencyInfo {
                    resource,
                    tier: placement.tier(),
                    memory_space: placement.memory_space(),
                    bytes,
                    leases: state.ledger.leases_for(buffer),
                    coherence: None,
                    residency: Some(placement.residency()),
                })
            }
        }
    }

    fn reserve(&self, request: ReservationRequest) -> MemoryResult<MemoryReservation> {
        self.locked()?.admission.reserve(request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backing::EvictionBacking;
    use crate::identity::{ContentGeneration, ReplicaSetGeneration};
    use crate::representation::{PhysicalLayout, StorageEncodingRef};
    use crate::residency::{ExpectedContentIdentity, SealComponent, StateBlockPlacement};
    use crate::space::{DurabilityClass, KernelAccess, MemorySpaceDescriptor};
    use crate::tier::StateTierCapability;
    use std::sync::Arc;
    use tenta_core_types::{ContentHash, SchemaId, TensorId, TensorVersion};
    use tenta_device::state::StateLayoutClass;

    fn space_id(raw: u64) -> MemorySpaceId {
        MemorySpaceId::new(raw).expect("non-zero")
    }

    fn bytes(raw: u64) -> NonZeroU64 {
        NonZeroU64::new(raw).expect("non-zero")
    }

    /// Two spaces: a host-pageable one with no kernel access, and a device-local one that declares
    /// 256-byte kernel access.
    fn manager_without_pools() -> Arc<RuntimeMemoryManager> {
        manager_without_pools_with_policy(CrossTierReplicaPolicy::AtMost {
            replicas: NonZeroU64::new(2).expect("non-zero"),
        })
    }

    fn manager_without_pools_with_policy(
        replicas: CrossTierReplicaPolicy,
    ) -> Arc<RuntimeMemoryManager> {
        let mut spaces = MemorySpaceRegistry::new();
        spaces
            .register(
                MemorySpaceDescriptor::new(space_id(1), bytes(1 << 16))
                    .with_durability(DurabilityClass::Volatile),
            )
            .expect("host space");
        spaces
            .register(
                MemorySpaceDescriptor::new(space_id(2), bytes(1 << 16))
                    .with_durability(DurabilityClass::Volatile)
                    .with_kernel_access(KernelAccess {
                        access: AccessMode::ReadWrite,
                        alignment: AlignmentRequirement(256),
                    }),
            )
            .expect("device space");
        let mut tiers = TierRegistry::new();
        tiers
            .register(
                StateTierCapability::declare(
                    StateTierKind::HostPageable,
                    vec![space_id(1)],
                    DurabilityClass::Volatile,
                    AlignmentRequirement(64),
                    None,
                    &spaces,
                )
                .expect("host tier"),
            )
            .expect("first");
        tiers
            .register(
                StateTierCapability::declare(
                    StateTierKind::DeviceLocal,
                    vec![space_id(2)],
                    DurabilityClass::Volatile,
                    AlignmentRequirement(256),
                    None,
                    &spaces,
                )
                .expect("device tier"),
            )
            .expect("second");
        let policy = state_policy(&tiers, replicas);
        Arc::new(
            RuntimeMemoryManager::new(spaces, tiers, policy)
                .expect("a manager over registered spaces"),
        )
    }

    /// The state tier policy the test managers enforce: device-local and host-pageable are allowed
    /// and nothing else is, so a placement into a third tier has something to be refused by.
    fn state_policy(tiers: &TierRegistry, replicas: CrossTierReplicaPolicy) -> StateTierPolicy {
        StateTierPolicy::declare(
            vec![StateTierKind::DeviceLocal, StateTierKind::HostPageable],
            vec![StateTierKind::DeviceLocal],
            crate::tier::MinimumHotResidency { blocks: 1 },
            crate::tier::StatePrefetchPolicy::OnDemand,
            crate::tier::StateEvictionPolicy::LeastRecentlyUsed,
            crate::tier::StateWritebackPolicy::OnEviction,
            replicas,
            DurabilityClass::Volatile,
            tiers,
        )
        .expect("both tiers are registered and volatile")
    }

    /// A manager whose state tier policy carries the given cross-tier replica rule.
    fn manager_with_policy(replicas: CrossTierReplicaPolicy) -> Arc<RuntimeMemoryManager> {
        let manager = manager_without_pools_with_policy(replicas);
        manager
            .install_pool(Box::new(
                HostPageablePool::new(space_id(1), 1 << 15).expect("a host pool"),
            ))
            .expect("host pool");
        manager
            .install_pool(Box::new(
                HostPageablePool::new(space_id(2), 1 << 16).expect("a second host pool"),
            ))
            .expect("device pool");
        manager
    }

    fn manager() -> Arc<RuntimeMemoryManager> {
        let manager = manager_without_pools();
        // The host pool is deliberately smaller than the space it backs, so that the two limits
        // can be told apart: admission refuses first, and the backend's own limit is the second
        // line rather than the only one.
        manager
            .install_pool(Box::new(
                HostPageablePool::new(space_id(1), 1 << 15).expect("a host pool"),
            ))
            .expect("host pool");
        manager
            .install_pool(Box::new(
                HostPageablePool::new(space_id(2), 1 << 16).expect("a second host pool"),
            ))
            .expect("device pool");
        manager
    }

    /// A manager whose device-space pool is far smaller than the space admits, so the backend can
    /// be made to refuse after admission has already said yes.
    fn leaky_manager() -> Arc<RuntimeMemoryManager> {
        let manager = manager_without_pools();
        manager
            .install_pool(Box::new(
                HostPageablePool::new(space_id(1), 1 << 15).expect("a host pool"),
            ))
            .expect("host pool");
        manager
            .install_pool(Box::new(
                HostPageablePool::new(space_id(2), 1_024).expect("a tiny device pool"),
            ))
            .expect("device pool");
        manager
    }

    fn request(space: u64, size: u64, alignment: u32) -> AllocationRequest {
        AllocationRequest {
            space: space_id(space),
            class: ResourceClass::State,
            bytes: bytes(size),
            alignment: AlignmentRequirement(alignment),
            reservation: None,
            access: AccessMode::ReadWrite,
            protecting_events: Vec::new(),
        }
    }

    fn hash(name: &str, byte: u8) -> ContentHash {
        ContentHash::new(SchemaId::new(name, 1).expect("canonical"), [byte; 32])
    }

    fn representation(id: u64, space: u64, tier: StateTierKind) -> PhysicalRepresentation {
        representation_of(id, space, tier, 1_024)
    }

    fn representation_of(
        id: u64,
        space: u64,
        tier: StateTierKind,
        byte_length: u64,
    ) -> PhysicalRepresentation {
        let mut spaces = MemorySpaceRegistry::new();
        for raw in 1..=2 {
            spaces
                .register(
                    MemorySpaceDescriptor::new(space_id(raw), bytes(1 << 16))
                        .with_durability(DurabilityClass::Volatile),
                )
                .expect("distinct");
        }
        PhysicalRepresentation::build(
            RepresentationId::new(id).expect("non-zero"),
            TensorId::new(1).expect("non-zero"),
            TensorVersion::initial(),
            PhysicalLayout {
                class: StateLayoutClass::Contiguous,
                alignment: AlignmentRequirement(1),
                byte_length,
            },
            StorageEncodingRef::new(hash("state-encoding-profile", 9), 1),
            vec![PhysicalShard {
                index: 0,
                tier,
                memory_space: space_id(space),
                byte_offset: 0,
                byte_length,
            }],
            CoherenceState::Exclusive,
            &spaces,
        )
        .expect("a well-formed representation")
    }

    #[test]
    fn an_allocation_weaker_than_the_space_requires_is_refused() {
        let manager = manager();
        assert_eq!(
            manager.allocate(request(2, 512, 64)),
            Err(MemoryRefusal::AlignmentBelowSpaceRequirement {
                space: space_id(2),
                required: 256,
                requested: 64,
            })
        );
        assert_eq!(
            manager.allocate(request(2, 512, 96)),
            Err(MemoryRefusal::AlignmentNotPowerOfTwo { alignment: 96 })
        );
        assert!(manager.allocate(request(2, 512, 256)).is_ok());
        // A space with no pool installed allocates nothing, and a space nobody registered is a
        // different refusal from one whose pool is missing only in that it names the space.
        assert!(matches!(
            manager.allocate(request(9, 512, 1)),
            Err(MemoryRefusal::Unknown { .. })
        ));
    }

    #[test]
    fn the_host_pool_backs_one_space_and_admission_refuses_before_it() {
        let manager = manager();
        // Reserve most of the host space, then ask for more than what is left without a
        // reservation. The refusal is the admission control's, and the host pool never sees it.
        let held = manager
            .reserve(ReservationRequest {
                space: space_id(1),
                bytes: bytes(60_000),
                class: ResourceClass::State,
            })
            .expect("available");

        // A reservation admitted for one class is not capacity for another. Without this the
        // request's class was taken and discarded, and a weights reservation was spendable on
        // state — which is the only thing admission distinguishes classes for.
        assert_eq!(
            manager.allocate(AllocationRequest {
                class: ResourceClass::Weights,
                reservation: Some(held.id()),
                ..request(1, 1_024, 1)
            }),
            Err(MemoryRefusal::ResourceClassMismatch {
                reservation: held.id(),
                expected: ResourceClass::Weights,
                found: ResourceClass::State,
            })
        );
        assert_eq!(
            manager.allocate(request(1, 6_000, 1)),
            Err(MemoryRefusal::ReservationViolated {
                space: space_id(1),
                requested: 6_000,
                available: 5_536,
            })
        );
        // Under the reservation, the same bytes are fine.
        let lease = manager
            .allocate(AllocationRequest {
                reservation: Some(held.id()),
                ..request(1, 6_000, 1)
            })
            .expect("the reservation covers it");
        assert_eq!(lease.space(), space_id(1));

        // And the P01 pool's own limit is still the second line: the reservation lets a caller
        // ask for more than the pool has, and the pool refuses without the budget leaking.
        let before = manager.unreserved_available(space_id(1)).expect("known");
        let over = manager.allocate(AllocationRequest {
            reservation: Some(held.id()),
            ..request(1, 40_000, 1)
        });
        assert!(matches!(over, Err(MemoryRefusal::HostPool(_))), "{over:?}");
        assert_eq!(
            manager.unreserved_available(space_id(1)).expect("known"),
            before,
            "a refused allocation refunds what admission charged"
        );
    }

    #[test]
    fn a_buffer_is_not_freed_while_a_lease_holds_it() {
        let manager = manager();
        let event = manager.open_event().expect("an event");
        let lease = manager
            .allocate(AllocationRequest {
                protecting_events: vec![event],
                ..request(1, 4_096, 1)
            })
            .expect("room");
        let buffer = lease.buffer();
        let before = manager.unreserved_available(space_id(1)).expect("known");

        assert_eq!(
            manager.release_buffer(buffer),
            Err(MemoryRefusal::ReleaseBlockedByLease {
                buffer,
                lease: lease.id()
            })
        );
        // The refused release changed nothing: the budget is untouched.
        assert_eq!(
            manager.unreserved_available(space_id(1)).expect("known"),
            before
        );
        assert_eq!(
            manager.release_lease(lease.id()),
            Err(MemoryRefusal::LeaseProtectedByEvent {
                lease: lease.id(),
                event
            })
        );
        manager.complete_event(event).expect("pending");
        manager.release_lease(lease.id()).expect("completed");
        manager.release_buffer(buffer).expect("nothing holds it");
        assert_eq!(
            manager.unreserved_available(space_id(1)).expect("known"),
            before + 4_096
        );
    }

    #[test]
    fn a_move_without_a_reservation_covering_its_cost_is_refused() {
        let manager = manager();
        let lease = manager.allocate(request(1, 1_024, 1)).expect("room");
        let representation = representation(1, 1, StateTierKind::HostPageable);
        manager
            .register_representation(representation, lease.buffer())
            .expect("a fresh representation");

        // A reservation on the wrong space.
        let wrong = manager
            .reserve(ReservationRequest {
                space: space_id(1),
                bytes: bytes(4_096),
                class: ResourceClass::State,
            })
            .expect("available");
        assert_eq!(
            manager.move_representation(
                RepresentationId::new(1).expect("non-zero"),
                MemoryTarget {
                    tier: StateTierKind::DeviceLocal,
                    space: space_id(2),
                },
                MovePolicy {
                    kind: TransferKind::Migration,
                    reservation: wrong.id(),
                    staging: StagingPlan::None,
                    access: AccessMode::WriteOnly,
                },
            ),
            Err(MemoryRefusal::ReservationSpaceMismatch {
                reservation: wrong.id(),
                expected: space_id(2),
                found: space_id(1),
            })
        );

        // A reservation on the right space that does not cover payload plus staging.
        let tight = manager
            .reserve(ReservationRequest {
                space: space_id(2),
                bytes: bytes(1_024),
                class: ResourceClass::State,
            })
            .expect("available");
        assert_eq!(
            manager.move_representation(
                RepresentationId::new(1).expect("non-zero"),
                MemoryTarget {
                    tier: StateTierKind::DeviceLocal,
                    space: space_id(2),
                },
                MovePolicy {
                    kind: TransferKind::Migration,
                    reservation: tight.id(),
                    staging: StagingPlan::Through {
                        space: space_id(1),
                        bytes: 512,
                    },
                    access: AccessMode::WriteOnly,
                },
            ),
            Err(MemoryRefusal::TransferCostNotReserved {
                reservation: tight.id(),
                required: 1_536,
                remaining: 1_024,
            })
        );

        // A target space the target tier does not contain.
        assert_eq!(
            manager.move_representation(
                RepresentationId::new(1).expect("non-zero"),
                MemoryTarget {
                    tier: StateTierKind::DeviceLocal,
                    space: space_id(1),
                },
                MovePolicy {
                    kind: TransferKind::Migration,
                    reservation: tight.id(),
                    staging: StagingPlan::None,
                    access: AccessMode::WriteOnly,
                },
            ),
            Err(MemoryRefusal::SpaceNotInTier {
                tier: StateTierKind::DeviceLocal,
                space: space_id(1),
            })
        );
    }

    #[test]
    fn a_move_that_is_admitted_leaves_a_ticket_with_its_cost_and_an_event() {
        let manager = manager();
        let lease = manager.allocate(request(1, 1_024, 1)).expect("room");
        manager
            .register_representation(
                representation(1, 1, StateTierKind::HostPageable),
                lease.buffer(),
            )
            .expect("fresh");
        let reservation = manager
            .reserve(ReservationRequest {
                space: space_id(2),
                bytes: bytes(4_096),
                class: ResourceClass::State,
            })
            .expect("available");
        let id = RepresentationId::new(1).expect("non-zero");
        let ticket = manager
            .move_representation(
                id,
                MemoryTarget {
                    tier: StateTierKind::DeviceLocal,
                    space: space_id(2),
                },
                MovePolicy {
                    kind: TransferKind::Migration,
                    reservation: reservation.id(),
                    staging: StagingPlan::Through {
                        space: space_id(1),
                        bytes: 512,
                    },
                    access: AccessMode::WriteOnly,
                },
            )
            .expect("the cost is admitted");
        assert_eq!(ticket.cost().admitted_bytes, 1_536);
        assert_eq!(ticket.cost().reservation, reservation.id());
        assert_eq!(ticket.target(), space_id(2));

        // Until the event completes, both leases hold and the source cannot be freed.
        assert_eq!(
            manager.release_lease(ticket.source_lease()),
            Err(MemoryRefusal::LeaseProtectedByEvent {
                lease: ticket.source_lease(),
                event: ticket.event(),
            })
        );

        // While the copy is in flight the published representation says so: a reader sees a
        // complete value whose coherence is `Migrating`, naming the ticket.
        let (generation, in_flight) = manager.published_representation(id).expect("published");
        assert_eq!(generation.get(), 1);
        assert_eq!(
            in_flight.coherence(),
            CoherenceState::Migrating {
                ticket: ticket.id()
            }
        );

        let moved = representation(1, 2, StateTierKind::DeviceLocal);
        let next = manager
            .complete_transfer(&ticket, id, generation, moved)
            .expect("the transfer completes");
        assert_eq!(next.get(), 2);
        let residency = manager
            .residency(ResourceId::Representation(id))
            .expect("registered");
        assert_eq!(residency.memory_space, space_id(2));
        assert_eq!(residency.tier, StateTierKind::DeviceLocal);
    }

    fn intent(next: StateBlockResidency, identity: ExpectedContentIdentity) -> PlacementIntent {
        PlacementIntent {
            next,
            identity,
            authoritative_writer: None,
            backing: EvictionBacking::not_the_last_copy(),
        }
    }

    fn sealed() -> ExpectedContentIdentity {
        let component = |name: &str, byte: u8| {
            ContentHash::new(SchemaId::new(name, 1).expect("canonical"), [byte; 32])
        };
        ExpectedContentIdentity::seal(
            component("state-block-content", 1),
            component("state-block-checksum", 2),
            component("state-block-object-set", 3),
        )
        .expect("a complete seal")
    }

    /// Records a placement over a real buffer and hands back the ingredients.
    fn placed_block(
        manager: &RuntimeMemoryManager,
    ) -> (LogicalStateBlockId, StateReplicaId, BufferLease) {
        let block = LogicalStateBlockId::new(1).expect("non-zero");
        let replica = StateReplicaId::new(1).expect("non-zero");
        let lease = manager
            .allocate(request(2, 1_024, 256))
            .expect("room in the device space");
        let placement = StateBlockPlacement::reserved(
            block,
            replica,
            ReplicaSetGeneration::initial(),
            ContentGeneration::initial(),
            StateTierKind::DeviceLocal,
            space_id(2),
        );
        manager
            .record_placement(placement, lease.buffer())
            .expect("the tier contains the space and the buffer is in it");
        (block, replica, lease)
    }

    #[test]
    fn residency_of_a_state_block_names_its_bytes_and_its_leases() {
        // `residency(StateBlock { .. })` answered `bytes: 0, leases: []` for every block from a
        // pair of literals. That is the answer a caller asking "may this block be evicted?" wants
        // to hear, and it contradicted `publish_placement`, which refused the same eviction off
        // the same ledger. Both read the ledger now, and this test is what says so.
        let manager = manager();
        let event = manager.open_event().expect("an event");
        let block = LogicalStateBlockId::new(7).expect("non-zero");
        let replica = StateReplicaId::new(3).expect("non-zero");
        let mut allocation = request(2, 1_024, 256);
        allocation.protecting_events = vec![event];
        let lease = manager
            .allocate(allocation)
            .expect("room in the device space");
        manager
            .record_placement(
                StateBlockPlacement::reserved(
                    block,
                    replica,
                    ReplicaSetGeneration::initial(),
                    ContentGeneration::initial(),
                    StateTierKind::DeviceLocal,
                    space_id(2),
                ),
                lease.buffer(),
            )
            .expect("the tier contains the space and the buffer is in it");

        let info = manager
            .residency(ResourceId::StateBlock { block, replica })
            .expect("recorded");
        assert_eq!(info.bytes, 1_024, "the block reports the buffer's charge");
        assert_eq!(
            info.leases,
            vec![lease.id()],
            "the lease holding the block is named"
        );
        assert_eq!(info.tier, StateTierKind::DeviceLocal);
        assert_eq!(info.memory_space, space_id(2));

        // And the answer moves with the ledger: once the lease is gone, so is the holder.
        manager.complete_event(event).expect("pending");
        manager
            .release_lease(lease.id())
            .expect("its event is done");
        let after = manager
            .residency(ResourceId::StateBlock { block, replica })
            .expect("still recorded");
        assert!(
            after.leases.is_empty(),
            "a released lease still appeared to hold the block"
        );
        assert_eq!(after.bytes, 1_024, "the buffer is still charged");
    }

    #[test]
    fn a_placement_into_a_tier_the_policy_forbids_is_refused() {
        // `StateTierPolicy` was validated at construction and then read by no code path in the
        // crate or the tree: a placement into a forbidden tier, or one replica past the policy's
        // cross-tier rule, was refused by nothing. Both are refused here, on the path that records
        // a placement.
        let manager = manager_with_policy(CrossTierReplicaPolicy::Single);
        let lease = manager
            .allocate(request(1, 1_024, 64))
            .expect("room in the host space");

        // `HostPinned` is registered by no tier here and allowed by no policy. The policy answers
        // first, because it is the one that says where state may go at all.
        let forbidden = StateBlockPlacement::reserved(
            LogicalStateBlockId::new(1).expect("non-zero"),
            StateReplicaId::new(1).expect("non-zero"),
            ReplicaSetGeneration::initial(),
            ContentGeneration::initial(),
            StateTierKind::HostPinned,
            space_id(1),
        );
        assert_eq!(
            manager.record_placement(forbidden, lease.buffer()),
            Err(MemoryRefusal::PreferredTierNotAllowed {
                tier: StateTierKind::HostPinned
            })
        );

        // And an allowed tier still records.
        let allowed = StateBlockPlacement::reserved(
            LogicalStateBlockId::new(1).expect("non-zero"),
            StateReplicaId::new(1).expect("non-zero"),
            ReplicaSetGeneration::initial(),
            ContentGeneration::initial(),
            StateTierKind::HostPageable,
            space_id(1),
        );
        manager
            .record_placement(allowed, lease.buffer())
            .expect("the policy allows host-pageable");
    }

    #[test]
    fn a_replica_past_the_policy_is_refused() {
        // `CrossTierReplicaPolicy::Single` means exactly one copy. The second replica of the same
        // block is refused with both numbers, and the first one stays recorded.
        let manager = manager_with_policy(CrossTierReplicaPolicy::Single);
        let block = LogicalStateBlockId::new(4).expect("non-zero");
        let first = manager
            .allocate(request(1, 1_024, 64))
            .expect("room in the host space");
        manager
            .record_placement(
                StateBlockPlacement::reserved(
                    block,
                    StateReplicaId::new(1).expect("non-zero"),
                    ReplicaSetGeneration::initial(),
                    ContentGeneration::initial(),
                    StateTierKind::HostPageable,
                    space_id(1),
                ),
                first.buffer(),
            )
            .expect("the only copy");

        let second = manager
            .allocate(request(2, 1_024, 256))
            .expect("room in the device space");
        assert_eq!(
            manager.record_placement(
                StateBlockPlacement::reserved(
                    block,
                    StateReplicaId::new(2).expect("non-zero"),
                    ReplicaSetGeneration::initial(),
                    ContentGeneration::initial(),
                    StateTierKind::DeviceLocal,
                    space_id(2),
                ),
                second.buffer(),
            ),
            Err(MemoryRefusal::StateTierPolicyViolated {
                block,
                allowed_replicas: 1,
                found_replicas: 2,
            })
        );
        assert!(
            manager
                .placement(block, StateReplicaId::new(1).expect("non-zero"))
                .is_ok(),
            "the refusal did not disturb the copy that was already there"
        );

        // The same second replica is recorded by a manager whose policy allows two.
        let permissive = manager_with_policy(CrossTierReplicaPolicy::AtMost {
            replicas: NonZeroU64::new(2).expect("non-zero"),
        });
        let host = permissive
            .allocate(request(1, 1_024, 64))
            .expect("room in the host space");
        let device = permissive
            .allocate(request(2, 1_024, 256))
            .expect("room in the device space");
        for (replica, tier, space, buffer) in [
            (1, StateTierKind::HostPageable, 1, host.buffer()),
            (2, StateTierKind::DeviceLocal, 2, device.buffer()),
        ] {
            permissive
                .record_placement(
                    StateBlockPlacement::reserved(
                        block,
                        StateReplicaId::new(replica).expect("non-zero"),
                        ReplicaSetGeneration::initial(),
                        ContentGeneration::initial(),
                        tier,
                        space_id(space),
                    ),
                    buffer,
                )
                .expect("two replicas are what this policy allows");
        }
    }

    #[test]
    fn a_carving_and_an_allocation_cannot_spend_the_same_bytes() {
        // The three allocators used to be carved against a capacity the caller passed in, while
        // `allocate` was admitted against the capacity in the registry. Two budgets over one
        // space: every byte was spendable twice, and the second spender found out during a step.
        // Carving now charges the manager's own admission control.
        let manager = manager();
        let space = space_id(2);
        let capacity = manager.unreserved_available(space).expect("registered");
        assert_eq!(capacity, 1 << 16, "the device space as the registry has it");

        let pool = crate::allocator::BlockAllocator::new(
            ResourceClass::State,
            space,
            bytes(4_096),
            12,
            250,
        )
        .expect("a pool");
        let carved = 4_096 * 12 + 8_192;
        let pools = manager
            .carve_pools(
                space,
                vec![pool],
                8_192,
                0,
                crate::identity::ExecutionRegionId::new(1).expect("non-zero"),
            )
            .expect("the space can hold the three budgets");
        assert_eq!(pools.space(), space);
        assert_eq!(
            manager.unreserved_available(space).expect("registered"),
            capacity - carved,
            "the carved bytes left the admission budget"
        );

        // What is left is genuinely allocatable, and one byte more than that is refused before
        // anything is handed out.
        let remaining = capacity - carved;
        assert_eq!(
            manager.allocate(request(2, remaining + 256, 256)),
            Err(MemoryRefusal::ReservationViolated {
                space,
                requested: remaining + 256,
                available: remaining,
            })
        );
        manager
            .allocate(request(2, remaining, 256))
            .expect("the bytes the pools did not take");
    }

    #[test]
    fn a_carving_that_would_eat_an_admitted_reservation_is_refused() {
        // The other direction: a reservation admitted first, and a carving that would spend its
        // bytes. Nothing is carved, and the reservation is untouched.
        let manager = manager();
        let space = space_id(2);
        let held = manager
            .reserve(ReservationRequest {
                space,
                bytes: bytes(1 << 15),
                class: ResourceClass::State,
            })
            .expect("half the space");
        let pool = crate::allocator::BlockAllocator::new(
            ResourceClass::State,
            space,
            bytes(4_096),
            8,
            250,
        )
        .expect("a pool");
        assert_eq!(
            manager.carve_pools(
                space,
                vec![pool],
                8_192,
                0,
                crate::identity::ExecutionRegionId::new(1).expect("non-zero"),
            ),
            Err(MemoryRefusal::ReservationViolated {
                space,
                requested: 4_096 * 8 + 8_192,
                available: 1 << 15,
            })
        );
        assert_eq!(
            manager.reservation_remaining(held.id()).expect("held"),
            1 << 15,
            "the refused carving did not touch the reservation"
        );
        assert_eq!(
            manager.unreserved_available(space).expect("registered"),
            1 << 15,
            "and it charged nothing"
        );
    }

    #[test]
    fn a_tier_data_movement_read_reaches_the_space_declarations() {
        // The manager owns the tier registry, so this is the only way a planner can ask a tier
        // what data movement costs. The manager's spaces declare durability, coherence and kernel
        // access and nothing else, so the answer is the refusal that names the missing property —
        // not a number, and not silence.
        let manager = manager();
        assert_eq!(
            manager.tier_data_movement(StateTierKind::DeviceLocal),
            Err(MemoryRefusal::PropertyNotDeclared {
                space: space_id(2),
                property: crate::space::SpaceProperty::Bandwidth,
            })
        );
    }

    #[test]
    fn a_poisoned_manager_refuses_every_call() {
        // `locked()` maps a poisoned mutex to `StatePoisoned` rather than absorbing it, because a
        // panic between the admission charge and the ledger record leaves capacity committed to a
        // buffer that does not exist. Nothing reached that mapping before this test: the refusal
        // could have been deleted, or turned back into an absorb, and every other test still
        // passed. The panic below is deliberate and its message says so.
        let manager = manager();
        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            manager.poison_for_test();
        }));
        assert!(poisoned.is_err(), "the helper has to actually unwind");

        assert_eq!(
            manager.allocate(request(1, 1_024, 256)),
            Err(MemoryRefusal::StatePoisoned)
        );
        assert_eq!(
            manager.reserve(ReservationRequest {
                space: space_id(1),
                bytes: bytes(1_024),
                class: ResourceClass::State,
            }),
            Err(MemoryRefusal::StatePoisoned)
        );
        assert_eq!(
            manager.publish_placement(
                LogicalStateBlockId::new(1).expect("non-zero"),
                StateReplicaId::new(1).expect("non-zero"),
                ReplicaSetGeneration::initial(),
                intent(
                    StateBlockResidency::Loading {
                        transfer: crate::identity::TransferId::new(1).expect("non-zero"),
                    },
                    ExpectedContentIdentity::preparing(),
                ),
            ),
            Err(MemoryRefusal::StatePoisoned)
        );
        assert_eq!(
            manager.residency(ResourceId::Buffer(BufferId::new(1).expect("non-zero"))),
            Err(MemoryRefusal::StatePoisoned)
        );
    }

    #[test]
    fn a_placement_publication_goes_through_the_residency_machine() {
        // The bug this replaces: the manager checked the identity and the generation and never
        // consulted the transition table, so a caller could drive a private clone anywhere and
        // publish the result. There is no candidate to hand in any more, and the table is
        // consulted on the only integrated path.
        let manager = manager();
        let (block, replica, _lease) = placed_block(&manager);

        // `Reserved -> Evicted` is not in the table, and the manager says so rather than the
        // placement's own unit test.
        assert_eq!(
            manager.publish_placement(
                block,
                replica,
                ReplicaSetGeneration::initial(),
                intent(
                    StateBlockResidency::Evicted,
                    ExpectedContentIdentity::preparing()
                ),
            ),
            Err(MemoryRefusal::IllegalResidencyTransition {
                from: crate::residency::ResidencyKind::Reserved,
                to: crate::residency::ResidencyKind::Evicted,
            })
        );
        assert_eq!(
            manager
                .placement(block, replica)
                .expect("recorded")
                .residency(),
            StateBlockResidency::Reserved,
            "a refused publication left the placement where it was"
        );

        // `Reserved -> Clean` is not in the table either: a copy has to arrive first.
        assert!(matches!(
            manager.publish_placement(
                block,
                replica,
                ReplicaSetGeneration::initial(),
                intent(StateBlockResidency::Clean, sealed()),
            ),
            Err(MemoryRefusal::IllegalResidencyTransition { .. })
        ));

        // The legal step goes through and advances the generation by one.
        let generation = manager
            .publish_placement(
                block,
                replica,
                ReplicaSetGeneration::initial(),
                intent(
                    StateBlockResidency::Loading {
                        transfer: crate::identity::TransferId::new(1).expect("non-zero"),
                    },
                    ExpectedContentIdentity::preparing(),
                ),
            )
            .expect("Reserved to Loading is in the table");
        assert_eq!(generation.get(), 1);

        // A second publication prepared from the same generation loses.
        assert_eq!(
            manager.publish_placement(
                block,
                replica,
                ReplicaSetGeneration::initial(),
                intent(
                    StateBlockResidency::Loading {
                        transfer: crate::identity::TransferId::new(1).expect("non-zero"),
                    },
                    ExpectedContentIdentity::preparing(),
                ),
            ),
            Err(MemoryRefusal::PublicationStale {
                expected: 0,
                observed: 1
            })
        );
    }

    #[test]
    fn the_manager_reads_the_lease_guard_off_its_own_ledger() {
        // `NoActiveLease` was inert on this path: the context was whatever the caller passed. Now
        // the manager observes its own ledger, and the allocation that holds the block is exactly
        // the lease that refuses the eviction.
        let manager = manager();
        let (block, replica, lease) = placed_block(&manager);
        let transfer = crate::identity::TransferId::new(1).expect("non-zero");

        let mut generation = manager
            .publish_placement(
                block,
                replica,
                ReplicaSetGeneration::initial(),
                intent(
                    StateBlockResidency::Loading { transfer },
                    ExpectedContentIdentity::preparing(),
                ),
            )
            .expect("legal");
        generation = manager
            .publish_placement(
                block,
                replica,
                generation,
                intent(StateBlockResidency::Clean, sealed()),
            )
            .expect("legal");

        // The buffer is still leased by the allocation, so eviction is refused — with a backing
        // rule that would otherwise satisfy the other guard.
        let evicting = PlacementIntent {
            next: StateBlockResidency::Evicting { transfer },
            identity: sealed(),
            authoritative_writer: None,
            backing: EvictionBacking::last_exact_copy(Some(
                crate::backing::StateBackingRule::Recompute {
                    descriptor: ContentHash::new(
                        SchemaId::new("recompute-descriptor", 1).expect("canonical"),
                        [4_u8; 32],
                    ),
                    deterministic: true,
                },
            )),
        };
        assert_eq!(
            manager.publish_placement(block, replica, generation, evicting.clone()),
            Err(MemoryRefusal::TransitionGuardUnsatisfied {
                from: crate::residency::ResidencyKind::Clean,
                to: crate::residency::ResidencyKind::Evicting,
                guard: crate::residency::TransitionGuard::NoActiveLease,
            })
        );

        // And the generation the lease protects did not move. This is the other half of
        // `TF-P02-014`'s `lease_blocks_eviction_and_generation_change`, and it was recorded as
        // unprovable because `with_next_set_generation` was a public value transform that took no
        // ledger. It is `pub(crate)` now, so the only path that advances a generation is this one —
        // and a guard that refuses leaves the placement, and its generation, exactly where it was.
        assert_eq!(
            manager
                .placement(block, replica)
                .expect("recorded")
                .set_generation(),
            generation,
            "a refused publication advanced the generation the lease was holding"
        );

        // Release the lease and the same intent goes through — nothing about the caller changed —
        // and *now* the generation moves. Both directions, so the refusal above was the lease.
        manager.release_lease(lease.id()).expect("no events");
        let advanced = manager
            .publish_placement(block, replica, generation, evicting)
            .expect("the eviction is legal once nothing holds the block");
        assert_eq!(
            advanced.get(),
            generation.get() + 1,
            "the publication that was admitted did not advance the generation"
        );
    }

    #[test]
    fn the_manager_refuses_an_unbacked_eviction_of_the_last_exact_copy() {
        let manager = manager();
        let (block, replica, lease) = placed_block(&manager);
        manager.release_lease(lease.id()).expect("no events");
        let transfer = crate::identity::TransferId::new(1).expect("non-zero");
        let mut generation = manager
            .publish_placement(
                block,
                replica,
                ReplicaSetGeneration::initial(),
                intent(
                    StateBlockResidency::Loading { transfer },
                    ExpectedContentIdentity::preparing(),
                ),
            )
            .expect("legal");
        generation = manager
            .publish_placement(
                block,
                replica,
                generation,
                intent(StateBlockResidency::Clean, sealed()),
            )
            .expect("legal");
        assert_eq!(
            manager.publish_placement(
                block,
                replica,
                generation,
                PlacementIntent {
                    next: StateBlockResidency::Evicting { transfer },
                    identity: sealed(),
                    authoritative_writer: None,
                    backing: EvictionBacking::last_exact_copy(None),
                },
            ),
            Err(MemoryRefusal::TransitionGuardUnsatisfied {
                from: crate::residency::ResidencyKind::Clean,
                to: crate::residency::ResidencyKind::Evicting,
                guard: crate::residency::TransitionGuard::ExactBackingOrRecompute,
            })
        );
    }

    #[test]
    fn a_placement_needs_a_tier_that_contains_its_space_and_a_buffer_in_it() {
        let manager = manager();
        let lease = manager.allocate(request(1, 512, 1)).expect("room");
        let mismatched = StateBlockPlacement::reserved(
            LogicalStateBlockId::new(2).expect("non-zero"),
            StateReplicaId::new(1).expect("non-zero"),
            ReplicaSetGeneration::initial(),
            ContentGeneration::initial(),
            StateTierKind::DeviceLocal,
            space_id(1),
        );
        assert_eq!(
            manager.record_placement(mismatched, lease.buffer()),
            Err(MemoryRefusal::SpaceNotInTier {
                tier: StateTierKind::DeviceLocal,
                space: space_id(1),
            })
        );

        // A buffer that lives in another space than the placement names is refused too: the two
        // fields have to agree, and only the manager can compare them.
        let elsewhere = StateBlockPlacement::reserved(
            LogicalStateBlockId::new(3).expect("non-zero"),
            StateReplicaId::new(1).expect("non-zero"),
            ReplicaSetGeneration::initial(),
            ContentGeneration::initial(),
            StateTierKind::DeviceLocal,
            space_id(2),
        );
        assert_eq!(
            manager.record_placement(elsewhere, lease.buffer()),
            Err(MemoryRefusal::SpaceMismatch {
                expected: space_id(2),
                found: space_id(1),
            })
        );
    }

    #[test]
    fn a_move_that_fails_leaves_nothing_behind() {
        // The leak this replaces: a target pool that refused after the source lease had been taken
        // returned `Err`, and the lease id went nowhere — the source buffer could never be
        // released again. The target space here admits 4096 bytes and its pool holds 1024, so the
        // backend refuses after admission said yes, which is exactly that shape.
        let manager = leaky_manager();
        let lease = manager.allocate(request(1, 2_048, 1)).expect("room");
        let source = lease.buffer();
        manager
            .register_representation(
                representation_of(1, 1, StateTierKind::HostPageable, 2_048),
                source,
            )
            .expect("fresh");
        let reservation = manager
            .reserve(ReservationRequest {
                space: space_id(2),
                bytes: bytes(8_192),
                class: ResourceClass::State,
            })
            .expect("available");
        let before = manager.unreserved_available(space_id(2)).expect("known");

        let refused = manager.move_representation(
            RepresentationId::new(1).expect("non-zero"),
            MemoryTarget {
                tier: StateTierKind::DeviceLocal,
                space: space_id(2),
            },
            MovePolicy {
                kind: TransferKind::Migration,
                reservation: reservation.id(),
                staging: StagingPlan::Through {
                    space: space_id(1),
                    bytes: 512,
                },
                access: AccessMode::WriteOnly,
            },
        );
        assert!(
            matches!(refused, Err(MemoryRefusal::HostPool(_))),
            "expected the target pool to refuse, got {refused:?}"
        );

        // Nothing survived the failure. The source lease is gone, so the source buffer frees.
        manager
            .release_lease(lease.id())
            .expect("the allocation's own lease");
        manager
            .release_buffer(source)
            .expect("the failed move left no lease on the source");

        // The staging charge was given back, and so was the reservation's remaining capacity.
        assert_eq!(
            manager.unreserved_available(space_id(2)).expect("known"),
            before
        );
        assert_eq!(
            manager
                .reservation_remaining(reservation.id())
                .expect("held"),
            8_192,
            "the staging half of a failed move stayed charged"
        );
    }

    #[test]
    fn a_transfer_that_loses_the_publication_can_still_be_finished() {
        // The mirror bug: `complete_transfer` retired the event *before* the compare-and-swap, so
        // a stale completion burned the event, returned `Err`, released nothing, and every retry
        // got `EventAlreadyCompleted`. The transfer became unfinishable. Publication now goes
        // first, so a lost race leaves the ticket exactly as it was.
        let manager = manager();
        let lease = manager.allocate(request(1, 1_024, 1)).expect("room");
        manager
            .register_representation(
                representation(1, 1, StateTierKind::HostPageable),
                lease.buffer(),
            )
            .expect("fresh");
        let reservation = manager
            .reserve(ReservationRequest {
                space: space_id(2),
                bytes: bytes(4_096),
                class: ResourceClass::State,
            })
            .expect("available");
        let id = RepresentationId::new(1).expect("non-zero");
        let ticket = manager
            .move_representation(
                id,
                MemoryTarget {
                    tier: StateTierKind::DeviceLocal,
                    space: space_id(2),
                },
                MovePolicy {
                    kind: TransferKind::Migration,
                    reservation: reservation.id(),
                    staging: StagingPlan::None,
                    access: AccessMode::WriteOnly,
                },
            )
            .expect("admitted");

        // A completion against a generation that is not current loses.
        let (current, _) = manager.published_representation(id).expect("published");
        let stale = RepresentationGeneration::initial();
        assert_ne!(current, stale);
        assert_eq!(
            manager.complete_transfer(
                &ticket,
                id,
                stale,
                representation(1, 2, StateTierKind::DeviceLocal)
            ),
            Err(MemoryRefusal::PublicationStale {
                expected: stale.get(),
                observed: current.get()
            })
        );

        // The event was not burned, so the retry at the right generation still works.
        let generation = manager
            .complete_transfer(
                &ticket,
                id,
                current,
                representation(1, 2, StateTierKind::DeviceLocal),
            )
            .expect("the retry finishes the transfer");
        assert_eq!(generation.get(), 2);
    }

    #[test]
    fn an_abandoned_transfer_gives_everything_back() {
        let manager = manager();
        let lease = manager.allocate(request(1, 1_024, 1)).expect("room");
        let source = lease.buffer();
        manager
            .register_representation(representation(1, 1, StateTierKind::HostPageable), source)
            .expect("fresh");
        let reservation = manager
            .reserve(ReservationRequest {
                space: space_id(2),
                bytes: bytes(4_096),
                class: ResourceClass::State,
            })
            .expect("available");
        let ticket = manager
            .move_representation(
                RepresentationId::new(1).expect("non-zero"),
                MemoryTarget {
                    tier: StateTierKind::DeviceLocal,
                    space: space_id(2),
                },
                MovePolicy {
                    kind: TransferKind::Migration,
                    reservation: reservation.id(),
                    staging: StagingPlan::Through {
                        space: space_id(1),
                        bytes: 512,
                    },
                    access: AccessMode::WriteOnly,
                },
            )
            .expect("admitted");
        assert_eq!(
            manager
                .reservation_remaining(reservation.id())
                .expect("held"),
            4_096 - 1_024 - 512
        );

        manager
            .abandon_transfer(&ticket)
            .expect("nothing signalled");
        manager
            .release_lease(lease.id())
            .expect("the allocation's own");
        manager
            .release_buffer(source)
            .expect("the abandoned transfer released the source");
        assert_eq!(
            manager
                .reservation_remaining(reservation.id())
                .expect("held"),
            4_096 - 1_024,
            "the staging half came back and the target buffer stayed"
        );
    }

    #[test]
    fn residency_of_something_nobody_registered_is_a_refusal() {
        let manager = manager();
        let ghost = BufferId::new(77).expect("non-zero");
        assert_eq!(
            manager.residency(ResourceId::Buffer(ghost)),
            Err(MemoryRefusal::Unknown {
                subject: Subject::Buffer(ghost)
            })
        );
        let lease = manager.allocate(request(1, 512, 1)).expect("room");
        let info = manager
            .residency(ResourceId::Buffer(lease.buffer()))
            .expect("registered");
        assert_eq!(info.memory_space, space_id(1));
        assert_eq!(info.tier, StateTierKind::HostPageable);
        assert_eq!(info.bytes, 512);
        assert_eq!(info.leases, vec![lease.id()]);
    }

    #[test]
    fn the_host_pool_still_reads_and_writes_what_it_is_given() {
        // The P01 behaviour, reached through the new boundary rather than around it.
        let mut pool = HostPageablePool::new(space_id(1), 4096).expect("a pool");
        let buffer = BufferId::new(1).expect("non-zero");
        pool.allocate(buffer, bytes(16), AlignmentRequirement(1))
            .expect("room");
        pool.write(buffer, 4, &[1, 2, 3, 4]).expect("in bounds");
        assert_eq!(
            pool.read(buffer).expect("allocated"),
            &[0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert!(matches!(
            pool.write(buffer, usize::MAX, &[1]),
            Err(MemoryRefusal::HostPool(_))
        ));
        assert_eq!(pool.release(buffer), Ok(16));
        assert!(matches!(
            pool.read(buffer),
            Err(MemoryRefusal::Unknown { .. })
        ));
        let _ = EvictionBacking::not_the_last_copy();
        let _ = SealComponent::ContentHash;
    }
}
