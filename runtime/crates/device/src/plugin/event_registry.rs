// =============================================================================
// File: event_registry.rs
// Description: Shared ownership, reservation, and retirement state for plugin events and parents.
// Example: EventRegistry::new(generation).reserve_event(parent, dependencies, dedupe)
// =============================================================================

use super::handle_hash::{HandleMap, HandleSet};

use super::api::{ExecuteInfoRepr, ExecuteResultRepr};
use super::error::{PluginRefusal, PluginResult};
use super::groups::GroupFunction;
use super::repr::{
    BackendHandle, BackendSubmitIdentity, ContentHashRepr, DeviceHandle, EventHandle,
    ExecutableHandle, ExecutionBufferRepr, OperationAttemptKeyRepr, QueueHandle, SecurityEnvelope,
    StateHandle, StoreHandle,
};
use super::status::Status;

pub(crate) const MAX_LIVE_EVENTS_PER_ADAPTER_GENERATION: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct EventAllocationKey {
    pub(crate) device: DeviceHandle,
    pub(crate) allocation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum EventParent {
    Allocation(EventAllocationKey),
    Queue(QueueHandle),
    Executable(ExecutableHandle),
    State(StateHandle),
    Backend(BackendHandle),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum AllocationDependencies {
    Exact(Vec<EventAllocationKey>),
    Device(DeviceHandle),
    Backend(BackendHandle),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct IdentitySnapshot {
    pub(crate) struct_size: usize,
    pub(crate) submission_intent: u64,
    pub(crate) snapshot_hash: ContentHashRepr,
    pub(crate) attempt: OperationAttemptKeyRepr,
    pub(crate) state_read_leases: Vec<u64>,
    pub(crate) security: SecurityEnvelope,
}

impl IdentitySnapshot {
    pub(crate) fn new(
        identity: &BackendSubmitIdentity,
        leases: &[u64],
        function: GroupFunction,
    ) -> PluginResult<Self> {
        if identity.state_read_lease_ids.len != leases.len() {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(Self {
            struct_size: identity.struct_size,
            submission_intent: identity.submission_intent,
            snapshot_hash: identity.snapshot_hash,
            attempt: identity.attempt,
            state_read_leases: leases.to_vec(),
            security: identity.security,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DedupeIdentity {
    Submit(IdentitySnapshot),
    Execute {
        identity: IdentitySnapshot,
        preconditions: Vec<super::repr::StateRepresentationRequirementRepr>,
        publication_contracts: Vec<ContentHashRepr>,
        inputs: Vec<ExecutionBufferRepr>,
        outputs: Vec<ExecutionBufferRepr>,
    },
    Dispatch {
        key: OperationAttemptKeyRepr,
        identity: IdentitySnapshot,
    },
}

impl DedupeIdentity {
    /// The submission intent this identity names, which is what the terminal index is keyed on.
    fn submission_intent(&self) -> u64 {
        match self {
            Self::Submit(identity)
            | Self::Execute { identity, .. }
            | Self::Dispatch { identity, .. } => identity.submission_intent,
        }
    }

    pub(crate) fn execute(
        info: &ExecuteInfoRepr,
        leases: &[u64],
        preconditions: &[super::repr::StateRepresentationRequirementRepr],
        publication_contracts: &[ContentHashRepr],
        buffers: &[ExecutionBufferRepr],
        outputs: &[ExecutionBufferRepr],
    ) -> PluginResult<Self> {
        Ok(Self::Execute {
            identity: IdentitySnapshot::new(&info.identity, leases, GroupFunction::Execute)?,
            preconditions: preconditions.to_vec(),
            publication_contracts: publication_contracts.to_vec(),
            inputs: buffers.to_vec(),
            outputs: outputs.to_vec(),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct EventKey {
    raw: u64,
    generation: u64,
}

impl EventKey {
    fn from_handle(handle: EventHandle) -> Self {
        Self {
            raw: handle.0.raw,
            generation: handle.0.generation,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ReservationId(u64);

/// One attempt domain of one producer: what an execute watermark is kept per (ADR-0036).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct WatermarkKey {
    parent: EventParent,
    security_context: u64,
    tenant: u64,
    incarnation: u64,
    recovery_domain: u64,
}

impl WatermarkKey {
    fn of(parent: EventParent, security: SecurityEnvelope, identity: &IdentitySnapshot) -> Self {
        Self {
            parent,
            security_context: security.security_context,
            tenant: security.tenant,
            incarnation: identity.attempt.incarnation,
            recovery_domain: identity.attempt.recovery_domain,
        }
    }
}

/// What a successful wait leaves of the event it retired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WaitRetention {
    /// The raw adapter wait: a terminal record answers the handle until its producer retires.
    KeepTerminal,
    /// The typed front retires with the wait (ADR-0036): nothing is left of the event but what
    /// deduplication needs — an execute's watermark, or a submit/dispatch identity.
    RetireWithFront,
}

/// How many records one event registry holds, by kind (ADR-0036 witnesses).
#[cfg(any(test, feature = "fixture"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EventRecordCounts {
    /// Live events: submitted and not yet waited, including cancel-requested and uncertain ones.
    pub live: usize,
    /// Reservations taken before a callback and not yet completed or released.
    pub pending: usize,
    /// Terminal records answering a waited handle.
    pub terminal: usize,
    /// `(producer, intent)` keys of the submit/dispatch terminal identity index.
    pub terminal_index: usize,
    /// Execute watermarks: one per producer and attempt domain.
    pub watermarks: usize,
}

#[derive(Clone, Debug)]
struct EventRecord {
    handle: EventHandle,
    parent: EventParent,
    security: SecurityEnvelope,
    dependencies: AllocationDependencies,
    state: EventState,
    dedupe: Option<DedupeIdentity>,
    original_execute: Option<ExecuteResultRepr>,
}

#[derive(Clone, Debug)]
struct PendingRecord {
    parent: EventParent,
    security: SecurityEnvelope,
    dependencies: AllocationDependencies,
    dedupe: Option<DedupeIdentity>,
    uncertain: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EventState {
    Live,
    CancelRequested,
    Uncertain,
}

#[derive(Clone, Debug)]
struct TerminalRecord {
    parent: EventParent,
    security: SecurityEnvelope,
    dedupe: Option<DedupeIdentity>,
    readiness: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EventReservation {
    id: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EventCompletion {
    Inserted(EventHandle),
    Duplicate(EventHandle, Option<ExecuteResultRepr>),
}

#[derive(Debug)]
pub(crate) struct EventRegistry {
    generation: u64,
    next_reservation: u64,
    active: HandleMap<EventKey, EventRecord>,
    pending: HandleMap<ReservationId, PendingRecord>,
    tombstones: HandleMap<EventKey, TerminalRecord>,
    /// **The tombstones that carry a dedupe identity, by `(parent, submission intent)`.**
    ///
    /// An index over [`Self::tombstones`] and nothing more: it holds no record of its own, and a
    /// tombstone is in it exactly when it carries an identity. `terminal_duplicate` used to scan
    /// every tombstone on every execute, and a tombstone is kept for every waited event until its
    /// parent retires — three a decode step — so the scan grew with every token served (ADR-0034
    /// Stage 3 S2a long run). The answer it gives is unchanged: the candidates under the key are
    /// compared in full.
    terminal_dedupe: HandleMap<(EventParent, u64), Vec<EventKey>>,
    /// **The terminal-duplicate answer of every execute identity, as one word per attempt domain**
    /// (ADR-0036).
    ///
    /// The highest submission intent whose execute event was waited on, per producer, security
    /// envelope, incarnation and recovery domain: exactly the watermark the AMD plugin keeps
    /// (`ExecutionAlreadyObserved`). An execute identity at or below it that is not itself live or
    /// pending is a terminal duplicate and is refused with `BUSY` before effect. It replaces the
    /// per-execute identity tombstone, which was one record a decode step kept until the executable
    /// retired, and it goes with its producer exactly as those tombstones did.
    terminal_watermarks: HandleMap<WatermarkKey, u64>,
    /// The terminal identities the per-execute tombstones used to hold, kept only under test so
    /// every answer the watermark gives is compared with the answer the full scan gave (ADR-0036
    /// equivalence witness).
    #[cfg(test)]
    reference_terminal: HandleMap<(EventParent, u64), Vec<(SecurityEnvelope, DedupeIdentity)>>,
    /// Whether a test deliberately drives a sequence the amended contract answers differently —
    /// a genuinely distinct identity at or below the watermark. Otherwise any difference fails.
    #[cfg(test)]
    pub(crate) allow_watermark_divergence: bool,
    backends: HandleMap<BackendHandle, SecurityEnvelope>,
    devices: HandleMap<DeviceHandle, BackendHandle>,
    device_security: HandleMap<DeviceHandle, SecurityEnvelope>,
    allocations: HandleSet<EventAllocationKey>,
    queues: HandleMap<QueueHandle, DeviceHandle>,
    executables: HandleMap<ExecutableHandle, DeviceHandle>,
    states: HandleMap<StateHandle, DeviceHandle>,
    stores: HandleMap<StoreHandle, DeviceHandle>,
}

#[cfg(test)]
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TestEventRegistrySnapshot {
    pub(crate) active: usize,
    pub(crate) pending: usize,
    pub(crate) uncertain_pending: usize,
    pub(crate) tombstones: usize,
}

impl EventRegistry {
    pub(crate) fn new(generation: u64) -> Self {
        Self {
            generation,
            next_reservation: 1,
            active: HandleMap::default(),
            pending: HandleMap::default(),
            tombstones: HandleMap::default(),
            terminal_dedupe: HandleMap::default(),
            terminal_watermarks: HandleMap::default(),
            #[cfg(test)]
            reference_terminal: HandleMap::default(),
            #[cfg(test)]
            allow_watermark_divergence: false,
            backends: HandleMap::default(),
            devices: HandleMap::default(),
            device_security: HandleMap::default(),
            allocations: HandleSet::default(),
            queues: HandleMap::default(),
            executables: HandleMap::default(),
            states: HandleMap::default(),
            stores: HandleMap::default(),
        }
    }

    pub(crate) fn contains_backend(&self, backend: BackendHandle) -> bool {
        self.backends.contains_key(&backend)
    }

    pub(crate) fn contains_device(&self, device: DeviceHandle) -> bool {
        self.devices.contains_key(&device)
    }

    #[cfg(test)]
    pub(crate) fn test_snapshot(&self) -> TestEventRegistrySnapshot {
        TestEventRegistrySnapshot {
            active: self.active.len(),
            pending: self.pending.len(),
            uncertain_pending: self
                .pending
                .values()
                .filter(|record| record.uncertain)
                .count(),
            tombstones: self.tombstones.len(),
        }
    }

    /// The record counts of this registry, for the ADR-0036 boundedness witnesses.
    #[cfg(any(test, feature = "fixture"))]
    pub(crate) fn record_counts(&self) -> EventRecordCounts {
        EventRecordCounts {
            live: self.active.len(),
            pending: self.pending.len(),
            terminal: self.tombstones.len(),
            terminal_index: self.terminal_dedupe.len(),
            watermarks: self.terminal_watermarks.len(),
        }
    }

    fn ensure_capacity<K: Eq + std::hash::Hash, V>(
        map: &mut HandleMap<K, V>,
        credits: usize,
    ) -> PluginResult<()> {
        let desired = map
            .len()
            .checked_add(credits)
            .ok_or(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Execute,
            })?;
        if map.capacity() < desired {
            map.try_reserve(desired - map.len())
                .map_err(|_| PluginRefusal::MalformedBuffer {
                    function: GroupFunction::Execute,
                })?;
        }
        Ok(())
    }

    fn reserve_set<T: Eq + std::hash::Hash>(set: &mut HandleSet<T>) -> PluginResult<()> {
        set.try_reserve(1)
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::Alloc,
            })
    }

    fn cleanup_busy(function: GroupFunction) -> PluginRefusal {
        PluginRefusal::PluginRefused {
            function,
            status: Status::BUSY,
        }
    }

    fn check_generation(
        &self,
        handle_generation: u64,
        function: GroupFunction,
    ) -> PluginResult<()> {
        if handle_generation != self.generation {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(())
    }

    fn parent_security(&self, parent: EventParent) -> Option<SecurityEnvelope> {
        match parent {
            EventParent::Allocation(key) => self.device_security.get(&key.device).copied(),
            EventParent::Queue(queue) => self
                .queues
                .get(&queue)
                .and_then(|device| self.device_security.get(device).copied()),
            EventParent::Executable(executable) => self
                .executables
                .get(&executable)
                .and_then(|device| self.device_security.get(device).copied()),
            EventParent::State(state) => self
                .states
                .get(&state)
                .and_then(|device| self.device_security.get(device).copied()),
            EventParent::Backend(backend) => self.backends.get(&backend).copied(),
        }
    }

    pub(crate) fn security_for_parent(&self, parent: EventParent) -> Option<SecurityEnvelope> {
        self.parent_security(parent)
    }

    fn parent_known(&self, parent: EventParent) -> bool {
        match parent {
            EventParent::Allocation(key) => self.allocations.contains(&key),
            EventParent::Queue(queue) => self.queues.contains_key(&queue),
            EventParent::Executable(executable) => self.executables.contains_key(&executable),
            EventParent::State(state) => self.states.contains_key(&state),
            EventParent::Backend(backend) => self.backends.contains_key(&backend),
        }
    }

    pub(crate) fn reserve_event(
        &mut self,
        parent: EventParent,
        security: SecurityEnvelope,
        dependencies: AllocationDependencies,
        dedupe: Option<DedupeIdentity>,
        function: GroupFunction,
    ) -> PluginResult<EventReservation> {
        if !self.parent_known(parent) || self.parent_security(parent) != Some(security) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        match &dependencies {
            AllocationDependencies::Exact(keys) => {
                if keys.iter().any(|key| !self.allocations.contains(key)) {
                    return Err(PluginRefusal::PluginRefused {
                        function,
                        status: Status::INVALID,
                    });
                }
            }
            AllocationDependencies::Device(device) => {
                if !self.devices.contains_key(device) {
                    return Err(PluginRefusal::MalformedBuffer { function });
                }
            }
            AllocationDependencies::Backend(backend) => {
                if !self.backends.contains_key(backend) {
                    return Err(PluginRefusal::MalformedBuffer { function });
                }
            }
        }
        if self.active.len().saturating_add(self.pending.len())
            >= MAX_LIVE_EVENTS_PER_ADAPTER_GENERATION
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let pending_credits = self.pending.len().saturating_add(1);
        Self::ensure_capacity(&mut self.active, pending_credits)?;
        let terminal_credits = self
            .active
            .len()
            .checked_add(self.pending.len())
            .and_then(|value| value.checked_add(1))
            .ok_or(PluginRefusal::MalformedBuffer { function })?;
        Self::ensure_capacity(&mut self.tombstones, terminal_credits)?;
        Self::ensure_capacity(&mut self.terminal_dedupe, terminal_credits)?;
        Self::ensure_capacity(&mut self.pending, 1)?;
        let id = ReservationId(self.next_reservation);
        self.next_reservation = self
            .next_reservation
            .checked_add(1)
            .ok_or(PluginRefusal::MalformedBuffer { function })?;
        self.pending.insert(
            id,
            PendingRecord {
                parent,
                security,
                dependencies,
                dedupe,
                uncertain: false,
            },
        );
        Ok(EventReservation { id: id.0 })
    }

    pub(crate) fn release_reservation(&mut self, reservation: EventReservation) {
        self.pending.remove(&ReservationId(reservation.id));
    }

    pub(crate) fn mark_uncertain(&mut self, reservation: EventReservation) {
        if let Some(record) = self.pending.get_mut(&ReservationId(reservation.id)) {
            record.uncertain = true;
        }
    }

    pub(crate) fn complete_event(
        &mut self,
        reservation: EventReservation,
        handle: EventHandle,
        original_execute: Option<ExecuteResultRepr>,
        function: GroupFunction,
    ) -> PluginResult<EventCompletion> {
        let id = ReservationId(reservation.id);
        let pending = self
            .pending
            .remove(&id)
            .ok_or(PluginRefusal::MalformedBuffer { function })?;
        if pending.uncertain || handle.is_null() || handle.generation() != self.generation {
            self.pending.insert(id, pending);
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let key = EventKey::from_handle(handle);
        if self.tombstones.contains_key(&key) {
            self.pending.insert(id, pending);
            return Err(Self::cleanup_busy(function));
        }
        if let Some(existing) = self.active.get(&key) {
            if pending.dedupe.is_some()
                && existing.parent == pending.parent
                && existing.dedupe == pending.dedupe
            {
                return Ok(EventCompletion::Duplicate(
                    existing.handle,
                    existing.original_execute,
                ));
            }
            self.pending.insert(id, pending);
            return Err(Self::cleanup_busy(function));
        }
        self.active.insert(
            key,
            EventRecord {
                handle,
                parent: pending.parent,
                security: pending.security,
                dependencies: pending.dependencies,
                state: EventState::Live,
                dedupe: pending.dedupe,
                original_execute,
            },
        );
        Ok(EventCompletion::Inserted(handle))
    }

    pub(crate) fn live_duplicate(
        &self,
        parent: EventParent,
        dedupe: &DedupeIdentity,
    ) -> Option<(EventHandle, Option<ExecuteResultRepr>)> {
        self.active.values().find_map(|record| {
            (record.state != EventState::Uncertain
                && record.parent == parent
                && record.dedupe.as_ref() == Some(dedupe))
            .then_some((record.handle, record.original_execute))
        })
    }

    pub(crate) fn terminal_duplicate(
        &self,
        parent: EventParent,
        security: SecurityEnvelope,
        dedupe: &DedupeIdentity,
    ) -> bool {
        if let DedupeIdentity::Execute { identity, .. } = dedupe {
            let answer = self.execute_observed(parent, security, dedupe, identity);
            #[cfg(test)]
            self.check_against_reference_scan(parent, security, dedupe, answer);
            return answer;
        }
        self.terminal_dedupe
            .get(&(parent, dedupe.submission_intent()))
            .is_some_and(|keys| {
                keys.iter().any(|key| {
                    self.tombstones.get(key).is_some_and(|record| {
                        record.parent == parent
                            && record.security == security
                            && record.dedupe.as_ref() == Some(dedupe)
                    })
                })
            })
    }

    /// Whether an execute identity repeats one whose completion was already waited on (ADR-0036).
    ///
    /// At or below its domain's watermark, and not itself outstanding: an identity that is still
    /// live or pending was never waited on, so it is answered by the live-duplicate path exactly as
    /// before, whichever order a transport asks the two questions in.
    fn execute_observed(
        &self,
        parent: EventParent,
        security: SecurityEnvelope,
        dedupe: &DedupeIdentity,
        identity: &IdentitySnapshot,
    ) -> bool {
        let at_or_below = self
            .terminal_watermarks
            .get(&WatermarkKey::of(parent, security, identity))
            .is_some_and(|&highest| identity.submission_intent <= highest);
        at_or_below && !self.identity_outstanding(parent, dedupe)
    }

    fn identity_outstanding(&self, parent: EventParent, dedupe: &DedupeIdentity) -> bool {
        self.active
            .values()
            .any(|record| record.parent == parent && record.dedupe.as_ref() == Some(dedupe))
            || self
                .pending
                .values()
                .any(|record| record.parent == parent && record.dedupe.as_ref() == Some(dedupe))
    }

    /// The ADR-0036 equivalence witness: the watermark answers what the full identity scan over
    /// the old per-execute tombstones answered. The watermark never lets through an identity the
    /// scan refused; it may refuse more only where a test says it drives that amended case.
    #[cfg(test)]
    fn check_against_reference_scan(
        &self,
        parent: EventParent,
        security: SecurityEnvelope,
        dedupe: &DedupeIdentity,
        answer: bool,
    ) {
        let scanned = self
            .reference_terminal
            .get(&(parent, dedupe.submission_intent()))
            .is_some_and(|records| {
                records
                    .iter()
                    .any(|(found, identity)| *found == security && identity == dedupe)
            });
        assert!(
            answer || !scanned,
            "the execute watermark let through an identity the terminal scan refused"
        );
        if !self.allow_watermark_divergence {
            assert_eq!(
                answer, scanned,
                "the execute watermark answered differently from the terminal scan"
            );
        }
    }

    pub(crate) fn query(
        &self,
        event: EventHandle,
        function: GroupFunction,
    ) -> PluginResult<Option<u32>> {
        self.check_generation(event.generation(), function)?;
        let key = EventKey::from_handle(event);
        if let Some(record) = self.active.get(&key) {
            return match record.state {
                EventState::Uncertain => Err(Self::cleanup_busy(function)),
                EventState::Live | EventState::CancelRequested => Ok(None),
            };
        }
        self.tombstones.get(&key).map_or_else(
            || {
                Err(PluginRefusal::PluginRefused {
                    function,
                    status: Status::INVALID,
                })
            },
            |record| Ok(Some(record.readiness)),
        )
    }

    pub(crate) fn mark_event_uncertain(&mut self, event: EventHandle) {
        if let Some(record) = self.active.get_mut(&EventKey::from_handle(event)) {
            record.state = EventState::Uncertain;
        }
    }

    pub(crate) fn mark_cancel_requested(&mut self, event: EventHandle) -> PluginResult<()> {
        self.check_generation(event.generation(), GroupFunction::CancelEvent)?;
        let record = self.active.get_mut(&EventKey::from_handle(event)).ok_or(
            PluginRefusal::PluginRefused {
                function: GroupFunction::CancelEvent,
                status: Status::INVALID,
            },
        )?;
        if record.state == EventState::Uncertain {
            return Err(Self::cleanup_busy(GroupFunction::CancelEvent));
        }
        record.state = EventState::CancelRequested;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn retire_wait(&mut self, event: EventHandle) -> PluginResult<()> {
        self.retire_waited(event, WaitRetention::KeepTerminal)
    }

    /// Retires a waited event, leaving what `retention` says (ADR-0036).
    ///
    /// With [`WaitRetention::RetireWithFront`] the session's front is `Retired` by the same wait
    /// and the session answers every later use of it itself, so the terminal record would only ever
    /// be read by a raw caller the session does not have. An execute leaves its watermark and a
    /// submit or dispatch its terminal identity, so deduplication answers exactly as it did.
    pub(crate) fn retire_waited(
        &mut self,
        event: EventHandle,
        retention: WaitRetention,
    ) -> PluginResult<()> {
        self.check_generation(event.generation(), GroupFunction::WaitEvent)?;
        let key = EventKey::from_handle(event);
        let record = self
            .active
            .remove(&key)
            .ok_or(PluginRefusal::PluginRefused {
                function: GroupFunction::WaitEvent,
                status: Status::INVALID,
            })?;
        if record.state == EventState::Uncertain {
            self.active.insert(key, record);
            return Err(Self::cleanup_busy(GroupFunction::WaitEvent));
        }
        // An execute raises its domain's watermark; a submit or dispatch keeps its identity in the
        // terminal index. Every slot either needs is reserved before anything is retired, so a
        // failed reservation leaves the event live exactly as it was.
        let watermark = match &record.dedupe {
            Some(DedupeIdentity::Execute { identity, .. }) => Some((
                WatermarkKey::of(record.parent, record.security, identity),
                identity.submission_intent,
            )),
            _ => None,
        };
        let indexed = match &record.dedupe {
            Some(dedupe @ (DedupeIdentity::Submit(_) | DedupeIdentity::Dispatch { .. })) => {
                Some((record.parent, dedupe.submission_intent()))
            }
            _ => None,
        };
        let reserved = watermark.map_or(Ok(()), |_| self.terminal_watermarks.try_reserve(1));
        let reserved = reserved.is_ok()
            && indexed.is_none_or(|index| {
                self.terminal_dedupe
                    .entry(index)
                    .or_default()
                    .try_reserve(1)
                    .is_ok()
            });
        if !reserved {
            self.active.insert(key, record);
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::WaitEvent,
            });
        }
        #[cfg(test)]
        if let Some(dedupe @ DedupeIdentity::Execute { .. }) = &record.dedupe {
            self.reference_terminal
                .entry((record.parent, dedupe.submission_intent()))
                .or_default()
                .push((record.security, dedupe.clone()));
        }
        if let Some((mark, intent)) = watermark {
            let highest = self.terminal_watermarks.entry(mark).or_insert(intent);
            *highest = (*highest).max(intent);
        }
        let keep = retention == WaitRetention::KeepTerminal || indexed.is_some();
        if keep {
            self.tombstones.insert(
                key,
                TerminalRecord {
                    parent: record.parent,
                    security: record.security,
                    // An execute's identity is answered by its watermark, not by its tombstone.
                    dedupe: if watermark.is_some() {
                        None
                    } else {
                        record.dedupe
                    },
                    readiness: 1,
                },
            );
        }
        if keep
            && let Some(index) = indexed
            && let Some(keys) = self.terminal_dedupe.get_mut(&index)
        {
            keys.push(key);
        }
        Ok(())
    }

    /// Drops the terminal index entries of a parent whose tombstones were just removed.
    fn forget_terminal_index_of(&mut self, parent: EventParent) {
        self.terminal_dedupe
            .retain(|(indexed, _), _| *indexed != parent);
        self.terminal_watermarks
            .retain(|mark, _| mark.parent != parent);
        #[cfg(test)]
        self.reference_terminal
            .retain(|(indexed, _), _| *indexed != parent);
    }

    /// The device a live or terminal event's parent is on, if the registry knows it (TF-P02-121).
    pub(crate) fn device_for_event(&self, event: EventHandle) -> Option<DeviceHandle> {
        let key = EventKey::from_handle(event);
        let parent = self
            .active
            .get(&key)
            .map(|record| record.parent)
            .or_else(|| self.tombstones.get(&key).map(|record| record.parent))?;
        self.device_for_parent(parent)
    }

    /// The device a store was opened on, if the registry holds it (TF-P02-121).
    pub(crate) fn device_for_store(&self, store: StoreHandle) -> Option<DeviceHandle> {
        self.stores.get(&store).copied()
    }

    pub(crate) fn device_for_parent(&self, parent: EventParent) -> Option<DeviceHandle> {
        match parent {
            EventParent::Allocation(key) => Some(key.device),
            EventParent::Queue(queue) => self.queues.get(&queue).copied(),
            EventParent::Executable(executable) => self.executables.get(&executable).copied(),
            EventParent::State(state) => self.states.get(&state).copied(),
            EventParent::Backend(_) => None,
        }
    }

    fn dependency_blocks(
        &self,
        dependency: &AllocationDependencies,
        allocation: EventAllocationKey,
    ) -> bool {
        match dependency {
            AllocationDependencies::Exact(keys) => keys.contains(&allocation),
            AllocationDependencies::Device(device) => *device == allocation.device,
            AllocationDependencies::Backend(backend) => self
                .devices
                .iter()
                .any(|(device, owner)| owner == backend && *device == allocation.device),
        }
    }

    fn event_references_parent(&self, parent: EventParent) -> bool {
        self.active.values().any(|record| record.parent == parent)
            || self.pending.values().any(|record| record.parent == parent)
    }

    fn event_references_device(&self, device: DeviceHandle) -> bool {
        self.active.values().any(|record| {
            matches!(&record.dependencies, AllocationDependencies::Device(found) if *found == device)
                || matches!(&record.dependencies, AllocationDependencies::Exact(keys) if keys.iter().any(|key| key.device == device))
                || matches!(&record.dependencies, AllocationDependencies::Backend(backend) if self.devices.get(&device).is_some_and(|owner| owner == backend))
        }) || self.pending.values().any(|record| {
            matches!(&record.dependencies, AllocationDependencies::Device(found) if *found == device)
                || matches!(&record.dependencies, AllocationDependencies::Exact(keys) if keys.iter().any(|key| key.device == device))
                || matches!(&record.dependencies, AllocationDependencies::Backend(backend) if self.devices.get(&device).is_some_and(|owner| owner == backend))
        })
    }

    pub(crate) fn can_free(&self, device: DeviceHandle, allocation: u64) -> PluginResult<()> {
        let key = EventAllocationKey { device, allocation };
        if !self.allocations.contains(&key) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::Free,
                status: Status::INVALID,
            });
        }
        if self
            .active
            .values()
            .any(|record| self.dependency_blocks(&record.dependencies, key))
            || self
                .pending
                .values()
                .any(|record| self.dependency_blocks(&record.dependencies, key))
        {
            return Err(Self::cleanup_busy(GroupFunction::Free));
        }
        Ok(())
    }

    pub(crate) fn can_destroy_queue(&self, queue: QueueHandle) -> PluginResult<()> {
        if !self.queues.contains_key(&queue) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::DestroyQueue,
                status: Status::INVALID,
            });
        }
        if self.event_references_parent(EventParent::Queue(queue)) {
            return Err(Self::cleanup_busy(GroupFunction::DestroyQueue));
        }
        Ok(())
    }

    pub(crate) fn can_unload(&self, executable: ExecutableHandle) -> PluginResult<()> {
        if !self.executables.contains_key(&executable) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::UnloadRegion,
                status: Status::INVALID,
            });
        }
        if self.event_references_parent(EventParent::Executable(executable)) {
            return Err(Self::cleanup_busy(GroupFunction::UnloadRegion));
        }
        Ok(())
    }

    pub(crate) fn can_release_state(&self, state: StateHandle) -> PluginResult<()> {
        if !self.states.contains_key(&state) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::ReleaseState,
                status: Status::INVALID,
            });
        }
        if self.event_references_parent(EventParent::State(state)) {
            return Err(Self::cleanup_busy(GroupFunction::ReleaseState));
        }
        Ok(())
    }

    pub(crate) fn can_close_store(&self, store: StoreHandle) -> PluginResult<()> {
        if !self.stores.contains_key(&store) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::CloseStore,
                status: Status::INVALID,
            });
        }
        Ok(())
    }

    pub(crate) fn can_close_device(&self, device: DeviceHandle) -> PluginResult<()> {
        if !self.devices.contains_key(&device) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::CloseDevice,
                status: Status::INVALID,
            });
        }
        if self.event_references_device(device)
            || self.allocations.iter().any(|key| key.device == device)
            || self.queues.values().any(|found| *found == device)
            || self.executables.values().any(|found| *found == device)
            || self.states.values().any(|found| *found == device)
            || self.stores.values().any(|found| *found == device)
        {
            return Err(Self::cleanup_busy(GroupFunction::CloseDevice));
        }
        Ok(())
    }

    pub(crate) fn can_destroy_backend(&self, backend: BackendHandle) -> PluginResult<()> {
        if !self.backends.contains_key(&backend) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::Destroy,
                status: Status::INVALID,
            });
        }
        if self.devices.values().any(|owner| *owner == backend)
            || self.event_references_parent(EventParent::Backend(backend))
        {
            return Err(Self::cleanup_busy(GroupFunction::Destroy));
        }
        Ok(())
    }

    pub(crate) fn reserve_backend(&mut self) -> PluginResult<()> {
        self.backends
            .try_reserve(1)
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::Create,
            })
    }

    pub(crate) fn register_backend(
        &mut self,
        backend: BackendHandle,
        security: SecurityEnvelope,
    ) -> PluginResult<()> {
        self.check_generation(backend.generation(), GroupFunction::Create)?;
        if self.backends.contains_key(&backend) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Create,
            });
        }
        self.backends.insert(backend, security);
        Ok(())
    }

    pub(crate) fn remove_backend(&mut self, backend: BackendHandle) {
        self.backends.remove(&backend);
        self.tombstones
            .retain(|_, record| record.parent != EventParent::Backend(backend));
        self.forget_terminal_index_of(EventParent::Backend(backend));
    }

    pub(crate) fn reserve_device(&mut self, backend: BackendHandle) -> PluginResult<()> {
        if !self.backends.contains_key(&backend) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::OpenDevice,
            });
        }
        self.devices
            .try_reserve(1)
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::OpenDevice,
            })?;
        self.device_security
            .try_reserve(1)
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::OpenDevice,
            })
    }

    pub(crate) fn register_device(
        &mut self,
        device: DeviceHandle,
        backend: BackendHandle,
        security: SecurityEnvelope,
    ) -> PluginResult<()> {
        self.check_generation(device.generation(), GroupFunction::OpenDevice)?;
        if self.devices.contains_key(&device) || self.device_security.contains_key(&device) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::OpenDevice,
            });
        }
        self.devices.insert(device, backend);
        self.device_security.insert(device, security);
        Ok(())
    }

    /// Whether the device whose `(raw, generation)` key this is is still open, under any backend.
    ///
    /// A backend's `destroy` is refused while any device it opened is open, so after a confirmed
    /// destroy every open device belongs to another live backend: this is what tells the hosting
    /// records of those devices, which the destroy keeps, from the records it retires.
    pub(crate) fn holds_device(&self, key: (u64, u64)) -> bool {
        self.devices.contains_key(&DeviceHandle::new(key.0, key.1))
    }

    pub(crate) fn remove_device(&mut self, device: DeviceHandle) {
        self.devices.remove(&device);
        self.device_security.remove(&device);
    }

    pub(crate) fn reserve_allocation(&mut self, device: DeviceHandle) -> PluginResult<()> {
        if !self.devices.contains_key(&device) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Alloc,
            });
        }
        Self::reserve_set(&mut self.allocations)
    }

    pub(crate) fn register_allocation(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
    ) -> PluginResult<()> {
        if !self
            .allocations
            .insert(EventAllocationKey { device, allocation })
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Alloc,
            });
        }
        Ok(())
    }

    pub(crate) fn remove_allocation(&mut self, device: DeviceHandle, allocation: u64) {
        let parent = EventParent::Allocation(EventAllocationKey { device, allocation });
        self.allocations
            .remove(&EventAllocationKey { device, allocation });
        self.tombstones.retain(|_, record| record.parent != parent);
        self.forget_terminal_index_of(parent);
    }

    pub(crate) fn reserve_queue(&mut self, device: DeviceHandle) -> PluginResult<()> {
        if !self.devices.contains_key(&device) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::CreateQueue,
            });
        }
        self.queues
            .try_reserve(1)
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::CreateQueue,
            })
    }

    pub(crate) fn register_queue(
        &mut self,
        queue: QueueHandle,
        device: DeviceHandle,
    ) -> PluginResult<()> {
        self.check_generation(queue.generation(), GroupFunction::CreateQueue)?;
        if self.queues.contains_key(&queue) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::CreateQueue,
            });
        }
        self.queues.insert(queue, device);
        Ok(())
    }

    pub(crate) fn remove_queue(&mut self, queue: QueueHandle) {
        self.queues.remove(&queue);
        self.tombstones
            .retain(|_, record| record.parent != EventParent::Queue(queue));
        self.forget_terminal_index_of(EventParent::Queue(queue));
    }

    pub(crate) fn reserve_executable(&mut self, device: DeviceHandle) -> PluginResult<()> {
        if !self.devices.contains_key(&device) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::CompileRegion,
            });
        }
        self.executables
            .try_reserve(1)
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::CompileRegion,
            })
    }

    pub(crate) fn register_executable(
        &mut self,
        executable: ExecutableHandle,
        device: DeviceHandle,
    ) -> PluginResult<()> {
        self.check_generation(executable.generation(), GroupFunction::CompileRegion)?;
        if self.executables.contains_key(&executable) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::CompileRegion,
            });
        }
        self.executables.insert(executable, device);
        Ok(())
    }

    pub(crate) fn remove_executable(&mut self, executable: ExecutableHandle) {
        self.executables.remove(&executable);
        self.tombstones
            .retain(|_, record| record.parent != EventParent::Executable(executable));
        self.forget_terminal_index_of(EventParent::Executable(executable));
    }

    pub(crate) fn reserve_state(&mut self, device: DeviceHandle) -> PluginResult<()> {
        if !self.devices.contains_key(&device) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::MaterializeState,
            });
        }
        self.states
            .try_reserve(1)
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::MaterializeState,
            })
    }

    pub(crate) fn register_state(
        &mut self,
        state: StateHandle,
        device: DeviceHandle,
    ) -> PluginResult<()> {
        self.check_generation(state.generation(), GroupFunction::MaterializeState)?;
        if self.states.contains_key(&state) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::MaterializeState,
            });
        }
        self.states.insert(state, device);
        Ok(())
    }

    pub(crate) fn remove_state(&mut self, state: StateHandle) {
        self.states.remove(&state);
        self.tombstones
            .retain(|_, record| record.parent != EventParent::State(state));
        self.forget_terminal_index_of(EventParent::State(state));
    }

    pub(crate) fn reserve_store(&mut self, device: DeviceHandle) -> PluginResult<()> {
        if !self.devices.contains_key(&device) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::OpenStore,
            });
        }
        self.stores
            .try_reserve(1)
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::OpenStore,
            })
    }

    pub(crate) fn register_store(
        &mut self,
        store: StoreHandle,
        device: DeviceHandle,
    ) -> PluginResult<()> {
        self.check_generation(store.generation(), GroupFunction::OpenStore)?;
        if self.stores.contains_key(&store) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::OpenStore,
            });
        }
        self.stores.insert(store, device);
        Ok(())
    }

    pub(crate) fn remove_store(&mut self, store: StoreHandle) {
        self.stores.remove(&store);
    }

    #[cfg(test)]
    pub(crate) fn test_register_cleanup_handles(
        &mut self,
        events: &[EventHandle],
    ) -> PluginResult<()> {
        let security = SecurityEnvelope {
            security_context: 11,
            tenant: 23,
        };
        let backend = BackendHandle::new(10, self.generation);
        let device = DeviceHandle::new(9, self.generation);
        let queue = QueueHandle::new(11, self.generation);
        let executable = ExecutableHandle::new(15, self.generation);
        let state = StateHandle::new(16, self.generation);
        let store = StoreHandle::new(17, self.generation);
        self.backends.insert(backend, security);
        self.devices.insert(device, backend);
        self.device_security.insert(device, security);
        self.queues.insert(queue, device);
        self.executables.insert(executable, device);
        self.states.insert(state, device);
        self.stores.insert(store, device);
        for event in events {
            let reservation = self.reserve_event(
                EventParent::Backend(backend),
                security,
                AllocationDependencies::Device(device),
                None,
                GroupFunction::Submit,
            )?;
            self.complete_event(reservation, *event, None, GroupFunction::Submit)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn security() -> SecurityEnvelope {
        SecurityEnvelope {
            security_context: 7,
            tenant: 11,
        }
    }

    fn identity() -> BackendSubmitIdentity {
        BackendSubmitIdentity {
            struct_size: std::mem::size_of::<BackendSubmitIdentity>(),
            submission_intent: 1,
            snapshot_hash: ContentHashRepr {
                digest: [1; 32],
                schema_name: [0; ContentHashRepr::SCHEMA_NAME_CAPACITY],
                schema_version: 1,
                schema_name_len: 0,
            },
            attempt: OperationAttemptKeyRepr {
                operation_kind: 1,
                sequence: 1,
                incarnation: 1,
                recovery_domain: 1,
                portable_identity: ContentHashRepr {
                    digest: [2; 32],
                    schema_name: [0; ContentHashRepr::SCHEMA_NAME_CAPACITY],
                    schema_version: 1,
                    schema_name_len: 0,
                },
            },
            state_read_lease_ids: super::super::repr::SliceRepr::empty(),
            security: security(),
        }
    }

    fn registry() -> (EventRegistry, QueueHandle, SecurityEnvelope) {
        let mut registry = EventRegistry::new(1);
        let backend = BackendHandle::new(1, 1);
        let device = DeviceHandle::new(2, 1);
        let queue = QueueHandle::new(3, 1);
        registry.reserve_backend().unwrap();
        registry.register_backend(backend, security()).unwrap();
        registry.reserve_device(backend).unwrap();
        registry
            .register_device(device, backend, security())
            .unwrap();
        registry.reserve_queue(device).unwrap();
        registry.register_queue(queue, device).unwrap();
        (registry, queue, security())
    }

    #[test]
    fn reserves_terminal_capacity_for_all_live_events() {
        let (mut registry, queue, security) = registry();
        let mut events = Vec::new();
        for index in 0..MAX_LIVE_EVENTS_PER_ADAPTER_GENERATION {
            let reservation = registry
                .reserve_event(
                    EventParent::Queue(queue),
                    security,
                    AllocationDependencies::Device(DeviceHandle::new(2, 1)),
                    None,
                    GroupFunction::Submit,
                )
                .unwrap();
            let event = EventHandle::new(100 + index as u64, 1);
            assert!(matches!(
                registry.complete_event(reservation, event, None, GroupFunction::Submit),
                Ok(EventCompletion::Inserted(_))
            ));
            events.push(event);
        }
        assert!(
            registry
                .reserve_event(
                    EventParent::Queue(queue),
                    security,
                    AllocationDependencies::Device(DeviceHandle::new(2, 1)),
                    None,
                    GroupFunction::Submit,
                )
                .is_err()
        );
        let tombstone_capacity = registry.tombstones.capacity();
        for event in events {
            registry.retire_wait(event).unwrap();
        }
        assert_eq!(
            registry.tombstones.len(),
            MAX_LIVE_EVENTS_PER_ADAPTER_GENERATION
        );
        assert_eq!(registry.tombstones.capacity(), tombstone_capacity);
    }

    /// **The terminal index answers exactly what the full scan answered, and goes with its parent.**
    ///
    /// Two thousand submissions with distinct intents are retired; every one of them is still a
    /// terminal duplicate of itself, an identity differing only in its snapshot is not, an intent
    /// never submitted is not, and removing the parent takes the index with the tombstones.
    ///
    /// **Mutation.** Key the index on the parent alone and look up the first candidate only; skip
    /// the push in `retire_wait`; leave the index behind on `remove_queue`: each fails.
    #[test]
    fn the_terminal_index_answers_what_the_scan_answered() {
        let (mut registry, queue, security) = registry();
        let identity_of = |intent: u64| {
            let mut identity = identity();
            identity.submission_intent = intent;
            DedupeIdentity::Submit(
                IdentitySnapshot::new(&identity, &[], GroupFunction::Submit).unwrap(),
            )
        };
        for intent in 1..=2_000_u64 {
            let reservation = registry
                .reserve_event(
                    EventParent::Queue(queue),
                    security,
                    AllocationDependencies::Device(DeviceHandle::new(2, 1)),
                    Some(identity_of(intent)),
                    GroupFunction::Submit,
                )
                .unwrap();
            let event = EventHandle::new(10_000 + intent, 1);
            registry
                .complete_event(reservation, event, None, GroupFunction::Submit)
                .unwrap();
            registry.retire_wait(event).unwrap();
        }
        for intent in [1_u64, 999, 2_000] {
            assert!(registry.terminal_duplicate(
                EventParent::Queue(queue),
                security,
                &identity_of(intent)
            ));
        }
        let mut other = identity();
        other.submission_intent = 5;
        other.snapshot_hash.digest = [9; 32];
        let other = DedupeIdentity::Submit(
            IdentitySnapshot::new(&other, &[], GroupFunction::Submit).unwrap(),
        );
        assert!(!registry.terminal_duplicate(EventParent::Queue(queue), security, &other));
        assert!(!registry.terminal_duplicate(
            EventParent::Queue(queue),
            security,
            &identity_of(2_001)
        ));
        assert_eq!(registry.terminal_dedupe.len(), 2_000);
        registry.remove_queue(queue);
        assert!(registry.tombstones.is_empty());
        assert!(registry.terminal_dedupe.is_empty());
        assert!(!registry.terminal_duplicate(EventParent::Queue(queue), security, &identity_of(1)));
    }

    /// An execute identity for `intent` under `security` and `recovery_domain`, with a snapshot
    /// digest that tells two otherwise equal identities apart.
    fn execute_identity(
        intent: u64,
        security: SecurityEnvelope,
        recovery_domain: u64,
        snapshot: u8,
    ) -> DedupeIdentity {
        let mut identity = identity();
        identity.submission_intent = intent;
        identity.security = security;
        identity.attempt.recovery_domain = recovery_domain;
        identity.snapshot_hash.digest = [snapshot; 32];
        DedupeIdentity::Execute {
            identity: IdentitySnapshot::new(&identity, &[], GroupFunction::Execute).unwrap(),
            preconditions: Vec::new(),
            publication_contracts: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        }
    }

    fn executable_registry() -> (EventRegistry, EventParent, SecurityEnvelope) {
        let (mut registry, _queue, security) = registry();
        let executable = ExecutableHandle::new(4, 1);
        registry
            .reserve_executable(DeviceHandle::new(2, 1))
            .unwrap();
        registry
            .register_executable(executable, DeviceHandle::new(2, 1))
            .unwrap();
        (registry, EventParent::Executable(executable), security)
    }

    fn live_execute(
        registry: &mut EventRegistry,
        parent: EventParent,
        security: SecurityEnvelope,
        dedupe: DedupeIdentity,
        raw: u64,
    ) -> EventHandle {
        let reservation = registry
            .reserve_event(
                parent,
                security,
                AllocationDependencies::Device(DeviceHandle::new(2, 1)),
                Some(dedupe),
                GroupFunction::Execute,
            )
            .unwrap();
        let event = EventHandle::new(raw, 1);
        registry
            .complete_event(reservation, event, None, GroupFunction::Execute)
            .unwrap();
        event
    }

    /// **The execute watermark answers what the terminal identity scan answered** (ADR-0036).
    ///
    /// Two thousand execute identities are waited on, alternately by the raw wait and by the
    /// front-retiring one. Every `terminal_duplicate` call also runs the old full scan over the
    /// identities the per-execute tombstones used to hold and asserts the same answer
    /// (`check_against_reference_scan`), so each question below is asked of both. Every waited
    /// identity is a terminal duplicate of itself; one never submitted above the watermark is not;
    /// another security envelope or recovery domain is another watermark; an identity still live
    /// is answered by the live path whatever the watermark says; and the producer's retirement
    /// takes the watermark with it. One watermark stands for all two thousand, and only the raw
    /// waits left a terminal record.
    ///
    /// The only answer that differs is the amended one, asked with the divergence allowed: a
    /// genuinely distinct identity at or below the watermark is now refused (the scan let it run).
    ///
    /// **Mutation.** Skip the watermark raise in `retire_waited`, key the watermark without the
    /// security context or without the tenant, or drop the outstanding-identity exclusion: each
    /// fails.
    #[test]
    fn the_execute_watermark_answers_what_the_terminal_scan_answered() {
        let (mut registry, parent, security) = executable_registry();
        let other_security = SecurityEnvelope {
            security_context: 8,
            tenant: 11,
        };
        for intent in 1..=2_000_u64 {
            let event = live_execute(
                &mut registry,
                parent,
                security,
                execute_identity(intent, security, 1, 1),
                10_000 + intent,
            );
            let retention = if intent % 2 == 0 {
                WaitRetention::KeepTerminal
            } else {
                WaitRetention::RetireWithFront
            };
            registry.retire_waited(event, retention).unwrap();
        }
        for intent in [1_u64, 2, 999, 2_000] {
            assert!(registry.terminal_duplicate(
                parent,
                security,
                &execute_identity(intent, security, 1, 1)
            ));
        }
        assert!(!registry.terminal_duplicate(
            parent,
            security,
            &execute_identity(2_001, security, 1, 1)
        ));
        assert!(!registry.terminal_duplicate(
            parent,
            other_security,
            &execute_identity(5, other_security, 1, 1)
        ));
        // Only the tenant differs, under the same security context: another watermark.
        let other_tenant = SecurityEnvelope {
            security_context: security.security_context,
            tenant: 12,
        };
        assert!(!registry.terminal_duplicate(
            parent,
            other_tenant,
            &execute_identity(5, other_tenant, 1, 1)
        ));
        assert!(!registry.terminal_duplicate(
            parent,
            security,
            &execute_identity(5, security, 2, 1)
        ));
        // Live below the watermark: not terminal, it has not been waited on.
        let live = execute_identity(1_500, security, 1, 2);
        let event = live_execute(&mut registry, parent, security, live.clone(), 50_000);
        assert!(!registry.terminal_duplicate(parent, security, &live));
        assert_eq!(registry.live_duplicate(parent, &live), Some((event, None)));
        registry
            .retire_waited(event, WaitRetention::RetireWithFront)
            .unwrap();
        assert!(registry.terminal_duplicate(parent, security, &live));

        let counts = registry.record_counts();
        assert_eq!(counts.watermarks, 1);
        assert_eq!(counts.terminal, 1_000);
        assert_eq!(counts.terminal_index, 0);
        assert_eq!(counts.live, 0);

        // The amended answer: distinct from every waited identity, at or below the watermark.
        registry.allow_watermark_divergence = true;
        assert!(registry.terminal_duplicate(
            parent,
            security,
            &execute_identity(5, security, 1, 9)
        ));
        registry.allow_watermark_divergence = false;

        let EventParent::Executable(executable) = parent else {
            unreachable!("an executable parent");
        };
        registry.remove_executable(executable);
        assert_eq!(registry.record_counts(), EventRecordCounts::default());
        assert!(!registry.terminal_duplicate(
            parent,
            security,
            &execute_identity(1, security, 1, 1)
        ));
    }

    /// **A front-retiring wait leaves nothing of a copy, and keeps a submit's identity** (ADR-0036).
    ///
    /// **Mutation.** Keep the terminal record on every wait: the copy's terminal count is one.
    #[test]
    fn a_front_retiring_wait_keeps_only_what_deduplication_needs() {
        let (mut registry, queue, security) = registry();
        let device = DeviceHandle::new(2, 1);
        registry.reserve_allocation(device).unwrap();
        registry.register_allocation(device, 44).unwrap();
        let key = EventAllocationKey {
            device,
            allocation: 44,
        };
        let reservation = registry
            .reserve_event(
                EventParent::Allocation(key),
                security,
                AllocationDependencies::Exact(vec![key]),
                None,
                GroupFunction::CopyToHost,
            )
            .unwrap();
        let copy = EventHandle::new(300, 1);
        registry
            .complete_event(reservation, copy, None, GroupFunction::CopyToHost)
            .unwrap();
        registry
            .retire_waited(copy, WaitRetention::RetireWithFront)
            .unwrap();
        assert_eq!(registry.record_counts(), EventRecordCounts::default());
        // The handle is unknown to the host again: the backend validates it (ADR-0018).
        assert!(matches!(
            registry.query(copy, GroupFunction::QueryEvent),
            Err(PluginRefusal::PluginRefused {
                status: Status::INVALID,
                ..
            })
        ));

        let dedupe = DedupeIdentity::Submit(
            IdentitySnapshot::new(&identity(), &[], GroupFunction::Submit).unwrap(),
        );
        let reservation = registry
            .reserve_event(
                EventParent::Queue(queue),
                security,
                AllocationDependencies::Device(device),
                Some(dedupe.clone()),
                GroupFunction::Submit,
            )
            .unwrap();
        let submit = EventHandle::new(301, 1);
        registry
            .complete_event(reservation, submit, None, GroupFunction::Submit)
            .unwrap();
        registry
            .retire_waited(submit, WaitRetention::RetireWithFront)
            .unwrap();
        assert!(registry.terminal_duplicate(EventParent::Queue(queue), security, &dedupe));
        let counts = registry.record_counts();
        assert_eq!((counts.terminal, counts.terminal_index), (1, 1));
    }

    #[test]
    fn query_and_cancel_do_not_retire_an_event() {
        let (mut registry, queue, security) = registry();
        let reservation = registry
            .reserve_event(
                EventParent::Queue(queue),
                security,
                AllocationDependencies::Device(DeviceHandle::new(2, 1)),
                None,
                GroupFunction::Submit,
            )
            .unwrap();
        let event = EventHandle::new(101, 1);
        registry
            .complete_event(reservation, event, None, GroupFunction::Submit)
            .unwrap();
        assert_eq!(registry.query(event, GroupFunction::QueryEvent), Ok(None));
        registry.mark_cancel_requested(event).unwrap();
        assert_eq!(registry.query(event, GroupFunction::QueryEvent), Ok(None));
        assert!(registry.tombstones.is_empty());
        registry.retire_wait(event).unwrap();
        assert_eq!(
            registry.query(event, GroupFunction::QueryEvent),
            Ok(Some(1))
        );
    }

    #[test]
    fn unknown_same_generation_events_are_refused_without_state_changes() {
        let (mut registry, _queue, _security) = registry();
        let event = EventHandle::new(999, 1);
        assert!(matches!(
            registry.query(event, GroupFunction::QueryEvent),
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::QueryEvent,
                status: Status::INVALID
            })
        ));
        assert!(matches!(
            registry.mark_cancel_requested(event),
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::CancelEvent,
                status: Status::INVALID
            })
        ));
        assert!(matches!(
            registry.retire_wait(event),
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::WaitEvent,
                status: Status::INVALID
            })
        ));
        assert!(registry.active.is_empty());
        assert!(registry.tombstones.is_empty());
    }

    #[test]
    fn terminal_identity_blocks_duplicate_and_handle_reuse() {
        let (mut registry, queue, security) = registry();
        let dedupe = DedupeIdentity::Submit(
            IdentitySnapshot::new(&identity(), &[], GroupFunction::Submit).unwrap(),
        );
        let reservation = registry
            .reserve_event(
                EventParent::Queue(queue),
                security,
                AllocationDependencies::Device(DeviceHandle::new(2, 1)),
                Some(dedupe.clone()),
                GroupFunction::Submit,
            )
            .unwrap();
        let event = EventHandle::new(100, 1);
        registry
            .complete_event(reservation, event, None, GroupFunction::Submit)
            .unwrap();
        registry.retire_wait(event).unwrap();
        assert!(registry.terminal_duplicate(EventParent::Queue(queue), security, &dedupe));
        let reservation = registry
            .reserve_event(
                EventParent::Queue(queue),
                security,
                AllocationDependencies::Device(DeviceHandle::new(2, 1)),
                None,
                GroupFunction::Submit,
            )
            .unwrap();
        assert!(
            registry
                .complete_event(reservation, event, None, GroupFunction::Submit)
                .is_err()
        );
    }

    #[test]
    fn reservation_ticket_exhaustion_is_refused_without_reuse() {
        let (mut registry, queue, security) = registry();
        registry.next_reservation = u64::MAX;
        assert!(
            registry
                .reserve_event(
                    EventParent::Queue(queue),
                    security,
                    AllocationDependencies::Device(DeviceHandle::new(2, 1)),
                    None,
                    GroupFunction::Submit,
                )
                .is_err()
        );
        assert!(registry.pending.is_empty());
    }

    #[test]
    fn retired_allocation_and_backend_remove_only_their_tombstones() {
        let (mut registry, queue, security) = registry();
        let backend = BackendHandle::new(1, 1);
        let device = DeviceHandle::new(2, 1);
        registry.reserve_allocation(device).unwrap();
        let allocation = 44;
        registry.register_allocation(device, allocation).unwrap();
        let allocation_key = EventAllocationKey { device, allocation };
        let allocation_reservation = registry
            .reserve_event(
                EventParent::Allocation(allocation_key),
                security,
                AllocationDependencies::Exact(vec![allocation_key]),
                None,
                GroupFunction::CopyFromHost,
            )
            .unwrap();
        let allocation_event = EventHandle::new(400, 1);
        registry
            .complete_event(
                allocation_reservation,
                allocation_event,
                None,
                GroupFunction::CopyFromHost,
            )
            .unwrap();
        registry.retire_wait(allocation_event).unwrap();

        let backend_reservation = registry
            .reserve_event(
                EventParent::Backend(backend),
                security,
                AllocationDependencies::Backend(backend),
                None,
                GroupFunction::DispatchDeduplicated,
            )
            .unwrap();
        let backend_event = EventHandle::new(401, 1);
        registry
            .complete_event(
                backend_reservation,
                backend_event,
                None,
                GroupFunction::DispatchDeduplicated,
            )
            .unwrap();
        registry.retire_wait(backend_event).unwrap();

        registry.remove_allocation(device, allocation);
        assert!(
            !registry
                .tombstones
                .contains_key(&EventKey::from_handle(allocation_event))
        );
        assert!(
            registry
                .tombstones
                .contains_key(&EventKey::from_handle(backend_event))
        );
        registry.remove_backend(backend);
        assert!(
            !registry
                .tombstones
                .contains_key(&EventKey::from_handle(backend_event))
        );
        assert!(registry.queues.contains_key(&queue));
    }

    #[test]
    fn cleanup_requires_registered_current_generation_parents() {
        let (registry, _queue, _security) = registry();
        let unknown_device = DeviceHandle::new(88, 1);
        let unknown_backend = BackendHandle::new(89, 1);
        assert!(matches!(
            registry.can_free(unknown_device, 1),
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::Free,
                status: Status::INVALID
            })
        ));
        assert!(matches!(
            registry.can_destroy_queue(QueueHandle::new(90, 1)),
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::DestroyQueue,
                status: Status::INVALID
            })
        ));
        assert!(matches!(
            registry.can_unload(ExecutableHandle::new(91, 1)),
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::UnloadRegion,
                status: Status::INVALID
            })
        ));
        assert!(matches!(
            registry.can_release_state(StateHandle::new(92, 1)),
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::ReleaseState,
                status: Status::INVALID
            })
        ));
        assert!(matches!(
            registry.can_close_store(StoreHandle::new(93, 1)),
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::CloseStore,
                status: Status::INVALID
            })
        ));
        assert!(matches!(
            registry.can_close_device(unknown_device),
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::CloseDevice,
                status: Status::INVALID
            })
        ));
        assert!(matches!(
            registry.can_destroy_backend(unknown_backend),
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::Destroy,
                status: Status::INVALID
            })
        ));
    }

    #[test]
    fn duplicate_allocation_registration_is_rejected() {
        let (mut registry, _queue, _security) = registry();
        let device = DeviceHandle::new(2, 1);
        registry.reserve_allocation(device).unwrap();
        registry.register_allocation(device, 55).unwrap();
        registry.reserve_allocation(device).unwrap();
        assert!(matches!(
            registry.register_allocation(device, 55),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Alloc
            })
        ));
    }
}
