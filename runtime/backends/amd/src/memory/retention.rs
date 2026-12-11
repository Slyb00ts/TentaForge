// =============================================================================
// File: retention.rs
// Description: Per-card retention of dropped KFD allocations, queue-use quiescence and the one
//              ordered, panic-safe retirement transaction (ADR-0032).
// Example: context.retention().retire_parked()
// =============================================================================

//! **Where a dropped allocation goes, and the only road back to the driver.**
//!
//! `MemoryBuffer` and `SplitArena` used to release their KFD objects and address ranges from `Drop`
//! with best-effort syscalls whose results were ignored, and with no proof that no queue of the
//! card could still address the memory. Now `Drop` makes no syscall: it moves the exact
//! construction record into this per-card owner. Retirement is one explicit transaction here,
//! and it runs only while the queue-use records of the card show nothing committed without a
//! proven completion.
//!
//! **What an entered nonzero syscall means here: nothing is known.** A unit whose UNMAP, FREE or
//! range release was entered and did not succeed is quarantined for the life of the process, with
//! its ledger charge kept. No errno is retried. The only retry is a later drain of a unit for which
//! no retirement syscall was ever entered, because the card was not quiescent.
//!
//! **Not claimed** (ADR-0032): that the driver performs the order correctly, that a zero
//! `DESTROY_QUEUE` means no packet of the queue still uses a VA, that a failed `CREATE_QUEUE` or an
//! unrung queue ran no GPU work, or that a successful completion wait means no packet still uses a
//! VA. Each of those is an assumption this owner acts on, not a kernel contract.

use super::{
    ChargedAs, HoleRestore, HostMapReply, KfdReply, MemoryBuffer, MemoryKind, PieceHole,
    RangeRelease, VaReservation,
};
use crate::submit::ResidentLedger;
use crate::uapi::{self, Entered, KfdIoctlFreeMemoryArgs, KfdIoctlMapMemoryArgs};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io;
use std::marker::PhantomData;
use std::num::NonZeroU32;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

// ---------------------------------------------------------------------------------------------
// Ownership records
// ---------------------------------------------------------------------------------------------

/// A fully constructed allocation: what `MemoryBuffer` owns. No Drop.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlacedAllocation {
    pub(super) handle: u64,
    pub(super) address: NonNull<u8>,
    /// Aligned, as the driver took it.
    pub(super) size: usize,
    pub(super) kind: MemoryKind,
    /// What it is held as on its card's ledger (ADR-0069 step 2a).
    pub(super) holding: ChargedAs,
    /// `n_success` of `MAP_MEMORY_TO_GPU`.
    pub(super) devices: NonZeroU32,
}

/// One KFD object exactly as far as construction or retirement got. No Drop, not Clone.
///
/// Invariant (F8): a record exists only once `ALLOC_MEMORY_OF_GPU` has been entered, and every
/// record is charged `size` on `kind`'s side of the card's `ResidentLedger`, whatever ALLOC
/// returned. The charge is given back only by a completed retirement of the unit holding the
/// record.
#[derive(Debug)]
pub(crate) struct AllocationRecord {
    /// Where the object sits. Retirement works from handles and the range; the address is read back
    /// only to forget the object's region (`kernels::fresh_reads`) once FREE returned. It is part of
    /// the exact state a retained owner keeps, printed by `Debug` and read by the test snapshot.
    pub(super) address: NonNull<u8>,
    pub(super) size: usize,
    pub(super) kind: MemoryKind,
    /// What it is charged as on its card's ledger, until the record retires (ADR-0069 step 2a).
    pub(super) holding: ChargedAs,
    pub(super) object: KfdObject,
    pub(super) host: HostMapping,
    pub(super) gpu: GpuMapping,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KfdObject {
    Allocated {
        handle: u64,
    },
    /// ALLOC entered and returned nonzero; no handle is known.
    AllocEntered {
        errno: i32,
    },
    /// FREE returned zero; the range may still be held.
    Freed {
        handle: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HostMapping {
    /// The kind is not host-accessible.
    NotRequested,
    /// Not attempted, or refused before the call.
    NotMapped,
    Mapped,
    /// `MAP_FIXED` entered and failed or misplaced.
    Uncertain(HostMapReply),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuMapping {
    /// Not attempted, or returned with `n_success` 0.
    NotMapped,
    Mapped {
        devices: NonZeroU32,
    },
    Uncertain {
        entered: Entered,
        n_success: u32,
    },
}

impl From<PlacedAllocation> for AllocationRecord {
    fn from(placed: PlacedAllocation) -> Self {
        Self {
            address: placed.address,
            size: placed.size,
            kind: placed.kind,
            holding: placed.holding,
            object: KfdObject::Allocated {
                handle: placed.handle,
            },
            host: if placed.kind.render_mapped() {
                HostMapping::Mapped
            } else {
                HostMapping::NotRequested
            },
            gpu: GpuMapping::Mapped {
                devices: placed.devices,
            },
        }
    }
}

impl AllocationRecord {
    /// The construction uncertainty this record carries, classified without a syscall.
    const fn uncertainty(&self) -> Option<ConstructionUncertainty> {
        if matches!(self.object, KfdObject::AllocEntered { .. }) {
            Some(ConstructionUncertainty::AllocEntered)
        } else if matches!(self.host, HostMapping::Uncertain(_)) {
            Some(ConstructionUncertainty::HostMap)
        } else if matches!(self.gpu, GpuMapping::Uncertain { .. }) {
            Some(ConstructionUncertainty::GpuMap)
        } else {
            None
        }
    }
}

/// The unit of retirement. A range is released once, after every KFD object in it.
#[derive(Debug)]
pub(crate) enum RetentionUnit {
    Buffer {
        record: AllocationRecord,
        range: Option<VaReservation>,
    },
    /// `range` is `Some` from park until a release call takes it; it stays `None` only for a unit
    /// whose range moved into a release call that panicked (a leak, the safe direction), so the
    /// unwind guard keeps the records and their charge.
    Arena {
        range: Option<VaReservation>,
        card: Option<AllocationRecord>,
        host: Option<AllocationRecord>,
    },
    /// **One piece retired out of a live arena** (a slot or an extent of a cache range, given back
    /// while the range lives): its record, and the hole it leaves in the arena's range, restored to an inaccessible reservation after FREE instead of a range release. A
    /// piece whose hole is `None` (a placement that failed into it) is quarantined at park.
    Piece {
        record: AllocationRecord,
        hole: Option<PieceHole>,
    },
}

impl RetentionUnit {
    /// The records of this unit, in retirement order: `Only`, then `Card`, then `Slot`, then
    /// `Host`.
    fn records(&self) -> impl Iterator<Item = (Piece, &AllocationRecord)> {
        let (only, card, slot, host) = match self {
            Self::Buffer { record, .. } => (Some(record), None, None, None),
            Self::Arena { card, host, .. } => (None, card.as_ref(), None, host.as_ref()),
            Self::Piece { record, .. } => (None, None, Some(record), None),
        };
        [
            (Piece::Only, only),
            (Piece::Card, card),
            (Piece::Slot, slot),
            (Piece::Host, host),
        ]
        .into_iter()
        .filter_map(|(piece, record)| record.map(|record| (piece, record)))
    }

    fn record_mut(&mut self, piece: Piece) -> Option<&mut AllocationRecord> {
        match (self, piece) {
            (Self::Buffer { record, .. }, Piece::Only) => Some(record),
            (Self::Arena { card, .. }, Piece::Card) => card.as_mut(),
            (Self::Piece { record, .. }, Piece::Slot) => Some(record),
            (Self::Arena { host, .. }, Piece::Host) => host.as_mut(),
            _ => None,
        }
    }

    /// The range a unit releases last, `None` for a piece, which restores its hole instead.
    fn range_slot(&mut self) -> Option<&mut Option<VaReservation>> {
        match self {
            Self::Buffer { range, .. } | Self::Arena { range, .. } => Some(range),
            Self::Piece { .. } => None,
        }
    }

    /// Whether this unit is one piece out of a live arena ([`Self::Piece`]).
    const fn is_piece(&self) -> bool {
        matches!(self, Self::Piece { .. })
    }

    /// A piece's hole, taken for its restore.
    fn take_hole(&mut self) -> Option<PieceHole> {
        match self {
            Self::Piece { hole, .. } => hole.take(),
            Self::Buffer { .. } | Self::Arena { .. } => None,
        }
    }

    /// Classifies a unit at park time, without a syscall.
    fn quarantine_cause(&self) -> Option<QuarantineCause> {
        if let Some(uncertainty) = self.records().find_map(|(_, record)| record.uncertainty()) {
            return Some(QuarantineCause::Construction(uncertainty));
        }
        match self {
            Self::Buffer { range: None, .. }
            | Self::Arena { range: None, .. }
            | Self::Piece { hole: None, .. } => Some(QuarantineCause::PieceOutsideArena),
            Self::Buffer { range: Some(_), .. }
            | Self::Arena { range: Some(_), .. }
            | Self::Piece { hole: Some(_), .. } => None,
        }
    }
}

// SAFETY: the addresses in a unit belong to the process rather than to the thread that mapped
// them — the argument `SharedAllocation` already makes in `plugin/executor.rs`. The retention owner
// never dereferences them, and every unit, record and reservation it holds is touched only under
// its mutex. This is the one place the state crosses threads, so the argument is made once, for
// everything behind that mutex.
unsafe impl Send for RetentionState {}

// ---------------------------------------------------------------------------------------------
// Retention owner
// ---------------------------------------------------------------------------------------------

/// **The per-card owner of every dropped, partial or uncertain allocation, and of the card's
/// queue-use records.**
///
/// Built once per card by the uncached `NativeContext` open, from that context's KFD descriptor,
/// discovered `gpu_id` and ledger. It has no `Drop`: if it were dropped, its records would leak,
/// which is the safe direction.
#[derive(Debug)]
pub(crate) struct AllocationRetention {
    kfd: Arc<File>,
    gpu_id: u32,
    resident: Arc<ResidentLedger>,
    /// **The card's class accounts** (ADR-0069 step 2a): every card record this owner holds is
    /// charged to one of them, or to its pool's or the graph class's own account, from its ALLOC to
    /// its retirement. `None` for an owner of no card ledger (a scripted test's).
    classes: Option<CardClasses>,
    state: Mutex<RetentionState>,
}

/// **The card's `Weights`, `Fixed` and `Ordinary` accounts of its [`DeviceLedger`]**
/// ([`crate::submit::NativeContext::device_ledger`], ADR-0069 step 2a), in the card's charge
/// granule ([`CLASS_GRANULE`]). They take nothing of the one byte budget `P`, and under the card's
/// rule (`DriverRefuses`) refuse nothing: they say what the card holds and as what.
///
/// [`DeviceLedger`]: tenta_cache::device_ledger::DeviceLedger
#[derive(Debug)]
struct CardClasses {
    weights: tenta_cache::device_ledger::Account,
    fixed: tenta_cache::device_ledger::Account,
    ordinary: tenta_cache::device_ledger::Account,
}

/// **The granule a card record is charged to its class in**: the card's allocation granule, which
/// the pools and the graph class are charged in too, and the plan's charge prices an allocation at.
pub(crate) const CLASS_GRANULE: u64 = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;

/// **What each class account of a card holds now** ([`AllocationRetention::class_backed`]).
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ClassBacked {
    pub(crate) weights: u64,
    pub(crate) fixed: u64,
    pub(crate) ordinary: u64,
}

impl CardClasses {
    fn open(ledger: &tenta_cache::device_ledger::DeviceLedger) -> Option<Self> {
        use tenta_cache::device_ledger::{AccountClass, OwnerKey};
        let open = |class| ledger.open(OwnerKey::UNNAMED, class, CLASS_GRANULE).ok();
        Some(Self {
            weights: open(AccountClass::Weights)?,
            fixed: open(AccountClass::Fixed)?,
            ordinary: open(AccountClass::Ordinary {
                rows: u32::MAX,
                most: u64::MAX,
            })?,
        })
    }

    /// The account a holding is charged to here: none for `Pooled` and `Graph`, whose bytes are
    /// their pool's and the graph class's own accounts'.
    const fn account(&self, holding: ChargedAs) -> Option<&tenta_cache::device_ledger::Account> {
        match holding {
            ChargedAs::Weights => Some(&self.weights),
            ChargedAs::Fixed => Some(&self.fixed),
            ChargedAs::Ordinary => Some(&self.ordinary),
            ChargedAs::Graph | ChargedAs::Pooled => None,
        }
    }
}

/// The bytes a card record of `size` is charged to its class: whole granules.
const fn class_charge(size: u64) -> u64 {
    size.div_ceil(CLASS_GRANULE).saturating_mul(CLASS_GRANULE)
}

#[derive(Debug, Default)]
struct RetentionState {
    next_queue: u64,
    queues: BTreeMap<u64, QueueEntry>,
    /// Sticky: the first cause wins.
    first_freeze: Option<FreezeCause>,
    /// Sticky: the first cause wins.
    first_queue_quarantine: Option<QueueQuarantine>,
    /// Retirable; no retirement syscall entered yet.
    parked: VecDeque<RetentionUnit>,
    /// Never retried; charge retained.
    quarantined: Vec<QuarantinedUnit>,
    kernel_owned: Vec<(AllocationRecord, Option<VaReservation>)>,
    retired_units: u64,
    destroys_entered: u64,
    destroys_settled: u64,
    /// `CREATE_QUEUE` entered nonzero.
    queue_create_failures: u64,
    /// `CreatedQueue::abandon`'s `DESTROY_QUEUE` entered nonzero.
    unrung_destroy_failures: u64,
    last_drain: Option<DrainOutcome>,
    /// Every retirement call and its reply, for H1 and W8.
    #[cfg(test)]
    log: Vec<RetirementEvent>,
}

#[derive(Debug)]
pub(crate) struct QuarantinedUnit {
    unit: RetentionUnit,
    /// Why the unit is never retried. Kept with the unit for `Debug` and the test snapshot; the
    /// production report counts units and bytes, and carries only the first queue quarantine.
    #[cfg_attr(not(test), allow(dead_code))]
    cause: QuarantineCause,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QuarantineCause {
    /// Classified at park, no syscall.
    Construction(ConstructionUncertainty),
    /// A `Buffer` with range `None`; unreachable by API, kept conservative.
    PieceOutsideArena,
    Entered {
        step: RetirementStep,
        outcome: Entered,
        n_success: Option<u32>,
    },
    RangeRetained {
        errno: i32,
    },
    /// A retired piece's hole was not restored: what it maps is not known.
    HoleRetained {
        errno: i32,
    },
    /// A panic unwound through this unit's retirement.
    Interrupted {
        step: Option<RetirementStep>,
    },
    /// One of the four buffers of a queue whose `CREATE_QUEUE` returned nonzero.
    QueueCreateEntered {
        errno: i32,
    },
    /// One of the four buffers of a `CreatedQueue` whose `DESTROY_QUEUE` returned nonzero.
    UnrungDestroyEntered {
        errno: i32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConstructionUncertainty {
    AllocEntered,
    HostMap,
    GpuMap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RetirementStep {
    UnmapFromGpu(Piece),
    FreeMemory(Piece),
    ReleaseRange,
    RestoreHole,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Piece {
    Only,
    Card,
    /// A piece placed and retired inside a live arena's range (a slot or an extent).
    Slot,
    Host,
}

#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrainOutcome {
    NothingParked,
    NotQuiescent {
        creating: usize,
        committed: usize,
        wait_failed: usize,
        frozen: usize,
    },
    Completed {
        retired: usize,
        quarantined: usize,
    },
}

/// The retirement calls of one drain. The production implementation is [`KfdRetirement`].
pub(crate) trait RetirementCalls {
    fn unmap_from_gpu(&mut self, handle: u64, gpu_id: u32, devices: NonZeroU32) -> KfdReply<u32>;
    fn free_memory(&mut self, handle: u64) -> Entered;
    fn release_range(&mut self, range: VaReservation) -> RangeRelease;
    fn restore_hole(&mut self, hole: PieceHole) -> HoleRestore;
}

/// The only production `RetirementCalls` (D5); `release_range` is `VaReservation::release`.
/// Built only by [`AllocationRetention::kfd_retirement`], so retirement always uses the original
/// owner's descriptor.
pub(super) struct KfdRetirement<'a> {
    kfd: &'a File,
}

impl RetirementCalls for KfdRetirement<'_> {
    fn unmap_from_gpu(&mut self, handle: u64, gpu_id: u32, devices: NonZeroU32) -> KfdReply<u32> {
        let device = [gpu_id];
        // The kernel reads `n_devices` ids from the array. A unit is parked `Mapped` only when its
        // one-device map returned `n_success == 1` (placement admits nothing else), so the count
        // always equals this one-element array; a larger count would read past it.
        debug_assert_eq!(
            devices.get() as usize,
            device.len(),
            "an unmap names more devices than the one-element id array holds"
        );
        let mut arguments = KfdIoctlMapMemoryArgs {
            handle,
            device_ids_array_ptr: device.as_ptr() as u64,
            n_devices: devices.get(),
            n_success: 0,
        };
        let entered = uapi::ioctl_entered(self.kfd, uapi::UNMAP_MEMORY_FROM_GPU, &mut arguments);
        KfdReply {
            entered,
            value: arguments.n_success,
        }
    }

    fn free_memory(&mut self, handle: u64) -> Entered {
        let mut arguments = KfdIoctlFreeMemoryArgs { handle };
        uapi::ioctl_entered(self.kfd, uapi::FREE_MEMORY_OF_GPU, &mut arguments)
    }

    fn release_range(&mut self, range: VaReservation) -> RangeRelease {
        range.release()
    }

    fn restore_hole(&mut self, hole: PieceHole) -> HoleRestore {
        hole.restore()
    }
}

impl AllocationRetention {
    pub(crate) fn new(kfd: Arc<File>, gpu_id: u32, resident: Arc<ResidentLedger>) -> Self {
        Self {
            kfd,
            gpu_id,
            resident,
            classes: None,
            state: Mutex::new(RetentionState::default()),
        }
    }

    /// [`Self::new`] whose card records are charged to the class accounts of the card's `ledger`
    /// (ADR-0069 step 2a).
    pub(crate) fn on_ledger(
        kfd: Arc<File>,
        gpu_id: u32,
        resident: Arc<ResidentLedger>,
        ledger: &tenta_cache::device_ledger::DeviceLedger,
    ) -> Self {
        Self {
            classes: CardClasses::open(ledger),
            ..Self::new(kfd, gpu_id, resident)
        }
    }

    /// **Charges a card record of `size` bytes to `holding`'s class account** (whatever ALLOC
    /// answered, as [`ResidentLedger::took`] counts it: a charge never given back is the fail-closed
    /// direction). A host-memory kind charges nothing to the card.
    pub(super) fn charge_class(&self, holding: ChargedAs, kind: MemoryKind, size: u64) {
        if !kind.on_the_card() {
            return;
        }
        if let Some(account) = self.classes.as_ref().and_then(|c| c.account(holding))
            && let Ok(grant) = account.request(size)
        {
            account.mapped(grant);
        }
    }

    /// **Gives a retired card record's charge back to its class account**: only where the record
    /// retired ([`Self::retire_parked_with`], beside [`ResidentLedger::gave_back`]) or where its
    /// holder named another class ([`Self::move_class`]).
    pub(super) fn discharge_class(&self, holding: ChargedAs, kind: MemoryKind, size: u64) {
        if !kind.on_the_card() {
            return;
        }
        if let Some(account) = self.classes.as_ref().and_then(|c| c.account(holding)) {
            account.unmapped(class_charge(size));
        }
    }

    /// **A live record's holder names its class**: its charge moves from `from` to `to`.
    pub(super) fn move_class(&self, kind: MemoryKind, size: u64, from: ChargedAs, to: ChargedAs) {
        if from == to {
            return;
        }
        self.discharge_class(from, kind, size);
        self.charge_class(to, kind, size);
    }

    /// **What each class account of the card holds now** (zero for an owner of no card ledger).
    #[cfg(test)]
    pub(crate) fn class_backed(&self) -> ClassBacked {
        self.classes
            .as_ref()
            .map_or_else(ClassBacked::default, |classes| ClassBacked {
                weights: classes.weights.own_mapped(),
                fixed: classes.fixed.own_mapped(),
                ordinary: classes.ordinary.own_mapped(),
            })
    }

    pub(crate) fn resident(&self) -> &ResidentLedger {
        &self.resident
    }

    /// The `gpu_id` of the context this owner was built from, which every allocation it retains
    /// was placed and mapped with.
    pub(crate) const fn gpu_id(&self) -> u32 {
        self.gpu_id
    }

    fn lock(&self) -> MutexGuard<'_, RetentionState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Retention: called only by `MemoryBuffer::Drop`, `SplitArena::Drop` and construction failure.
    /// Classifies (no syscall) into `parked` or `quarantined`.
    pub(super) fn park(&self, unit: RetentionUnit) {
        let mut state = self.lock();
        match unit.quarantine_cause() {
            Some(cause) => state.quarantined.push(QuarantinedUnit { unit, cause }),
            None => state.parked.push_back(unit),
        }
    }

    /// **Whether a unit this owner holds, parked or quarantined, still carries the KFD object
    /// `handle`**: a retired unit carries none. What a caller that needs one piece gone now (a slot
    /// of a cache range, before another is placed at its address) asks after a drain.
    pub(super) fn retains(&self, handle: u64) -> bool {
        let state = self.lock();
        let carries = |unit: &RetentionUnit| {
            unit.records().any(|(_, record)| {
                matches!(record.object, KfdObject::Allocated { handle: held } | KfdObject::Freed { handle: held } if held == handle)
            })
        };
        state.parked.iter().any(carries)
            || state
                .quarantined
                .iter()
                .any(|quarantined| carries(&quarantined.unit))
    }

    /// A buffer the kernel still holds (the event page). Never retired and never given back.
    pub(super) fn keep_kernel_owned(&self, record: AllocationRecord, range: Option<VaReservation>) {
        self.lock().kernel_owned.push((record, range));
    }

    /// The one production `RetirementCalls` value, over this owner's own descriptor (D5).
    pub(super) fn kfd_retirement(&self) -> KfdRetirement<'_> {
        KfdRetirement { kfd: &self.kfd }
    }

    /// **Whether a unit with a record at `address` is still parked or quarantined** (not retired):
    /// what a registration given back asks before it tells the host its pages are free to unmap.
    pub(crate) fn retains_at(&self, address: u64) -> bool {
        let state = self.lock();
        let at = |record: &AllocationRecord| record.address.as_ptr() as u64 == address;
        state
            .parked
            .iter()
            .any(|unit| unit.records().any(|(_, record)| at(record)))
            || state
                .quarantined
                .iter()
                .any(|quarantined| quarantined.unit.records().any(|(_, record)| at(record)))
    }

    /// Retirement: the one production transaction.
    pub(crate) fn retire_parked(&self) -> DrainOutcome {
        self.retire_parked_with(&mut self.kfd_retirement())
    }

    /// **The ordered retirement of every parked unit, while the card is quiescent.**
    ///
    /// Holds the state lock for the whole call, so no commit can be recorded — and therefore no
    /// write pointer or doorbell touched — while a unit is being retired. Order per unit: UNMAP,
    /// then FREE, for each record (`Only`, `Card`, `Host`); then the range; then the ledger. Units
    /// are handled one at a time under an unwind guard, oldest first.
    pub(crate) fn retire_parked_with(&self, calls: &mut impl RetirementCalls) -> DrainOutcome {
        let mut state = self.lock();
        if state.parked.is_empty() {
            let outcome = DrainOutcome::NothingParked;
            state.last_drain = Some(outcome);
            return outcome;
        }
        let blocking = state.blocking();
        if blocking != (0, 0, 0, 0) {
            let (creating, committed, wait_failed, frozen) = blocking;
            let outcome = DrainOutcome::NotQuiescent {
                creating,
                committed,
                wait_failed,
                frozen,
            };
            state.last_drain = Some(outcome);
            return outcome;
        }
        let (mut retired, mut quarantined) = (0_usize, 0_usize);
        while let Some(unit) = state.parked.pop_front() {
            let mut guard = InFlight {
                state: &mut state,
                unit: Some(unit),
                step: None,
            };
            if self.retire_one(&mut guard, calls) {
                retired += 1;
            } else {
                quarantined += 1;
            }
            guard.finish();
        }
        let outcome = DrainOutcome::Completed {
            retired,
            quarantined,
        };
        state.last_drain = Some(outcome);
        outcome
    }

    /// Retires the unit in `guard`, or quarantines it at the first uncertain reply. `true` when
    /// retired.
    fn retire_one(&self, guard: &mut InFlight<'_>, calls: &mut impl RetirementCalls) -> bool {
        for piece in [Piece::Only, Piece::Card, Piece::Slot, Piece::Host] {
            let Some((object, gpu)) = guard
                .record_mut(piece)
                .map(|record| (record.object, record.gpu))
            else {
                continue;
            };
            let handle = match object {
                KfdObject::Allocated { handle } => handle,
                // FREE already returned zero for this object: nothing to unmap or free.
                KfdObject::Freed { .. } => continue,
                // Classified into quarantine at park; kept conservative if it ever arrives here.
                KfdObject::AllocEntered { .. } => {
                    guard.quarantine(QuarantineCause::Construction(
                        ConstructionUncertainty::AllocEntered,
                    ));
                    return false;
                }
            };

            guard.step = Some(RetirementStep::UnmapFromGpu(piece));
            if let GpuMapping::Mapped { devices } = gpu {
                let reply = calls.unmap_from_gpu(handle, self.gpu_id, devices);
                guard.log(RetirementEvent::Unmap {
                    handle,
                    gpu_id: self.gpu_id,
                    devices: devices.get(),
                    reply,
                });
                let Some(record) = guard.record_mut(piece) else {
                    return false;
                };
                if reply.entered == Entered::Returned && reply.value == devices.get() {
                    record.gpu = GpuMapping::NotMapped;
                } else {
                    record.gpu = GpuMapping::Uncertain {
                        entered: reply.entered,
                        n_success: reply.value,
                    };
                    guard.quarantine(QuarantineCause::Entered {
                        step: RetirementStep::UnmapFromGpu(piece),
                        outcome: reply.entered,
                        n_success: Some(reply.value),
                    });
                    return false;
                }
            }

            guard.step = Some(RetirementStep::FreeMemory(piece));
            let reply = calls.free_memory(handle);
            guard.log(RetirementEvent::Free { handle, reply });
            match reply {
                Entered::Returned => {
                    if let Some(record) = guard.record_mut(piece) {
                        record.object = KfdObject::Freed { handle };
                        crate::kernels::fresh_reads::forget_region(record.address.as_ptr() as u64);
                        // KFD's own account gave the object's bytes back with the FREE
                        let (kind, size) = (record.kind, record.size as u64);
                        self.resident.freed(kind, size);
                    }
                }
                Entered::Failed { .. } => {
                    guard.quarantine(QuarantineCause::Entered {
                        step: RetirementStep::FreeMemory(piece),
                        outcome: reply,
                        n_success: None,
                    });
                    return false;
                }
            }
        }

        // **A piece out of a live arena restores its hole**, which keeps the arena's range whole
        // for the piece placed there next; the range itself goes with the arena.
        if guard.unit.as_ref().is_some_and(RetentionUnit::is_piece) {
            guard.step = Some(RetirementStep::RestoreHole);
            let Some(hole) = guard.unit.as_mut().and_then(RetentionUnit::take_hole) else {
                guard.quarantine(QuarantineCause::PieceOutsideArena);
                return false;
            };
            let (address, size) = (hole.address().as_ptr() as usize, hole.size());
            let restored = calls.restore_hole(hole);
            guard.log(RetirementEvent::Restore {
                address,
                size,
                failed: match restored {
                    HoleRestore::Restored => None,
                    HoleRestore::Failed { errno } => Some(errno),
                },
            });
            if let HoleRestore::Failed { errno } = restored {
                guard.quarantine(QuarantineCause::HoleRetained { errno });
                return false;
            }
            if let Some(unit) = guard.unit.as_ref() {
                for (_, record) in unit.records() {
                    self.resident.gave_back(record.kind, record.size as u64);
                    self.discharge_class(record.holding, record.kind, record.size as u64);
                }
            }
            guard.state.retired_units += 1;
            return true;
        }
        guard.step = Some(RetirementStep::ReleaseRange);
        let Some(range) = guard.take_range() else {
            guard.quarantine(QuarantineCause::PieceOutsideArena);
            return false;
        };
        let (address, size) = (range.address().as_ptr() as usize, range.size());
        match calls.release_range(range) {
            RangeRelease::Released => guard.log(RetirementEvent::Release {
                address,
                size,
                retained: None,
            }),
            RangeRelease::Retained { range, errno } => {
                guard.log(RetirementEvent::Release {
                    address,
                    size,
                    retained: Some(errno),
                });
                guard.put_range_back(range);
                guard.quarantine(QuarantineCause::RangeRetained { errno });
                return false;
            }
        }

        if let Some(unit) = guard.unit.as_ref() {
            for (_, record) in unit.records() {
                self.resident.gave_back(record.kind, record.size as u64);
                self.discharge_class(record.holding, record.kind, record.size as u64);
            }
        }
        guard.state.retired_units += 1;
        true
    }

    /// Quiescence producer registration (§5): records `Live(Creating)` immediately before
    /// `CREATE_QUEUE` is entered.
    pub(crate) fn register_queue(self: &Arc<Self>) -> QueueRegistration {
        let mut state = self.lock();
        let serial = state.next_queue;
        state.next_queue += 1;
        state
            .queues
            .insert(serial, QueueEntry::Live(QueueUseState::Creating));
        QueueRegistration {
            retention: Arc::clone(self),
            serial,
            settled: false,
        }
    }

    /// **Whether a drain would retire what is parked now**: no queue of the card creating,
    /// committed without a proven completion, after a failed wait or frozen
    /// ([`RetentionState::blocking`]). [`Self::retire_parked`] answers this only where something
    /// is parked, so a caller that is about to park asks here first.
    pub(crate) fn drains_now(&self) -> bool {
        self.lock().blocking() == (0, 0, 0, 0)
    }

    /// **The card's queues that block a drain now, named** (the committed queue of 2026-11-20, a
    /// diagnostic of the seat supply's line): `serial:through` for a queue committed without a
    /// proven completion, `serial:creating`, `serial:failed@through` after a failed wait and
    /// `serial:frozen`, in serial order, comma separated; `none` when every live queue is idle. The
    /// entries [`RetentionState::blocking`] counts, under the state lock.
    pub(crate) fn blocking_queues_named(&self) -> String {
        let state = self.lock();
        let named: Vec<String> = state
            .queues
            .iter()
            .filter_map(|(serial, entry)| match entry {
                QueueEntry::Live(QueueUseState::Idle) => None,
                QueueEntry::Live(QueueUseState::Creating) => Some(format!("{serial}:creating")),
                QueueEntry::Live(QueueUseState::Committed { through }) => {
                    Some(format!("{serial}:{through}"))
                }
                QueueEntry::Live(QueueUseState::WaitFailed { through }) => {
                    Some(format!("{serial}:failed@{through}"))
                }
                QueueEntry::Frozen(_) => Some(format!("{serial}:frozen")),
            })
            .collect();
        if named.is_empty() {
            "none".to_owned()
        } else {
            named.join(",")
        }
    }

    /// **The production read-only report** (§8), built under the state lock.
    pub(crate) fn report(&self) -> RetentionReport {
        let state = self.lock();
        let mut sides = Sides::default();
        for unit in &state.parked {
            for (_, record) in unit.records() {
                sides.parked.add(record);
            }
        }
        for quarantined in &state.quarantined {
            for (_, record) in quarantined.unit.records() {
                sides.quarantined.add(record);
            }
        }
        for (record, _) in &state.kernel_owned {
            sides.kernel_owned.add(record);
        }
        let live = |ledger: u64, side: fn(&Side) -> u64| {
            ledger
                .saturating_sub(side(&sides.parked))
                .saturating_sub(side(&sides.quarantined))
                .saturating_sub(side(&sides.kernel_owned))
        };
        let (creating, committed, wait_failed, frozen) = state.blocking();
        RetentionReport {
            live_on_the_card: live(self.resident.on_the_card(), |side| side.card),
            live_in_host_memory: live(self.resident.in_host_memory(), |side| side.host),
            parked_on_the_card: sides.parked.card,
            parked_in_host_memory: sides.parked.host,
            parked_units: state.parked.len() as u64,
            quarantined_on_the_card: sides.quarantined.card,
            quarantined_in_host_memory: sides.quarantined.host,
            quarantined_units: state.quarantined.len() as u64,
            kernel_owned_on_the_card: sides.kernel_owned.card,
            kernel_owned_in_host_memory: sides.kernel_owned.host,
            retired_units: state.retired_units,
            blocking_queues: (creating + committed + wait_failed) as u64,
            queue_create_failures: state.queue_create_failures,
            unrung_destroy_failures: state.unrung_destroy_failures,
            first_queue_quarantine: state.first_queue_quarantine,
            frozen_queues: frozen as u64,
            first_freeze: state.first_freeze,
        }
    }
}

/// One record of a retained unit, as the test snapshot copies it.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RecordView {
    pub(crate) piece: Piece,
    pub(crate) address: usize,
    pub(crate) size: usize,
    pub(crate) kind: MemoryKind,
    pub(crate) object: KfdObject,
    pub(crate) host: HostMapping,
    pub(crate) gpu: GpuMapping,
}

#[cfg(test)]
impl RecordView {
    fn of(piece: Piece, record: &AllocationRecord) -> Self {
        Self {
            piece,
            address: record.address.as_ptr() as usize,
            size: record.size,
            kind: record.kind,
            object: record.object,
            host: record.host,
            gpu: record.gpu,
        }
    }

    /// The KFD handle, when ALLOC returned one.
    pub(crate) const fn handle(&self) -> Option<u64> {
        match self.object {
            KfdObject::Allocated { handle } | KfdObject::Freed { handle } => Some(handle),
            KfdObject::AllocEntered { .. } => None,
        }
    }
}

/// One retained unit, as the test snapshot copies it.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct UnitView {
    pub(crate) arena: bool,
    pub(crate) records: Vec<RecordView>,
    /// `(address, size)` of the range the unit still holds.
    pub(crate) range: Option<(usize, usize)>,
}

#[cfg(test)]
impl UnitView {
    fn of(unit: &RetentionUnit) -> Self {
        let range = match unit {
            RetentionUnit::Buffer { range, .. } | RetentionUnit::Arena { range, .. } => range
                .as_ref()
                .map(|range| (range.address().as_ptr() as usize, range.size())),
            RetentionUnit::Piece { hole, .. } => hole
                .as_ref()
                .map(|hole| (hole.address().as_ptr() as usize, hole.size())),
        };
        Self {
            arena: matches!(unit, RetentionUnit::Arena { .. }),
            records: unit
                .records()
                .map(|(piece, record)| RecordView::of(piece, record))
                .collect(),
            range,
        }
    }

    /// Whether any record of this unit carries `handle`.
    pub(crate) fn holds(&self, handle: u64) -> bool {
        self.records
            .iter()
            .any(|record| record.handle() == Some(handle))
    }
}

/// **Everything the owner holds, copied under its lock**, for the witnesses and the card checks.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RetentionSnapshot {
    pub(crate) parked: Vec<UnitView>,
    pub(crate) quarantined: Vec<(UnitView, QuarantineCause)>,
    pub(crate) kernel_owned: Vec<UnitView>,
    pub(crate) queues: Vec<(u64, QueueEntry)>,
    pub(crate) first_freeze: Option<FreezeCause>,
    pub(crate) first_queue_quarantine: Option<QueueQuarantine>,
    pub(crate) retired_units: u64,
    pub(crate) destroys_entered: u64,
    pub(crate) destroys_settled: u64,
    pub(crate) queue_create_failures: u64,
    pub(crate) unrung_destroy_failures: u64,
    pub(crate) last_drain: Option<DrainOutcome>,
    pub(crate) log: Vec<RetirementEvent>,
}

#[cfg(test)]
impl AllocationRetention {
    pub(crate) fn snapshot(&self) -> RetentionSnapshot {
        let state = self.lock();
        RetentionSnapshot {
            parked: state.parked.iter().map(UnitView::of).collect(),
            quarantined: state
                .quarantined
                .iter()
                .map(|quarantined| (UnitView::of(&quarantined.unit), quarantined.cause))
                .collect(),
            kernel_owned: state
                .kernel_owned
                .iter()
                .map(|(record, range)| UnitView {
                    arena: false,
                    records: vec![RecordView::of(Piece::Only, record)],
                    range: range
                        .as_ref()
                        .map(|range| (range.address().as_ptr() as usize, range.size())),
                })
                .collect(),
            queues: state
                .queues
                .iter()
                .map(|(serial, entry)| (*serial, *entry))
                .collect(),
            first_freeze: state.first_freeze,
            first_queue_quarantine: state.first_queue_quarantine,
            retired_units: state.retired_units,
            destroys_entered: state.destroys_entered,
            destroys_settled: state.destroys_settled,
            queue_create_failures: state.queue_create_failures,
            unrung_destroy_failures: state.unrung_destroy_failures,
            last_drain: state.last_drain,
            log: state.log.clone(),
        }
    }
}

#[derive(Default)]
struct Side {
    card: u64,
    host: u64,
}

impl Side {
    fn add(&mut self, record: &AllocationRecord) {
        if record.kind.on_the_card() {
            self.card += record.size as u64;
        } else {
            self.host += record.size as u64;
        }
    }
}

#[derive(Default)]
struct Sides {
    parked: Side,
    quarantined: Side,
    kernel_owned: Side,
}

impl RetentionState {
    /// `(creating, committed, wait_failed, frozen)` queue entries: everything that blocks a drain.
    fn blocking(&self) -> (usize, usize, usize, usize) {
        let mut counts = (0, 0, 0, 0);
        for entry in self.queues.values() {
            match entry {
                QueueEntry::Live(QueueUseState::Creating) => counts.0 += 1,
                QueueEntry::Live(QueueUseState::Committed { .. }) => counts.1 += 1,
                QueueEntry::Live(QueueUseState::WaitFailed { .. }) => counts.2 += 1,
                QueueEntry::Frozen(_) => counts.3 += 1,
                QueueEntry::Live(QueueUseState::Idle) => {}
            }
        }
        counts
    }

    /// Freezes a live entry; the first freeze of the card is the one reported.
    fn freeze(&mut self, serial: u64, cause: FreezeCause) {
        self.queues.insert(serial, QueueEntry::Frozen(cause));
        self.first_freeze.get_or_insert(cause);
        #[cfg(test)]
        {
            let parked_units = self.parked.len();
            self.log.push(RetirementEvent::Froze {
                serial,
                cause,
                parked_units,
            });
        }
    }

    fn quarantine_queue(&mut self, cause: QueueQuarantine) {
        self.first_queue_quarantine.get_or_insert(cause);
    }
}

/// **Every retirement call and its reply, and every freeze**, in the order they happened.
///
/// Kept in the owner's log only in test builds, where H1 and the witnesses read it; production
/// builds construct the value and drop it.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RetirementEvent {
    Unmap {
        handle: u64,
        gpu_id: u32,
        devices: u32,
        reply: KfdReply<u32>,
    },
    Free {
        handle: u64,
        reply: Entered,
    },
    Release {
        address: usize,
        size: usize,
        retained: Option<i32>,
    },
    /// A retired piece's hole restored (`failed` its errno where it was not).
    Restore {
        address: usize,
        size: usize,
        failed: Option<i32>,
    },
    /// A queue entry froze, with how many units were parked at that moment.
    Froze {
        serial: u64,
        cause: FreezeCause,
        parked_units: usize,
    },
}

/// **The unit being retired, and what happens to it if a panic unwinds.**
///
/// Declared after the `MutexGuard`, so it drops first: a unit still inside is pushed into
/// `quarantined` as `Interrupted { step }`, with no syscall and no ledger movement, and the mutex
/// is poisoned by the unwinding guard after it. The next lock recovers the consistent state.
struct InFlight<'a> {
    state: &'a mut RetentionState,
    unit: Option<RetentionUnit>,
    step: Option<RetirementStep>,
}

impl InFlight<'_> {
    fn record_mut(&mut self, piece: Piece) -> Option<&mut AllocationRecord> {
        self.unit.as_mut()?.record_mut(piece)
    }

    fn take_range(&mut self) -> Option<VaReservation> {
        self.unit.as_mut()?.range_slot()?.take()
    }

    fn put_range_back(&mut self, range: VaReservation) {
        if let Some(slot) = self.unit.as_mut().and_then(RetentionUnit::range_slot) {
            *slot = Some(range);
        }
    }

    fn quarantine(&mut self, cause: QuarantineCause) {
        if let Some(unit) = self.unit.take() {
            self.state.quarantined.push(QuarantinedUnit { unit, cause });
        }
    }

    fn log(&mut self, event: RetirementEvent) {
        #[cfg(test)]
        self.state.log.push(event);
        #[cfg(not(test))]
        let _ = event;
    }

    /// The unit is consumed (retired) or already moved into `quarantined`.
    fn finish(mut self) {
        self.unit = None;
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        if let Some(unit) = self.unit.take() {
            self.state.quarantined.push(QuarantinedUnit {
                unit,
                cause: QuarantineCause::Interrupted { step: self.step },
            });
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Quiescence producer
// ---------------------------------------------------------------------------------------------

/// One queue of the card, as retirement sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QueueEntry {
    Live(QueueUseState),
    Frozen(FreezeCause),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QueueUseState {
    /// Registered immediately before `CREATE_QUEUE` is entered.
    Creating,
    /// No committed packet without proven completion.
    Idle,
    Committed {
        through: u64,
    },
    /// Sticky while the queue lives; settled only by a zero destroy.
    WaitFailed {
        through: u64,
    },
}

impl QueueUseState {
    const fn phase(self) -> QueuePhase {
        match self {
            Self::Creating => QueuePhase::Creating,
            Self::Idle => QueuePhase::Idle,
            Self::Committed { .. } => QueuePhase::Committed,
            Self::WaitFailed { .. } => QueuePhase::WaitFailed,
        }
    }
}

/// **Why a card stopped retiring for the rest of the process.** Carried in [`RetentionReport`].
///
/// Only a live queue's destroy can freeze: an entered nonzero `DESTROY_QUEUE`, or a queue whose use
/// record was dropped without one. A failed `CREATE_QUEUE` and a nonzero destroy of a queue whose
/// doorbell never mapped are queue quarantines instead ([`QueueQuarantine`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreezeCause {
    DestroyEntered { errno: i32, was: QueuePhase },
    DroppedWithoutDestroy { was: QueuePhase },
}

/// Where a queue was in its use when it froze.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueuePhase {
    Creating,
    Idle,
    Committed,
    WaitFailed,
}

/// **Why a queue's four buffers were quarantined.** Carried in [`RetentionReport`]; never a freeze.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueQuarantine {
    CreateEntered { errno: i32 },
    UnrungDestroyEntered { errno: i32 },
}

/// The four buffers `CREATE_QUEUE` names: ring, descriptor (MQD), EOP and context save (CWSR).
/// Fields are `pub(crate)` so `create` can build it and destructure it after `into_live`.
#[derive(Debug)]
pub(crate) struct QueueBuffers {
    pub(crate) ring: MemoryBuffer,
    pub(crate) descriptor: MemoryBuffer,
    pub(crate) eop: MemoryBuffer,
    pub(crate) cwsr: MemoryBuffer,
}

impl QueueBuffers {
    /// Under the caller's state lock: four `QuarantinedUnit { Buffer { record, range }, cause }`
    /// through `MemoryBuffer::into_parts`. No syscall, no ledger movement. A kernel-owned buffer
    /// would land here too, which is equally never retired; no queue buffer is kernel-owned.
    fn quarantine_into(self, state: &mut RetentionState, cause: QuarantineCause) {
        let Self {
            ring,
            descriptor,
            eop,
            cwsr,
        } = self;
        for buffer in [ring, descriptor, eop, cwsr] {
            let (record, range) = buffer.into_parts();
            state.quarantined.push(QuarantinedUnit {
                unit: RetentionUnit::Buffer { record, range },
                cause,
            });
        }
    }
}

/// Not Clone. Exists from registration until the `CREATE_QUEUE` outcome is recorded.
#[derive(Debug)]
pub(crate) struct QueueRegistration {
    retention: Arc<AllocationRetention>,
    serial: u64,
    settled: bool,
}

impl QueueRegistration {
    /// **Records what `CREATE_QUEUE` answered, with the four buffers it named.**
    ///
    /// `Returned`: `Creating` becomes `Idle`, and the created queue comes back with its buffers.
    ///
    /// `Failed { errno }` (D1): under one lock, removes the `Creating` entry, quarantines the four
    /// buffers with `QueueCreateEntered { errno }`, counts the failure and sets
    /// `first_queue_quarantine` if it is unset; returns `io::Error::from_raw_os_error(errno)`. The
    /// card is not frozen. The ledger does not move either way.
    pub(crate) fn created(
        mut self,
        outcome: Entered,
        buffers: QueueBuffers,
    ) -> io::Result<CreatedQueue> {
        // L1: settled before anything locks, so this record's own `Drop` never locks.
        self.settled = true;
        let retention = Arc::clone(&self.retention);
        let mut state = retention.lock();
        match outcome {
            Entered::Returned => {
                state
                    .queues
                    .insert(self.serial, QueueEntry::Live(QueueUseState::Idle));
                drop(state);
                Ok(CreatedQueue {
                    usage: QueueUseRecord {
                        retention: Arc::clone(&self.retention),
                        serial: self.serial,
                        settled: false,
                    },
                    buffers,
                })
            }
            Entered::Failed { errno } => {
                state.queues.remove(&self.serial);
                buffers.quarantine_into(&mut state, QuarantineCause::QueueCreateEntered { errno });
                state.queue_create_failures += 1;
                state.quarantine_queue(QueueQuarantine::CreateEntered { errno });
                drop(state);
                Err(io::Error::from_raw_os_error(errno))
            }
        }
    }
}

impl Drop for QueueRegistration {
    /// Unsettled only when a panic unwound before `created`: the queue may exist, so the card
    /// freezes.
    fn drop(&mut self) {
        if self.settled {
            return;
        }
        let mut state = self.retention.lock();
        state.freeze(
            self.serial,
            FreezeCause::DroppedWithoutDestroy {
                was: QueuePhase::Creating,
            },
        );
    }
}

/// Not Clone. A queue `CREATE_QUEUE` returned 0 for, before its doorbell is mapped.
///
/// It exposes no commit, so nothing can ring or advance the write pointer while it exists.
/// **Field order is load-bearing**: `usage` drops before `buffers`, so a `CreatedQueue` dropped
/// without `into_live` or `abandon` freezes the card before its buffers park.
#[derive(Debug)]
pub(crate) struct CreatedQueue {
    usage: QueueUseRecord,
    buffers: QueueBuffers,
}

impl CreatedQueue {
    /// The doorbell mapped: hands the use record and the buffers to the `NativeQueue`.
    pub(crate) fn into_live(self) -> (QueueUseRecord, QueueBuffers) {
        let Self { usage, buffers } = self;
        (usage, buffers)
    }

    /// **The doorbell did not map: destroy the queue that was never rung.**
    ///
    /// Calls `destroy(queue_id)` once without the lock, then locks: `destroys_entered` +1 and the
    /// entry is removed whatever the reply.
    /// - `Returned`: `destroys_settled` +1; after unlock the buffers drop and park as retirable.
    /// - `Failed { errno }`: the four buffers are quarantined with `UnrungDestroyEntered { errno }`
    ///   under the same lock, `unrung_destroy_failures` +1, `first_queue_quarantine` set if unset.
    ///   No freeze.
    pub(crate) fn abandon(self, queue_id: u32, destroy: impl FnOnce(u32) -> Entered) -> Entered {
        // Called while `self` is whole, so a panic inside it freezes through `usage` before the
        // buffers park.
        let reply = destroy(queue_id);
        let Self { mut usage, buffers } = self;
        // L1: settled before anything locks, so the record's own `Drop` never locks.
        usage.settled = true;
        let mut state = usage.retention.lock();
        state.destroys_entered += 1;
        state.queues.remove(&usage.serial);
        let retirable = match reply {
            Entered::Returned => {
                state.destroys_settled += 1;
                Some(buffers)
            }
            Entered::Failed { errno } => {
                buffers
                    .quarantine_into(&mut state, QuarantineCause::UnrungDestroyEntered { errno });
                state.unrung_destroy_failures += 1;
                state.quarantine_queue(QueueQuarantine::UnrungDestroyEntered { errno });
                None
            }
        };
        drop(state);
        // Outside the lock: each buffer's `Drop` parks, and parking locks.
        drop(retirable);
        reply
    }
}

/// Not Clone. One per constructed `NativeQueue`.
#[derive(Debug)]
pub(crate) struct QueueUseRecord {
    retention: Arc<AllocationRetention>,
    serial: u64,
    settled: bool,
}

/// **Evidence that this commit is recorded as `Committed`.** Only
/// [`QueueUseRecord::commit_through`] constructs one, and the higher-ranked closure argument keeps
/// it from escaping the closure.
pub(crate) struct CommitPermit<'a> {
    _record: PhantomData<&'a QueueUseRecord>,
}

impl QueueUseRecord {
    /// The serial the card's retention owner registered this queue under (a diagnostic's name for
    /// it: [`AllocationRetention::blocking_queues_named`]).
    pub(crate) const fn serial(&self) -> u64 {
        self.serial
    }

    /// **Records `Committed { through: submitted_index }`, then lets `ring` touch the device.**
    ///
    /// `Idle` or `Committed` becomes `Committed { through }`; `WaitFailed` stays. The lock is the
    /// one a drain holds for its whole call, so a commit that starts during retirement cannot reach
    /// the device until the drain has returned.
    pub(crate) fn commit_through<R>(
        &self,
        submitted_index: u64,
        ring: impl FnOnce(CommitPermit<'_>) -> io::Result<R>,
    ) -> io::Result<R> {
        {
            let mut state = self.retention.lock();
            if let Some(QueueEntry::Live(use_state)) = state.queues.get_mut(&self.serial) {
                match use_state {
                    QueueUseState::Idle | QueueUseState::Committed { .. } => {
                        *use_state = QueueUseState::Committed {
                            through: submitted_index,
                        };
                    }
                    QueueUseState::WaitFailed { .. } | QueueUseState::Creating => {}
                }
            }
        }
        ring(CommitPermit {
            _record: PhantomData,
        })
    }

    /// **Runs `wait` without the lock, then records what it proved.**
    ///
    /// `Ok` returns `Committed { through: submitted_index }` to `Idle` and leaves every other state
    /// alone, including a later commit's (F4). `Err` makes the queue `WaitFailed`, which only a zero
    /// destroy settles.
    pub(crate) fn wait_through<R>(
        &self,
        submitted_index: u64,
        wait: impl FnOnce() -> io::Result<R>,
    ) -> io::Result<R> {
        let result = wait();
        let mut state = self.retention.lock();
        if let Some(QueueEntry::Live(use_state)) = state.queues.get_mut(&self.serial) {
            match (&result, *use_state) {
                (Ok(_), QueueUseState::Committed { through }) if through == submitted_index => {
                    *use_state = QueueUseState::Idle;
                }
                (Ok(_), _) | (Err(_), QueueUseState::Creating) => {}
                (
                    Err(_),
                    QueueUseState::Idle
                    | QueueUseState::Committed { .. }
                    | QueueUseState::WaitFailed { .. },
                ) => {
                    *use_state = QueueUseState::WaitFailed {
                        through: submitted_index,
                    };
                }
            }
        }
        drop(state);
        result
    }

    /// **Runs `destroy` without the lock, then settles or freezes** (§5.4).
    ///
    /// `destroys_entered` +1. `Returned` removes the entry from any live state and counts it
    /// settled; `Failed { errno }` freezes it as `DestroyEntered { errno, was }`.
    pub(crate) fn destroy_through(mut self, destroy: impl FnOnce() -> Entered) -> Entered {
        let reply = destroy();
        self.settled = true;
        let mut state = self.retention.lock();
        state.destroys_entered += 1;
        if let Some(QueueEntry::Live(use_state)) = state.queues.get(&self.serial).copied() {
            match reply {
                Entered::Returned => {
                    state.queues.remove(&self.serial);
                    state.destroys_settled += 1;
                }
                Entered::Failed { errno } => state.freeze(
                    self.serial,
                    FreezeCause::DestroyEntered {
                        errno,
                        was: use_state.phase(),
                    },
                ),
            }
        }
        drop(state);
        reply
    }
}

impl Drop for QueueUseRecord {
    /// Unsettled only when the record was dropped without a destroy: the queue may still exist and
    /// its packets may still use this card's memory, so the card freezes.
    fn drop(&mut self) {
        if self.settled {
            return;
        }
        let mut state = self.retention.lock();
        if let Some(QueueEntry::Live(use_state)) = state.queues.get(&self.serial).copied() {
            state.freeze(
                self.serial,
                FreezeCause::DroppedWithoutDestroy {
                    was: use_state.phase(),
                },
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Production retention report
// ---------------------------------------------------------------------------------------------

/// **What this card's retention owner holds, and why it may not be retiring.**
///
/// Read-only and built under the owner's lock by `NativeContext::retention_report`; there is no
/// other production constructor. Bytes are summed per side of the bus the way the
/// `ResidentLedger` counts them. `live_*` is the ledger less everything parked, quarantined and
/// kernel-owned, which relies on every retained record being charged; an allocation in progress on
/// another thread can skew it by that allocation.
///
/// **A report with `parked_* == 0` is not retirement evidence.** Only a completed drain that counts
/// a unit is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetentionReport {
    live_on_the_card: u64,
    live_in_host_memory: u64,
    parked_on_the_card: u64,
    parked_in_host_memory: u64,
    parked_units: u64,
    quarantined_on_the_card: u64,
    quarantined_in_host_memory: u64,
    quarantined_units: u64,
    kernel_owned_on_the_card: u64,
    kernel_owned_in_host_memory: u64,
    retired_units: u64,
    /// Live entries in `Creating`, `Committed` or `WaitFailed`.
    blocking_queues: u64,
    /// `CREATE_QUEUE` entered nonzero (D1).
    queue_create_failures: u64,
    /// `CreatedQueue::abandon`'s destroy entered nonzero.
    unrung_destroy_failures: u64,
    first_queue_quarantine: Option<QueueQuarantine>,
    frozen_queues: u64,
    first_freeze: Option<FreezeCause>,
}

impl RetentionReport {
    /// Bytes of the card's memory held by live allocations.
    #[must_use]
    pub const fn live_on_the_card(&self) -> u64 {
        self.live_on_the_card
    }

    /// Bytes of host memory held by live allocations.
    #[must_use]
    pub const fn live_in_host_memory(&self) -> u64 {
        self.live_in_host_memory
    }

    /// Bytes of the card's memory dropped and waiting for a quiescent drain.
    #[must_use]
    pub const fn parked_on_the_card(&self) -> u64 {
        self.parked_on_the_card
    }

    /// Bytes of host memory dropped and waiting for a quiescent drain.
    #[must_use]
    pub const fn parked_in_host_memory(&self) -> u64 {
        self.parked_in_host_memory
    }

    /// Units waiting for a quiescent drain.
    #[must_use]
    pub const fn parked_units(&self) -> u64 {
        self.parked_units
    }

    /// Bytes of the card's memory never to be retired, charge kept.
    #[must_use]
    pub const fn quarantined_on_the_card(&self) -> u64 {
        self.quarantined_on_the_card
    }

    /// Bytes of host memory never to be retired, charge kept.
    #[must_use]
    pub const fn quarantined_in_host_memory(&self) -> u64 {
        self.quarantined_in_host_memory
    }

    /// Units never to be retired.
    #[must_use]
    pub const fn quarantined_units(&self) -> u64 {
        self.quarantined_units
    }

    /// Bytes of the card's memory the kernel still owns.
    #[must_use]
    pub const fn kernel_owned_on_the_card(&self) -> u64 {
        self.kernel_owned_on_the_card
    }

    /// Bytes of host memory the kernel still owns (the event page).
    #[must_use]
    pub const fn kernel_owned_in_host_memory(&self) -> u64 {
        self.kernel_owned_in_host_memory
    }

    /// Units a completed drain has retired.
    #[must_use]
    pub const fn retired_units(&self) -> u64 {
        self.retired_units
    }

    /// Queues creating, committed without a proven completion, or after a failed wait.
    #[must_use]
    pub const fn blocking_queues(&self) -> u64 {
        self.blocking_queues
    }

    /// `CREATE_QUEUE` calls that returned nonzero.
    #[must_use]
    pub const fn queue_create_failures(&self) -> u64 {
        self.queue_create_failures
    }

    /// Destroys of never-rung queues that returned nonzero.
    #[must_use]
    pub const fn unrung_destroy_failures(&self) -> u64 {
        self.unrung_destroy_failures
    }

    /// The first reason a queue's buffers were quarantined.
    #[must_use]
    pub const fn first_queue_quarantine(&self) -> Option<QueueQuarantine> {
        self.first_queue_quarantine
    }

    /// Frozen queue entries; while any exists, nothing on this card is retired.
    #[must_use]
    pub const fn frozen_queues(&self) -> u64 {
        self.frozen_queues
    }

    /// The first reason the card froze.
    #[must_use]
    pub const fn first_freeze(&self) -> Option<FreezeCause> {
        self.first_freeze
    }

    /// Whether the card stopped retiring for the rest of the process.
    #[must_use]
    pub const fn frozen(&self) -> bool {
        self.first_freeze.is_some()
    }

    /// All zero, both causes `None`: the report of a plan no engine produced.
    #[cfg(any(test, feature = "conformance"))]
    pub const EMPTY: Self = Self {
        live_on_the_card: 0,
        live_in_host_memory: 0,
        parked_on_the_card: 0,
        parked_in_host_memory: 0,
        parked_units: 0,
        quarantined_on_the_card: 0,
        quarantined_in_host_memory: 0,
        quarantined_units: 0,
        kernel_owned_on_the_card: 0,
        kernel_owned_in_host_memory: 0,
        retired_units: 0,
        blocking_queues: 0,
        queue_create_failures: 0,
        unrung_destroy_failures: 0,
        first_queue_quarantine: None,
        frozen_queues: 0,
        first_freeze: None,
    };

    /// **A report a test names**, behind `conformance` for the reason `Placement::for_a_test` is
    /// behind `tenta-placement`'s `fixture`: the binary must have no road to a report no owner
    /// produced. This crate's own tests reach it
    /// too, which is what lets the ADR-0037 ledger be checked against every figure without a card.
    #[cfg(any(test, feature = "conformance"))]
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn for_a_test(
        live_on_the_card: u64,
        live_in_host_memory: u64,
        parked_on_the_card: u64,
        parked_in_host_memory: u64,
        parked_units: u64,
        quarantined_on_the_card: u64,
        quarantined_in_host_memory: u64,
        quarantined_units: u64,
        kernel_owned_on_the_card: u64,
        kernel_owned_in_host_memory: u64,
        retired_units: u64,
        blocking_queues: u64,
        queue_create_failures: u64,
        unrung_destroy_failures: u64,
        first_queue_quarantine: Option<QueueQuarantine>,
        frozen_queues: u64,
        first_freeze: Option<FreezeCause>,
    ) -> Self {
        Self {
            live_on_the_card,
            live_in_host_memory,
            parked_on_the_card,
            parked_in_host_memory,
            parked_units,
            quarantined_on_the_card,
            quarantined_in_host_memory,
            quarantined_units,
            kernel_owned_on_the_card,
            kernel_owned_in_host_memory,
            retired_units,
            blocking_queues,
            queue_create_failures,
            unrung_destroy_failures,
            first_queue_quarantine,
            frozen_queues,
            first_freeze,
        }
    }
}

#[cfg_attr(
    not(target_os = "linux"),
    allow(dead_code, unused_imports, unused_variables, unused_mut)
)]
#[cfg(test)]
pub(crate) mod tests {
    //! **The CPU witness matrix of ADR-0032 this file owns**, over one scripted seam.
    //!
    //! `ScriptedNativeCalls` implements both `PlacementCalls` and `RetirementCalls` over one
    //! ordered log, so a single call order spans construction and retirement. Ranges are real
    //! `PROT_NONE` reservations; a scripted `Released` passes through to the real
    //! `VaReservation::release`. The owner's descriptor is `/dev/null` and is never used by a
    //! scripted call. No `/dev/kfd`, no `/dev/dri`, no `NativeContext`.

    use super::*;
    use crate::memory::{AllocReply, AllocRequest, PAGE_BYTES, PlacementCalls};
    use std::cell::RefCell;
    use std::rc::Rc;

    pub(crate) const GPU: u32 = 0x5a5a;
    pub(crate) const EINTR: i32 = 4;
    pub(crate) const EIO: i32 = 5;
    pub(crate) const EAGAIN: i32 = 11;
    pub(crate) const ENOMEM: i32 = 12;
    pub(crate) const EFAULT: i32 = 14;
    pub(crate) const EBUSY: i32 = 16;
    pub(crate) const ENODEV: i32 = 19;
    pub(crate) const EINVAL: i32 = 22;
    pub(crate) const PAGE: u64 = PAGE_BYTES;

    /// One call either seam made, with what it was asked.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum NativeCall {
        Alloc {
            va: usize,
            size: u64,
            gpu_id: u32,
        },
        MapRender {
            address: usize,
            size: usize,
        },
        MapToGpu {
            handle: u64,
            gpu_id: u32,
        },
        Unmap {
            handle: u64,
            gpu_id: u32,
            devices: u32,
        },
        Free {
            handle: u64,
        },
        Release {
            address: usize,
            size: usize,
        },
        Restore {
            address: usize,
            size: usize,
        },
    }

    impl NativeCall {
        pub(crate) const fn name(self) -> &'static str {
            match self {
                Self::Alloc { .. } => "Alloc",
                Self::MapRender { .. } => "MapRender",
                Self::MapToGpu { .. } => "MapToGpu",
                Self::Unmap { .. } => "Unmap",
                Self::Free { .. } => "Free",
                Self::Release { .. } => "Release",
                Self::Restore { .. } => "Restore",
            }
        }
    }

    #[derive(Default)]
    struct Script {
        alloc: VecDeque<Entered>,
        mmap_offset: VecDeque<u64>,
        map_render: VecDeque<HostMapReply>,
        map_to_gpu: VecDeque<KfdReply<u32>>,
        unmap: VecDeque<KfdReply<u32>>,
        free: VecDeque<Entered>,
        release: VecDeque<i32>,
        panic_on_unmap: Option<usize>,
        unmaps: usize,
        next_handle: u64,
        log: Vec<NativeCall>,
    }

    type Hook = Box<dyn FnMut(NativeCall)>;

    /// **The one scripted seam**: replies queued per call kind, defaults that succeed, one ordered
    /// log, an optional hook run inside every call, and an optional panic on the n-th unmap.
    #[derive(Default)]
    pub(crate) struct ScriptedNativeCalls {
        script: RefCell<Script>,
        hook: RefCell<Option<Hook>>,
    }

    pub(crate) struct ScriptedPlacement<'a>(&'a ScriptedNativeCalls);
    pub(crate) struct ScriptedRetirement<'a>(&'a ScriptedNativeCalls);

    pub(crate) const fn returned(n_success: u32) -> KfdReply<u32> {
        KfdReply {
            entered: Entered::Returned,
            value: n_success,
        }
    }

    pub(crate) const fn failed(errno: i32) -> KfdReply<u32> {
        KfdReply {
            entered: Entered::Failed { errno },
            value: 0,
        }
    }

    impl ScriptedNativeCalls {
        pub(crate) fn placement(&self) -> ScriptedPlacement<'_> {
            ScriptedPlacement(self)
        }

        pub(crate) fn retirement(&self) -> ScriptedRetirement<'_> {
            ScriptedRetirement(self)
        }

        pub(crate) fn alloc(&self, replies: impl IntoIterator<Item = Entered>) {
            self.script.borrow_mut().alloc.extend(replies);
        }

        pub(crate) fn mmap_offset(&self, offsets: impl IntoIterator<Item = u64>) {
            self.script.borrow_mut().mmap_offset.extend(offsets);
        }

        pub(crate) fn map_render(&self, replies: impl IntoIterator<Item = HostMapReply>) {
            self.script.borrow_mut().map_render.extend(replies);
        }

        pub(crate) fn map_to_gpu(&self, replies: impl IntoIterator<Item = KfdReply<u32>>) {
            self.script.borrow_mut().map_to_gpu.extend(replies);
        }

        pub(crate) fn unmap(&self, replies: impl IntoIterator<Item = KfdReply<u32>>) {
            self.script.borrow_mut().unmap.extend(replies);
        }

        pub(crate) fn free(&self, replies: impl IntoIterator<Item = Entered>) {
            self.script.borrow_mut().free.extend(replies);
        }

        /// The errno a range release answers with, instead of passing through.
        pub(crate) fn retain_range(&self, errno: i32) {
            self.script.borrow_mut().release.push_back(errno);
        }

        pub(crate) fn panic_on_unmap(&self, nth: usize) {
            self.script.borrow_mut().panic_on_unmap = Some(nth);
        }

        pub(crate) fn hook(&self, hook: impl FnMut(NativeCall) + 'static) {
            *self.hook.borrow_mut() = Some(Box::new(hook));
        }

        pub(crate) fn calls(&self) -> Vec<NativeCall> {
            self.script.borrow().log.clone()
        }

        pub(crate) fn names(&self) -> Vec<&'static str> {
            self.calls().into_iter().map(NativeCall::name).collect()
        }

        pub(crate) fn clear(&self) {
            self.script.borrow_mut().log.clear();
        }

        fn record(&self, call: NativeCall) {
            self.script.borrow_mut().log.push(call);
            if let Some(hook) = self.hook.borrow_mut().as_mut() {
                hook(call);
            }
        }
    }

    impl PlacementCalls for ScriptedPlacement<'_> {
        fn alloc_memory(&mut self, request: AllocRequest) -> KfdReply<AllocReply> {
            self.0.record(NativeCall::Alloc {
                va: request.va as usize,
                size: request.size,
                gpu_id: request.gpu_id,
            });
            let mut script = self.0.script.borrow_mut();
            let entered = script.alloc.pop_front().unwrap_or(Entered::Returned);
            script.next_handle += 1;
            let handle = 0x100 + script.next_handle;
            let mmap_offset = script.mmap_offset.pop_front().unwrap_or(handle << 12);
            KfdReply {
                entered,
                value: AllocReply {
                    handle: if entered == Entered::Returned {
                        handle
                    } else {
                        0
                    },
                    mmap_offset,
                },
            }
        }

        fn map_render_fixed(
            &mut self,
            address: NonNull<u8>,
            size: usize,
            _offset: i64,
        ) -> HostMapReply {
            self.0.record(NativeCall::MapRender {
                address: address.as_ptr() as usize,
                size,
            });
            self.0
                .script
                .borrow_mut()
                .map_render
                .pop_front()
                .unwrap_or(HostMapReply::Mapped)
        }

        fn map_to_gpu(&mut self, handle: u64, gpu_id: u32) -> KfdReply<u32> {
            self.0.record(NativeCall::MapToGpu { handle, gpu_id });
            self.0
                .script
                .borrow_mut()
                .map_to_gpu
                .pop_front()
                .unwrap_or(returned(1))
        }
    }

    impl RetirementCalls for ScriptedRetirement<'_> {
        fn unmap_from_gpu(
            &mut self,
            handle: u64,
            gpu_id: u32,
            devices: NonZeroU32,
        ) -> KfdReply<u32> {
            self.0.record(NativeCall::Unmap {
                handle,
                gpu_id,
                devices: devices.get(),
            });
            let mut script = self.0.script.borrow_mut();
            script.unmaps += 1;
            if script.panic_on_unmap == Some(script.unmaps) {
                drop(script);
                panic!("a scripted unmap panicked");
            }
            script.unmap.pop_front().unwrap_or(returned(devices.get()))
        }

        fn free_memory(&mut self, handle: u64) -> Entered {
            self.0.record(NativeCall::Free { handle });
            self.0
                .script
                .borrow_mut()
                .free
                .pop_front()
                .unwrap_or(Entered::Returned)
        }

        fn release_range(&mut self, range: VaReservation) -> RangeRelease {
            self.0.record(NativeCall::Release {
                address: range.address().as_ptr() as usize,
                size: range.size(),
            });
            let retained = self.0.script.borrow_mut().release.pop_front();
            match retained {
                Some(errno) => RangeRelease::Retained { range, errno },
                None => range.release(),
            }
        }

        fn restore_hole(&mut self, hole: PieceHole) -> HoleRestore {
            self.0.record(NativeCall::Restore {
                address: hole.address().as_ptr() as usize,
                size: hole.size(),
            });
            hole.restore()
        }
    }

    /// [`owner`] whose card records are charged to the class accounts of `card` (ADR-0069 step 2a).
    pub(crate) fn owner_on(
        card: &tenta_cache::device_ledger::DeviceLedger,
    ) -> Arc<AllocationRetention> {
        Arc::new(AllocationRetention::on_ledger(
            Arc::new(
                File::open(if cfg!(windows) { "NUL" } else { "/dev/null" })
                    .expect("the null device opens"),
            ),
            GPU,
            Arc::default(),
            card,
        ))
    }

    /// The test owner: `/dev/null` as its descriptor, `GPU` as its id, a fresh ledger.
    pub(crate) fn owner() -> Arc<AllocationRetention> {
        Arc::new(AllocationRetention::new(
            Arc::new(
                File::open(if cfg!(windows) { "NUL" } else { "/dev/null" })
                    .expect("the null device opens"),
            ),
            GPU,
            Arc::default(),
        ))
    }

    /// A buffer built through the real construction path over the scripted seam.
    pub(crate) fn buffer(
        owner: &Arc<AllocationRetention>,
        scripted: &ScriptedNativeCalls,
        bytes: u64,
        kind: MemoryKind,
    ) -> MemoryBuffer {
        MemoryBuffer::allocate_through(
            owner,
            &mut scripted.placement(),
            &mut scripted.retirement(),
            bytes,
            kind,
        )
        .expect("a scripted allocation")
    }

    /// The four queue buffers, with distinct sizes: ring 1 page and descriptor 2 pages in host
    /// memory, EOP 3 pages and CWSR 4 pages on the card.
    pub(crate) fn queue_buffers(
        owner: &Arc<AllocationRetention>,
        scripted: &ScriptedNativeCalls,
    ) -> QueueBuffers {
        QueueBuffers {
            ring: buffer(owner, scripted, PAGE, MemoryKind::QueueRing),
            descriptor: buffer(owner, scripted, 2 * PAGE, MemoryKind::QueueControl),
            eop: buffer(owner, scripted, 3 * PAGE, MemoryKind::QueueEop),
            cwsr: buffer(owner, scripted, 4 * PAGE, MemoryKind::ContextSave),
        }
    }

    /// A live queue use record, and the buffers `into_live` handed back.
    pub(crate) fn live_queue(
        owner: &Arc<AllocationRetention>,
        scripted: &ScriptedNativeCalls,
    ) -> (QueueUseRecord, QueueBuffers) {
        let buffers = queue_buffers(owner, scripted);
        owner
            .register_queue()
            .created(Entered::Returned, buffers)
            .expect("a created queue")
            .into_live()
    }

    fn drain(owner: &AllocationRetention, scripted: &ScriptedNativeCalls) -> DrainOutcome {
        owner.retire_parked_with(&mut scripted.retirement())
    }

    fn entry(owner: &AllocationRetention, serial: u64) -> Option<QueueEntry> {
        owner
            .snapshot()
            .queues
            .into_iter()
            .find(|(each, _)| *each == serial)
            .map(|(_, entry)| entry)
    }

    const fn quiescent_blocked(
        committed: usize,
        wait_failed: usize,
        frozen: usize,
    ) -> DrainOutcome {
        DrainOutcome::NotQuiescent {
            creating: 0,
            committed,
            wait_failed,
            frozen,
        }
    }

    /// **W8: a quiescent drain retires a dropped buffer in the order UNMAP, FREE, range, ledger.**
    ///
    /// **Mutation.** Swap FREE and the release, settle the ledger before the release, or forget to
    /// drain: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w08_a_quiescent_drain_retires_a_dropped_buffer_in_order() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let dropped = buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData);
        let (handle, address) = (dropped.handle(), dropped.va() as usize);
        drop(dropped);
        scripted.clear();
        let ledger = Arc::clone(&owner.resident);
        let charged_at_release = Rc::new(std::cell::Cell::new(None));
        let seen = Rc::clone(&charged_at_release);
        scripted.hook(move |call| {
            if let NativeCall::Release { .. } = call {
                seen.set(Some(ledger.on_the_card()));
            }
        });

        assert_eq!(
            drain(&owner, &scripted),
            DrainOutcome::Completed {
                retired: 1,
                quarantined: 0
            }
        );
        assert_eq!(
            scripted.calls(),
            vec![
                NativeCall::Unmap {
                    handle,
                    gpu_id: GPU,
                    devices: 1
                },
                NativeCall::Free { handle },
                NativeCall::Release {
                    address,
                    size: PAGE as usize
                },
            ]
        );
        assert_eq!(
            charged_at_release.get(),
            Some(PAGE),
            "the ledger was settled before the range was released"
        );
        assert_eq!(owner.resident().on_the_card(), 0);
        assert_eq!(owner.resident().in_host_memory(), 0);
        let snapshot = owner.snapshot();
        assert_eq!(snapshot.retired_units, 1);
        assert!(snapshot.parked.is_empty() && snapshot.quarantined.is_empty());
        assert_eq!(
            snapshot.last_drain,
            Some(DrainOutcome::Completed {
                retired: 1,
                quarantined: 0
            })
        );
        assert_eq!(
            snapshot.log,
            vec![
                RetirementEvent::Unmap {
                    handle,
                    gpu_id: GPU,
                    devices: 1,
                    reply: returned(1)
                },
                RetirementEvent::Free {
                    handle,
                    reply: Entered::Returned
                },
                RetirementEvent::Release {
                    address,
                    size: PAGE as usize,
                    retained: None
                },
            ]
        );

        scripted.clear();
        assert_eq!(drain(&owner, &scripted), DrainOutcome::NothingParked);
        assert!(scripted.calls().is_empty());
        assert_eq!(owner.resident().changes(), 2, "one charge and one release");
    }

    /// **W9: an entered nonzero UNMAP quarantines the unit, whatever the errno.**
    ///
    /// **Mutation.** Any "retryable errno" branch — re-park, retry, or FREE after it: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w09_an_entered_nonzero_unmap_is_never_retried_for_any_errno() {
        for errno in [EINTR, EBUSY, EAGAIN, ENODEV, EINVAL, EFAULT] {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            drop(buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData));
            let (card, changes) = (owner.resident().on_the_card(), owner.resident().changes());
            scripted.unmap([failed(errno)]);
            scripted.clear();
            assert_eq!(
                drain(&owner, &scripted),
                DrainOutcome::Completed {
                    retired: 0,
                    quarantined: 1
                },
                "errno {errno}"
            );
            assert_eq!(scripted.names(), vec!["Unmap"], "errno {errno}");
            let snapshot = owner.snapshot();
            assert!(snapshot.parked.is_empty(), "errno {errno}");
            assert_eq!(
                snapshot.quarantined[0].1,
                QuarantineCause::Entered {
                    step: RetirementStep::UnmapFromGpu(Piece::Only),
                    outcome: Entered::Failed { errno },
                    n_success: Some(0),
                },
                "errno {errno}"
            );
            assert_eq!(
                (owner.resident().on_the_card(), owner.resident().changes()),
                (card, changes),
                "errno {errno}: the ledger moved"
            );
            scripted.clear();
            assert_eq!(drain(&owner, &scripted), DrainOutcome::NothingParked);
            assert!(scripted.calls().is_empty(), "errno {errno}: retried");
        }
    }

    /// **W10: an UNMAP that returned without unmapping every device quarantines the unit.**
    ///
    /// **Mutation.** Ignore `n_success` on a zero return: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w10_an_unmap_that_returned_short_is_quarantined() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        drop(buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData));
        scripted.unmap([returned(0)]);
        scripted.clear();
        assert_eq!(
            drain(&owner, &scripted),
            DrainOutcome::Completed {
                retired: 0,
                quarantined: 1
            }
        );
        assert_eq!(scripted.names(), vec!["Unmap"], "FREE after a short unmap");
        let snapshot = owner.snapshot();
        assert_eq!(
            snapshot.quarantined[0].1,
            QuarantineCause::Entered {
                step: RetirementStep::UnmapFromGpu(Piece::Only),
                outcome: Entered::Returned,
                n_success: Some(0),
            }
        );
        assert_eq!(owner.resident().on_the_card(), PAGE);
    }

    /// **W11: an entered nonzero FREE quarantines the unit and keeps its range and charge.**
    ///
    /// **Mutation.** Release the range after a failed FREE, or re-park the unit: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w11_a_failed_free_keeps_the_range_and_is_never_retried() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        drop(buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData));
        let changes = owner.resident().changes();
        scripted.free([Entered::Failed { errno: EIO }]);
        scripted.clear();
        assert_eq!(
            drain(&owner, &scripted),
            DrainOutcome::Completed {
                retired: 0,
                quarantined: 1
            }
        );
        assert_eq!(scripted.names(), vec!["Unmap", "Free"]);
        let snapshot = owner.snapshot();
        let (unit, cause) = &snapshot.quarantined[0];
        assert_eq!(
            *cause,
            QuarantineCause::Entered {
                step: RetirementStep::FreeMemory(Piece::Only),
                outcome: Entered::Failed { errno: EIO },
                n_success: None,
            }
        );
        assert!(unit.range.is_some(), "the range left with a failed FREE");
        assert_eq!(unit.records[0].gpu, GpuMapping::NotMapped);
        assert_eq!(owner.resident().on_the_card(), PAGE);
        assert_eq!(owner.resident().changes(), changes);
        scripted.clear();
        assert_eq!(drain(&owner, &scripted), DrainOutcome::NothingParked);
        assert!(
            scripted.calls().is_empty(),
            "a quarantined unit was unmapped again"
        );
    }

    /// **W12: a retained range quarantines a freed unit without settling the ledger.**
    ///
    /// **Mutation.** Settle the ledger after FREE rather than after the release: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w12_a_retained_range_is_quarantined_with_its_records_freed() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let dropped = buffer(&owner, &scripted, 2 * PAGE, MemoryKind::HostData);
        let (handle, address) = (dropped.handle(), dropped.va() as usize);
        drop(dropped);
        scripted.retain_range(EINVAL);
        assert_eq!(
            drain(&owner, &scripted),
            DrainOutcome::Completed {
                retired: 0,
                quarantined: 1
            }
        );
        let snapshot = owner.snapshot();
        let (unit, cause) = &snapshot.quarantined[0];
        assert_eq!(*cause, QuarantineCause::RangeRetained { errno: EINVAL });
        assert_eq!(unit.records[0].object, KfdObject::Freed { handle });
        assert_eq!(unit.range, Some((address, 2 * PAGE as usize)));
        assert_eq!(owner.resident().in_host_memory(), 2 * PAGE);
        assert_eq!(snapshot.retired_units, 0);
    }

    /// **W13: a committed queue blocks a drain until its wait proves the same index.**
    ///
    /// **Mutation.** A drain that ignores `Committed`, or a wait that does not clear it: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w13_a_committed_queue_blocks_until_its_wait_succeeds() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let (usage, _buffers) = live_queue(&owner, &scripted);
        drop(buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData));
        usage.commit_through(0, |_permit| Ok(())).expect("a commit");
        scripted.clear();
        assert_eq!(drain(&owner, &scripted), quiescent_blocked(1, 0, 0));
        assert!(scripted.calls().is_empty());
        assert_eq!(owner.snapshot().parked.len(), 1);
        usage.wait_through(0, || Ok(())).expect("a wait");
        assert_eq!(
            entry(&owner, usage.serial),
            Some(QueueEntry::Live(QueueUseState::Idle))
        );
        assert_eq!(
            drain(&owner, &scripted),
            DrainOutcome::Completed {
                retired: 1,
                quarantined: 0
            }
        );
        assert_eq!(
            usage.destroy_through(|| Entered::Returned),
            Entered::Returned
        );
    }

    /// **The blocking queues are named by serial and the index they wait for** (the committed queue
    /// of 2026-11-20): an idle queue is not named, a committed one is `serial:through` until a wait
    /// proves that same index, and a wait of an earlier index leaves it named.
    ///
    /// **Mutation.** Name an idle queue, or clear the name on a wait of an earlier index: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_blocking_queues_are_named_by_serial_and_index() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let (first, _first_buffers) = live_queue(&owner, &scripted);
        let (second, _second_buffers) = live_queue(&owner, &scripted);
        assert_eq!(owner.blocking_queues_named(), "none");
        second.commit_through(4, |_| Ok(())).expect("a commit");
        second.commit_through(5, |_| Ok(())).expect("a commit");
        assert_eq!(
            owner.blocking_queues_named(),
            format!("{}:5", second.serial())
        );
        // a wait of the earlier commit proves nothing of the latest
        second.wait_through(4, || Ok(())).expect("a wait");
        assert_eq!(
            owner.blocking_queues_named(),
            format!("{}:5", second.serial())
        );
        first.commit_through(0, |_| Ok(())).expect("a commit");
        assert_eq!(
            owner.blocking_queues_named(),
            format!("{}:0,{}:5", first.serial(), second.serial())
        );
        second.wait_through(5, || Ok(())).expect("a wait");
        first.wait_through(0, || Ok(())).expect("a wait");
        assert_eq!(owner.blocking_queues_named(), "none");
        for usage in [first, second] {
            assert_eq!(
                usage.destroy_through(|| Entered::Returned),
                Entered::Returned
            );
        }
    }

    /// **W14: a failed wait blocks for the life of the queue; a later success does not clear it.**
    ///
    /// **Mutation.** Clear `WaitFailed` on a later successful wait: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w14_a_failed_wait_stays_failed_while_the_queue_lives() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let (usage, _buffers) = live_queue(&owner, &scripted);
        drop(buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData));
        usage.commit_through(0, |_| Ok(())).expect("a commit");
        usage
            .wait_through(0, || Err::<(), _>(io::Error::other("a stop")))
            .expect_err("the wait failed");
        assert_eq!(
            entry(&owner, usage.serial),
            Some(QueueEntry::Live(QueueUseState::WaitFailed { through: 0 }))
        );
        assert_eq!(drain(&owner, &scripted), quiescent_blocked(0, 1, 0));
        usage.commit_through(1, |_| Ok(())).expect("a commit");
        usage.wait_through(1, || Ok(())).expect("a wait");
        assert!(matches!(
            entry(&owner, usage.serial),
            Some(QueueEntry::Live(QueueUseState::WaitFailed { .. }))
        ));
        assert_eq!(drain(&owner, &scripted), quiescent_blocked(0, 1, 0));
        assert_eq!(owner.snapshot().parked.len(), 1);
        assert_eq!(
            usage.destroy_through(|| Entered::Returned),
            Entered::Returned
        );
    }

    /// **W15: a zero destroy settles, a nonzero one freezes, a dropped record freezes, and the
    /// first freeze is the one reported.** A failed create freezes nothing.
    ///
    /// **Mutation.** Freeze on a failed create; keep blocking after a zero destroy; remove the entry
    /// on a nonzero destroy; overwrite the first cause; make a record's `Drop` a no-op: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w15_destroys_settle_or_freeze_and_the_first_freeze_is_kept() {
        // (a) A failed create, then (e) a nonzero destroy of a live queue.
        {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            let buffers = queue_buffers(&owner, &scripted);
            owner
                .register_queue()
                .created(Entered::Failed { errno: EBUSY }, buffers)
                .expect_err("the create failed");
            let report = owner.report();
            assert_eq!(
                report.first_freeze(),
                None,
                "a failed create froze the card"
            );
            assert_eq!(report.frozen_queues(), 0);
            let (usage, _buffers) = live_queue(&owner, &scripted);
            usage.destroy_through(|| Entered::Failed { errno: EIO });
            assert!(matches!(
                owner.report().first_freeze(),
                Some(FreezeCause::DestroyEntered { errno: EIO, .. })
            ));
        }
        // (b)(c)(d) A zero destroy from each live state removes the entry and counts it settled.
        for state in ["idle", "committed", "wait_failed"] {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            let (usage, _buffers) = live_queue(&owner, &scripted);
            let serial = usage.serial;
            match state {
                "idle" => {}
                "committed" => usage.commit_through(3, |_| Ok(())).expect("a commit"),
                _ => {
                    usage.commit_through(3, |_| Ok(())).expect("a commit");
                    usage
                        .wait_through(3, || Err::<(), _>(io::Error::other("a stop")))
                        .expect_err("a failed wait");
                }
            }
            drop(buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData));
            let before = owner.snapshot();
            assert_eq!(
                usage.destroy_through(|| Entered::Returned),
                Entered::Returned
            );
            let after = owner.snapshot();
            assert_eq!(entry(&owner, serial), None, "{state}: the entry was kept");
            assert_eq!(
                after.destroys_entered,
                before.destroys_entered + 1,
                "{state}"
            );
            assert_eq!(
                after.destroys_settled,
                before.destroys_settled + 1,
                "{state}"
            );
            assert_eq!(after.first_freeze, None, "{state}");
            assert_eq!(
                drain(&owner, &scripted),
                DrainOutcome::Completed {
                    retired: 1,
                    quarantined: 0
                },
                "{state}: a settled queue still blocks"
            );
        }
        // (e) A nonzero destroy from each live state freezes with the phase it was in.
        for (state, was) in [
            ("idle", QueuePhase::Idle),
            ("committed", QueuePhase::Committed),
            ("wait_failed", QueuePhase::WaitFailed),
        ] {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            let (usage, _buffers) = live_queue(&owner, &scripted);
            let serial = usage.serial;
            if state != "idle" {
                usage.commit_through(0, |_| Ok(())).expect("a commit");
            }
            if state == "wait_failed" {
                usage
                    .wait_through(0, || Err::<(), _>(io::Error::other("a stop")))
                    .expect_err("a failed wait");
            }
            drop(buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData));
            assert_eq!(
                usage.destroy_through(|| Entered::Failed { errno: EIO }),
                Entered::Failed { errno: EIO }
            );
            let cause = FreezeCause::DestroyEntered { errno: EIO, was };
            assert_eq!(
                entry(&owner, serial),
                Some(QueueEntry::Frozen(cause)),
                "{state}"
            );
            assert_eq!(owner.snapshot().destroys_settled, 0, "{state}");
            assert_eq!(
                drain(&owner, &scripted),
                quiescent_blocked(0, 0, 1),
                "{state}"
            );
            assert_eq!(owner.report().first_freeze(), Some(cause), "{state}");
        }
        // (f) A use record dropped without a destroy.
        {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            let (usage, _buffers) = live_queue(&owner, &scripted);
            usage.commit_through(0, |_| Ok(())).expect("a commit");
            let serial = usage.serial;
            drop(usage);
            assert_eq!(
                entry(&owner, serial),
                Some(QueueEntry::Frozen(FreezeCause::DroppedWithoutDestroy {
                    was: QueuePhase::Committed
                }))
            );
        }
        // (g) A registration dropped before its create outcome was recorded.
        {
            let owner = owner();
            let registration = owner.register_queue();
            let serial = registration.serial;
            drop(registration);
            assert_eq!(
                entry(&owner, serial),
                Some(QueueEntry::Frozen(FreezeCause::DroppedWithoutDestroy {
                    was: QueuePhase::Creating
                }))
            );
        }
        // (h) Two freezes in sequence: the first is the one reported.
        {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            let (first, _first_buffers) = live_queue(&owner, &scripted);
            let (second, _second_buffers) = live_queue(&owner, &scripted);
            first.destroy_through(|| Entered::Failed { errno: EIO });
            second.destroy_through(|| Entered::Failed { errno: EBUSY });
            let report = owner.report();
            assert_eq!(
                report.first_freeze(),
                Some(FreezeCause::DestroyEntered {
                    errno: EIO,
                    was: QueuePhase::Idle
                })
            );
            assert_eq!(report.frozen_queues(), 2);
        }
    }

    /// **W16: a drain excludes every commit for its whole call.**
    ///
    /// **Mutation.** Release the lock around the retirement calls, or record `Committed` after the
    /// commit's closure: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w16_a_drain_and_a_commit_exclude_each_other() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        drop(buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData));
        let observed = Rc::new(std::cell::Cell::new(None));
        let (seen, locked) = (Rc::clone(&observed), Arc::clone(&owner));
        scripted.hook(move |call| {
            if let NativeCall::Unmap { .. } = call {
                seen.set(Some(matches!(
                    locked.state.try_lock(),
                    Err(std::sync::TryLockError::WouldBlock)
                )));
            }
        });
        let _ = drain(&owner, &scripted);
        assert_eq!(
            observed.get(),
            Some(true),
            "the state lock was not held through a retirement call"
        );

        let (owner, scripted) = (self::owner(), ScriptedNativeCalls::default());
        let (usage, _buffers) = live_queue(&owner, &scripted);
        drop(buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData));
        let inside = usage
            .commit_through(0, |_permit| Ok(drain(&owner, &scripted)))
            .expect("a commit");
        assert_eq!(inside, quiescent_blocked(1, 0, 0));
        usage.destroy_through(|| Entered::Returned);
    }

    /// **W20: a kernel-owned buffer is kept, never parked and never given back.**
    ///
    /// **Mutation.** Park kernel-owned buffers: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w20_a_kernel_owned_buffer_is_kept_and_never_retired() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let mut page = buffer(&owner, &scripted, 8 * PAGE, MemoryKind::HostData);
        page.mark_kernel_owned();
        let changes = owner.resident().changes();
        drop(page);
        scripted.clear();
        let snapshot = owner.snapshot();
        assert_eq!(snapshot.kernel_owned.len(), 1);
        assert!(snapshot.parked.is_empty() && snapshot.quarantined.is_empty());
        assert_eq!(drain(&owner, &scripted), DrainOutcome::NothingParked);
        assert!(scripted.calls().is_empty());
        assert_eq!(owner.resident().in_host_memory(), 8 * PAGE);
        assert_eq!(owner.resident().changes(), changes);
    }

    /// **W28: a wait for an older index does not clear a later commit** (F4).
    ///
    /// **Mutation.** Clear `Committed` on any successful wait: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w28_a_stale_wait_index_does_not_clear_a_later_commit() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let (usage, _buffers) = live_queue(&owner, &scripted);
        usage.commit_through(5, |_| Ok(())).expect("a commit");
        usage.wait_through(4, || Ok(())).expect("a wait");
        assert_eq!(
            entry(&owner, usage.serial),
            Some(QueueEntry::Live(QueueUseState::Committed { through: 5 }))
        );
        usage.wait_through(5, || Ok(())).expect("a wait");
        assert_eq!(
            entry(&owner, usage.serial),
            Some(QueueEntry::Live(QueueUseState::Idle))
        );
        usage.destroy_through(|| Entered::Returned);
    }

    /// **W29: one drain handles every parked unit, oldest first, and one quarantine stops only its
    /// own unit** (F4).
    ///
    /// **Mutation.** Stop the drain at the first quarantine, or settle the quarantined unit: this
    /// fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w29_several_units_in_one_drain_are_handled_one_at_a_time() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let sizes = [PAGE, 2 * PAGE, 4 * PAGE];
        // All three built before any is dropped: an allocation drains what was parked before it.
        let built: Vec<MemoryBuffer> = sizes
            .iter()
            .map(|bytes| buffer(&owner, &scripted, *bytes, MemoryKind::DeviceData))
            .collect();
        let handles: Vec<u64> = built.iter().map(MemoryBuffer::handle).collect();
        drop(built);
        scripted.free([
            Entered::Returned,
            Entered::Failed { errno: EIO },
            Entered::Returned,
        ]);
        scripted.clear();
        assert_eq!(
            drain(&owner, &scripted),
            DrainOutcome::Completed {
                retired: 2,
                quarantined: 1
            }
        );
        let handled: Vec<(&str, Option<u64>)> = scripted
            .calls()
            .into_iter()
            .map(|call| {
                let handle = match call {
                    NativeCall::Unmap { handle, .. } | NativeCall::Free { handle } => Some(handle),
                    _ => None,
                };
                (call.name(), handle)
            })
            .collect();
        assert_eq!(
            handled,
            vec![
                ("Unmap", Some(handles[0])),
                ("Free", Some(handles[0])),
                ("Release", None),
                ("Unmap", Some(handles[1])),
                ("Free", Some(handles[1])),
                ("Unmap", Some(handles[2])),
                ("Free", Some(handles[2])),
                ("Release", None),
            ]
        );
        assert_eq!(
            owner.resident().on_the_card(),
            sizes[1],
            "only the quarantined unit stays charged"
        );
        let snapshot = owner.snapshot();
        assert_eq!(snapshot.retired_units, 2);
        assert!(snapshot.quarantined[0].0.holds(handles[1]));
    }

    /// **W30: a panic mid-drain loses no unit** (F4, F5).
    ///
    /// **Mutation.** Take the whole parked queue before the loop, drop the unwind guard, or lock
    /// with `lock().unwrap()`: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w30_a_panic_mid_drain_quarantines_the_unit_in_flight_and_keeps_the_rest() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let built: Vec<MemoryBuffer> = (0..3)
            .map(|_| buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData))
            .collect();
        let handles: Vec<u64> = built.iter().map(MemoryBuffer::handle).collect();
        drop(built);
        scripted.panic_on_unmap(2);
        scripted.clear();
        let unwound =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drain(&owner, &scripted)));
        assert!(unwound.is_err(), "the scripted unmap did not panic");
        assert!(owner.state.is_poisoned(), "the mutex was not poisoned");
        let snapshot = owner.snapshot();
        assert_eq!(snapshot.retired_units, 1);
        assert_eq!(snapshot.quarantined.len(), 1);
        assert!(snapshot.quarantined[0].0.holds(handles[1]));
        assert_eq!(
            snapshot.quarantined[0].1,
            QuarantineCause::Interrupted {
                step: Some(RetirementStep::UnmapFromGpu(Piece::Only))
            }
        );
        assert_eq!(snapshot.parked.len(), 1);
        assert!(snapshot.parked[0].holds(handles[2]));
        assert_eq!(owner.resident().on_the_card(), 2 * PAGE);

        scripted.clear();
        assert_eq!(
            drain(&owner, &scripted),
            DrainOutcome::Completed {
                retired: 1,
                quarantined: 0
            }
        );
        assert!(
            scripted.calls().iter().all(|call| match call {
                NativeCall::Unmap { handle, .. } | NativeCall::Free { handle } =>
                    *handle == handles[2],
                _ => true,
            }),
            "the recovered drain touched another unit: {:?}",
            scripted.calls()
        );
        assert_eq!(scripted.calls().len(), 3);
        assert_eq!(owner.resident().on_the_card(), PAGE);
    }

    /// The source of every file, with the test code of each cut off: everything from a line
    /// `#[cfg(test)]` immediately followed by a line starting `mod tests {` or
    /// `pub(crate) mod tests {`, to the end of the file.
    pub(crate) fn production_sources() -> Vec<(String, String)> {
        let opening = [
            format!("{} {{", "mod tests"),
            format!("{} {{", "pub(crate) mod tests"),
        ];
        crate::uapi::tests::crate_sources()
            .into_iter()
            .map(|(path, text)| {
                let lines: Vec<&str> = text.lines().collect();
                let cut = lines
                    .windows(2)
                    .position(|pair| {
                        pair[0].trim() == "#[cfg(test)]"
                            && opening
                                .iter()
                                .any(|open| pair[1].trim_start().starts_with(open.as_str()))
                    })
                    .unwrap_or(lines.len());
                let name = path
                    .strip_prefix(concat!(env!("CARGO_MANIFEST_DIR"), "/src/"))
                    .expect("a crate source")
                    .display()
                    .to_string()
                    .replace(std::path::MAIN_SEPARATOR, "/");
                (name, lines[..cut].join("\n"))
            })
            .collect()
    }

    /// **W31: the ledger is given back only by retirement, and each seam has one production
    /// implementation** (F6, D5).
    ///
    /// **Mutation.** Put `gave_back` back in `MemoryBuffer::Drop`; widen the test exemption to a
    /// whole file; add a second production `RetirementCalls` (for example for `KfdPlacement`): this
    /// fails.
    #[test]
    fn w31_the_ledger_and_the_seams_have_one_production_road_each() {
        let sources = production_sources();
        let file = |name: &str| {
            sources
                .iter()
                .find(|(each, _)| each == name)
                .map(|(_, text)| text.as_str())
                .unwrap_or_else(|| panic!("{name} is a crate source"))
        };
        // The exemption is the test module and nothing more.
        assert!(
            file("memory/mod.rs").contains(&format!("{} for MemoryBuffer", "impl Drop")),
            "the census exempts `MemoryBuffer::Drop`"
        );
        assert!(
            file("memory/retention.rs").contains(&format!("fn {}", "retire_parked_with(")),
            "the census exempts the retirement transaction"
        );
        assert!(
            !file("memory/retention.rs").contains(&format!("struct {}", "ScriptedNativeCalls")),
            "the census reads the scripted seam as production code"
        );

        let gave_back = format!("{}{}", "gave_", "back(");
        for (name, text) in &sources {
            let count = text.matches(gave_back.as_str()).count();
            match name.as_str() {
                "memory/retention.rs" => assert!(count >= 1, "retirement gives nothing back"),
                "submit/mod.rs" => {
                    assert_eq!(count, 1, "{name}: `gave_back` is called outside retirement");
                    assert!(text.contains(&format!("fn {gave_back}")));
                }
                _ => assert_eq!(count, 0, "{name}: `gave_back` is called outside retirement"),
            }
        }

        // **One production road each, and the SDMA queue's own pair** (the copy engine's queue has
        // another pointer rule: bytes, not packet indices): `commit_recorded` and `wait_recorded` are
        // the only roads, and each seam has the AQL queue's implementation and the SDMA queue's.
        for (seam, implementations) in [
            ("PlacementCalls", vec![("memory/mod.rs", "KfdPlacement")]),
            (
                "RetirementCalls",
                vec![("memory/retention.rs", "KfdRetirement")],
            ),
            (
                "CommitTarget",
                vec![
                    ("queue/mod.rs", "LiveCommit"),
                    ("queue/sdma.rs", "SdmaCommit"),
                ],
            ),
            (
                "CompletionProbe",
                vec![
                    ("queue/mod.rs", "LiveProbe"),
                    ("queue/sdma.rs", "SdmaProbe"),
                ],
            ),
        ] {
            let needle = format!("impl{seam}for");
            let mut found = Vec::new();
            for (name, text) in &sources {
                let normalized: String = text.split_whitespace().collect();
                for (at, _) in normalized.match_indices(needle.as_str()) {
                    found.push((name.clone(), normalized[at + needle.len()..].to_owned()));
                }
            }
            assert_eq!(
                found.len(),
                implementations.len(),
                "`{seam}` has {} production implementations",
                found.len()
            );
            for (file_name, implementation) in implementations {
                assert!(
                    found
                        .iter()
                        .any(|(name, rest)| name == file_name && rest.starts_with(implementation)),
                    "`{seam}` is not implemented for `{implementation}` in {file_name}"
                );
            }
        }
    }

    /// **W32: the report is the owner's state, field for field, on the right side of the bus.**
    ///
    /// **Mutation.** Count a record on the wrong side; leave `kernel_owned` out of `live`; count a
    /// blocking queue as frozen; count a queue quarantine as a freeze, or not at all: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w32_the_report_is_the_owners_state_field_for_field() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        // Everything is built before anything is dropped, because every allocation drains what was
        // parked before it. The two sets of queue buffers are live until they are used below:
        // each is 1 + 2 pages of host memory and 3 + 4 pages of the card.
        let _live = buffer(&owner, &scripted, 4 * PAGE, MemoryKind::DeviceData);
        let parked = buffer(&owner, &scripted, PAGE, MemoryKind::HostData);
        scripted.alloc([Entered::Failed { errno: ENOMEM }]);
        MemoryBuffer::allocate_through(
            &owner,
            &mut scripted.placement(),
            &mut scripted.retirement(),
            2 * PAGE,
            MemoryKind::DeviceData,
        )
        .expect_err("a scripted ALLOC failure");
        let mut kernel = buffer(&owner, &scripted, 8 * PAGE, MemoryKind::HostData);
        kernel.mark_kernel_owned();
        let first_buffers = queue_buffers(&owner, &scripted);
        let second_buffers = queue_buffers(&owner, &scripted);
        drop(parked);
        drop(kernel);

        let expected = RetentionReport {
            live_on_the_card: 4 * PAGE + 2 * 7 * PAGE,
            live_in_host_memory: 2 * 3 * PAGE,
            parked_on_the_card: 0,
            parked_in_host_memory: PAGE,
            parked_units: 1,
            quarantined_on_the_card: 2 * PAGE,
            quarantined_in_host_memory: 0,
            quarantined_units: 1,
            kernel_owned_on_the_card: 0,
            kernel_owned_in_host_memory: 8 * PAGE,
            retired_units: 0,
            blocking_queues: 0,
            queue_create_failures: 0,
            unrung_destroy_failures: 0,
            first_queue_quarantine: None,
            frozen_queues: 0,
            first_freeze: None,
        };
        assert_eq!(owner.report(), expected);

        // One committed queue blocks; its nonzero destroy freezes it and it stops blocking.
        let (usage, _first_buffers) = owner
            .register_queue()
            .created(Entered::Returned, first_buffers)
            .expect("a created queue")
            .into_live();
        usage.commit_through(0, |_| Ok(())).expect("a commit");
        let blocked = owner.report();
        assert_eq!(
            blocked,
            RetentionReport {
                blocking_queues: 1,
                ..expected
            }
        );
        assert!(!blocked.frozen());
        usage.destroy_through(|| Entered::Failed { errno: EIO });
        let frozen = owner.report();
        assert!(frozen.frozen());
        assert_eq!(
            frozen,
            RetentionReport {
                frozen_queues: 1,
                blocking_queues: 0,
                first_freeze: Some(FreezeCause::DestroyEntered {
                    errno: EIO,
                    was: QueuePhase::Committed
                }),
                ..blocked
            }
        );

        // A failed create quarantines the second four: 3 pages of host memory, 7 of the card.
        owner
            .register_queue()
            .created(Entered::Failed { errno: EBUSY }, second_buffers)
            .expect_err("the create failed");
        assert_eq!(
            owner.report(),
            RetentionReport {
                live_on_the_card: frozen.live_on_the_card - 7 * PAGE,
                live_in_host_memory: frozen.live_in_host_memory - 3 * PAGE,
                quarantined_on_the_card: frozen.quarantined_on_the_card + 7 * PAGE,
                quarantined_in_host_memory: frozen.quarantined_in_host_memory + 3 * PAGE,
                quarantined_units: 5,
                queue_create_failures: 1,
                unrung_destroy_failures: 0,
                first_queue_quarantine: Some(QueueQuarantine::CreateEntered { errno: EBUSY }),
                frozen_queues: 1,
                ..frozen
            }
        );
    }

    /// **W35: a failed `CREATE_QUEUE` quarantines exactly its four buffers and freezes nothing**
    /// (D1).
    ///
    /// **Mutation.** Let the four buffers drop (parking them as retirable); freeze the card; leave
    /// the `Creating` entry; give back their charge; overwrite the first cause: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w35_a_failed_create_quarantines_its_four_buffers_and_nothing_else() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let buffers = queue_buffers(&owner, &scripted);
        let four = [
            buffers.ring.handle(),
            buffers.descriptor.handle(),
            buffers.eop.handle(),
            buffers.cwsr.handle(),
        ];
        let unrelated = buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData);
        let (unrelated_handle, unrelated_address) = (unrelated.handle(), unrelated.va() as usize);
        drop(unrelated);
        let registration = owner.register_queue();
        let serial = registration.serial;
        assert_eq!(
            entry(&owner, serial),
            Some(QueueEntry::Live(QueueUseState::Creating))
        );
        let totals = (
            owner.resident().on_the_card(),
            owner.resident().in_host_memory(),
            owner.resident().changes(),
        );

        let error = registration
            .created(Entered::Failed { errno: EBUSY }, buffers)
            .expect_err("the create failed");
        assert_eq!(error.raw_os_error(), Some(EBUSY));
        assert_eq!(error.kind(), io::Error::from_raw_os_error(EBUSY).kind());
        let snapshot = owner.snapshot();
        assert!(snapshot.queues.is_empty(), "the Creating entry was kept");
        assert_eq!(snapshot.quarantined.len(), 4);
        for (handle, (unit, cause)) in four.iter().zip(&snapshot.quarantined) {
            assert!(unit.holds(*handle), "a queue buffer is not quarantined");
            assert!(
                unit.range.is_some(),
                "a quarantined queue buffer lost its range"
            );
            assert_eq!(*cause, QuarantineCause::QueueCreateEntered { errno: EBUSY });
        }
        assert_eq!(
            snapshot.parked.len(),
            1,
            "only the unrelated buffer is parked"
        );
        assert_eq!(
            (
                owner.resident().on_the_card(),
                owner.resident().in_host_memory(),
                owner.resident().changes()
            ),
            totals,
            "the ledger moved"
        );
        assert_eq!(snapshot.queue_create_failures, 1);
        assert_eq!(
            snapshot.first_queue_quarantine,
            Some(QueueQuarantine::CreateEntered { errno: EBUSY })
        );
        let report = owner.report();
        assert!(!report.frozen());
        assert_eq!((report.frozen_queues(), report.blocking_queues()), (0, 0));

        scripted.clear();
        assert_eq!(
            drain(&owner, &scripted),
            DrainOutcome::Completed {
                retired: 1,
                quarantined: 0
            }
        );
        assert_eq!(
            scripted.calls(),
            vec![
                NativeCall::Unmap {
                    handle: unrelated_handle,
                    gpu_id: GPU,
                    devices: 1
                },
                NativeCall::Free {
                    handle: unrelated_handle
                },
                NativeCall::Release {
                    address: unrelated_address,
                    size: PAGE as usize
                },
            ]
        );

        let buffers = queue_buffers(&owner, &scripted);
        owner
            .register_queue()
            .created(Entered::Failed { errno: ENOMEM }, buffers)
            .expect_err("the second create failed");
        let snapshot = owner.snapshot();
        assert_eq!(snapshot.queue_create_failures, 2);
        assert_eq!(
            snapshot.first_queue_quarantine,
            Some(QueueQuarantine::CreateEntered { errno: EBUSY })
        );
    }

    /// **W36: a queue whose doorbell never mapped is abandoned without freezing the card.**
    ///
    /// **Mutation.** Freeze on a nonzero unrung destroy; park the buffers on a nonzero destroy;
    /// quarantine them on a zero one; keep the entry after `abandon`; drop `usage` after `buffers`:
    /// this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w36_an_unrung_queue_is_abandoned_without_freezing_the_card() {
        // (a) A zero destroy parks the four buffers as retirable.
        {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            let created = owner
                .register_queue()
                .created(Entered::Returned, queue_buffers(&owner, &scripted))
                .expect("a created queue");
            let mut asked = Vec::new();
            let before = owner.snapshot();
            let reply = created.abandon(7, |id| {
                asked.push(id);
                Entered::Returned
            });
            assert_eq!(reply, Entered::Returned);
            assert_eq!(asked, vec![7]);
            let after = owner.snapshot();
            assert!(after.queues.is_empty(), "the entry was kept");
            assert_eq!(after.destroys_entered, before.destroys_entered + 1);
            assert_eq!(after.destroys_settled, before.destroys_settled + 1);
            assert_eq!(after.parked.len(), 4);
            assert!(after.quarantined.is_empty());
            assert_eq!(
                drain(&owner, &scripted),
                DrainOutcome::Completed {
                    retired: 4,
                    quarantined: 0
                }
            );
        }
        // (b) A nonzero destroy quarantines them, with an unrelated unit still retiring.
        {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            let created = owner
                .register_queue()
                .created(Entered::Returned, queue_buffers(&owner, &scripted))
                .expect("a created queue");
            let unrelated = buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData);
            let unrelated_handle = unrelated.handle();
            drop(unrelated);
            let charged = (
                owner.resident().on_the_card(),
                owner.resident().in_host_memory(),
            );
            let mut asked = 0;
            let before = owner.snapshot();
            let reply = created.abandon(7, |_| {
                asked += 1;
                Entered::Failed { errno: EIO }
            });
            assert_eq!(reply, Entered::Failed { errno: EIO });
            assert_eq!(asked, 1);
            let after = owner.snapshot();
            assert!(after.queues.is_empty(), "the entry was kept");
            assert_eq!(after.destroys_entered, before.destroys_entered + 1);
            assert_eq!(after.destroys_settled, before.destroys_settled);
            assert_eq!(after.quarantined.len(), 4);
            assert!(
                after.quarantined.iter().all(
                    |(_, cause)| *cause == QuarantineCause::UnrungDestroyEntered { errno: EIO }
                )
            );
            assert_eq!(after.unrung_destroy_failures, 1);
            assert_eq!(
                after.first_queue_quarantine,
                Some(QueueQuarantine::UnrungDestroyEntered { errno: EIO })
            );
            assert_eq!(after.first_freeze, None, "an unrung destroy froze the card");
            assert_eq!(after.parked.len(), 1);
            assert_eq!(
                (
                    owner.resident().on_the_card(),
                    owner.resident().in_host_memory()
                ),
                charged
            );
            scripted.clear();
            assert_eq!(
                drain(&owner, &scripted),
                DrainOutcome::Completed {
                    retired: 1,
                    quarantined: 0
                }
            );
            assert!(scripted.calls().iter().all(|call| match call {
                NativeCall::Unmap { handle, .. } | NativeCall::Free { handle } =>
                    *handle == unrelated_handle,
                _ => true,
            }));
        }
        // (c) Dropped without `into_live` or `abandon`: the freeze comes before the buffers park.
        {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            let created = owner
                .register_queue()
                .created(Entered::Returned, queue_buffers(&owner, &scripted))
                .expect("a created queue");
            drop(buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData));
            drop(created);
            let snapshot = owner.snapshot();
            let cause = FreezeCause::DroppedWithoutDestroy {
                was: QueuePhase::Idle,
            };
            assert_eq!(snapshot.first_freeze, Some(cause));
            assert_eq!(
                snapshot.log.iter().find_map(|event| match event {
                    RetirementEvent::Froze { parked_units, .. } => Some(*parked_units),
                    _ => None,
                }),
                Some(1),
                "the queue's buffers parked before the card froze"
            );
            assert_eq!(snapshot.parked.len(), 5);
            assert_eq!(drain(&owner, &scripted), quiescent_blocked(0, 0, 1));
        }
    }

    /// **R1 (review F1): a queue whose `CREATE_QUEUE` is in progress blocks a drain and is
    /// reported as blocking.**
    ///
    /// The drain and the report run on a second thread between `register_queue` and `created`,
    /// which is where production is inside `ioctl_entered(CREATE_QUEUE)`. Once the create returns
    /// zero the queue is `Idle`, it stops blocking and the same parked unit retires.
    ///
    /// **Mutation.** Leave `Creating` out of the drain gate; leave `creating` out of the report's
    /// `blocking_queues`: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn r1_a_queue_being_created_blocks_the_drain_and_is_reported_as_blocking() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        // Built before the drop: every allocation drains what was parked before it.
        let buffers = queue_buffers(&owner, &scripted);
        let parked = buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData);
        let (handle, address) = (parked.handle(), parked.va() as usize);
        drop(parked);
        scripted.clear();

        let registration = owner.register_queue();
        let serial = registration.serial;
        // The scripted create: while it is "in the kernel", another thread drains and reports.
        let (during, reported, calls) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let other = ScriptedNativeCalls::default();
                    let outcome = owner.retire_parked_with(&mut other.retirement());
                    (outcome, owner.report(), other.calls())
                })
                .join()
                .expect("the draining thread")
        });
        assert_eq!(
            during,
            DrainOutcome::NotQuiescent {
                creating: 1,
                committed: 0,
                wait_failed: 0,
                frozen: 0,
            },
            "a drain ran while a queue was being created"
        );
        assert!(calls.is_empty(), "the refused drain made calls: {calls:?}");
        assert_eq!(reported.blocking_queues(), 1);
        assert_eq!(reported.frozen_queues(), 0);
        assert!(!reported.frozen());
        assert_eq!(reported.parked_units(), 1);
        let snapshot = owner.snapshot();
        assert_eq!(snapshot.parked.len(), 1);
        assert_eq!(snapshot.retired_units, 0);
        assert_eq!(
            entry(&owner, serial),
            Some(QueueEntry::Live(QueueUseState::Creating))
        );

        let (usage, _buffers) = registration
            .created(Entered::Returned, buffers)
            .expect("a created queue")
            .into_live();
        assert_eq!(owner.report().blocking_queues(), 0);
        assert_eq!(
            drain(&owner, &scripted),
            DrainOutcome::Completed {
                retired: 1,
                quarantined: 0
            }
        );
        assert_eq!(
            scripted.calls(),
            vec![
                NativeCall::Unmap {
                    handle,
                    gpu_id: GPU,
                    devices: 1
                },
                NativeCall::Free { handle },
                NativeCall::Release {
                    address,
                    size: PAGE as usize
                },
            ]
        );
        usage.destroy_through(|| Entered::Returned);
    }

    /// **R4 (review F5): the production unmap refuses, in debug builds, a device count its
    /// one-element id array does not hold.**
    ///
    /// The assertion fires before the ioctl is built, so nothing is sent (the descriptor is
    /// `/dev/null` in any case).
    ///
    /// **Mutation.** Delete the `debug_assert_eq!` in `KfdRetirement::unmap_from_gpu`: this fails.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "an unmap names more devices than the one-element id array holds")]
    fn r4_the_production_unmap_names_exactly_one_device() {
        let owner = owner();
        let two = NonZeroU32::new(2).expect("two is nonzero");
        let _ = owner.kfd_retirement().unmap_from_gpu(0x101, GPU, two);
    }

    /// The source of each production file, whitespace removed.
    fn normalized(sources: &[(String, String)], name: &str) -> String {
        sources
            .iter()
            .find(|(each, _)| each == name)
            .map(|(_, text)| text.split_whitespace().collect())
            .unwrap_or_else(|| panic!("{name} is a crate source"))
    }

    /// The byte range of the body of the first `signature` at or after `from`, in a normalized
    /// source.
    pub(crate) fn body_after(text: &str, signature: &str, from: usize) -> (usize, usize) {
        let at = from
            + text[from..]
                .find(signature)
                .unwrap_or_else(|| panic!("`{signature}` is declared"));
        let open = at + text[at..].find('{').expect("a body");
        let mut depth = 0_usize;
        for (offset, character) in text[open..].char_indices() {
            match character {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return (open, open + offset);
                    }
                }
                _ => {}
            }
        }
        panic!("`{signature}` never closes");
    }

    /// **R2 (review F2): `release_devices` drains the card only after it has cleared the backend's
    /// allocations**, so the drain sees them parked.
    ///
    /// A census and not a run: the drain is reached through `AmdBackend.context`, a
    /// `NativeContext`, and the only constructor of one (`NativeContext::open_uncached`) probes the
    /// card, opens `/dev/kfd` and the render node, acquires the VM and reads the apertures and the
    /// available memory. A CPU-only run would need a test constructor forging the profile, the host
    /// stamp, the layout report and a `RuntimeGuard` whose `Drop` sends `RUNTIME_ENABLE` — a seam
    /// wider than this finding. The on-card M13/H2 check remains the behavioural witness.
    ///
    /// **Mutation.** Move the `self.context.take()` drain above `self.allocations.clear()`; clear
    /// the allocations a second time after the drain; drain twice: this fails.
    #[test]
    fn r2_release_devices_drains_after_the_allocations_are_cleared() {
        let sources = production_sources();
        let executor = normalized(&sources, "plugin/executor.rs");
        let (start, end) = body_after(&executor, "fnrelease_devices(", 0);
        let body = &executor[start..end];
        let only = |needle: &str| {
            let found: Vec<usize> = body.match_indices(needle).map(|(at, _)| at).collect();
            assert_eq!(
                found.len(),
                1,
                "`release_devices` holds `{needle}` {} times",
                found.len()
            );
            found[0]
        };
        let clear = only("self.allocations.clear();");
        let drain = only("context.retention().retire_parked()");
        assert_eq!(
            body.matches("self.allocations").count(),
            1,
            "`release_devices` touches the allocations outside the one clear"
        );
        assert!(
            clear < drain,
            "the drain in `release_devices` does not follow `allocations.clear()`"
        );
    }
}

#[cfg(test)]
pub(crate) mod card {
    //! **The on-card checks H1, H4 and H5 of ADR-0032.** Ignored: they open the device, and root
    //! runs each alone in its process, serialized, with `--exact --test-threads=1`. Each starts
    //! with `settle_start`, asserts on its own handles and on deltas from that start, and prints
    //! the snapshot, the last drain, the retirement log, the ledger and `AVAILABLE_MEMORY`
    //! (corroboration only) at every step.

    use super::*;
    use crate::aql::KernelDispatchPacket;
    use crate::emitter::Emitter;
    use crate::memory::{PAGE_BYTES, SplitArena};
    use crate::queue::{CompletionSignal, NativeQueue};
    use crate::submit::NativeContext;
    use std::time::Duration;

    const PAGE: u64 = PAGE_BYTES;
    pub(crate) const FILL: u32 = 0x5eed_1234;
    pub(crate) const FILL_ELEMENTS: usize = 64;

    fn print_step(context: &NativeContext, step: &str) {
        let owner = context.retention();
        let snapshot = owner.snapshot();
        println!("{step}: snapshot={snapshot:?}");
        println!("{step}: last_drain={:?}", snapshot.last_drain);
        println!("{step}: log={:?}", snapshot.log);
        println!(
            "{step}: ledger on_the_card={} in_host_memory={} changes={}",
            owner.resident().on_the_card(),
            owner.resident().in_host_memory(),
            owner.resident().changes()
        );
        println!("{step}: device_memory={:?}", context.device_memory());
    }

    /// Settles what earlier work in this process left, and returns the starting snapshot.
    fn settle_start(context: &NativeContext) -> RetentionSnapshot {
        let owner = context.retention();
        let report = owner.report();
        assert_eq!(
            report.first_freeze(),
            None,
            "the card is frozen before this check: {:?}",
            report.first_freeze()
        );
        assert_eq!(
            report.blocking_queues(),
            0,
            "a queue blocks retirement: {report:?}"
        );
        println!(
            "settle_start: queue_create_failures={} unrung_destroy_failures={} \
             first_queue_quarantine={:?}",
            report.queue_create_failures(),
            report.unrung_destroy_failures(),
            report.first_queue_quarantine()
        );
        match owner.retire_parked() {
            DrainOutcome::NothingParked | DrainOutcome::Completed { quarantined: 0, .. } => {}
            other => panic!("settle_start: the starting drain answered {other:?}"),
        }
        print_step(context, "settle_start");
        owner.snapshot()
    }

    fn assert_no_queue_quarantine_moved(context: &NativeContext, start: &RetentionSnapshot) {
        let now = context.retention().snapshot();
        assert_eq!(now.queue_create_failures, start.queue_create_failures);
        assert_eq!(now.unrung_destroy_failures, start.unrung_destroy_failures);
    }

    fn new_log(context: &NativeContext, start: &RetentionSnapshot) -> Vec<RetirementEvent> {
        context.retention().snapshot().log[start.log.len()..].to_vec()
    }

    const fn unmap(handle: u64, gpu_id: u32) -> RetirementEvent {
        RetirementEvent::Unmap {
            handle,
            gpu_id,
            devices: 1,
            reply: KfdReply {
                entered: Entered::Returned,
                value: 1,
            },
        }
    }

    const fn free(handle: u64) -> RetirementEvent {
        RetirementEvent::Free {
            handle,
            reply: Entered::Returned,
        }
    }

    const fn release(address: usize, size: usize) -> RetirementEvent {
        RetirementEvent::Release {
            address,
            size,
            retained: None,
        }
    }

    /// The proof kernel, a queue, and one staged fill packet's buffers, as `proof.rs::run_fill`.
    /// Crate-visible for the KFD event routing checks in `queue::events::card`.
    pub(crate) struct Fill {
        _code: MemoryBuffer,
        pub(crate) output: MemoryBuffer,
        _kernargs: MemoryBuffer,
        pub(crate) signal: CompletionSignal,
        pub(crate) packet: KernelDispatchPacket,
    }

    pub(crate) fn fill(context: &NativeContext, queue: &NativeQueue) -> Fill {
        let module = Emitter::gfx1201().emit_proof().expect("the proof module");
        // The proof image is larger than one page today, so the code buffer is sized from it.
        let code_bytes = (module.image.len() as u64).div_ceil(PAGE) * PAGE;
        let mut code =
            MemoryBuffer::allocate(context, code_bytes, MemoryKind::DeviceCode).expect("the code");
        code.zero().expect("zeroed code");
        code.write(0, &module.image).expect("the image");
        let mut output =
            MemoryBuffer::allocate(context, PAGE, MemoryKind::HostData).expect("the output");
        output.zero().expect("zeroed output");
        let mut kernargs =
            MemoryBuffer::allocate(context, PAGE, MemoryKind::HostData).expect("the kernargs");
        kernargs.zero().expect("zeroed kernargs");
        kernargs
            .write(0, &output.va().to_le_bytes())
            .expect("the output address");
        kernargs.write(8, &FILL.to_le_bytes()).expect("the value");
        let signal = queue.create_signal().expect("a signal");
        let packet = KernelDispatchPacket::new(
            [FILL_ELEMENTS as u16, 1, 1],
            [FILL_ELEMENTS as u32, 1, 1],
            code.va() + module.descriptor_offset,
            kernargs.va(),
            signal.va(),
        )
        .expect("a fill packet");
        Fill {
            _code: code,
            output,
            _kernargs: kernargs,
            signal,
            packet,
        }
    }

    /// **H1: dropped allocations are retired, in order, by the next allocation** (r2 root answer
    /// 1; F3).
    #[test]
    #[ignore = "requires the designated AMD device; root runs it alone"]
    fn h1_dropped_allocations_are_retired_by_the_next_allocation() {
        let context = NativeContext::open_primary().expect("the primary AMD device");
        let owner = context.retention();
        let start = settle_start(&context);
        let gpu_id = context.gpu_id();

        let arena = SplitArena::allocate(&context, 8 * PAGE, 3 * PAGE).expect("an arena");
        let buffer =
            MemoryBuffer::allocate(&context, 4 * PAGE, MemoryKind::DeviceData).expect("a buffer");
        let card = arena.card_piece_read().expect("a card piece").handle();
        let host = arena.host_piece_read().expect("a host piece").handle();
        let arena_base = arena.va() as usize;
        let (handle, address) = (buffer.handle(), buffer.va() as usize);
        print_step(&context, "h1 allocated");
        let ledger = (
            owner.resident().on_the_card(),
            owner.resident().in_host_memory(),
        );

        drop(arena);
        drop(buffer);
        print_step(&context, "h1 dropped");
        let dropped = owner.snapshot();
        assert!(
            dropped
                .parked
                .iter()
                .any(|unit| unit.holds(card) && unit.holds(host))
        );
        assert!(dropped.parked.iter().any(|unit| unit.holds(handle)));
        assert_eq!(dropped.parked.len(), start.parked.len() + 2);
        assert_eq!(
            (
                owner.resident().on_the_card(),
                owner.resident().in_host_memory()
            ),
            ledger,
            "a drop moved the ledger"
        );
        assert!(new_log(&context, &start).is_empty(), "a drop made a call");

        // No explicit retirement: the allocation drains.
        let _probe =
            MemoryBuffer::allocate(&context, PAGE, MemoryKind::HostData).expect("the probe page");
        print_step(&context, "h1 probe allocated");
        let after = owner.snapshot();
        for each in [card, host, handle] {
            assert!(!after.parked.iter().any(|unit| unit.holds(each)));
            assert!(!after.quarantined.iter().any(|(unit, _)| unit.holds(each)));
        }
        assert_eq!(
            after.last_drain,
            Some(DrainOutcome::Completed {
                retired: 2,
                quarantined: 0
            })
        );
        assert_eq!(after.retired_units, start.retired_units + 2);
        assert_eq!(
            new_log(&context, &start),
            vec![
                unmap(card, gpu_id),
                free(card),
                unmap(host, gpu_id),
                free(host),
                release(arena_base, 8 * PAGE as usize),
                unmap(handle, gpu_id),
                free(handle),
                release(address, 4 * PAGE as usize),
            ]
        );
        assert_eq!(
            owner.resident().on_the_card(),
            ledger.0 - 3 * PAGE - 4 * PAGE,
            "the card side is not down by the arena's card piece and the buffer"
        );
        assert_eq!(
            owner.resident().in_host_memory(),
            ledger.1 - 5 * PAGE + PAGE,
            "the host side is not down by the arena's host piece and up by the probe page"
        );
        assert_no_queue_quarantine_moved(&context, &start);
    }

    /// **H4: an in-flight dispatch is not quiescent, and retires after its wait** (F3).
    #[test]
    #[ignore = "requires the designated AMD device; root runs it alone"]
    fn h4_an_in_flight_dispatch_blocks_retirement_until_its_wait() {
        let context = NativeContext::open_primary().expect("the primary AMD device");
        let owner = context.retention();
        let start = settle_start(&context);

        let mut queue = NativeQueue::create(&context).expect("a queue");
        let fill = fill(&context, &queue);
        let victim =
            MemoryBuffer::allocate(&context, PAGE, MemoryKind::DeviceData).expect("a victim");
        let victim_handle = victim.handle();
        print_step(&context, "h4 prepared");

        let index = queue
            .publish_deferred(fill.packet)
            .expect("a staged packet");
        queue.commit_deferred(index).expect("a commit");
        drop(victim);
        let blocked = owner.retire_parked();
        print_step(&context, "h4 committed");
        assert!(
            matches!(blocked, DrainOutcome::NotQuiescent { committed: 1, .. }),
            "a drain during a committed dispatch answered {blocked:?}"
        );
        assert!(
            owner
                .snapshot()
                .parked
                .iter()
                .any(|unit| unit.holds(victim_handle))
        );

        queue
            .wait_completion(&fill.signal, index, Duration::from_secs(5))
            .expect("the fill completes");
        for element in 0..FILL_ELEMENTS {
            assert_eq!(
                fill.output.read_u32_volatile(element * 4).expect("a word"),
                FILL
            );
        }
        let waited = owner.snapshot();
        print_step(&context, "h4 waited");
        assert!(
            waited
                .queues
                .iter()
                .all(|(_, entry)| *entry == QueueEntry::Live(QueueUseState::Idle)),
            "a queue is not idle after its wait: {:?}",
            waited.queues
        );
        let retired = owner.retire_parked();
        print_step(&context, "h4 retired");
        assert!(
            matches!(retired, DrainOutcome::Completed { retired: 1, .. }),
            "the drain after the wait answered {retired:?}"
        );
        assert!(
            !owner
                .snapshot()
                .parked
                .iter()
                .any(|unit| unit.holds(victim_handle))
        );
        assert_no_queue_quarantine_moved(&context, &start);
    }

    /// **H5: a failed wait blocks until the queue's destroy returns zero, then everything retires;
    /// and the ids are printed** (F1, F2). No assertion depends on an id value (ADR-0030).
    #[test]
    #[ignore = "requires the designated AMD device; root runs it alone"]
    fn h5_a_failed_wait_blocks_until_destroy_returns_zero_then_retires() {
        let context = NativeContext::open_primary().expect("the primary AMD device");
        let owner = context.retention();
        let start = settle_start(&context);

        // 1. A queue, and its id printed.
        let mut queue = NativeQueue::create(&context).expect("a queue");
        println!("h5 first queue_id={}", queue.queue_id());
        let created = owner.snapshot();
        assert_eq!(created.queues.len(), start.queues.len() + 1);
        let serial = created
            .queues
            .iter()
            .map(|(serial, _)| *serial)
            .max()
            .expect("the new queue's entry");
        assert_eq!(
            created.queues.last().map(|(_, entry)| *entry),
            Some(QueueEntry::Live(QueueUseState::Idle))
        );

        // 2. A staged, uncommitted packet: its wait must time out and fail the queue.
        let fill = fill(&context, &queue);
        let ring = queue.trace_addresses();
        let index = queue
            .publish_deferred(fill.packet)
            .expect("a staged packet");
        let error = queue
            .wait_completion(&fill.signal, index, Duration::from_millis(50))
            .expect_err("an uncommitted packet does not complete");
        assert_eq!(error.kind(), io::ErrorKind::TimedOut, "{error}");
        let failed = owner.snapshot();
        print_step(&context, "h5 wait failed");
        assert_eq!(
            failed
                .queues
                .iter()
                .find(|(each, _)| *each == serial)
                .map(|(_, entry)| *entry),
            Some(QueueEntry::Live(QueueUseState::WaitFailed {
                through: index
            }))
        );
        let victim =
            MemoryBuffer::allocate(&context, PAGE, MemoryKind::DeviceData).expect("a victim");
        drop(victim);
        let blocked = owner.retire_parked();
        assert!(
            matches!(blocked, DrainOutcome::NotQuiescent { wait_failed: 1, .. }),
            "a drain behind a failed wait answered {blocked:?}"
        );

        // 3. The queue's destroy settles it and parks its four buffers.
        let before_destroy = owner.snapshot();
        let ledger = (
            owner.resident().on_the_card(),
            owner.resident().in_host_memory(),
        );
        drop(queue);
        let destroyed = owner.snapshot();
        print_step(&context, "h5 destroyed");
        assert_eq!(
            destroyed.destroys_entered,
            before_destroy.destroys_entered + 1
        );
        assert_eq!(
            destroyed.destroys_settled,
            before_destroy.destroys_settled + 1
        );
        assert!(!destroyed.queues.iter().any(|(each, _)| *each == serial));
        assert_eq!(destroyed.first_freeze, None);
        assert_eq!(destroyed.parked.len(), before_destroy.parked.len() + 4);
        assert!(
            destroyed
                .parked
                .iter()
                .any(|unit| unit.range.map(|(address, _)| address as u64) == Some(ring.0)),
            "the ring is not parked after the destroy"
        );

        // 4. Everything retires: the victim and the four queue buffers.
        let parked_bytes: (u64, u64) = destroyed
            .parked
            .iter()
            .flat_map(|unit| unit.records.iter())
            .fold((0, 0), |(card, host), record| {
                if record.kind.on_the_card() {
                    (card + record.size as u64, host)
                } else {
                    (card, host + record.size as u64)
                }
            });
        let retired = owner.retire_parked();
        print_step(&context, "h5 retired");
        assert_eq!(
            retired,
            DrainOutcome::Completed {
                retired: 5,
                quarantined: 0
            }
        );
        assert_eq!(
            (
                owner.resident().on_the_card(),
                owner.resident().in_host_memory()
            ),
            (ledger.0 - parked_bytes.0, ledger.1 - parked_bytes.1)
        );
        assert!(!context.retention_report().frozen());
        drop(fill);

        // 5. An idle destroy: a committed fill that completed, then the drop.
        let mut second = NativeQueue::create(&context).expect("a second queue");
        println!("h5 second queue_id={}", second.queue_id());
        let second_fill = self::fill(&context, &second);
        let index = second
            .publish_deferred(second_fill.packet)
            .expect("a staged packet");
        second.commit_deferred(index).expect("a commit");
        second
            .wait_completion(&second_fill.signal, index, Duration::from_secs(5))
            .expect("the fill completes");
        let before_destroy = owner.snapshot();
        drop(second);
        let destroyed = owner.snapshot();
        print_step(&context, "h5 second destroyed");
        assert_eq!(
            destroyed.destroys_settled,
            before_destroy.destroys_settled + 1
        );
        assert_eq!(destroyed.first_freeze, None);
        drop(second_fill);
        assert!(matches!(
            owner.retire_parked(),
            DrainOutcome::Completed { quarantined: 0, .. }
        ));
        print_step(&context, "h5 second retired");
        assert_no_queue_quarantine_moved(&context, &start);
    }
}
