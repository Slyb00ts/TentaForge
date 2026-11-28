// =============================================================================
// File: events.rs
// Description: The process's one KFD event set: its page, its pooled per-queue wake events and its fault latch.
// Example: ProcessEvents::shared(&context)?.take_wake(&mut KfdEventCalls::new(context.kfd()))
// =============================================================================

//! **One event set per process, not per thread** (ADR-0033).
//!
//! KFD allows a process one event page: the second `CREATE_EVENT` that names a page is refused with
//! `EINVAL` and the kernel logs `amdgpu: Event page is already set`. A thread-local set therefore
//! failed on the second thread of a process that creates queues, and since ADR-0032 each such
//! attempt also kept its 32 KiB page charged as kernel-owned. The page, the two fault events and
//! the pool of wake events live in one process-wide cell that is never dropped, and every live
//! queue leases one wake event of its own, so one thread waits on each event and no wake-up is
//! stolen or lost across threads.

use crate::memory::retention::AllocationRetention;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use crate::uapi::{
    self, Entered, KfdEventData, KfdIoctlCreateEventArgs, KfdIoctlDestroyEventArgs,
    KfdIoctlWaitEventsArgs,
};
use std::cell::Cell;
use std::fmt;
use std::fs::File;
use std::io;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

/// Size of the process's event page: one 8-byte mailbox slot per signal event the kernel allows.
///
/// Derived from the constant the installed-header check compares
/// ([`uapi::KFD_SIGNAL_EVENT_LIMIT`]), and a whole number of pages, so the BO size the kernel
/// records is exactly `KFD_SIGNAL_EVENT_LIMIT * 8` and no allocated id ever reaches the limit the
/// interrupt path stops at.
pub(super) const EVENT_PAGE_BYTES: u64 = uapi::KFD_SIGNAL_EVENT_LIMIT as u64 * EVENT_SLOT_BYTES;
const EVENT_SLOT_BYTES: u64 = size_of::<u64>() as u64;

/// What one `CREATE_EVENT` returned. Used as returned; `slot == id` is never assumed (ADR-0030).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EventIds {
    pub(super) id: u32,
    pub(super) slot: u32,
    pub(super) trigger: u32,
}

/// One `WAIT_EVENTS` over exactly one event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WaitReply {
    Complete { payload: [u64; 4] },
    TimedOut,
    Other(u32),
}

/// The three event ioctls, so opening, pooling, clearing and the fault latch run without a device.
///
/// Every event is created auto-resetting; there is no parameter to get that wrong. A fault event
/// that did not auto-reset would stay lit once raised, and every later wait in the process would
/// then read a standing fault, so one real fault would turn into an unbounded run of unrelated
/// ones.
pub(super) trait EventCalls {
    /// `CREATE_EVENT`; `page` is `Some(handle)` only for the one call that names the page.
    fn create(&mut self, kind: u32, page: Option<u64>) -> io::Result<EventIds>;
    /// `DESTROY_EVENT`, result ignored. Only for events no queue can have named.
    fn destroy(&mut self, event: EventIds);
    fn wait(
        &mut self,
        event: EventIds,
        timeout_ms: u32,
        wait_for_all: bool,
    ) -> io::Result<WaitReply>;
}

/// The only production [`EventCalls`]: the process's `/dev/kfd` through [`uapi::ioctl_mut`].
pub(super) struct KfdEventCalls<'a> {
    kfd: &'a File,
}

impl<'a> KfdEventCalls<'a> {
    pub(super) const fn new(kfd: &'a File) -> Self {
        Self { kfd }
    }
}

impl EventCalls for KfdEventCalls<'_> {
    fn create(&mut self, kind: u32, page: Option<u64>) -> io::Result<EventIds> {
        let mut arguments = KfdIoctlCreateEventArgs {
            event_page_offset: page.unwrap_or(0),
            event_trigger_data: 0,
            event_type: kind,
            auto_reset: 1,
            node_id: 0,
            event_id: 0,
            event_slot_index: 0,
        };
        uapi::ioctl_mut(self.kfd, uapi::CREATE_EVENT, &mut arguments)?;
        Ok(EventIds {
            id: arguments.event_id,
            slot: arguments.event_slot_index,
            trigger: arguments.event_trigger_data,
        })
    }

    fn destroy(&mut self, event: EventIds) {
        let mut arguments = KfdIoctlDestroyEventArgs {
            event_id: event.id,
            pad: 0,
        };
        let _ = uapi::ioctl_mut(self.kfd, uapi::DESTROY_EVENT, &mut arguments);
    }

    fn wait(
        &mut self,
        event: EventIds,
        timeout_ms: u32,
        wait_for_all: bool,
    ) -> io::Result<WaitReply> {
        let mut data = [KfdEventData {
            event_id: event.id,
            ..KfdEventData::default()
        }];
        let mut arguments = KfdIoctlWaitEventsArgs {
            events_ptr: data.as_mut_ptr() as u64,
            num_events: data.len() as u32,
            wait_for_all: u32::from(wait_for_all),
            timeout: timeout_ms,
            wait_result: uapi::KFD_WAIT_RESULT_TIMEOUT,
        };
        uapi::ioctl_mut(self.kfd, uapi::WAIT_EVENTS, &mut arguments)?;
        Ok(match arguments.wait_result {
            uapi::KFD_WAIT_RESULT_COMPLETE => WaitReply::Complete {
                payload: data[0].payload,
            },
            uapi::KFD_WAIT_RESULT_TIMEOUT => WaitReply::TimedOut,
            other => WaitReply::Other(other),
        })
    }
}

/// Where the page lives and whose it is. The owner decides; the address is only printed.
#[derive(Debug)]
pub(super) struct EventCard {
    pub(super) retention: Arc<AllocationRetention>,
    pub(super) pci_address: String,
}

/// The handle the page was allocated as, and the host address its mailboxes are read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PageAddress {
    pub(super) handle: u64,
    pub(super) va: u64,
}

/// **The process's event set.** Opened once, at the first queue, and never dropped.
#[derive(Debug)]
pub(crate) struct ProcessEvents {
    card: EventCard,
    page_va: u64,
    /// The page's KFD handle, which a later card's `MAP_MEMORY_TO_GPU` names (ADR-0033
    /// amendment 2026-10-14).
    page_handle: u64,
    /// **Every other card the page is mapped into**, by retention-owner identity, and the cards
    /// whose mapping entered and failed — refused for the life of the process, because the
    /// kernel's state of that mapping is unknown (ADR-0032).
    peers: Mutex<PeerCards>,
    memory: EventIds,
    hardware: EventIds,
    wakes: Mutex<WakePool>,
    faults: Mutex<FaultLatch>,
}

#[derive(Debug, Default)]
struct WakePool {
    /// Wake events no queue holds and no live queue ever named since their last successful
    /// settlement.
    idle: Vec<EventIds>,
    /// Never handed out again: a live queue's destroy failed or was never recorded, or a stale
    /// clear failed.
    kept: Vec<EventIds>,
    /// `CREATE_EVENT`s of wake events that returned zero (the opening one included).
    created: u64,
    /// Reused events whose clear found a latch. Diagnostic.
    stale_cleared: u64,
    /// Reused events whose clear failed, and the last failure's text. Diagnostic.
    clear_failures: u64,
    last_clear_failure: Option<String>,
}

#[derive(Debug, Default)]
struct FaultLatch {
    /// How many standing faults this process has consumed. Only grows.
    consumed: u64,
    /// The latest one, formatted exactly as the thread-local set formatted it.
    last: Option<String>,
}

/// What one fault probe reports to one waiter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct StandingFault {
    /// The message the wait loop prints after `standing=`.
    pub(super) text: String,
    /// The latch count this report covers: `consumed` when it reports consumed faults, the
    /// waiter's own `seen` when it reports that the events could not be read (nothing was consumed
    /// for it).
    pub(super) covered: u64,
}

/// A queue's watch over the commits no successful wait has covered yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FaultWatch {
    /// Faults with a latch count above this are reported to this queue's waits.
    pub(super) mark: u64,
    /// The highest index among the commits this watch holds.
    pub(super) through: u64,
}

/// How a completion wait ended, as [`after_wait`] needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WaitOutcome {
    Completed,
    /// `reported` is the `covered` value of the fault report that ended the wait, if one did.
    Failed {
        reported: Option<u64>,
    },
}

/// A wake event no packet can have named. `Drop` returns it to `idle`, whatever happened to the
/// queue: before `into_live` no `NativeQueue` exists, so no completion signal was ever created for
/// it and the ring was never rung.
#[derive(Debug)]
pub(super) struct WakeLease<'a> {
    events: &'a ProcessEvents,
    ids: EventIds,
    moved: bool,
}

/// The wake event of a constructed queue, whose signals may name its mailbox. `Drop` without
/// [`LiveWake::settle`] keeps it.
#[derive(Debug)]
pub(super) struct LiveWake<'a> {
    events: &'a ProcessEvents,
    ids: EventIds,
    settled: bool,
}

/// Completion-wait slices, counted only when a card check asks. Production passes `None`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SliceCounts {
    pub(crate) woken: u32,
    pub(crate) timed_out: u32,
}

/// **A queue asked for on a card the process's event page could not be mapped into.**
///
/// Since the ADR-0033 amendment of 2026-10-14 the one page is mapped into every card a queue is
/// created on; this is what is left of the old one-card refusal: the `MAP_MEMORY_TO_GPU` of the page
/// into the queue's card was refused, or entered and failed before, which leaves that card refused
/// for the life of the process. Both addresses are the discovered `profile().bdf` values, printed
/// and never compared: the admission itself is by the identity of the card's retention owner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EventPageOnAnotherCard {
    pub event_page_card: String,
    pub queue_card: String,
    pub cause: String,
}

impl fmt::Display for EventPageOnAnotherCard {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "this process's KFD event page lives on {} and could not be mapped into {} ({}); a \
             queue there would name a mailbox that card cannot address, so it is refused",
            self.event_page_card, self.queue_card, self.cause
        )
    }
}

impl std::error::Error for EventPageOnAnotherCard {}

impl From<EventPageOnAnotherCard> for io::Error {
    fn from(refusal: EventPageOnAnotherCard) -> Self {
        Self::new(io::ErrorKind::Unsupported, refusal)
    }
}

/// The cards other than the page's own that a queue was admitted on, and the ones refused.
#[derive(Debug, Default)]
struct PeerCards {
    mapped: Vec<Arc<AllocationRetention>>,
    refused: Vec<(Arc<AllocationRetention>, String)>,
}

/// The outcome of one `MAP_MEMORY_TO_GPU` of the page into a peer card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PeerMapReply {
    /// The call returned and named the one device.
    Mapped,
    /// The call returned and mapped nothing, or entered and failed: the kernel state of the
    /// mapping is not known, so the card stays refused.
    Failed { errno: i32, mapped: u32 },
}

/// The process's cell and the mutex that serialises its one open.
type EventsCell = OnceLock<Result<ProcessEvents, (io::ErrorKind, String)>>;

/// **The one pair of process cells.** A function, so a test can prove from many threads that every
/// thread sees the same pair rather than a per-thread one.
fn process_cells() -> (&'static EventsCell, &'static Mutex<()>) {
    static EVENTS: EventsCell = OnceLock::new();
    static OPENING: Mutex<()> = Mutex::new(());
    (&EVENTS, &OPENING)
}

/// What a cached refusal says, and the kind it keeps.
fn answer<T>(done: &Result<T, (io::ErrorKind, String)>) -> io::Result<&T> {
    done.as_ref().map_err(|(kind, cause)| {
        io::Error::new(
            *kind,
            format!("this process's KFD event set did not open: {cause}"),
        )
    })
}

/// The refusal cached when an open unwound after the page was named.
const UNWOUND_AFTER_ATTACH: &str =
    "a panic unwound through the event set's open after its page was named";

/// Caches a refusal when `open` unwinds after its page was named.
struct UnwindAfterAttach<'a, T> {
    cell: &'a OnceLock<Result<T, (io::ErrorKind, String)>>,
    attached: &'a Cell<bool>,
    armed: bool,
}

impl<T> Drop for UnwindAfterAttach<'_, T> {
    fn drop(&mut self) {
        // Only while armed, which means `open` unwound rather than returned. If the page was named,
        // the kernel may hold it, so a retry would log "Event page is already set" and keep another
        // page: the refusal is cached for the process instead.
        if self.armed && self.attached.get() {
            let _ = self
                .cell
                .set(Err((io::ErrorKind::Other, UNWOUND_AFTER_ATTACH.to_owned())));
        }
    }
}

/// **The fallible-once cell**, as `ProcessKfd::shared` is, with an unwind guard.
///
/// A failure *before* the page was named took nothing, so nothing is cached and the next queue
/// retries. A failure or a panic *after* it was named is cached for the life of the process, so at
/// most one page is ever kernel-owned.
fn open_once<'c, T>(
    cell: &'c OnceLock<Result<T, (io::ErrorKind, String)>>,
    opening: &Mutex<()>,
    open: impl FnOnce(&Cell<bool>) -> io::Result<T>,
) -> io::Result<&'c T> {
    if let Some(done) = cell.get() {
        return answer(done);
    }
    let _serialised = opening.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(done) = cell.get() {
        return answer(done);
    }
    let attached = Cell::new(false);
    let mut guard = UnwindAfterAttach {
        cell,
        attached: &attached,
        armed: true,
    };
    let result = open(&attached);
    guard.armed = false;
    match result {
        Ok(value) => {
            let _ = cell.set(Ok(value));
            answer(cell.get().expect("the set this thread opened"))
        }
        Err(error) if attached.get() => {
            let _ = cell.set(Err((error.kind(), error.to_string())));
            answer(cell.get().expect("the refusal this thread recorded"))
        }
        Err(error) => Err(error),
    }
}

/// **Allocates the event page, zeroes it, and hands it to the kernel.**
///
/// The page is marked kernel-owned **before** the call that names it is entered, not after: once
/// `CREATE_EVENT` is entered the kernel may hold the page whatever the call returns, so the record
/// is kept rather than parked for retirement (ADR-0032). A failed zero parks it unmarked, because
/// nothing named it. The `zero` seam exists so a CPU test can reach both paths on a buffer it
/// cannot write through.
fn attach_page(
    allocated: io::Result<MemoryBuffer>,
    zero: impl FnOnce(&mut MemoryBuffer) -> io::Result<()>,
) -> io::Result<PageAddress> {
    let mut page = allocated?;
    zero(&mut page)?;
    let address = PageAddress {
        handle: page.handle(),
        va: page.va(),
    };
    page.mark_kernel_owned();
    drop(page);
    Ok(address)
}

impl ProcessEvents {
    /// The process's event set, opened once through `context`.
    ///
    /// Not opened in `ProcessKfd::open`: the page must be one card's buffer (the kernel resolves
    /// its handle through that card's `kfd_process_device`, and ADR-0032 charges it to that card's
    /// ledger and retention owner), and opening it there would charge 32 KiB and three events to
    /// every process that opens KFD without creating a queue.
    pub(crate) fn shared(context: &NativeContext) -> io::Result<&'static Self> {
        let (events, opening) = process_cells();
        open_once(events, opening, |attached| {
            Self::open(
                EventCard {
                    retention: Arc::clone(context.retention()),
                    pci_address: context.profile().bdf.clone(),
                },
                &mut KfdEventCalls::new(context.kfd()),
                || {
                    attach_page(
                        MemoryBuffer::allocate(context, EVENT_PAGE_BYTES, MemoryKind::HostData),
                        MemoryBuffer::zero,
                    )
                },
                attached,
            )
        })
    }

    /// The page, then the three events, in the order and with the auto-reset the thread-local set
    /// used. `attached` is set before the one call that names the page is entered.
    fn open(
        card: EventCard,
        calls: &mut impl EventCalls,
        page: impl FnOnce() -> io::Result<PageAddress>,
        attached: &Cell<bool>,
    ) -> io::Result<Self> {
        let address = page()?;
        attached.set(true);
        let first = calls.create(uapi::KFD_EVENT_SIGNAL, Some(address.handle))?;
        // Destroying an event here is safe and is this ioctl's only call site: no queue exists yet,
        // so no packet can name one of them.
        let memory = match calls.create(uapi::KFD_EVENT_MEMORY, None) {
            Ok(memory) => memory,
            Err(error) => {
                calls.destroy(first);
                return Err(error);
            }
        };
        let hardware = match calls.create(uapi::KFD_EVENT_HW_EXCEPTION, None) {
            Ok(hardware) => hardware,
            Err(error) => {
                calls.destroy(memory);
                calls.destroy(first);
                return Err(error);
            }
        };
        Ok(Self {
            card,
            page_va: address.va,
            page_handle: address.handle,
            peers: Mutex::new(PeerCards::default()),
            memory,
            hardware,
            wakes: Mutex::new(WakePool {
                idle: vec![first],
                created: 1,
                ..WakePool::default()
            }),
            faults: Mutex::new(FaultLatch::default()),
        })
    }

    /// **Admits a queue's card, mapping the page into it the first time** (ADR-0033 amendment
    /// 2026-10-14), before any allocation or event call on that card.
    ///
    /// The comparison is the identity of the cached per-card retention owner, of which there is one
    /// per card for the life of the process — not a `gpu_id`, not the PCI string and not any other
    /// number (ADR-0030). The page's own card needs no call. Another card is mapped once, under the
    /// peer lock so two threads never map one card twice; a map that failed leaves that card
    /// refused for good, with the cause it first failed with.
    pub(crate) fn admit(
        &self,
        card: &Arc<AllocationRetention>,
        pci_address: &str,
        map: impl FnOnce(u64) -> PeerMapReply,
    ) -> Result<(), EventPageOnAnotherCard> {
        if Arc::ptr_eq(card, &self.card.retention) {
            return Ok(());
        }
        let mut peers = self.peers.lock().unwrap_or_else(PoisonError::into_inner);
        if peers.mapped.iter().any(|mapped| Arc::ptr_eq(mapped, card)) {
            return Ok(());
        }
        let refusal = |cause: String| EventPageOnAnotherCard {
            event_page_card: self.card.pci_address.clone(),
            queue_card: pci_address.to_owned(),
            cause,
        };
        if let Some((_, cause)) = peers
            .refused
            .iter()
            .find(|(refused, _)| Arc::ptr_eq(refused, card))
        {
            return Err(refusal(cause.clone()));
        }
        match map(self.page_handle) {
            PeerMapReply::Mapped => {
                peers.mapped.push(Arc::clone(card));
                Ok(())
            }
            PeerMapReply::Failed { errno, mapped } => {
                let cause = format!("MAP_MEMORY_TO_GPU errno={errno} n_success={mapped}");
                peers.refused.push((Arc::clone(card), cause.clone()));
                Err(refusal(cause))
            }
        }
    }

    /// The one production map of the page into `context`'s card.
    pub(crate) fn map_into(context: &NativeContext, handle: u64) -> PeerMapReply {
        let device = [context.gpu_id()];
        let mut map = uapi::KfdIoctlMapMemoryArgs {
            handle,
            device_ids_array_ptr: device.as_ptr() as u64,
            n_devices: 1,
            n_success: 0,
        };
        match uapi::ioctl_entered(context.kfd(), uapi::MAP_MEMORY_TO_GPU, &mut map) {
            Entered::Returned if map.n_success == 1 => PeerMapReply::Mapped,
            Entered::Returned => PeerMapReply::Failed {
                errno: 0,
                mapped: map.n_success,
            },
            Entered::Failed { errno } => PeerMapReply::Failed {
                errno,
                mapped: map.n_success,
            },
        }
    }

    fn wakes(&self) -> MutexGuard<'_, WakePool> {
        self.wakes.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lease(&self, ids: EventIds) -> WakeLease<'_> {
        WakeLease {
            events: self,
            ids,
            moved: false,
        }
    }

    fn keep_after_failed_clear(&self, ids: EventIds, cause: String) {
        let mut wakes = self.wakes();
        wakes.kept.push(ids);
        wakes.clear_failures += 1;
        wakes.last_clear_failure = Some(cause);
    }

    /// **One wake event for the queue being created**: a pooled one whose stale latch is cleared
    /// first, or a fresh one that names no page.
    ///
    /// Only a reused event is cleared: a freshly created one has never been named. The clear runs
    /// outside the pool lock and before any packet can name the event, because the lease is taken
    /// before the queue is registered and a completion signal can only be created through a
    /// constructed queue. It is best effort — a zero `DESTROY_QUEUE` does not flush interrupt work
    /// already queued for the previous owner's last completion, so a late set can land after the
    /// clear and cost the new owner one early wait slice. Correctness rests on the signal word and
    /// the read pointer, never on the clear.
    pub(super) fn take_wake(&self, calls: &mut impl EventCalls) -> io::Result<WakeLease<'_>> {
        let reused = self.wakes().idle.pop();
        if let Some(ids) = reused {
            match calls.wait(ids, 0, false) {
                Ok(WaitReply::Complete { .. }) => {
                    self.wakes().stale_cleared += 1;
                    return Ok(self.lease(ids));
                }
                Ok(WaitReply::TimedOut) => return Ok(self.lease(ids)),
                // The event's state is unknown, so it is never handed out again. A fresh event is
                // created instead, and a diagnostic clear does not fail queue creation.
                Ok(WaitReply::Other(result)) => {
                    self.keep_after_failed_clear(ids, format!("wait_result={result}"));
                }
                Err(error) => self.keep_after_failed_clear(ids, error.to_string()),
            }
        }
        let ids = calls.create(uapi::KFD_EVENT_SIGNAL, None)?;
        self.wakes().created += 1;
        Ok(self.lease(ids))
    }

    /// One `WAIT_EVENTS` on one wake event, with the thread-local set's replies and error text.
    pub(super) fn wait_wake(
        &self,
        wake: EventIds,
        calls: &mut impl EventCalls,
        timeout_ms: u32,
    ) -> io::Result<bool> {
        match calls.wait(wake, timeout_ms, false)? {
            WaitReply::Complete { .. } => Ok(true),
            WaitReply::TimedOut => Ok(false),
            WaitReply::Other(_) => Err(io::Error::other("KFD WAIT_EVENTS returned an error")),
        }
    }

    /// The latch count now: what a commit reads before its record, so every fault consumed from
    /// there on is reported to that commit's wait.
    pub(super) fn fault_mark(&self) -> u64 {
        self.faults
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .consumed
    }

    /// **Which standing fault this waiter has not been told about.**
    ///
    /// Faults are process-wide: the kernel sets every memory event of the process with a
    /// last-writer-wins payload, so attribution per queue is unsound and there is no per-card
    /// filter that could not lose a fault. The probe and its record are one critical section, so a
    /// fault consumed by any queue's probe is reported to every waiter whose `seen` predates it. A
    /// report covering `c` covers every consumed fault in `(seen, c]` and carries the text of the
    /// latest, which is what the kernel's own payload holds.
    pub(super) fn standing_fault(
        &self,
        calls: &mut impl EventCalls,
        seen: u64,
    ) -> Option<StandingFault> {
        let mut latch = self.faults.lock().unwrap_or_else(PoisonError::into_inner);
        match probe(calls, self.memory, self.hardware) {
            Ok(Some(message)) => {
                latch.consumed += 1;
                latch.last = Some(message);
            }
            Ok(None) => {}
            // Nothing was consumed for this report, so it covers only what this waiter had seen.
            Err(_) => {
                return Some(StandingFault {
                    text: "the fault events could not be read".to_string(),
                    covered: seen,
                });
            }
        }
        if latch.consumed <= seen {
            return None;
        }
        latch.last.clone().map(|text| StandingFault {
            text,
            covered: latch.consumed,
        })
    }

    pub(super) const fn page_va(&self) -> u64 {
        self.page_va
    }
}

/// Which of the two fault events is standing, asked with no timeout, and where it happened.
///
/// A memory fault carries the failing virtual address in the third word of its payload and the
/// failure bits in the first two, so a stop can say *which address* rather than only that something
/// went wrong. A stop that is a fault and a stop that is a lost wake-up need different repairs.
fn probe(
    calls: &mut impl EventCalls,
    memory: EventIds,
    hardware: EventIds,
) -> io::Result<Option<String>> {
    for (event, name) in [(memory, "memory fault"), (hardware, "hardware exception")] {
        if let WaitReply::Complete { payload } = calls.wait(event, 0, true)? {
            // The payload of a memory exception is four failure words — not present, read only,
            // no execute, imprecise — and then the virtual address and the node.
            let flag = |word: u64, high: bool| -> &'static str {
                if (if high { word >> 32 } else { word & 0xffff_ffff }) != 0 {
                    "yes"
                } else {
                    "no"
                }
            };
            return Ok(Some(format!(
                "{name} at {:#018x}, not-present={} read-only={} no-execute={} imprecise={}{}",
                payload[2],
                flag(payload[0], false),
                flag(payload[0], true),
                flag(payload[1], false),
                flag(payload[1], true),
                reserved_top_note(payload[2]),
            )));
        }
    }
    Ok(None)
}

/// **The top of a forty-eight-bit address space the kernel driver keeps for itself**: the
/// context-save area and the sequence area, two mebibytes each, and below them the sixty-four
/// kibibytes of the trap area whose first byte is the trap handler (`AMDGPU_VA_RESERVED_TOP`).
const DRIVER_RESERVED_TOP: u64 = (2 << 20) + (2 << 20) + (1 << 16);
const FORTY_EIGHT_BITS: u64 = 1 << 48;

/// **What a fault inside the driver's reserved top says, and what it does not.**
///
/// `0x0000ffffffbf0000` is the trap handler's base on this card: `2^48` less the two two-mebibyte
/// areas and the sixty-four-kibibyte trap area. The kernel log attributes every fault at it to the
/// instruction cache (`SQC (inst)`), so it is a wave that **entered the trap handler and could not
/// fetch it** — a memory violation somewhere else, or a context save — and not an address any
/// program of this tree computed. Four notes in `evidence/` read it as a wild pointer of the
/// dispatch the read pointer sat on, and the dispatches named were ordinary ones with exact
/// arguments. The note says so, so the next stop is not read as that dispatch's arithmetic.
fn reserved_top_note(va: u64) -> &'static str {
    if (FORTY_EIGHT_BITS - DRIVER_RESERVED_TOP..FORTY_EIGHT_BITS).contains(&va) {
        " (inside the kernel driver's reserved top of the address space, whose lowest page is the \
         trap handler: a wave trapped — on a memory violation elsewhere or on a context save — \
         and could not fetch the handler, so this address is not the access that trapped and \
         the dispatch named with it is where the queue stopped, not proof of what faulted)"
    } else {
        ""
    }
}

impl<'a> WakeLease<'a> {
    /// The queue is constructed: from here a completion signal can name this event.
    pub(super) fn live(mut self) -> LiveWake<'a> {
        self.moved = true;
        LiveWake {
            events: self.events,
            ids: self.ids,
            settled: false,
        }
    }
}

impl Drop for WakeLease<'_> {
    fn drop(&mut self) {
        if !self.moved {
            self.events.wakes().idle.push(self.ids);
        }
    }
}

impl LiveWake<'_> {
    pub(super) const fn ids(&self) -> EventIds {
        self.ids
    }

    /// `Returned` → `idle`; `Failed { .. }` → `kept`, because a queue whose destroy failed may
    /// still complete work whose packet names this event.
    pub(super) fn settle(mut self, destroy: Entered) {
        self.settled = true;
        let mut wakes = self.events.wakes();
        match destroy {
            Entered::Returned => wakes.idle.push(self.ids),
            Entered::Failed { .. } => wakes.kept.push(self.ids),
        }
    }
}

impl Drop for LiveWake<'_> {
    fn drop(&mut self) {
        if !self.settled {
            self.events.wakes().kept.push(self.ids);
        }
    }
}

/// The two words a completion signal holds for its wake event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CompletionWords {
    pub(super) mailbox: u64,
    pub(super) trigger: u32,
}

/// The mailbox slot and trigger the firmware writes for `wake`. Pure.
pub(super) fn completion_words(page_va: u64, wake: EventIds) -> CompletionWords {
    CompletionWords {
        mailbox: page_va + u64::from(wake.slot) * EVENT_SLOT_BYTES,
        trigger: wake.trigger,
    }
}

/// **`Ok` iff the signal was created for the wake event this queue holds now.**
///
/// The binding is by value, not by queue identity: a signal is accepted by whichever queue holds
/// the event it names, which while its creating queue lives is that queue alone. After a successful
/// destroy the event returns to the pool, and the next holder accepts the old signal too — harmless
/// for routing, since the signal names that holder's own mailbox and its one waiting thread.
pub(super) fn require_own_signal(signal: EventIds, queue: Option<EventIds>) -> io::Result<()> {
    if queue == Some(signal) {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        "the completion signal names another queue's wake event",
    ))
}

/// The watch after a commit is entered: the oldest unwaited commit's mark is kept, and `through`
/// rises to the newest index. Pure.
pub(super) fn watch_commit(
    pending: Option<FaultWatch>,
    mark: u64,
    submitted_index: u64,
) -> FaultWatch {
    match pending {
        None => FaultWatch {
            mark,
            through: submitted_index,
        },
        Some(older) => FaultWatch {
            mark: older.mark,
            through: older.through.max(submitted_index),
        },
    }
}

/// What a wait reports against: the standing watch's mark, or the latch count now. Pure.
pub(super) fn wait_mark(pending: Option<FaultWatch>, mark_now: u64) -> u64 {
    pending.map_or(mark_now, |watch| watch.mark)
}

/// **The watch after a wait.**
///
/// Only a successful wait whose index covers every entered commit the watch holds clears it. A
/// failed wait keeps `through` and moves its mark past what the report that ended it covered, so no
/// fault is reported twice to one queue and none consumed after the mark read is missed.
pub(super) fn after_wait(
    pending: Option<FaultWatch>,
    submitted_index: u64,
    outcome: WaitOutcome,
) -> Option<FaultWatch> {
    match (pending, outcome) {
        (None, _) => None,
        (Some(watch), WaitOutcome::Completed) if watch.through <= submitted_index => None,
        (Some(watch), WaitOutcome::Completed) => Some(watch),
        (Some(watch), WaitOutcome::Failed { reported: None }) => Some(watch),
        (
            Some(watch),
            WaitOutcome::Failed {
                reported: Some(covered),
            },
        ) => Some(FaultWatch {
            mark: watch.mark.max(covered),
            through: watch.through,
        }),
    }
}

/// What the pool holds, for the witnesses and the card checks. `kept` is visible nowhere else.
#[cfg(test)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct PoolView {
    pub(super) idle: Vec<EventIds>,
    pub(super) kept: Vec<EventIds>,
    pub(super) created: u64,
    pub(super) stale_cleared: u64,
    pub(super) clear_failures: u64,
    pub(super) last_clear_failure: Option<String>,
}

#[cfg(test)]
impl ProcessEvents {
    pub(super) fn pool_view(&self) -> PoolView {
        let wakes = self.wakes();
        PoolView {
            idle: wakes.idle.clone(),
            kept: wakes.kept.clone(),
            created: wakes.created,
            stale_cleared: wakes.stale_cleared,
            clear_failures: wakes.clear_failures,
            last_clear_failure: wakes.last_clear_failure.clone(),
        }
    }

    /// The process's set if it is already open, for a card check that must assert deltas.
    pub(super) fn opened() -> Option<&'static Self> {
        process_cells().0.get().and_then(|done| done.as_ref().ok())
    }
}

/// **Whether this process has consumed a memory fault or hardware exception** (TF-P02-121).
///
/// The kernel does not say which card a fault came from, and the latch reports a consumed fault
/// only to the waits whose commit predates it: a card whose faulting dispatch had already answered
/// its wait would otherwise go on serving after another card's step took the report. The host may
/// fence one card alone for a step's `DEVICE_LOST`, so once any fault is consumed every step of
/// every card is refused as the device's (`executor::step_unlocked`), and the host fences each card
/// in turn, the last one fencing everything: a fault ends the process's cards as it did before.
pub(crate) fn process_fault_seen() -> bool {
    process_cells()
        .0
        .get()
        .and_then(|done| done.as_ref().ok())
        .is_some_and(|events| events.fault_mark() > 0)
}

#[cfg_attr(
    not(target_os = "linux"),
    allow(dead_code, unused_imports, unused_variables, unused_mut)
)]
#[cfg(test)]
mod tests {
    //! **The CPU witness matrix of ADR-0033 this file owns.**
    //!
    //! The three event ioctls are scripted, the event page is a `PageAddress` or a scripted
    //! retention buffer, and nothing here opens `/dev/kfd`, `/dev/dri` or a `NativeContext`.

    use super::*;
    use crate::memory::PAGE_BYTES;
    use crate::memory::retention::DrainOutcome;
    use crate::memory::retention::tests::{
        EINVAL, EIO, ScriptedNativeCalls, buffer, live_queue, owner,
    };
    use crate::queue::{retire_queue, wait_watched};
    use std::collections::{BTreeSet, VecDeque};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    const FIRST_CARD: &str = "0000:03:00.0";
    const OTHER_CARD: &str = "0000:07:00.0";
    const PAGE_HANDLE: u64 = 0x77;
    const PAGE_VA: u64 = 0x7f00_0000_0000;
    /// A memory-exception payload: not present, read only, no execute, at `0xdeadb000`.
    const FAULT_PAYLOAD: [u64; 4] = [0x1_0000_0001, 0x1, 0xdead_b000, 0];
    const MEMORY_TEXT: &str = "memory fault at 0x00000000deadb000, not-present=yes read-only=yes \
                               no-execute=yes imprecise=no";
    const HARDWARE_TEXT: &str = "hardware exception at 0x00000000deadb000, not-present=yes \
                                 read-only=yes no-execute=yes imprecise=no";

    /// **The trap handler's base is named as the driver's, and nothing else is.** The address is
    /// the one the kernel log of 2026-09-21 attributes to `SQC (inst)` on `0000:07:00.0`.
    #[test]
    fn a_fault_at_the_trap_handler_base_is_named_as_the_drivers() {
        let note = super::reserved_top_note(0x0000_ffff_ffbf_0000);
        assert!(note.contains("trap handler") && note.contains("not the access that trapped"));
        assert!(!super::reserved_top_note(0x0000_ffff_ffff_f000).is_empty());
        for ordinary in [
            0xdead_b000,
            0x7fa5_0860_0000,
            0x0000_ffff_ffbe_f000,
            1 << 48,
        ] {
            assert_eq!(super::reserved_top_note(ordinary), "", "{ordinary:#x}");
        }
    }

    /// Distinct id, slot and trigger, so nothing can pass by assuming two of them are equal.
    const fn ids(n: u32) -> EventIds {
        EventIds {
            id: n,
            slot: n + 1_000,
            trigger: n + 2_000,
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Call {
        Create {
            kind: u32,
            page: Option<u64>,
        },
        Destroy(EventIds),
        Wait {
            event: EventIds,
            timeout_ms: u32,
            wait_for_all: bool,
        },
    }

    /// The scripted seam: an ordered log, queued replies, fresh ids when none are queued, and an
    /// optional hook run inside every call.
    #[derive(Default)]
    struct Scripted<'h> {
        log: Vec<Call>,
        creates: VecDeque<io::Result<EventIds>>,
        waits: VecDeque<io::Result<WaitReply>>,
        next: u32,
        hook: Option<Box<dyn FnMut(Call) + 'h>>,
    }

    impl<'h> Scripted<'h> {
        fn from_id(next: u32) -> Self {
            Self {
                next,
                ..Self::default()
            }
        }

        fn creating(replies: impl IntoIterator<Item = io::Result<EventIds>>) -> Self {
            Self {
                creates: replies.into_iter().collect(),
                ..Self::default()
            }
        }

        fn waiting(replies: impl IntoIterator<Item = io::Result<WaitReply>>) -> Self {
            Self {
                waits: replies.into_iter().collect(),
                ..Self::default()
            }
        }

        fn with_hook(hook: impl FnMut(Call) + 'h) -> Self {
            Self {
                hook: Some(Box::new(hook)),
                ..Self::default()
            }
        }

        fn record(&mut self, call: Call) {
            self.log.push(call);
            if let Some(hook) = self.hook.as_mut() {
                hook(call);
            }
        }

        fn waits_logged(&self) -> Vec<Call> {
            self.log
                .iter()
                .filter(|call| matches!(call, Call::Wait { .. }))
                .copied()
                .collect()
        }
    }

    impl EventCalls for Scripted<'_> {
        fn create(&mut self, kind: u32, page: Option<u64>) -> io::Result<EventIds> {
            self.record(Call::Create { kind, page });
            match self.creates.pop_front() {
                Some(reply) => reply,
                None => {
                    self.next += 1;
                    Ok(ids(self.next))
                }
            }
        }

        fn destroy(&mut self, event: EventIds) {
            self.record(Call::Destroy(event));
        }

        fn wait(
            &mut self,
            event: EventIds,
            timeout_ms: u32,
            wait_for_all: bool,
        ) -> io::Result<WaitReply> {
            self.record(Call::Wait {
                event,
                timeout_ms,
                wait_for_all,
            });
            self.waits.pop_front().unwrap_or(Ok(WaitReply::TimedOut))
        }
    }

    fn card(owner: &Arc<AllocationRetention>, pci_address: &str) -> EventCard {
        EventCard {
            retention: Arc::clone(owner),
            pci_address: pci_address.to_owned(),
        }
    }

    /// A process event set opened over a scripted page and scripted event calls.
    fn opened(calls: &mut Scripted<'_>) -> ProcessEvents {
        let owner = owner();
        let native = ScriptedNativeCalls::default();
        ProcessEvents::open(
            card(&owner, FIRST_CARD),
            calls,
            || {
                attach_page(
                    Ok(buffer(
                        &owner,
                        &native,
                        EVENT_PAGE_BYTES,
                        MemoryKind::HostData,
                    )),
                    |_| Ok(()),
                )
            },
            &Cell::new(false),
        )
        .expect("a scripted event set opens")
    }

    /// What the page closure of one open attempt does.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Page {
        Attaches,
        Refuses,
        Panics,
    }

    /// One `open_once` over a local cell, counting the page closure's entries.
    fn open_attempt<'c>(
        cell: &'c EventsCell,
        opening: &Mutex<()>,
        calls: &mut Scripted<'_>,
        attempts: &Cell<u32>,
        page: Page,
    ) -> io::Result<&'c ProcessEvents> {
        let owner = owner();
        open_once(cell, opening, |attached| {
            ProcessEvents::open(
                card(&owner, FIRST_CARD),
                calls,
                || {
                    attempts.set(attempts.get() + 1);
                    match page {
                        Page::Attaches => Ok(PageAddress {
                            handle: PAGE_HANDLE,
                            va: PAGE_VA,
                        }),
                        Page::Refuses => Err(io::Error::other("page allocation refused")),
                        Page::Panics => panic!("the page closure panics before the page is named"),
                    }
                },
                attached,
            )
        })
    }

    /// **EV1: the set opens once per process, under racing threads.**
    ///
    /// **Mutation.** Per-thread cells; no `OPENING`, or no second read of the cell: this fails.
    #[test]
    fn ev1_the_event_set_opens_once_per_process_under_racing_threads() {
        const THREADS: usize = 16;

        // (a) One open, whatever the race.
        let cell: OnceLock<Result<u64, (io::ErrorKind, String)>> = OnceLock::new();
        let opening = Mutex::new(());
        let entrants = AtomicUsize::new(0);
        let barrier = Barrier::new(THREADS);
        let opened: Vec<usize> = thread::scope(|scope| {
            let handles: Vec<_> = (0..THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        let value = open_once(&cell, &opening, |_| {
                            entrants.fetch_add(1, Ordering::SeqCst);
                            thread::sleep(Duration::from_millis(100));
                            Ok(7_u64)
                        })
                        .expect("the value this thread opened or waited for");
                        std::ptr::from_ref(value) as usize
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a thread"))
                .collect()
        });
        assert_eq!(
            entrants.load(Ordering::SeqCst),
            1,
            "the open ran more than once"
        );
        assert!(
            opened.iter().all(|address| *address == opened[0]),
            "the threads did not all get one value: {opened:?}"
        );

        // (b) One pair of process cells for every thread, not one pair per thread.
        let barrier = Barrier::new(THREADS);
        let pairs: Vec<(usize, usize)> = thread::scope(|scope| {
            let handles: Vec<_> = (0..THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        let (events, opening) = process_cells();
                        (
                            std::ptr::from_ref(events) as usize,
                            std::ptr::from_ref(opening) as usize,
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a thread"))
                .collect()
        });
        assert!(
            pairs.iter().all(|pair| *pair == pairs[0]),
            "the process cells are per thread: {pairs:?}"
        );
    }

    /// **EV2: a failure before the page is named is retried, and after it is cached** — including
    /// a panic.
    ///
    /// **Mutation.** Cache nothing; set `attached` before the page closure; skip the cleanup
    /// destroys; drop the unwind guard; cache whatever the guard sees: this fails.
    #[test]
    #[cfg(unix)]
    fn ev2_a_failure_before_the_page_is_named_is_retried_and_after_it_is_cached() {
        // (a) The page closure refuses, then attaches.
        {
            let (cell, opening, attempts) = (EventsCell::new(), Mutex::new(()), Cell::new(0));
            let mut calls = Scripted::default();
            let refused = open_attempt(&cell, &opening, &mut calls, &attempts, Page::Refuses)
                .expect_err("the page refused");
            assert_eq!(refused.to_string(), "page allocation refused");
            assert!(
                calls.log.is_empty(),
                "a refused page made an event call: {:?}",
                calls.log
            );
            open_attempt(&cell, &opening, &mut calls, &attempts, Page::Attaches)
                .expect("the retry opens");
            assert_eq!(attempts.get(), 2, "the retry did not allocate a page");
        }

        // (b) The one call that names the page fails: cached, and no later call is made.
        {
            let (cell, opening, attempts) = (EventsCell::new(), Mutex::new(()), Cell::new(0));
            let mut calls = Scripted::creating([Err(io::Error::from_raw_os_error(EINVAL))]);
            let refused = open_attempt(&cell, &opening, &mut calls, &attempts, Page::Attaches)
                .expect_err("the named page failed");
            assert_eq!(refused.kind(), io::ErrorKind::InvalidInput);
            let cause = io::Error::from_raw_os_error(EINVAL).to_string();
            let mut later = Scripted::default();
            let cached = open_attempt(&cell, &opening, &mut later, &attempts, Page::Attaches)
                .expect_err("the cached refusal");
            assert!(
                later.log.is_empty(),
                "the retry made a call: {:?}",
                later.log
            );
            assert_eq!(attempts.get(), 1, "the retry allocated a second page");
            assert_eq!(cached.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(
                cached.to_string(),
                format!("this process's KFD event set did not open: {cause}"),
                "the cached refusal lost its cause"
            );
            assert_eq!(refused.to_string(), cached.to_string());
        }

        // (c) The memory event fails: the first event is destroyed, and the cause is cached.
        {
            let (cell, opening, attempts) = (EventsCell::new(), Mutex::new(()), Cell::new(0));
            let mut calls =
                Scripted::creating([Ok(ids(1)), Err(io::Error::from_raw_os_error(EIO))]);
            open_attempt(&cell, &opening, &mut calls, &attempts, Page::Attaches)
                .expect_err("the memory event failed");
            assert_eq!(
                calls.log,
                vec![
                    Call::Create {
                        kind: uapi::KFD_EVENT_SIGNAL,
                        page: Some(PAGE_HANDLE)
                    },
                    Call::Create {
                        kind: uapi::KFD_EVENT_MEMORY,
                        page: None
                    },
                    Call::Destroy(ids(1)),
                ]
            );
            let mut later = Scripted::default();
            open_attempt(&cell, &opening, &mut later, &attempts, Page::Attaches)
                .expect_err("the cached refusal");
            assert!(later.log.is_empty());
        }

        // (d) The hardware event fails: both earlier events are destroyed, newest first.
        {
            let (cell, opening, attempts) = (EventsCell::new(), Mutex::new(()), Cell::new(0));
            let mut calls = Scripted::creating([
                Ok(ids(1)),
                Ok(ids(2)),
                Err(io::Error::from_raw_os_error(EIO)),
            ]);
            open_attempt(&cell, &opening, &mut calls, &attempts, Page::Attaches)
                .expect_err("the hardware event failed");
            assert_eq!(
                calls.log[3..],
                [Call::Destroy(ids(2)), Call::Destroy(ids(1))]
            );
            let mut later = Scripted::default();
            open_attempt(&cell, &opening, &mut later, &attempts, Page::Attaches)
                .expect_err("the cached refusal");
            assert!(later.log.is_empty());
        }

        // (e) A panic after the page was named is cached by the unwind guard.
        {
            let (cell, opening, attempts) = (EventsCell::new(), Mutex::new(()), Cell::new(0));
            let unwound = catch_unwind(AssertUnwindSafe(|| {
                let mut calls = Scripted::with_hook(|call| {
                    assert!(
                        !matches!(call, Call::Create { page: Some(_), .. }),
                        "the scripted create panics once the page is named"
                    );
                });
                let _ = open_attempt(&cell, &opening, &mut calls, &attempts, Page::Attaches);
            }));
            assert!(unwound.is_err(), "the scripted create did not panic");
            let mut later = Scripted::default();
            let cached = open_attempt(&cell, &opening, &mut later, &attempts, Page::Attaches)
                .expect_err("the cached refusal");
            assert!(
                later.log.is_empty(),
                "the retry made a call: {:?}",
                later.log
            );
            assert_eq!(attempts.get(), 1);
            assert!(
                cached.to_string().contains(UNWOUND_AFTER_ATTACH),
                "the cached refusal does not name the panic: {cached}"
            );
        }

        // (f) A panic before the page was named is not cached.
        {
            let (cell, opening, attempts) = (EventsCell::new(), Mutex::new(()), Cell::new(0));
            let unwound = catch_unwind(AssertUnwindSafe(|| {
                let mut calls = Scripted::default();
                let _ = open_attempt(&cell, &opening, &mut calls, &attempts, Page::Panics);
            }));
            assert!(unwound.is_err(), "the page closure did not panic");
            let mut calls = Scripted::default();
            open_attempt(&cell, &opening, &mut calls, &attempts, Page::Attaches)
                .expect("the retry opens");
            assert_eq!(attempts.get(), 2, "the retry did not run the page closure");
        }
    }

    /// **EV3: the page is kernel-owned before it is named, and charged once.**
    ///
    /// **Mutation.** Mark after the create; park instead of keep; a page per call; mark before the
    /// zero: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn ev3_the_page_is_kernel_owned_before_it_is_named_and_charged_once() {
        let owner = owner();
        let native = ScriptedNativeCalls::default();
        let (cell, opening) = (EventsCell::new(), Mutex::new(()));
        let attempts = Cell::new(0_u32);
        let seen: Cell<Option<(usize, bool)>> = Cell::new(None);
        let page = || {
            attempts.set(attempts.get() + 1);
            let page = buffer(&owner, &native, EVENT_PAGE_BYTES, MemoryKind::HostData);
            attach_page(Ok(page), |_| Ok(()))
        };
        let mut calls = Scripted {
            // Six refusals, so a mutant that retries the open gets as far as a second page.
            creates: (0..6)
                .map(|_| Err(io::Error::from_raw_os_error(EINVAL)))
                .collect(),
            hook: Some(Box::new(|call| {
                if let Call::Create {
                    page: Some(handle), ..
                } = call
                {
                    let snapshot = owner.snapshot();
                    seen.set(Some((
                        snapshot.kernel_owned.len(),
                        snapshot.parked.iter().any(|unit| unit.holds(handle)),
                    )));
                }
            })),
            ..Scripted::default()
        };
        let page_card = card(&owner, FIRST_CARD);
        open_once(&cell, &opening, |attached| {
            ProcessEvents::open(page_card, &mut calls, page, attached)
        })
        .expect_err("the scripted create refuses");
        assert_eq!(
            seen.get(),
            Some((1, false)),
            "the page was not kernel-owned, and not parked, when the create named it"
        );
        let charged = owner.resident().in_host_memory();

        for _ in 0..5 {
            let owner = owner.clone();
            let native = ScriptedNativeCalls::default();
            let mut later = Scripted::default();
            open_once(&cell, &opening, |attached| {
                ProcessEvents::open(
                    card(&owner, FIRST_CARD),
                    &mut later,
                    || {
                        attempts.set(attempts.get() + 1);
                        attach_page(
                            Ok(buffer(
                                &owner,
                                &native,
                                EVENT_PAGE_BYTES,
                                MemoryKind::HostData,
                            )),
                            |_| Ok(()),
                        )
                    },
                    attached,
                )
            })
            .expect_err("the cached refusal");
            assert!(later.log.is_empty());
        }
        assert_eq!(attempts.get(), 1, "a later call allocated another page");
        assert_eq!(owner.snapshot().kernel_owned.len(), 1);
        assert_eq!(
            owner.retire_parked_with(&mut native.retirement()),
            DrainOutcome::NothingParked,
            "the kernel-owned page was parked for retirement"
        );
        assert_eq!(
            owner.resident().in_host_memory(),
            charged,
            "a drain gave the kernel-owned page back"
        );

        // A page whose zero fails is parked, because nothing named it.
        let owner = self::owner();
        let native = ScriptedNativeCalls::default();
        let page = buffer(&owner, &native, EVENT_PAGE_BYTES, MemoryKind::HostData);
        let handle = page.handle();
        attach_page(Ok(page), |_| Err(io::Error::other("the zero refused")))
            .expect_err("the zero refused");
        let snapshot = owner.snapshot();
        assert!(snapshot.kernel_owned.is_empty(), "a failed zero was kept");
        assert!(
            snapshot.parked.iter().any(|unit| unit.holds(handle)),
            "a failed zero did not park the page"
        );
    }

    /// **EV4: only the first create names the page.**
    ///
    /// **Mutation.** Pass the page handle in `take_wake`: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn ev4_only_the_first_create_names_the_page() {
        let mut calls = Scripted::default();
        let events = opened(&mut calls);
        let leases: Vec<WakeLease<'_>> = (0..5)
            .map(|_| events.take_wake(&mut calls).expect("a wake event"))
            .collect();
        assert_eq!(leases.len(), 5);
        let named: Vec<usize> = calls
            .log
            .iter()
            .enumerate()
            .filter(|(_, call)| matches!(call, Call::Create { page: Some(_), .. }))
            .map(|(at, _)| at)
            .collect();
        assert_eq!(
            named,
            vec![0],
            "the page is named more than once: {named:?}"
        );
    }

    /// **EV5: no two held leases share a wake event, across threads.**
    ///
    /// **Mutation.** Read the idle event without popping it; hand out a kept event: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn ev5_no_two_live_queues_hold_one_wake_event() {
        let mut opening_calls = Scripted::default();
        let events = opened(&mut opening_calls);
        let held: Mutex<BTreeSet<u32>> = Mutex::new(BTreeSet::new());
        let kept: Mutex<BTreeSet<u32>> = Mutex::new(BTreeSet::new());
        thread::scope(|scope| {
            for thread in 0..8_u32 {
                let (events, held, kept) = (&events, &held, &kept);
                scope.spawn(move || {
                    let mut calls = Scripted::from_id((thread + 1) * 100_000);
                    for round in 0..200_u32 {
                        let lease = events.take_wake(&mut calls).expect("a wake event");
                        let ids = lease.ids;
                        assert!(
                            !kept.lock().expect("the kept set").contains(&ids.id),
                            "a kept wake event was handed out again: {ids:?}"
                        );
                        assert!(
                            held.lock().expect("the held set").insert(ids.id),
                            "two leases hold one wake event: {ids:?}"
                        );
                        match round % 4 {
                            0 => {
                                assert!(held.lock().expect("the held set").remove(&ids.id));
                                drop(lease);
                            }
                            1 => {
                                let live = lease.live();
                                assert!(held.lock().expect("the held set").remove(&ids.id));
                                live.settle(Entered::Returned);
                            }
                            2 => {
                                let live = lease.live();
                                kept.lock().expect("the kept set").insert(ids.id);
                                assert!(held.lock().expect("the held set").remove(&ids.id));
                                live.settle(Entered::Failed { errno: EIO });
                            }
                            _ => {
                                let live = lease.live();
                                kept.lock().expect("the kept set").insert(ids.id);
                                assert!(held.lock().expect("the held set").remove(&ids.id));
                                drop(live);
                            }
                        }
                    }
                });
            }
        });
        assert!(held.lock().expect("the held set").is_empty());
        let pool = events.pool_view();
        assert_eq!(pool.kept.len(), kept.lock().expect("the kept set").len());
    }

    /// **EV6: a wake event returns to the pool only when no live queue may name it.**
    ///
    /// **Mutation.** A failed destroy to `idle`; an unsettled drop to `idle`; an unnamed lease to
    /// `kept`: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn ev6_a_wake_event_returns_to_the_pool_only_when_no_live_queue_may_name_it() {
        let mut calls = Scripted::default();
        let events = opened(&mut calls);
        let created = events.pool_view().created;

        // A lease no queue reached: idle, whatever happened to the create.
        let lease = events.take_wake(&mut calls).expect("a wake event");
        let unnamed = lease.ids;
        drop(lease);
        assert!(events.pool_view().idle.contains(&unnamed));

        // A live queue whose destroy returned zero: idle.
        let returned = events.take_wake(&mut calls).expect("a wake event");
        let returned_ids = returned.ids;
        returned.live().settle(Entered::Returned);
        assert!(events.pool_view().idle.contains(&returned_ids));

        // A live queue whose destroy failed, and one dropped without a recorded destroy: kept.
        let failed = events.take_wake(&mut calls).expect("a wake event");
        let failed_ids = failed.ids;
        failed.live().settle(Entered::Failed { errno: EIO });
        let unsettled = events.take_wake(&mut calls).expect("a wake event");
        let unsettled_ids = unsettled.ids;
        drop(unsettled.live());
        let pool = events.pool_view();
        assert_eq!(pool.kept, vec![failed_ids, unsettled_ids]);
        assert!(!pool.idle.contains(&failed_ids) && !pool.idle.contains(&unsettled_ids));

        // A kept event is never handed out again.
        let later: Vec<WakeLease<'_>> = (0..50)
            .map(|_| events.take_wake(&mut calls).expect("a wake event"))
            .collect();
        for lease in &later {
            assert!(
                lease.ids != failed_ids && lease.ids != unsettled_ids,
                "a kept wake event was handed out: {:?}",
                lease.ids
            );
        }
        let pool = events.pool_view();
        assert_eq!(
            pool.created - created,
            calls
                .log
                .iter()
                .filter(|call| matches!(
                    call,
                    Call::Create {
                        kind: uapi::KFD_EVENT_SIGNAL,
                        page: None
                    }
                ))
                .count() as u64,
            "`created` counts something other than new wake events"
        );
    }

    /// **EV6b (review S1): a queue's retirement settles its own wake event with the reply its
    /// `DESTROY_QUEUE` entered.**
    ///
    /// EV6 proves what each reply does to the pool; this proves the call site passes the reply the
    /// destroy produced rather than a constant, through `retire_queue`, which is the whole body of
    /// `Drop for NativeQueue` (EV13 pins that). A settlement that always says `Returned` hands a
    /// possibly still-live queue's event to the next queue; one that always says `Failed` never
    /// reuses an event and walks into `KFD_SIGNAL_EVENT_LIMIT`.
    ///
    /// **Mutation.** `settle(Entered::Returned)` regardless of the reply; `settle(Entered::Failed
    /// { .. })` always; settle before the destroy is recorded; drop the wake instead of settling
    /// it; destroy an id other than the queue's: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn ev6b_a_retired_queue_settles_its_wake_event_with_its_destroy_reply() {
        let mut opening_calls = Scripted::default();
        let events = opened(&mut opening_calls);
        let mut calls = Scripted::default();

        for (reply, idle_after, kept_after) in [
            (Entered::Returned, true, false),
            (Entered::Failed { errno: EIO }, false, true),
        ] {
            let owner = owner();
            let scripted = ScriptedNativeCalls::default();
            let (usage, _buffers) = live_queue(&owner, &scripted);
            let lease = events.take_wake(&mut calls).expect("a wake event");
            let ids = lease.ids;
            let mut asked = Vec::new();
            retire_queue(usage, 0x51, Some(lease.live()), |id| {
                asked.push(id);
                // The event is settled after the destroy, so the pool cannot hold it yet.
                assert!(
                    !events.pool_view().idle.contains(&ids)
                        && !events.pool_view().kept.contains(&ids),
                    "the wake event was settled before the destroy was recorded"
                );
                reply
            });
            assert_eq!(asked, vec![0x51], "the destroy did not get the queue's id");
            let pool = events.pool_view();
            assert_eq!(
                pool.idle.contains(&ids),
                idle_after,
                "{reply:?}: `idle` holds {ids:?}: {:?}",
                pool.idle
            );
            assert_eq!(
                pool.kept.contains(&ids),
                kept_after,
                "{reply:?}: `kept` holds {ids:?}: {:?}",
                pool.kept
            );
        }
    }

    /// **EV15(g) (review S2): a wait reports against the watch standing when it started, and
    /// stores exactly what `after_wait` returns.**
    ///
    /// EV15(a)–(d) prove the pure rules; this proves the wait body binds the standing watch and
    /// not `None`, gives that watch's mark to the probe, and writes back the update rather than the
    /// value it read. Run over `wait_watched`, which is the whole watch plumbing of
    /// `wait_completion_counting` (EV13 pins that), so no card and no `NativeQueue` are needed.
    ///
    /// **Mutation.** Bind `pending` to `None`; give the probe `events.fault_mark()` instead of
    /// `wait_mark(pending, …)`; store `pending` instead of the `after_wait` result; drop the
    /// report from the failed outcome; skip the store: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn ev15g_a_wait_reports_against_the_standing_watch_and_stores_its_update() {
        let mut opening_calls = Scripted::default();
        let events = opened(&mut opening_calls);
        let standing = FaultWatch {
            mark: 3,
            through: 5,
        };
        assert_ne!(
            events.fault_mark(),
            standing.mark,
            "the latch count and the watch's mark must differ for this witness to separate them"
        );
        let watched = |cell: &Cell<Option<FaultWatch>>,
                       submitted_index: u64,
                       outcome: io::Result<()>,
                       reported: Option<u64>| {
            let mut seen = None;
            let result = wait_watched(cell, &events, submitted_index, |fault_seen| {
                seen = Some(fault_seen);
                (outcome, reported)
            });
            (seen.expect("the wait ran"), result)
        };

        // (1) The probe reports against the standing watch's mark, and a successful wait that
        // covers every entered commit clears the watch.
        let cell = Cell::new(Some(standing));
        let (seen, result) = watched(&cell, 5, Ok(()), None);
        assert_eq!(seen, standing.mark, "the wait ignored the standing watch");
        assert!(result.is_ok());
        assert_eq!(cell.get(), None, "a covering wait left the watch standing");

        // (2) With nothing standing the mark is the latch count now, and nothing is stored.
        let cell = Cell::new(None);
        let (seen, _) = watched(&cell, 5, Ok(()), None);
        assert_eq!(seen, events.fault_mark());
        assert_eq!(cell.get(), None);

        // (3) A successful wait short of the watch's reach keeps it unchanged.
        let cell = Cell::new(Some(standing));
        let (_, result) = watched(&cell, 4, Ok(()), None);
        assert!(result.is_ok());
        assert_eq!(cell.get(), Some(standing));

        // (4) A failed wait that reported keeps `through` and moves the mark past the report.
        let cell = Cell::new(Some(standing));
        let (seen, result) = watched(&cell, 5, Err(io::Error::other("the wait failed")), Some(7));
        assert_eq!(seen, standing.mark);
        assert!(result.is_err(), "the wait's error was swallowed");
        assert_eq!(
            cell.get(),
            Some(FaultWatch {
                mark: 7,
                through: 5
            }),
            "the failed wait did not carry its report into the watch"
        );

        // (5) A failed wait that reported nothing keeps the watch as it was.
        let cell = Cell::new(Some(standing));
        let (_, result) = watched(&cell, 5, Err(io::Error::other("the wait failed")), None);
        assert!(result.is_err());
        assert_eq!(cell.get(), Some(standing));
    }

    /// **EV7: each signal names its own queue's mailbox and trigger.**
    ///
    /// **Mutation.** The mailbox from the id; the trigger from the slot; every signal from one
    /// event: this fails.
    #[test]
    fn ev7_each_signal_names_its_own_queue_mailbox_and_trigger() {
        let (a, b) = (ids(1), ids(2));
        assert_ne!(a.id, a.slot);
        assert_ne!(a.slot, a.trigger);
        assert_eq!(
            completion_words(PAGE_VA, a),
            CompletionWords {
                mailbox: PAGE_VA + u64::from(a.slot) * 8,
                trigger: a.trigger,
            }
        );
        let other = completion_words(PAGE_VA, b);
        assert_ne!(completion_words(PAGE_VA, a).mailbox, other.mailbox);
        assert_ne!(completion_words(PAGE_VA, a).trigger, other.trigger);
    }

    /// **EV8: one waiter reads faults exactly as the thread-local set did.**
    ///
    /// **Mutation.** Report a fault the waiter has already seen; probe the hardware event first;
    /// go on to the hardware event after a memory hit: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn ev8_a_single_waiter_reads_faults_exactly_as_before() {
        let mut opening_calls = Scripted::default();
        let events = opened(&mut opening_calls);
        let (memory, hardware) = (events.memory, events.hardware);
        let both = |wait_for_all: bool| {
            vec![
                Call::Wait {
                    event: memory,
                    timeout_ms: 0,
                    wait_for_all,
                },
                Call::Wait {
                    event: hardware,
                    timeout_ms: 0,
                    wait_for_all,
                },
            ]
        };
        let complete = || {
            Ok(WaitReply::Complete {
                payload: FAULT_PAYLOAD,
            })
        };

        // Nothing standing.
        let mut calls = Scripted::default();
        assert_eq!(events.standing_fault(&mut calls, 0), None);
        assert_eq!(calls.waits_logged(), both(true));

        // A memory fault, consumed once.
        let mut calls = Scripted::waiting([complete()]);
        assert_eq!(
            events.standing_fault(&mut calls, 0),
            Some(StandingFault {
                text: MEMORY_TEXT.to_owned(),
                covered: 1,
            })
        );
        assert_eq!(calls.waits_logged(), both(true)[..1].to_vec());

        // A hardware exception, read only after the memory event.
        let mut calls = Scripted::waiting([Ok(WaitReply::TimedOut), complete()]);
        assert_eq!(
            events.standing_fault(&mut calls, 1),
            Some(StandingFault {
                text: HARDWARE_TEXT.to_owned(),
                covered: 2,
            })
        );
        assert_eq!(calls.waits_logged(), both(true));

        // An ioctl error: nothing was consumed, so the report covers only what this waiter saw.
        let mut calls = Scripted::waiting([Err(io::Error::from_raw_os_error(EIO))]);
        assert_eq!(
            events.standing_fault(&mut calls, 2),
            Some(StandingFault {
                text: "the fault events could not be read".to_owned(),
                covered: 2,
            })
        );

        // A `wait_result` that is neither complete nor a timeout is not a fault.
        let mut calls = Scripted::waiting([Ok(WaitReply::Other(2))]);
        assert_eq!(events.standing_fault(&mut calls, 2), None);
        assert_eq!(calls.waits_logged(), both(true));

        // And the same waiter is not told twice.
        let mut calls = Scripted::default();
        assert_eq!(events.standing_fault(&mut calls, 2), None);
    }

    /// **EV9: a consumed fault ends every wait whose mark predates it.**
    ///
    /// **Mutation.** Report only to the probe that consumed it; consume the latch's text: this
    /// fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn ev9_a_fault_ends_every_wait_that_began_before_it_was_consumed() {
        let mut opening_calls = Scripted::default();
        let events = opened(&mut opening_calls);
        let mut first = Scripted::waiting([Ok(WaitReply::Complete {
            payload: FAULT_PAYLOAD,
        })]);
        assert_eq!(
            events.standing_fault(&mut first, 0),
            Some(StandingFault {
                text: MEMORY_TEXT.to_owned(),
                covered: 1,
            })
        );
        let mut second = Scripted::default();
        assert_eq!(
            events.standing_fault(&mut second, 0),
            Some(StandingFault {
                text: MEMORY_TEXT.to_owned(),
                covered: 1,
            }),
            "a waiter whose mark predates the fault was not told"
        );
        let mut third = Scripted::default();
        assert_eq!(events.standing_fault(&mut third, 1), None);
    }

    /// **EV10: the probe and its record are one critical section.**
    ///
    /// **Mutation.** Release the latch between the probe and the record: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn ev10_fault_probes_are_serialised_with_their_record() {
        let mut opening_calls = Scripted::default();
        let events = opened(&mut opening_calls);
        let started = Barrier::new(2);
        thread::scope(|scope| {
            scope.spawn(|| {
                let mut calls = Scripted {
                    waits: [Ok(WaitReply::Complete {
                        payload: FAULT_PAYLOAD,
                    })]
                    .into(),
                    hook: Some(Box::new(|call| {
                        if matches!(call, Call::Wait { .. }) {
                            thread::sleep(Duration::from_millis(50));
                        }
                    })),
                    ..Scripted::default()
                };
                started.wait();
                assert_eq!(
                    events
                        .standing_fault(&mut calls, 0)
                        .map(|fault| fault.covered),
                    Some(1)
                );
            });
            started.wait();
            thread::sleep(Duration::from_millis(10));
            let mut calls = Scripted::default();
            let report = events
                .standing_fault(&mut calls, 0)
                .expect("the second waiter's report");
            assert_eq!(
                report.covered, 1,
                "the probe and its record are not one critical section"
            );
        });
    }

    /// **EV11: another card gets the page mapped once, by owner identity; a failed map stays
    /// refused** (ADR-0033 amendment 2026-10-14).
    ///
    /// **Mutation.** Compare the `gpu_id`; skip the map; map on every admission; retry a failed
    /// map; flatten the refusal into a message: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn ev11_another_card_maps_the_page_once_and_a_failed_map_stays_refused() {
        let (page_card, other_card) = (owner(), owner());
        let mut calls = Scripted::default();
        let native = ScriptedNativeCalls::default();
        let events = ProcessEvents::open(
            card(&page_card, FIRST_CARD),
            &mut calls,
            || {
                attach_page(
                    Ok(buffer(
                        &page_card,
                        &native,
                        EVENT_PAGE_BYTES,
                        MemoryKind::HostData,
                    )),
                    |_| Ok(()),
                )
            },
            &Cell::new(false),
        )
        .expect("a scripted event set opens");
        calls.log.clear();

        // The owner decides, whatever the address printed beside it: the page's own card needs no
        // map call.
        let unexpected = |_: u64| -> PeerMapReply { panic!("the page's own card was mapped") };
        assert_eq!(events.admit(&page_card, FIRST_CARD, unexpected), Ok(()));
        assert_eq!(events.admit(&page_card, OTHER_CARD, unexpected), Ok(()));
        // Another card is mapped once, with the page's own handle, and then admitted with no call.
        let page_handle = events.page_handle;
        let mut seen = Vec::new();
        assert_eq!(
            events.admit(&other_card, OTHER_CARD, |handle| {
                seen.push(handle);
                PeerMapReply::Mapped
            }),
            Ok(())
        );
        assert_eq!(seen, vec![page_handle]);
        assert_eq!(events.admit(&other_card, OTHER_CARD, unexpected), Ok(()));
        // A card whose map failed is refused, typed, and stays refused without a second call.
        let third_card = owner();
        let refusal = events
            .admit(&third_card, OTHER_CARD, |_| PeerMapReply::Failed {
                errno: 22,
                mapped: 0,
            })
            .expect_err("a failed map refuses the card");
        assert_eq!(
            refusal,
            EventPageOnAnotherCard {
                event_page_card: FIRST_CARD.to_owned(),
                queue_card: OTHER_CARD.to_owned(),
                cause: "MAP_MEMORY_TO_GPU errno=22 n_success=0".to_owned(),
            }
        );
        assert_eq!(
            events.admit(&third_card, OTHER_CARD, unexpected),
            Err(refusal.clone()),
            "a card whose map failed was mapped again"
        );
        let error = io::Error::from(refusal.clone());
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
        assert_eq!(
            error
                .get_ref()
                .and_then(|inner| inner.downcast_ref::<EventPageOnAnotherCard>()),
            Some(&refusal),
            "the typed refusal was flattened into a message"
        );
        assert!(
            error.to_string().contains(FIRST_CARD) && error.to_string().contains(OTHER_CARD),
            "the refusal does not name both cards: {error}"
        );
        assert!(
            calls.log.is_empty(),
            "admission made a call: {:?}",
            calls.log
        );
    }

    /// **EV12: the event set crosses threads, nothing here is thread-local, and both test modules
    /// are cut from the production census.**
    ///
    /// **Mutation.** Reintroduce the thread-local; add an `unsafe impl Sync`; put `mod card` before
    /// `mod tests`: this fails.
    #[test]
    fn ev12_the_event_set_crosses_threads_and_nothing_is_thread_local() {
        const fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ProcessEvents>();
        assert_send_sync::<WakeLease<'static>>();
        assert_send_sync::<LiveWake<'static>>();

        let sources = crate::memory::retention::tests::production_sources();
        let text = |name: &str| {
            sources
                .iter()
                .find(|(each, _)| each == name)
                .map(|(_, text)| text.clone())
                .unwrap_or_else(|| panic!("{name} is a crate source"))
        };
        for name in ["queue/mod.rs", "queue/events.rs"] {
            let source = text(name);
            for banned in [
                format!("{}!", "thread_local"),
                format!("{}<", "Rc"),
                "RefCell".to_owned(),
                format!("{} impl", "unsafe"),
            ] {
                assert!(
                    !source.contains(banned.as_str()),
                    "{name}: production code holds `{banned}`"
                );
            }
        }
        let events = text("queue/events.rs");
        for cell in ["static EVENTS", "static OPENING"] {
            assert_eq!(
                events.matches(cell).count(),
                1,
                "`{cell}` is declared more than once"
            );
        }
        let normalized: String = events.split_whitespace().collect();
        let (start, end) = crate::memory::retention::tests::body_after(
            &normalized,
            &format!("fn{}(", "process_cells"),
            0,
        );
        for cell in ["staticEVENTS", "staticOPENING"] {
            let at = normalized.find(cell).expect("the cell is declared");
            assert!(
                start < at && at < end,
                "`{cell}` is outside `process_cells`"
            );
        }

        // The witnesses come before the card checks, so `production_sources` cuts both.
        let raw =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/queue/events.rs"))
                .expect("queue/events.rs");
        let lines: Vec<&str> = raw.lines().collect();
        let opening = |module: &str| {
            lines
                .windows(2)
                .position(|pair| {
                    pair[0].trim() == "#[cfg(test)]" && pair[1].trim_start().starts_with(module)
                })
                .unwrap_or_else(|| panic!("`{module}` is declared"))
        };
        assert!(
            opening(&format!("{} {{", "mod tests")) < opening(&format!("{} {{", "mod card")),
            "`mod card` precedes `mod tests`, so the census reads the card checks as production"
        );
        assert!(!events.contains("mod card") && !events.contains("fn e1_"));
    }

    /// **EV15 (a)–(d), (f): the fault watch reports each consumed fault once and misses none after
    /// a commit.**
    ///
    /// **Mutation.** `wait_mark` ignores the watch; `watch_commit` keeps the newest mark;
    /// `after_wait` clears on a failure, or clears a watch its index does not cover, or keeps the
    /// old mark after a report; a read failure covers the latch count: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn ev15_the_fault_watch_reports_each_consumed_fault_once_and_misses_none_after_a_commit() {
        let mut opening_calls = Scripted::default();
        let events = opened(&mut opening_calls);

        // (a) A fault another thread consumes after this commit's mark ends this queue's wait.
        let watch = watch_commit(None, events.fault_mark(), 4);
        assert_eq!(
            watch,
            FaultWatch {
                mark: 0,
                through: 4
            }
        );
        thread::scope(|scope| {
            scope.spawn(|| {
                let mut calls = Scripted::waiting([Ok(WaitReply::Complete {
                    payload: FAULT_PAYLOAD,
                })]);
                assert_eq!(
                    events
                        .standing_fault(&mut calls, 0)
                        .map(|fault| fault.covered),
                    Some(1)
                );
            });
        });
        let mut calls = Scripted::default();
        assert_eq!(
            events.standing_fault(&mut calls, wait_mark(Some(watch), events.fault_mark())),
            Some(StandingFault {
                text: MEMORY_TEXT.to_owned(),
                covered: 1,
            })
        );

        // (b) A later commit keeps the oldest unwaited commit's mark.
        assert_eq!(
            watch_commit(
                Some(FaultWatch {
                    mark: 0,
                    through: 4
                }),
                1,
                5
            ),
            FaultWatch {
                mark: 0,
                through: 5
            }
        );

        // (c) Only a successful wait that covers every entered commit clears the watch.
        let standing = FaultWatch {
            mark: 0,
            through: 5,
        };
        assert_eq!(
            after_wait(Some(standing), 4, WaitOutcome::Completed),
            Some(standing)
        );
        assert_eq!(
            after_wait(Some(standing), 5, WaitOutcome::Failed { reported: None }),
            Some(standing)
        );
        assert_eq!(after_wait(Some(standing), 5, WaitOutcome::Completed), None);
        assert_eq!(
            after_wait(None, 5, WaitOutcome::Failed { reported: Some(3) }),
            None
        );

        // (d) A queue with no unwaited commit reports against the latch count now.
        assert_eq!(wait_mark(None, 3), 3);

        // (f) Reported once, missed never, and a read failure hides nothing.
        let mut watch = FaultWatch {
            mark: 0,
            through: 5,
        };
        let consume = |text: &str| {
            let mut calls = Scripted::waiting([Ok(WaitReply::Complete {
                payload: FAULT_PAYLOAD,
            })]);
            let consumed = events.standing_fault(&mut calls, u64::MAX - 1);
            assert_eq!(consumed, None, "the consuming probe reported {text}");
        };
        // (1) is already consumed above: fault 1 was reported to this watch.
        watch = after_wait(Some(watch), 5, WaitOutcome::Failed { reported: Some(1) })
            .expect("a failed wait keeps its watch");
        assert_eq!(
            watch,
            FaultWatch {
                mark: 1,
                through: 5
            }
        );
        // (3) The next wait is not told about fault 1 again.
        let mut calls = Scripted::default();
        assert_eq!(
            events.standing_fault(&mut calls, wait_mark(Some(watch), events.fault_mark())),
            None,
            "the same fault was reported twice to one queue"
        );
        // (4) A fault consumed after that report is not missed.
        consume("fault 2");
        let mut calls = Scripted::default();
        let second = events
            .standing_fault(&mut calls, wait_mark(Some(watch), events.fault_mark()))
            .expect("the fault consumed after the report");
        assert_eq!(second.covered, 2);
        watch = after_wait(
            Some(watch),
            5,
            WaitOutcome::Failed {
                reported: Some(second.covered),
            },
        )
        .expect("a failed wait keeps its watch");
        assert_eq!(watch.mark, 2);
        // (5) A read failure covers only what this waiter had seen, so it hides no later fault.
        consume("fault 3");
        let mut calls = Scripted::waiting([Err(io::Error::from_raw_os_error(EIO))]);
        let unreadable = events
            .standing_fault(&mut calls, wait_mark(Some(watch), events.fault_mark()))
            .expect("the read failure");
        assert_eq!(
            unreadable,
            StandingFault {
                text: "the fault events could not be read".to_owned(),
                covered: 2,
            }
        );
        watch = after_wait(
            Some(watch),
            5,
            WaitOutcome::Failed {
                reported: Some(unreadable.covered),
            },
        )
        .expect("a failed wait keeps its watch");
        let mut calls = Scripted::default();
        let third = events
            .standing_fault(&mut calls, wait_mark(Some(watch), events.fault_mark()))
            .expect("the fault the read failure must not hide");
        assert_eq!(third.covered, 3);
        // (6) A failed wait that no report ended keeps the watch as it was.
        let standing = FaultWatch {
            mark: 3,
            through: 5,
        };
        assert_eq!(
            after_wait(Some(standing), 5, WaitOutcome::Failed { reported: None }),
            Some(standing)
        );
    }

    /// **EV16: a reused wake event is cleared outside the pool lock, before it is handed out.**
    ///
    /// **Mutation.** Clear fresh events too; do not clear on reuse; clear under the pool lock; a
    /// failed clear to `idle`; a failed clear returned as the create's error: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn ev16_a_reused_wake_event_is_cleared_outside_the_lock_before_it_is_handed_out() {
        let mut calls = Scripted::default();
        let events = opened(&mut calls);

        // (a) An empty pool creates, and a fresh event is never cleared.
        let first = events.take_wake(&mut calls).expect("the pooled event");
        calls.log.clear();
        let fresh = events.take_wake(&mut calls).expect("a fresh event");
        assert_eq!(
            calls.log,
            vec![Call::Create {
                kind: uapi::KFD_EVENT_SIGNAL,
                page: None
            }],
            "a fresh event was cleared"
        );
        let first_ids = first.ids;
        drop(fresh);
        drop(first);

        // (b) A reused event is cleared before the lease is handed out, and not under the lock.
        {
            let mut clearing = Scripted::with_hook(|call| {
                if matches!(call, Call::Wait { .. }) {
                    assert!(
                        events.wakes.try_lock().is_ok(),
                        "the stale clear runs under the pool lock"
                    );
                }
            });
            let reused = events.take_wake(&mut clearing).expect("the reused event");
            assert_eq!(
                clearing.log,
                vec![Call::Wait {
                    event: reused.ids,
                    timeout_ms: 0,
                    wait_for_all: false,
                }]
            );
            drop(reused);
        }

        // (c) A latch found on reuse is counted; a timeout is not.
        let mut clearing = Scripted::waiting([Ok(WaitReply::Complete { payload: [0; 4] })]);
        let reused = events.take_wake(&mut clearing).expect("the reused event");
        assert_eq!(reused.ids, first_ids);
        assert_eq!(events.pool_view().stale_cleared, 1);
        drop(reused);
        let reused = events.take_wake(&mut clearing).expect("the reused event");
        assert_eq!(reused.ids, first_ids);
        assert_eq!(events.pool_view().stale_cleared, 1);
        drop(reused);

        // (d) A clear that failed keeps the event and creates a fresh one instead.
        for (reply, failures) in [
            (Err(io::Error::from_raw_os_error(EIO)), 1_u64),
            (Ok(WaitReply::Other(2)), 2_u64),
        ] {
            let mut clearing = Scripted::waiting([reply]);
            clearing.next = 500 * u32::try_from(failures).expect("a small count");
            let lease = events.take_wake(&mut clearing).expect("a fresh event");
            assert_ne!(
                lease.ids, first_ids,
                "the event whose clear failed was handed out"
            );
            let pool = events.pool_view();
            assert!(pool.kept.contains(&first_ids), "the event was not kept");
            assert_eq!(pool.clear_failures, failures);
            assert!(pool.last_clear_failure.is_some());
            assert!(
                matches!(
                    clearing.log.last(),
                    Some(Call::Create {
                        kind: uapi::KFD_EVENT_SIGNAL,
                        page: None
                    })
                ),
                "no fresh event followed the failed clear: {:?}",
                clearing.log
            );
            drop(lease);
            // The kept event never comes back.
            let later: Vec<WakeLease<'_>> = (0..20)
                .map(|_| events.take_wake(&mut clearing).expect("a wake event"))
                .collect();
            assert!(later.iter().all(|lease| lease.ids != first_ids));
        }

        // (e) `take_wake` is the only production caller of a timeout-0 any-of wait.
        let source: String = crate::memory::retention::tests::production_sources()
            .into_iter()
            .find(|(name, _)| name == "queue/events.rs")
            .map(|(_, text)| text.split_whitespace().collect())
            .expect("queue/events.rs is a crate source");
        let (start, end) =
            crate::memory::retention::tests::body_after(&source, &format!("fn{}(", "take_wake"), 0);
        let clears: Vec<usize> = source
            .match_indices(&format!("{}(ids,0,false)", "calls.wait"))
            .map(|(at, _)| at)
            .collect();
        assert_eq!(
            clears.len(),
            1,
            "the stale clear has {} call sites",
            clears.len()
        );
        assert!(start < clears[0] && clears[0] < end);
    }

    /// **EV17 (c): the event page is sized from the constant the header check compares.**
    ///
    /// **Mutation.** A literal page size again: this fails.
    #[test]
    fn ev17_the_event_page_is_derived_from_the_compared_limit() {
        assert_eq!(
            EVENT_PAGE_BYTES,
            u64::from(uapi::KFD_SIGNAL_EVENT_LIMIT) * 8
        );
        assert_eq!(EVENT_PAGE_BYTES % PAGE_BYTES, 0);
        let source: String = crate::memory::retention::tests::production_sources()
            .into_iter()
            .find(|(name, _)| name == "queue/events.rs")
            .map(|(_, text)| text.split_whitespace().collect())
            .expect("queue/events.rs is a crate source");
        let at = source
            .find(&format!("const{}:u64=", "EVENT_PAGE_BYTES"))
            .expect("the page size is declared");
        let end = at + source[at..].find(';').expect("the declaration ends");
        assert!(
            source[at..end].contains("KFD_SIGNAL_EVENT_LIMIT"),
            "the page size is not derived from the compared limit: `{}`",
            &source[at..end]
        );
    }

    /// **EV18 (a): a wait with another queue's signal is refused.**
    ///
    /// **Mutation.** Compare the slot and the trigger only: this fails.
    #[test]
    fn ev18_a_wait_with_another_queues_signal_is_refused() {
        let own = ids(1);
        let twin = EventIds { id: 9, ..own };
        assert!(require_own_signal(own, Some(own)).is_ok());
        let refused = require_own_signal(own, Some(twin)).expect_err("another queue's signal");
        assert_eq!(refused.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(
            refused.to_string(),
            "the completion signal names another queue's wake event"
        );
        assert!(require_own_signal(own, None).is_err());
    }
}

#[cfg(test)]
mod card {
    //! **The on-card checks E1, E2, E3 and E7 of ADR-0033.**
    //!
    //! Ignored: they open the device, and root runs each alone in its process, serialized, with
    //! `--exact --test-threads=1`. Each starts from a report with no freeze and no blocking queue,
    //! records whether the process event set was already open and what its pool held, and asserts
    //! **deltas** from that start, so each also passes inside a whole-suite run. Every event id,
    //! slot, trigger, queue id, pool view and ledger reading is printed and none is asserted
    //! (ADR-0030).

    use super::*;
    use crate::discovery::Device;
    use crate::memory::retention::card::{FILL, FILL_ELEMENTS, Fill, fill};
    use crate::queue::NativeQueue;
    use std::sync::{Barrier, mpsc};
    use std::thread;
    use std::time::{Duration, Instant};

    const NO_WAIT_MS: u32 = 0;
    const OWN_WAKE_TIMEOUT_MS: u32 = 1_000;
    const COMPLETION_POLL: Duration = Duration::from_secs(5);
    const LATE_SET_SETTLE: Duration = Duration::from_millis(100);

    /// What the process pool holds now, or an empty view if the set is not open yet.
    fn pool() -> PoolView {
        ProcessEvents::opened()
            .map(ProcessEvents::pool_view)
            .unwrap_or_default()
    }

    fn was_open() -> bool {
        ProcessEvents::opened().is_some()
    }

    /// The card this check runs on, and the process event set its queues share.
    struct Card<'a> {
        context: &'a NativeContext,
        events: &'a ProcessEvents,
    }

    impl Card<'_> {
        /// One `WAIT_EVENTS` on one wake event through the production path.
        fn wake_slice(&self, wake: EventIds, timeout_ms: u32) -> bool {
            self.events
                .wait_wake(
                    wake,
                    &mut KfdEventCalls::new(self.context.kfd()),
                    timeout_ms,
                )
                .expect("WAIT_EVENTS on a wake event is entered")
        }
    }

    /// One signal event and the mailbox address a completion signal names for it.
    struct Wake {
        name: &'static str,
        ids: EventIds,
        mailbox: u64,
    }

    /// One observation: an event, the step, the timeout, the reply, and what the premise requires.
    struct Observation {
        round: &'static str,
        step: &'static str,
        event: &'static str,
        timeout_ms: u32,
        woken: bool,
        required: Option<bool>,
    }

    fn observe(
        card: &Card<'_>,
        into: &mut Vec<Observation>,
        round: &'static str,
        step: &'static str,
        wake: &Wake,
        timeout_ms: u32,
        required: Option<bool>,
    ) {
        let woken = card.wake_slice(wake.ids, timeout_ms);
        println!(
            "e1 {round} {step}: {} (id={}) wake_slice({timeout_ms})={woken} required={required:?}",
            wake.name, wake.ids.id
        );
        into.push(Observation {
            round,
            step,
            event: wake.name,
            timeout_ms,
            woken,
            required,
        });
    }

    /// One round: `queue` dispatches `fill`, whose signal names `own`; `others` must stay unset.
    fn round(
        card: &Card<'_>,
        into: &mut Vec<Observation>,
        round: &'static str,
        queue: &mut NativeQueue,
        fill: &Fill,
        own: &Wake,
        others: &[&Wake],
    ) -> u64 {
        println!("e1 {round}: queue_id={} own={}", queue.queue_id(), own.name);
        // (1) Drain stale latches on every event this round observes.
        for wake in others.iter().copied().chain([own]) {
            observe(card, into, round, "drain", wake, NO_WAIT_MS, None);
        }

        // (2) Publish and commit, then poll the signal word and read pointer without WAIT_EVENTS.
        let index = queue
            .publish_deferred(fill.packet)
            .expect("a staged packet");
        queue.commit_deferred(index).expect("a commit");
        let started = Instant::now();
        let (signal, read_index) = loop {
            let signal = fill.signal.value().expect("the signal word");
            let read_index = queue.read_index().expect("the read index");
            if (signal == 0 && read_index > index) || started.elapsed() >= COMPLETION_POLL {
                break (signal, read_index);
            }
            thread::sleep(Duration::from_millis(1));
        };
        println!(
            "e1 {round} poll: submitted_index={index} signal={signal} read_index={read_index} \
             after {:?}",
            started.elapsed()
        );
        assert!(
            signal == 0 && read_index > index,
            "e1 {round}: the fill did not complete within {COMPLETION_POLL:?}, so no routing was \
             observed: signal={signal} read_index={read_index} submitted_index={index}"
        );

        // (3) The other events first, then the own event with a bounded wait, then the others again
        // after a settle, in case a set of a wrong event arrived after the first look.
        for wake in others {
            observe(
                card,
                into,
                round,
                "others before own",
                wake,
                NO_WAIT_MS,
                Some(false),
            );
        }
        observe(
            card,
            into,
            round,
            "own",
            own,
            OWN_WAKE_TIMEOUT_MS,
            Some(true),
        );
        thread::sleep(LATE_SET_SETTLE);
        for wake in others {
            observe(
                card,
                into,
                round,
                "others after own and settle",
                wake,
                NO_WAIT_MS,
                Some(false),
            );
        }
        // Diagnostic only: whether one completion left a second latch on the own event.
        observe(
            card,
            into,
            round,
            "own again (diagnostic)",
            own,
            NO_WAIT_MS,
            None,
        );

        // (4) The recorded wait returns the use record to `Idle`; the fill wrote its output.
        queue
            .wait_completion(&fill.signal, index, COMPLETION_POLL)
            .expect("the recorded wait of a completed fill");
        let words: Vec<u32> = (0..FILL_ELEMENTS)
            .map(|element| fill.output.read_u32_volatile(element * 4).expect("a word"))
            .collect();
        let wrong = words.iter().filter(|word| **word != FILL).count();
        println!(
            "e1 {round} waited: output words not equal to the fill value={wrong} queues={:?}",
            card.context.retention().snapshot().queues
        );
        assert_eq!(wrong, 0, "e1 {round}: the fill output is wrong: {words:x?}");
        index
    }

    /// **E1: each queue is woken only by its own wake event** (premise R5; the ported spike).
    #[test]
    #[ignore = "requires the designated AMD device; root runs it alone"]
    fn e1_each_queue_is_woken_only_by_its_own_wake_event() {
        let context = NativeContext::open_primary().expect("the primary AMD device");
        let report = context.retention_report();
        println!(
            "e1 start: report={report:?} was_open={} pool={:?}",
            was_open(),
            pool()
        );
        assert_eq!(report.first_freeze(), None, "the card is frozen before E1");
        assert_eq!(report.blocking_queues(), 0, "a queue blocks before E1");
        let start = pool();

        let mut queue_a = NativeQueue::create(&context).expect("queue A");
        let mut queue_b = NativeQueue::create(&context).expect("queue B");
        let events = queue_a.events;
        assert!(
            std::ptr::eq(events, queue_b.events),
            "the two queues do not share one process event set"
        );
        // The control: a wake event this round's packets never name.
        let control = events
            .take_wake(&mut KfdEventCalls::new(context.kfd()))
            .expect("a control wake event");
        let mailbox = |wake: EventIds| events.page_va() + u64::from(wake.slot) * 8;
        let own_a = Wake {
            name: "A's wake event E_A",
            ids: queue_a.own_wake().expect("queue A's wake event"),
            mailbox: mailbox(queue_a.own_wake().expect("queue A's wake event")),
        };
        let own_b = Wake {
            name: "B's wake event E_B",
            ids: queue_b.own_wake().expect("queue B's wake event"),
            mailbox: mailbox(queue_b.own_wake().expect("queue B's wake event")),
        };
        let control_wake = Wake {
            name: "the control wake event W0 (named by no packet)",
            ids: control.ids,
            mailbox: mailbox(control.ids),
        };
        println!(
            "e1 page: va={:#x} queue A id={} queue B id={}",
            events.page_va(),
            queue_a.queue_id(),
            queue_b.queue_id()
        );
        let distinct = [&own_a, &own_b, &control_wake];
        for wake in distinct {
            println!(
                "e1 event: {} id={} slot={} trigger={} mailbox={:#x}",
                wake.name, wake.ids.id, wake.ids.slot, wake.ids.trigger, wake.mailbox
            );
        }
        for (at, left) in distinct.iter().enumerate() {
            for right in &distinct[at + 1..] {
                assert_ne!(left.ids.id, right.ids.id, "two events share an id");
                assert_ne!(left.mailbox, right.mailbox, "two events share a mailbox");
            }
        }

        let fill_a = fill(&context, &queue_a);
        let fill_b = fill(&context, &queue_b);
        for (label, each) in [("A", &fill_a), ("B", &fill_b)] {
            let word = |offset| {
                each.signal
                    .buffer
                    .read_u64_volatile(offset)
                    .expect("a word")
            };
            println!(
                "e1 {label}: signal va={:#x} words [0]={:#x} [8]={:#x} [16]={:#x} [24]={:#x}",
                each.signal.va(),
                word(0),
                word(8),
                word(16),
                word(24)
            );
        }

        let card = Card {
            context: &context,
            events,
        };
        let mut observations = Vec::new();
        let index_a = round(
            &card,
            &mut observations,
            "round 1 (A dispatches)",
            &mut queue_a,
            &fill_a,
            &own_a,
            &[&own_b, &control_wake],
        );
        round(
            &card,
            &mut observations,
            "round 2 (B dispatches)",
            &mut queue_b,
            &fill_b,
            &own_b,
            &[&own_a, &control_wake],
        );

        let report = context.retention_report();
        println!("e1 end: report={report:?}");

        println!("e1 summary:");
        let mut violations = Vec::new();
        for each in &observations {
            let verdict = match each.required {
                None => "not asserted",
                Some(required) if required == each.woken => "as required",
                Some(_) => "VIOLATES THE PREMISE",
            };
            println!(
                "e1   {} | {} | {} | wake_slice({})={} | {verdict}",
                each.round, each.step, each.event, each.timeout_ms, each.woken
            );
            if verdict == "VIOLATES THE PREMISE" {
                violations.push(format!(
                    "{} {}: {} woken={}",
                    each.round, each.step, each.event, each.woken
                ));
            }
        }
        println!(
            "e1 premise R5 (each queue woken only by its own wake event): {}",
            if violations.is_empty() {
                "HOLDS"
            } else {
                "DOES NOT HOLD"
            }
        );
        assert!(
            violations.is_empty(),
            "E1 premise violated: {violations:#?}"
        );
        assert_eq!(report.first_freeze(), None, "the card froze during E1");
        assert_eq!(report.blocking_queues(), 0, "a queue blocks after E1");

        // (7) A wait with the other queue's signal is refused, and nothing is recorded for it.
        let before = (
            context.retention().snapshot().queues,
            queue_b.unwaited.get(),
        );
        let refused = queue_b
            .wait_completion(&fill_a.signal, index_a, COMPLETION_POLL)
            .expect_err("a wait with another queue's signal");
        println!("e1 binding: {refused}");
        assert_eq!(refused.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(
            (
                context.retention().snapshot().queues,
                queue_b.unwaited.get()
            ),
            before,
            "the refused wait touched the use record or the fault watch"
        );

        // (8) Everything settles: the three events are idle and nothing is kept.
        drop(fill_a);
        drop(fill_b);
        drop(queue_a);
        drop(queue_b);
        drop(control);
        let end = pool();
        println!("e1 pool: start={start:?} end={end:?}");
        assert_eq!(end.kept.len(), start.kept.len(), "a wake event was kept");
        for wake in [own_a.ids, own_b.ids, control_wake.ids] {
            assert!(
                end.idle.contains(&wake),
                "{wake:?} did not return to the pool"
            );
        }
    }

    /// **E3: racing first queues attach one page.**
    #[test]
    #[ignore = "requires the designated AMD device; root runs it alone"]
    fn e3_racing_first_queues_attach_one_page() {
        const THREADS: usize = 8;
        let context = NativeContext::open_primary().expect("the primary AMD device");
        let opened_before = was_open();
        let start = pool();
        let charged = context.retention_report().kernel_owned_in_host_memory();
        println!("e3 start: was_open={opened_before} pool={start:?} kernel_owned={charged}");

        let ready = Barrier::new(THREADS);
        let holding = Barrier::new(THREADS + 1);
        let (sender, receiver) = mpsc::channel();
        thread::scope(|scope| {
            for thread in 0..THREADS {
                let (ready, holding, sender) = (&ready, &holding, sender.clone());
                scope.spawn(move || {
                    let context = NativeContext::open_primary();
                    ready.wait();
                    let created = context.and_then(|context| {
                        let queue = NativeQueue::create(&context)?;
                        let wake = queue.own_wake()?;
                        Ok((queue, wake))
                    });
                    let queue = match created {
                        Ok((queue, wake)) => {
                            sender.send(Ok(wake)).expect("the wake ids are received");
                            Some(queue)
                        }
                        Err(error) => {
                            sender
                                .send(Err(format!("thread {thread}: {error}")))
                                .expect("the refusal is received");
                            None
                        }
                    };
                    holding.wait();
                    drop(queue);
                });
            }
            drop(sender);
            let replies: Vec<Result<EventIds, String>> = receiver.iter().take(THREADS).collect();
            let wakes: Vec<EventIds> = replies
                .iter()
                .map(|reply| *reply.as_ref().expect("every racing create succeeds"))
                .collect();
            println!("e3 wakes: {wakes:?}");
            let ids: std::collections::BTreeSet<u32> = wakes.iter().map(|wake| wake.id).collect();
            assert_eq!(ids.len(), THREADS, "two live queues share a wake event");
            let now = context.retention_report().kernel_owned_in_host_memory();
            assert_eq!(
                now - charged,
                if opened_before { 0 } else { EVENT_PAGE_BYTES },
                "the racing creates attached {} bytes of event page",
                now - charged
            );
            holding.wait();
        });

        let end = pool();
        println!("e3 end: pool={end:?}");
        assert_eq!(end.kept.len(), start.kept.len(), "a wake event was kept");
        assert_eq!(end.clear_failures, start.clear_failures);
        assert_eq!(
            end.idle.len() - start.idle.len(),
            usize::try_from(end.created - start.created).expect("a small count"),
            "the pool did not take every wake event back"
        );
    }

    /// **E7: a queue on the other card maps the process's event page and completes a dispatch**
    /// (ADR-0033 amendment 2026-10-14): both cards' queues wait on the one page.
    #[test]
    #[ignore = "requires both AMD devices; root runs it alone"]
    fn e7_a_queue_on_the_other_card_shares_the_event_page() {
        let context = NativeContext::open_primary().expect("the primary AMD device");
        let queue = NativeQueue::create(&context).expect("a queue on this process's card");
        let this = Device::selected();
        let other = Device::ALL
            .into_iter()
            .find(|device| *device != this)
            .expect("the other card");
        let elsewhere = NativeContext::open(other).expect("the other card opens");
        let mut second = NativeQueue::create(&elsewhere).expect("a queue on the other card");
        println!(
            "e7: event page card={} second queue card={}",
            context.profile().bdf,
            elsewhere.profile().bdf
        );
        let mut each = fill(&elsewhere, &second);
        each.signal.arm().expect("an armed signal");
        let index = each_index(&mut second, &each);
        let counts = Cell::new(SliceCounts::default());
        second
            .wait_completion_counted(&each.signal, index, COMPLETION_POLL, &counts)
            .expect("the other card's fill completes through the shared page");
        for element in 0..FILL_ELEMENTS {
            assert_eq!(
                each.output.read_u32_volatile(element * 4).expect("a word"),
                FILL,
                "the other card's fill output is wrong"
            );
        }
        drop(each);
        drop(second);
        drop(queue);
    }

    /// **E2: two threads dispatching concurrently on one card.**
    #[test]
    #[ignore = "requires the designated AMD device; root runs it alone"]
    fn e2_two_threads_dispatch_concurrently_on_one_card() {
        const THREADS: usize = 2;
        const ITERATIONS: usize = 200;
        let context = NativeContext::open_primary().expect("the primary AMD device");
        let opened_before = was_open();
        let start = pool();
        let charged = context.retention_report().kernel_owned_in_host_memory();
        let report = context.retention_report();
        assert_eq!(report.first_freeze(), None, "the card is frozen before E2");
        assert_eq!(report.blocking_queues(), 0, "a queue blocks before E2");
        println!("e2 start: was_open={opened_before} pool={start:?} kernel_owned={charged}");

        let ready = Barrier::new(THREADS);
        thread::scope(|scope| {
            for thread in 0..THREADS {
                let ready = &ready;
                scope.spawn(move || {
                    let context = NativeContext::open_primary().expect("the primary AMD device");
                    let mut queue = NativeQueue::create(&context).expect("a queue");
                    let mut each = fill(&context, &queue);
                    let wake = queue.own_wake().expect("this queue's wake event");
                    let mut waits: Vec<(SliceCounts, Duration)> = Vec::with_capacity(ITERATIONS);
                    ready.wait();
                    for _ in 0..ITERATIONS {
                        each.output.zero().expect("a cleared output");
                        each.signal.arm().expect("an armed signal");
                        let index = each_index(&mut queue, &each);
                        let counts = Cell::new(SliceCounts::default());
                        let started = Instant::now();
                        queue
                            .wait_completion_counted(&each.signal, index, COMPLETION_POLL, &counts)
                            .expect("the recorded wait of a completed fill");
                        waits.push((counts.get(), started.elapsed()));
                        for element in 0..FILL_ELEMENTS {
                            assert_eq!(
                                each.output.read_u32_volatile(element * 4).expect("a word"),
                                FILL,
                                "thread {thread}: the fill output is wrong"
                            );
                        }
                    }
                    report_waits(thread, wake, &waits);
                });
            }
        });

        let report = context.retention_report();
        println!("e2 end: report={report:?} pool={:?}", pool());
        assert_eq!(report.first_freeze(), None, "the card froze during E2");
        assert_eq!(report.blocking_queues(), 0, "a queue blocks after E2");
        assert_eq!(
            report.kernel_owned_in_host_memory() - charged,
            if opened_before { 0 } else { EVENT_PAGE_BYTES }
        );
        assert_eq!(pool().kept.len(), start.kept.len(), "a wake event was kept");
    }

    /// One staged and committed fill packet, and the index it was submitted at.
    fn each_index(queue: &mut NativeQueue, each: &Fill) -> u64 {
        let index = queue
            .publish_deferred(each.packet)
            .expect("a staged packet");
        queue.commit_deferred(index).expect("a commit");
        index
    }

    /// What one thread's waits cost, printed and not asserted.
    fn report_waits(thread: usize, wake: EventIds, waits: &[(SliceCounts, Duration)]) {
        let mut histogram = [0_usize; 4];
        let mut timed_out = 0_u32;
        let mut with_any = 0_usize;
        for (counts, _) in waits {
            histogram[(counts.woken as usize).min(3)] += 1;
            timed_out += counts.timed_out;
            if counts.timed_out > 0 {
                with_any += 1;
            }
        }
        let mut elapsed: Vec<Duration> = waits.iter().map(|(_, each)| *each).collect();
        elapsed.sort_unstable();
        let at = |fraction: f64| {
            elapsed
                .get(((elapsed.len() as f64 * fraction) as usize).min(elapsed.len() - 1))
                .copied()
                .unwrap_or_default()
        };
        println!(
            "e2 thread {thread}: wake id={} slot={} trigger={} waits={} woken slices {{0}}={} \
             {{1}}={} {{2}}={} {{>=3}}={} timed_out_slices={timed_out} waits_with_timeout={with_any} \
             p50={:?} p99={:?} max={:?}",
            wake.id,
            wake.slot,
            wake.trigger,
            waits.len(),
            histogram[0],
            histogram[1],
            histogram[2],
            histogram[3],
            at(0.50),
            at(0.99),
            elapsed.last().copied().unwrap_or_default()
        );
        println!("e2 thread {thread}: pool={:?}", pool());
    }
}
