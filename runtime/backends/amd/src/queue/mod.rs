// =============================================================================
// File: mod.rs
// Description: Minimal AQL queue, KFD events, completion signal, and primary GPU doorbell.
// Example: NativeQueue::create(&context)?.publish(packet)
// =============================================================================

pub(crate) mod events;
pub mod sdma;

pub use events::EventPageOnAnotherCard;

use crate::aql::KernelDispatchPacket;
use crate::memory::retention::{CommitPermit, QueueBuffers, QueueUseRecord};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::os_compat::AsRawFd;
use crate::submit::NativeContext;
use crate::uapi::{self, Entered, KfdIoctlCreateQueueArgs, KfdIoctlDestroyQueueArgs};
use events::{
    EventIds, FaultWatch, KfdEventCalls, LiveWake, ProcessEvents, SliceCounts, WaitOutcome,
    after_wait, completion_words, require_own_signal, wait_mark, watch_commit,
};
use std::cell::Cell;
use std::fs::File;
use std::io;
use std::marker::PhantomData;
use std::ptr;
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

const RING_BYTES: u64 = 8 * 1024 * 1024;
/// **A queue's one buffer in the card's own memory**, the end-of-pipe buffer. The ring, the descriptor, the signal and the
/// context-save area are host memory the card reads over the bus.
///
/// One figure the queue is created from and a working-set prediction reads (ADR-0039).
pub(crate) const EOP_BYTES: u64 = 4096;
const SIGNAL_BYTES: u64 = 64;
const CWSR_DEBUG_BYTES: u64 = 64 * 1024;
const DOORBELL_WINDOW_BYTES: usize = 0x2000;

const QUEUE_TYPE_OFFSET: usize = 0;
const FEATURES_OFFSET: usize = 4;
const BASE_ADDRESS_OFFSET: usize = 8;
const QUEUE_SIZE_OFFSET: usize = 24;
const QUEUE_ID_OFFSET: usize = 32;
const WRITE_POINTER_OFFSET: usize = 56;
const GROUP_APERTURE_HI_OFFSET: usize = 64;
const PRIVATE_APERTURE_HI_OFFSET: usize = 68;
const MAX_CU_ID_OFFSET: usize = 72;
const MAX_WAVE_ID_OFFSET: usize = 76;
const READ_POINTER_OFFSET: usize = 128;
const READ_POINTER_FIELD_BASE_OFFSET: usize = 136;
const QUEUE_PROPERTIES_OFFSET: usize = 180;

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_SHARED: i32 = 1;

use crate::os_compat::libc_words::{mmap, munmap};

/// **One AQL completion signal, bound to the wake event it names.**
///
/// The two words the firmware writes are that event's mailbox slot and its trigger, so the signal
/// is usable only by the queue that holds the event now — the wait refuses any other.
#[derive(Debug)]
pub struct CompletionSignal {
    buffer: MemoryBuffer,
    wake: EventIds,
}

impl CompletionSignal {
    fn create(context: &NativeContext, events: &ProcessEvents, wake: EventIds) -> io::Result<Self> {
        let words = completion_words(events.page_va(), wake);
        let mut buffer = MemoryBuffer::allocate(context, SIGNAL_BYTES, MemoryKind::HostData)?;
        buffer.zero()?;
        buffer.write_u64_volatile(0, 1)?;
        buffer.write_u64_volatile(8, 1)?;
        buffer.write_u64_volatile(16, words.mailbox)?;
        buffer.write_u32_volatile(24, words.trigger)?;
        Ok(Self { buffer, wake })
    }

    pub fn arm(&mut self) -> io::Result<()> {
        self.buffer.write_u64_volatile(8, 1)
    }

    pub fn value(&self) -> io::Result<u64> {
        self.buffer.read_u64_volatile(8)
    }

    pub fn va(&self) -> u64 {
        self.buffer.va()
    }
}

#[derive(Debug)]
struct Doorbell {
    address: *mut u8,
    offset_in_window: usize,
}

impl Doorbell {
    fn map(context: &NativeContext, offset: u64) -> io::Result<Self> {
        let base = offset & !(DOORBELL_WINDOW_BYTES as u64 - 1);
        let offset_in_window = usize::try_from(offset - base)
            .map_err(|_| io::Error::other("doorbell offset exceeds usize"))?;
        if offset_in_window + 8 > DOORBELL_WINDOW_BYTES || !offset.is_multiple_of(8) {
            return Err(io::Error::other(
                "doorbell is outside the window or unaligned",
            ));
        }
        let base = base as i64;
        // The mapping covers only the MMIO window returned by CREATE_QUEUE.
        let address = unsafe {
            mmap(
                ptr::null_mut(),
                DOORBELL_WINDOW_BYTES,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                context.kfd().as_raw_fd(),
                base,
            )
        };
        if address as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            address: address.cast(),
            offset_in_window,
        })
    }

    /// The only doorbell write. It needs a [`CommitPermit`], which exists only while the queue's
    /// use record says `Committed`.
    fn ring(&self, _permit: &CommitPermit<'_>, index: u64) {
        // The aligned slot belongs to a live 8 KiB mapping and requires one 64-bit store.
        unsafe {
            ptr::write_volatile(self.address.add(self.offset_in_window).cast::<u64>(), index)
        };
    }
}

impl Drop for Doorbell {
    fn drop(&mut self) {
        // The mapping is created exactly once and is never cloned.
        unsafe { munmap(self.address.cast(), DOORBELL_WINDOW_BYTES) };
    }
}

#[derive(Debug)]
pub struct NativeQueue {
    context: NativeContext,
    /// The id `CREATE_QUEUE` returned; used only to destroy this queue.
    queue_id: u32,
    /// `Some` for the whole life of a constructed queue; taken only in `Drop`. Whether the queue
    /// exists is this, never the value of `queue_id` (F1).
    usage: Option<QueueUseRecord>,
    /// The process's event set, which is never dropped.
    events: &'static ProcessEvents,
    /// This queue's own wake event, leased for as long as the queue lives; taken only in `Drop`.
    wake: Option<LiveWake<'static>>,
    /// The commits no successful wait has covered yet, and the latch count their faults are
    /// reported against. A `Cell` because a wait takes `&self`.
    unwaited: Cell<Option<FaultWatch>>,
    doorbell: Doorbell,
    ring: MemoryBuffer,
    descriptor: MemoryBuffer,
    _eop: MemoryBuffer,
    _cwsr: MemoryBuffer,
    write_index: u64,
    /// **Not `Sync`, on purpose.** A queue's wake event has exactly one waiting thread, which is
    /// what makes its latch unstealable and its sets unlosable across threads. `&NativeQueue` must
    /// never reach two threads. This holds independently of the doorbell's raw pointer, which could
    /// one day be made `Send`.
    _one_waiter: PhantomData<Cell<()>>,
    /// The controls' fault hook ([`Self::read_next_signal_live_for_a_test`]).
    #[cfg(test)]
    next_signal_live: Cell<bool>,
}

/// **A commit's fault watch, between its mark read and its record.**
///
/// It holds the mark and applies nothing until [`CommitWatch::enter`], which only a holder of a
/// [`CommitPermit`] can call — so a commit refused by the index check leaves no watch behind, and
/// an entered one is watched before the device can see it.
struct CommitWatch<'a> {
    unwaited: &'a Cell<Option<FaultWatch>>,
    mark: u64,
    submitted_index: u64,
}

impl<'a> CommitWatch<'a> {
    const fn new(unwaited: &'a Cell<Option<FaultWatch>>, mark: u64, submitted_index: u64) -> Self {
        Self {
            unwaited,
            mark,
            submitted_index,
        }
    }

    /// The permit is the proof that `commit_through` has entered the record.
    fn enter(&self, _entered: &CommitPermit<'_>) {
        self.unwaited.set(Some(watch_commit(
            self.unwaited.get(),
            self.mark,
            self.submitted_index,
        )));
    }
}

/// What a commit touches: the write pointer and the doorbell, each behind a [`CommitPermit`].
trait CommitTarget {
    fn fence(&mut self);
    fn write_pointer(&mut self, permit: &CommitPermit<'_>, write_index: u64) -> io::Result<()>;
    fn ring(&mut self, permit: &CommitPermit<'_>, submitted_index: u64);
}

/// The only production `CommitTarget`: the queue's descriptor and doorbell.
struct LiveCommit<'a> {
    descriptor: &'a mut MemoryBuffer,
    doorbell: &'a Doorbell,
    watch: CommitWatch<'a>,
}

impl CommitTarget for LiveCommit<'_> {
    fn fence(&mut self) {
        fence(Ordering::SeqCst);
    }

    fn write_pointer(&mut self, permit: &CommitPermit<'_>, write_index: u64) -> io::Result<()> {
        // The first call that holds the permit: the record is entered and the device cannot see the
        // commit yet, so this is where the commit's fault watch is applied.
        self.watch.enter(permit);
        self.descriptor
            .write_u64_volatile(WRITE_POINTER_OFFSET, write_index)
    }

    fn ring(&mut self, permit: &CommitPermit<'_>, submitted_index: u64) {
        self.doorbell.ring(permit, submitted_index);
    }
}

/// What a completion wait reads.
trait CompletionProbe {
    fn signal(&mut self) -> io::Result<u64>;
    fn read_index(&mut self) -> io::Result<u64>;
    fn standing_fault(&mut self) -> Option<String>;
    fn wait_slice(&mut self, timeout_ms: u32) -> io::Result<bool>;
    fn fence(&mut self);
    fn yield_now(&mut self);
    fn now(&mut self) -> Instant;
}

/// The only production `CompletionProbe`: the queue's descriptor and events, and one signal.
struct LiveProbe<'a> {
    queue: &'a NativeQueue,
    signal: &'a CompletionSignal,
    /// The latch count this wait reports against.
    fault_seen: u64,
    /// The `covered` value of the fault report that ended this wait, if one did.
    reported: Option<u64>,
    /// Counted only when a card check asks.
    slices: Option<&'a Cell<SliceCounts>>,
    /// The controls' fault hook: the signal reads as still live for this whole wait.
    #[cfg(test)]
    signal_live: bool,
}

impl CompletionProbe for LiveProbe<'_> {
    fn signal(&mut self) -> io::Result<u64> {
        #[cfg(test)]
        if self.signal_live {
            return Ok(1);
        }
        self.signal.value()
    }

    fn read_index(&mut self) -> io::Result<u64> {
        self.queue.read_index()
    }

    fn standing_fault(&mut self) -> Option<String> {
        let fault = self.queue.events.standing_fault(
            &mut KfdEventCalls::new(self.queue.context.kfd()),
            self.fault_seen,
        )?;
        self.reported = Some(fault.covered);
        Some(fault.text)
    }

    fn wait_slice(&mut self, timeout_ms: u32) -> io::Result<bool> {
        let woken = self.queue.events.wait_wake(
            self.queue.own_wake()?,
            &mut KfdEventCalls::new(self.queue.context.kfd()),
            timeout_ms,
        )?;
        if let Some(counts) = self.slices {
            let mut counted = counts.get();
            if woken {
                counted.woken += 1;
            } else {
                counted.timed_out += 1;
            }
            counts.set(counted);
        }
        Ok(woken)
    }

    fn fence(&mut self) {
        fence(Ordering::SeqCst);
    }

    fn yield_now(&mut self) {
        std::thread::yield_now();
    }

    fn now(&mut self) -> Instant {
        Instant::now()
    }
}

/// **A commit, recorded before the device can see it.**
///
/// The index check comes first, with nothing recorded. Then the use record says `Committed`, and
/// only then can the write pointer and the doorbell be touched — neither is reachable without the
/// permit `commit_through` hands the closure.
fn commit_recorded(
    usage: &QueueUseRecord,
    target: &mut impl CommitTarget,
    submitted_index: u64,
    write_index: u64,
) -> io::Result<()> {
    if submitted_index.checked_add(1) != Some(write_index) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "deferred queue commit does not end at the current write index",
        ));
    }
    usage.commit_through(submitted_index, |permit| {
        target.fence();
        target.write_pointer(&permit, write_index)?;
        target.fence();
        // The value is the index of the last packet, not the new write pointer: ringing with the
        // write pointer stops the processor at the very first submission of a run, measured twice.
        //
        // A stop that is neither of those is open, and four repairs for it were measured and none
        // of them is the answer: ringing with the write pointer, ringing twice with the same value,
        // reading the last packet's header back before ringing so a posted write cannot be behind
        // the doorbell, and ringing the last index and then the write pointer.
        //
        // Two of those were re-measured with counts rather than impressions. The stop is **two runs
        // in twenty** of the operation conformance example. Ringing the last index and then the
        // write pointer — which keeps the value that works and adds one the processor cannot already
        // have reached — **stops the first submission of every run**, `submitted_index=1
        // read_index=1`, four times out of four. And ringing the same value again from the wait loop
        // while the last packet is still unconsumed, which looks idempotent because it is the value
        // the commit already wrote, is **worse than the defect**: five failures in twelve, and they
        // are no longer stops but `SIGBUS` on the host with an empty error, five of twelve, which is
        // what a processor re-fetching a packet index it has already passed does to the mappings
        // this process holds.
        //
        // **So the contract is narrower than it looks: exactly one ring per submission, carrying
        // exactly the last packet's index.** Neither a different value nor a repetition is safe, and
        // a lost wake-up cannot be recovered from the host. Whatever the remaining stop is, it is
        // not reachable from this side of the doorbell. About one submission in ten of a single packet behind a long one
        // stops with the read pointer exactly at that packet, no memory fault and no hardware
        // exception standing. It has only ever been seen from the operation conformance example,
        // never from the model path, and the two diagnostics that narrowed it that far — the
        // dispatch a stop names and the fault events it reports — are kept.
        target.ring(&permit, submitted_index);
        Ok(())
    })
}

/// **A completion wait whose every exit is recorded**: `Ok` returns the committed index to `Idle`,
/// any error makes the queue `WaitFailed`.
fn wait_recorded(
    usage: &QueueUseRecord,
    probe: &mut impl CompletionProbe,
    submitted_index: u64,
    timeout: Duration,
) -> io::Result<()> {
    usage.wait_through(submitted_index, || {
        wait_loop(probe, submitted_index, timeout)
    })
}

/// **The two ends of a wait's fault watch: what it reports against, and what it leaves behind**
/// (review S2).
///
/// The standing watch is read once, before the wait. It is both the mark the wait reports faults
/// against and the value the update is computed from; reading it before and still using it after is
/// sound because a commit needs `&mut self` and the queue is not `Sync`, so nothing else can touch
/// the watch while this wait runs. The wait itself is the closure, which is given that mark and
/// hands back its result and the `covered` value of the report that ended it — so both ends are
/// witnessable without a card.
fn wait_watched(
    unwaited: &Cell<Option<FaultWatch>>,
    events: &ProcessEvents,
    submitted_index: u64,
    wait: impl FnOnce(u64) -> (io::Result<()>, Option<u64>),
) -> io::Result<()> {
    let pending = unwaited.get();
    let (result, reported) = wait(wait_mark(pending, events.fault_mark()));
    let outcome = match &result {
        Ok(()) => WaitOutcome::Completed,
        Err(_) => WaitOutcome::Failed { reported },
    };
    unwaited.set(after_wait(pending, submitted_index, outcome));
    result
}

/// The completion wait itself, read through the probe.
fn wait_loop(
    probe: &mut impl CompletionProbe,
    submitted_index: u64,
    timeout: Duration,
) -> io::Result<()> {
    let deadline = probe.now() + timeout;
    loop {
        let signal_done = probe.signal()? == 0;
        if signal_done && probe.read_index()? > submitted_index {
            return Ok(());
        }
        // **A standing fault ends the wait now.** The work this queue is waiting for is never
        // going to finish, and the two minutes the deadline allows are two minutes of a card
        // whose driver is already resetting it. Asking costs one ioctl per fifty milliseconds.
        let standing = probe.standing_fault();
        if standing.is_some() || probe.now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "stopped waiting for AQL completion: submitted_index={submitted_index} read_index={} signal={} standing={}",
                    probe.read_index()?,
                    probe.signal()?,
                    standing.unwrap_or_else(|| "nothing".to_string()),
                ),
            ));
        }
        if probe.wait_slice(50)? {
            // An event wake is a hint, not a verdict. The signal write need not be visible to
            // the host yet, and the packet processor need not have retired the last packet, so
            // treating any early wake as a fault fails runs that then complete normally. Only a
            // queue that has consumed every packet and still holds a live signal after a
            // re-read has actually gone wrong; anything else is caught by the deadline.
            probe.fence();
            if probe.signal()? != 0 && probe.read_index()? > submitted_index {
                probe.yield_now();
                probe.fence();
                if probe.signal()? != 0 && probe.read_index()? > submitted_index {
                    return Err(io::Error::other(format!(
                        "the queue consumed every packet and the completion signal is still live: submitted_index={submitted_index} read_index={}",
                        probe.read_index()?
                    )));
                }
            }
        }
    }
}

/// **The destroy of a live queue, recorded**: zero settles its use record, nonzero freezes the card.
fn destroy_recorded(
    usage: QueueUseRecord,
    queue_id: u32,
    destroy: impl FnOnce(u32) -> Entered,
) -> Entered {
    usage.destroy_through(|| destroy(queue_id))
}

/// **A live queue's retirement: the recorded destroy, then its wake event settled with that exact
/// reply** (review S1).
///
/// A zero destroy returns the wake event to the pool; anything else keeps it, because a queue that
/// may still exist can still complete work whose packet names it. The settlement gets the reply
/// `DESTROY_QUEUE` entered and never a constant, which is what this seam makes witnessable without
/// a card.
fn retire_queue(
    usage: QueueUseRecord,
    queue_id: u32,
    wake: Option<LiveWake<'_>>,
    destroy: impl FnOnce(u32) -> Entered,
) {
    let reply = destroy_recorded(usage, queue_id, destroy);
    if let Some(wake) = wake {
        wake.settle(reply);
    }
}

/// One entered `DESTROY_QUEUE` of the queue whose id `CREATE_QUEUE` returned.
fn destroy_queue(kfd: &File, queue_id: u32) -> Entered {
    let mut arguments = KfdIoctlDestroyQueueArgs { queue_id, pad: 0 };
    uapi::ioctl_entered(kfd, uapi::DESTROY_QUEUE, &mut arguments)
}

impl NativeQueue {
    /// The serial the card's retention owner counts this queue under, while it lives (a
    /// diagnostic's name for it).
    pub(crate) fn serial(&self) -> Option<u64> {
        self.usage.as_ref().map(QueueUseRecord::serial)
    }

    pub fn create(context: &NativeContext) -> io::Result<Self> {
        Self::at_priority(context, 7)
    }

    /// The expert queue runs short routing work beside a large product on the same card.
    /// Give that queue the first opportunity to issue its waves. Signals still order the queues.
    pub(crate) fn create_preferred(context: &NativeContext) -> io::Result<Self> {
        Self::at_priority(context, uapi::KFD_MAX_QUEUE_PRIORITY)
    }

    fn at_priority(context: &NativeContext, priority: u32) -> io::Result<Self> {
        // **The process event set and its card first.** A queue on another card is refused before
        // this call allocates anything on that card, and on the process's first queue this opens
        // the set, so the page is allocated before the ring.
        let events =
            ProcessEvents::shared(context).map_err(|error| contextual("event creation", error))?;
        events
            .admit(context.retention(), &context.profile().bdf, |handle| {
                ProcessEvents::map_into(context, handle)
            })
            .map_err(io::Error::from)?;
        let mut ring = MemoryBuffer::allocate(context, RING_BYTES, MemoryKind::QueueRing)
            .map_err(|error| contextual("ring allocation", error))?;
        ring.zero()?;
        let mut descriptor = MemoryBuffer::allocate(context, 4096, MemoryKind::QueueControl)
            .map_err(|error| contextual("queue descriptor allocation", error))?;
        initialize_descriptor(context, &ring, &mut descriptor)?;
        let cwsr_bytes = u64::from(context.profile().cwsr_size) + CWSR_DEBUG_BYTES;
        let eop = MemoryBuffer::allocate(context, EOP_BYTES, MemoryKind::QueueEop)
            .map_err(|error| contextual("EOP allocation", error))?;
        let cwsr = MemoryBuffer::allocate(context, cwsr_bytes, MemoryKind::ContextSave)
            .map_err(|error| contextual("CWSR allocation", error))?;
        // One wake event of this queue's own, taken before the queue is registered: no packet can
        // name it yet, so a stale latch left by a previous holder is cleared here.
        let wake = events
            .take_wake(&mut KfdEventCalls::new(context.kfd()))
            .map_err(|error| contextual("event creation", error))?;
        let mut arguments = KfdIoctlCreateQueueArgs {
            ring_base_address: ring.va(),
            write_pointer_address: descriptor.va() + WRITE_POINTER_OFFSET as u64,
            read_pointer_address: descriptor.va() + READ_POINTER_OFFSET as u64,
            doorbell_offset: 0,
            ring_size: RING_BYTES as u32,
            gpu_id: context.gpu_id(),
            queue_type: uapi::KFD_QUEUE_TYPE_COMPUTE_AQL,
            queue_percentage: 100,
            queue_priority: priority,
            queue_id: 0,
            eop_buffer_address: eop.va(),
            eop_buffer_size: EOP_BYTES,
            ctx_save_restore_address: cwsr.va(),
            ctx_save_restore_size: context.profile().cwsr_size,
            ctl_stack_size: context.profile().ctl_stack_size,
            sdma_engine_id: 0,
            metadata_ring_size: 0,
        };
        let buffers = QueueBuffers {
            ring,
            descriptor,
            eop,
            cwsr,
        };
        // `Live(Creating)` immediately before the call is entered: a drain from here on refuses.
        let registration = context.retention().register_queue();
        // A nonzero return removes the entry and quarantines the four buffers with their charge;
        // the card is not frozen (ADR-0032, D1).
        let created = registration
            .created(
                uapi::ioctl_entered(context.kfd(), uapi::CREATE_QUEUE, &mut arguments),
                buffers,
            )
            .map_err(|error| contextual("CREATE_QUEUE", error))?;
        let doorbell = match Doorbell::map(context, arguments.doorbell_offset) {
            Ok(doorbell) => doorbell,
            Err(error) => {
                // Never rung: a zero destroy parks the four buffers as retirable, a nonzero one
                // quarantines them. Either way the doorbell's error is the one returned.
                let _ = created.abandon(arguments.queue_id, |id| destroy_queue(context.kfd(), id));
                return Err(error);
            }
        };
        let (
            usage,
            QueueBuffers {
                ring,
                descriptor,
                eop,
                cwsr,
            },
        ) = created.into_live();
        // diagnostic (`--diagnostics seat-trace`): which queue the card's retention owner counts,
        // by the serial the seat supply's line names a blocking queue by
        if crate::diagnostics::on(crate::diagnostics::Instrument::SeatTrace) {
            eprintln!(
                "tenta-backend-amd queue_registered gpu_id={} serial={} kind=compute diagnostic=true",
                context.gpu_id(),
                usage.serial()
            );
        }
        Ok(Self {
            context: context.clone(),
            queue_id: arguments.queue_id,
            usage: Some(usage),
            events,
            wake: Some(wake.live()),
            unwaited: Cell::new(None),
            doorbell,
            ring,
            descriptor,
            _eop: eop,
            _cwsr: cwsr,
            write_index: 0,
            _one_waiter: PhantomData,
            #[cfg(test)]
            next_signal_live: Cell::new(false),
        })
    }

    /// What takes this queue off its card and puts it back, for a test ([`turns_for_a_test`]).
    #[cfg(test)]
    pub(crate) fn turns_for_a_test(&self) -> io::Result<turns_for_a_test::Turns> {
        turns_for_a_test::Turns::of(self)
    }

    /// Where the firmware saves this queue's waves, and the bytes there. The host has no mapping of it.
    #[cfg(test)]
    pub(crate) fn saves_for_a_test(&self) -> (u64, usize) {
        (self._cwsr.va(), self.context.profile().cwsr_size as usize)
    }

    /// The id `CREATE_QUEUE` returned, for H5's printed id witness. No assertion depends on it.
    #[cfg(test)]
    pub(crate) const fn queue_id(&self) -> u32 {
        self.queue_id
    }

    /// **Names what the queue's end-of-pipe buffer is held as on the card's ledger** (ADR-0069 step 2a); the rest of the
    /// queue is host memory.
    pub(crate) fn hold_as(&mut self, holding: crate::memory::ChargedAs) {
        self._eop.hold_as(holding);
    }

    pub fn create_signal(&self) -> io::Result<CompletionSignal> {
        CompletionSignal::create(&self.context, self.events, self.own_wake()?)
    }

    /// The wake event this queue holds. `Some` for the whole life of a constructed queue.
    fn own_wake(&self) -> io::Result<EventIds> {
        self.wake
            .as_ref()
            .map(LiveWake::ids)
            .ok_or_else(|| io::Error::other("the queue has no wake event"))
    }

    pub fn trace_addresses(&self) -> (u64, u64) {
        (self.ring.va(), self.descriptor.va())
    }

    pub fn stage_unpublished(&mut self, packet: KernelDispatchPacket) -> io::Result<()> {
        self.stage_bytes(&packet.unpublished_bytes())
    }

    fn stage_bytes(&mut self, bytes: &[u8; 64]) -> io::Result<()> {
        let slot = ((self.write_index * 64) & (RING_BYTES - 1)) as usize;
        self.ring.write_u32_volatile(slot, 0)?;
        self.ring.write(slot + 4, &bytes[4..])?;
        fence(Ordering::SeqCst);
        Ok(())
    }

    pub fn publish(&mut self, packet: KernelDispatchPacket) -> io::Result<u64> {
        let index = self.publish_deferred(packet)?;
        self.commit_deferred(index)?;
        Ok(index)
    }

    /// Writes a dispatch packet and publishes it, its header last, without ringing the doorbell. A packet that would
    /// acquire beside a running dispatch is refused and nothing is written.
    pub fn publish_deferred(&mut self, packet: KernelDispatchPacket) -> io::Result<u64> {
        if crate::aql::acquires_beside_running_work(packet.header_word()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a packet without the barrier bit asks for an acquire, which would drop the caches of the dispatches \
                 still running",
            ));
        }
        self.stage_unpublished(packet)?;
        let index = self.write_index;
        let slot = ((index * 64) & (RING_BYTES - 1)) as usize;
        self.ring.write_u32_volatile(slot, packet.header_word())?;
        self.write_index += 1;
        Ok(index)
    }

    /// **A barrier-AND packet, written and published but not yet committed** (multi-GPU slice
    /// E2): the same two steps as a dispatch's, the header last.
    pub fn publish_barrier_deferred(
        &mut self,
        packet: crate::aql::BarrierAndPacket,
    ) -> io::Result<u64> {
        self.stage_bytes(&packet.unpublished_bytes())?;
        let index = self.write_index;
        let slot = ((index * 64) & (RING_BYTES - 1)) as usize;
        self.ring.write_u32_volatile(slot, packet.header_word())?;
        self.write_index += 1;
        Ok(index)
    }

    pub fn commit_deferred(&mut self, submitted_index: u64) -> io::Result<()> {
        let Some(usage) = self.usage.as_ref() else {
            return Err(io::Error::other("the queue has no use record"));
        };
        // The mark, before the record: every fault consumed from here on is reported to this
        // commit's wait. A commit the index check refuses discards it and leaves no watch.
        let mark = self.events.fault_mark();
        commit_recorded(
            usage,
            &mut LiveCommit {
                descriptor: &mut self.descriptor,
                doorbell: &self.doorbell,
                watch: CommitWatch::new(&self.unwaited, mark, submitted_index),
            },
            submitted_index,
            self.write_index,
        )
    }

    pub fn read_index(&self) -> io::Result<u64> {
        self.descriptor.read_u64_volatile(READ_POINTER_OFFSET)
    }

    pub fn wait_completion(
        &self,
        signal: &CompletionSignal,
        submitted_index: u64,
        timeout: Duration,
    ) -> io::Result<()> {
        self.wait_completion_counting(signal, submitted_index, timeout, None)
    }

    /// **Arms the controls' fault hook on this queue** (never a GPU fault): its next completion
    /// wait reads the completion signal as still live, so the real wait (its recorded exit and its
    /// fault watch included) answers timed out at its deadline and the queue's use record is left
    /// `WaitFailed` exactly as a production timeout leaves it, whether or not the batch has already
    /// finished. Consumed by that one wait.
    #[cfg(test)]
    pub(crate) fn read_next_signal_live_for_a_test(&self) {
        self.next_signal_live.set(true);
    }

    /// Whether the card has taken every packet of this queue.
    #[cfg(test)]
    pub(crate) fn ran_dry_for_a_test(&self) -> io::Result<bool> {
        Ok(self.read_index()? >= self.write_index)
    }

    /// [`Self::wait_completion`], counting the wake slices a card check asks for.
    #[cfg(test)]
    pub(crate) fn wait_completion_counted(
        &self,
        signal: &CompletionSignal,
        submitted_index: u64,
        timeout: Duration,
        slices: &Cell<SliceCounts>,
    ) -> io::Result<()> {
        self.wait_completion_counting(signal, submitted_index, timeout, Some(slices))
    }

    fn wait_completion_counting(
        &self,
        signal: &CompletionSignal,
        submitted_index: u64,
        timeout: Duration,
        slices: Option<&Cell<SliceCounts>>,
    ) -> io::Result<()> {
        let Some(usage) = self.usage.as_ref() else {
            return Err(io::Error::other("the queue has no use record"));
        };
        require_own_signal(signal.wake, self.wake.as_ref().map(LiveWake::ids))?;
        wait_watched(&self.unwaited, self.events, submitted_index, |fault_seen| {
            let mut probe = LiveProbe {
                queue: self,
                signal,
                fault_seen,
                reported: None,
                slices,
                #[cfg(test)]
                signal_live: self.next_signal_live.take(),
            };
            let result = wait_recorded(usage, &mut probe, submitted_index, timeout);
            (result, probe.reported)
        })
    }

    pub fn wait_unsubmitted_timeout(
        &self,
        signal: &CompletionSignal,
        timeout: Duration,
    ) -> io::Result<()> {
        require_own_signal(signal.wake, self.wake.as_ref().map(LiveWake::ids))?;
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if signal.value()? == 0 {
                return Err(io::Error::other(
                    "unsubmitted signal completed unexpectedly",
                ));
            }
            let _ = self.events.wait_wake(
                self.own_wake()?,
                &mut KfdEventCalls::new(self.context.kfd()),
                1,
            )?;
        }
        Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "expected timeout for an unsubmitted signal",
        ))
    }
}

impl Drop for NativeQueue {
    fn drop(&mut self) {
        // Sent from every live state. The destroy outcome is recorded before the fields drop, so
        // the ring, descriptor, EOP and CWSR buffers park only after it, and the doorbell window is
        // unmapped after the destroy, as it always was.
        if let Some(usage) = self.usage.take() {
            let kfd = self.context.kfd();
            retire_queue(usage, self.queue_id, self.wake.take(), |id| {
                destroy_queue(kfd, id)
            });
        }
    }
}

fn initialize_descriptor(
    context: &NativeContext,
    ring: &MemoryBuffer,
    descriptor: &mut MemoryBuffer,
) -> io::Result<()> {
    descriptor.zero()?;
    descriptor.write_u32_volatile(QUEUE_TYPE_OFFSET, 0)?;
    descriptor.write_u32_volatile(FEATURES_OFFSET, 1)?;
    descriptor.write_u64_volatile(BASE_ADDRESS_OFFSET, ring.va())?;
    descriptor.write_u32_volatile(QUEUE_SIZE_OFFSET, (RING_BYTES / 64) as u32)?;
    descriptor.write_u64_volatile(QUEUE_ID_OFFSET, u64::MAX)?;
    descriptor.write_u64_volatile(WRITE_POINTER_OFFSET, 0)?;
    descriptor.write_u32_volatile(
        GROUP_APERTURE_HI_OFFSET,
        (context.apertures().lds_base >> 32) as u32,
    )?;
    descriptor.write_u32_volatile(
        PRIVATE_APERTURE_HI_OFFSET,
        (context.apertures().scratch_base >> 32) as u32,
    )?;
    let compute_units = context.profile().simd_count / context.profile().simd_per_cu;
    descriptor.write_u32_volatile(MAX_CU_ID_OFFSET, compute_units - 1)?;
    descriptor.write_u32_volatile(
        MAX_WAVE_ID_OFFSET,
        context.profile().simd_per_cu * context.profile().max_waves_per_simd - 1,
    )?;
    descriptor.write_u64_volatile(READ_POINTER_OFFSET, 0)?;
    descriptor.write_u32_volatile(READ_POINTER_FIELD_BASE_OFFSET, READ_POINTER_OFFSET as u32)?;
    descriptor.write_u32_volatile(QUEUE_PROPERTIES_OFFSET, 0x02)
}

fn contextual(operation: &str, error: io::Error) -> io::Error {
    io::Error::new(error.kind(), format!("{operation}: {error}"))
}

#[cfg_attr(
    not(target_os = "linux"),
    allow(dead_code, unused_imports, unused_variables, unused_mut)
)]
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    #[test]
    fn descriptor_offsets_fit_in_the_first_page() {
        for offset in [
            QUEUE_TYPE_OFFSET,
            FEATURES_OFFSET,
            BASE_ADDRESS_OFFSET,
            QUEUE_SIZE_OFFSET,
            QUEUE_ID_OFFSET,
            WRITE_POINTER_OFFSET,
            READ_POINTER_OFFSET,
            QUEUE_PROPERTIES_OFFSET,
        ] {
            assert!(offset + 8 <= 4096);
        }
    }

    // ---- ADR-0032 producer witnesses ----

    use crate::memory::retention::tests::{
        ScriptedNativeCalls, buffer, live_queue, owner, queue_buffers,
    };
    use crate::memory::retention::{
        AllocationRetention, DrainOutcome, QueueEntry, QueueUseState, RetentionSnapshot,
    };
    use std::sync::Arc;

    fn only_queue(snapshot: &RetentionSnapshot) -> Option<QueueEntry> {
        snapshot.queues.first().map(|(_, entry)| *entry)
    }

    /// **W23 (descriptor rule, D6, L3): outside tests the queue descriptor is written only by
    /// `initialize_descriptor` and by `LiveCommit::write_pointer`, and lent by `&mut` only to them.**
    ///
    /// It is what "the write pointer stays 0 on a queue that was never rung" rests on. The rule is
    /// on every writer call, not on a constant name, and `memory/retention.rs` — which owns the
    /// quarantined descriptor — must write none.
    ///
    /// **Mutation.** Leave `descriptor.zero()` in `create`; write the write pointer outside the
    /// permit (for example in `publish_deferred`); add a `zero_range` in `wait_completion`; lend
    /// `&mut self.descriptor` elsewhere: this fails.
    #[test]
    fn w23_the_descriptor_is_written_only_before_create_and_under_a_permit() {
        fn production(text: &str) -> String {
            let opening = format!("{} {{", "mod tests");
            let lines: Vec<&str> = text.lines().collect();
            let cut = lines
                .windows(2)
                .position(|pair| {
                    pair[0].trim() == "#[cfg(test)]" && pair[1].trim_start().starts_with(&opening)
                })
                .unwrap_or(lines.len());
            lines[..cut].concat().split_whitespace().collect()
        }
        /// The byte range of the body of the first `fn name(` at or after `from`.
        fn body(text: &str, signature: &str, from: usize) -> (usize, usize) {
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
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/src/");
        let queue = production(
            &std::fs::read_to_string(format!("{root}queue/mod.rs")).expect("queue/mod.rs"),
        );
        let retention = production(
            &std::fs::read_to_string(format!("{root}memory/retention.rs"))
                .expect("memory/retention.rs"),
        );

        let initialize = body(&queue, &format!("fn{}(", "initialize_descriptor"), 0);
        let live_commit = queue
            .find(&format!("impl{}for{}", "CommitTarget", "LiveCommit"))
            .expect("the live commit target");
        let write_pointer = body(&queue, &format!("fn{}(", "write_pointer"), live_commit);
        let writer = format!("{}.", "descriptor");
        for (text, name, allowed) in [
            (&queue, "queue/mod.rs", vec![initialize, write_pointer]),
            (&retention, "memory/retention.rs", vec![]),
        ] {
            for (at, _) in text.match_indices(writer.as_str()) {
                let after = &text[at + writer.len()..];
                if !(after.starts_with("write") || after.starts_with("zero")) {
                    continue;
                }
                assert!(
                    allowed.iter().any(|(start, end)| *start < at && at < *end),
                    "{name}: the descriptor is written outside `initialize_descriptor` and \
                     `LiveCommit::write_pointer`: `{}`",
                    &text[at..(at + 48).min(text.len())]
                );
            }
        }

        let lend_local = format!("&mut{}", "descriptor");
        let lend_field = format!("&mutself.{}", "descriptor");
        assert_eq!(queue.matches(lend_local.as_str()).count(), 1);
        assert!(
            queue.contains(&format!(
                "{}(context,&ring,{lend_local})",
                "initialize_descriptor"
            )),
            "`&mut descriptor` is lent to something other than `initialize_descriptor`"
        );
        assert_eq!(queue.matches(lend_field.as_str()).count(), 1);
        assert!(
            queue.contains(&format!("{}{{descriptor:{lend_field}", "LiveCommit")),
            "`&mut self.descriptor` is lent to something other than the live commit"
        );
        let borrowed = format!("descriptor:&'a{}", "mutMemoryBuffer");
        assert_eq!(queue.matches(borrowed.as_str()).count(), 1);
        assert!(queue.contains(&format!("struct{}<'a>{{{borrowed}", "LiveCommit")));
        for needle in [&lend_local, &lend_field, &borrowed] {
            assert!(
                !retention.contains(needle.as_str()),
                "memory/retention.rs lends the descriptor: `{needle}`"
            );
        }
    }

    /// **R3 (review F3, sibling of W23): outside tests the doorbell mapping is written only by
    /// `Doorbell::ring`, which only `LiveCommit::ring` calls.**
    ///
    /// `ring` is the only doorbell write that needs a `CommitPermit`; a raw store to the mapping
    /// anywhere else would reach the device without a recorded commit. The doorbell is a private
    /// type of this file, so this file is the whole census. Four rules, on the production source
    /// with whitespace removed:
    ///
    /// 1. every raw pointer store (`write_volatile`, `write_unaligned`, `ptr::write`, the copy and
    ///    `write_bytes` families) lies inside `Doorbell::ring`;
    /// 2. the mapping's `address` field is read only inside `Doorbell::ring` and `Doorbell::drop`;
    /// 3. the queue's `doorbell` field is used only by `LiveCommit::ring` and lent only to the live
    ///    commit in `commit_deferred`, and `ring` is called once;
    /// 4. `Doorbell` derives nothing that copies the mapping.
    ///
    /// **Mutation.** A raw `write_volatile` to the doorbell address in `publish_deferred`; a store
    /// through `*` to that address; a second `Doorbell` method that writes; `Clone` on `Doorbell`:
    /// this fails.
    #[test]
    fn r3_the_doorbell_is_written_only_by_ring_under_a_permit() {
        use crate::memory::retention::tests::{body_after, production_sources};
        let queue: String = production_sources()
            .into_iter()
            .find(|(name, _)| name == "queue/mod.rs")
            .map(|(_, text)| text.split_whitespace().collect())
            .expect("queue/mod.rs is a crate source");
        let inside = |ranges: &[(usize, usize)], at: usize| {
            ranges.iter().any(|(start, end)| *start < at && at < *end)
        };
        let doorbell = queue.find("implDoorbell{").expect("the doorbell impl");
        let ring = body_after(&queue, "fnring(", doorbell);
        let drop = body_after(
            &queue,
            "fndrop(",
            queue
                .find("implDropforDoorbell{")
                .expect("the doorbell drop"),
        );
        let live_commit = queue
            .find("implCommitTargetforLiveCommit")
            .expect("the live commit target");
        let live_ring = body_after(&queue, "fnring(", live_commit);
        let commit_deferred = body_after(&queue, "pubfncommit_deferred(", 0);

        // 1. Raw stores.
        for primitive in [
            "write_volatile(",
            "write_unaligned(",
            "ptr::write(",
            ".write(",
            "copy_nonoverlapping(",
            "copy_from(",
            "copy_to(",
            "write_bytes(",
        ] {
            for (at, _) in queue.match_indices(primitive) {
                // `MemoryBuffer::write` is a bounds-checked buffer write, not a pointer store.
                if primitive == ".write(" && queue[..at].ends_with("self.ring") {
                    continue;
                }
                assert!(
                    inside(&[ring], at),
                    "queue/mod.rs: a raw store outside `Doorbell::ring`: `{}`",
                    &queue[at.saturating_sub(48)..(at + 48).min(queue.len())]
                );
            }
        }

        // 2. The mapping's address.
        for (at, _) in queue.match_indices(".address") {
            assert!(
                inside(&[ring, drop], at),
                "queue/mod.rs: the doorbell address is read outside `ring` and `drop`: `{}`",
                &queue[at.saturating_sub(48)..(at + 48).min(queue.len())]
            );
        }

        // 3. The queue's doorbell field and the one call of `ring`.
        let uses: Vec<usize> = queue
            .match_indices(".doorbell")
            .filter(|(at, needle)| !queue[at + needle.len()..].starts_with('_'))
            .map(|(at, _)| at)
            .collect();
        assert_eq!(
            uses.len(),
            2,
            "the doorbell field is used {} times",
            uses.len()
        );
        assert!(
            queue[uses[0]..].starts_with(".doorbell.ring(permit,submitted_index);")
                && inside(&[live_ring], uses[0]),
            "the doorbell is rung outside `LiveCommit::ring`"
        );
        assert!(
            queue[..uses[1]].ends_with("LiveCommit{descriptor:&mutself.descriptor,doorbell:&self")
                && inside(&[commit_deferred], uses[1]),
            "the doorbell is lent to something other than the live commit"
        );
        assert_eq!(queue.matches(".ring(permit,").count(), 1);

        // 4. Nothing copies the mapping.
        assert!(
            queue.contains("#[derive(Debug)]structDoorbell{"),
            "`Doorbell` derives more than `Debug`"
        );
    }

    /// **W24: a queue is destroyed by the id `CREATE_QUEUE` returned, whatever its value** (F1).
    ///
    /// **Mutation.** A `queue_id != 0` guard in `destroy_recorded` or in `abandon`: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w24_a_queue_whose_id_is_zero_is_destroyed_like_any_other() {
        for id in [0, u32::MAX] {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            let (usage, _buffers) = live_queue(&owner, &scripted);
            let mut asked = Vec::new();
            destroy_recorded(usage, id, |given| {
                asked.push(given);
                Entered::Returned
            });
            assert_eq!(asked, vec![id]);
            assert_eq!(
                only_queue(&owner.snapshot()),
                None,
                "id {id}: the entry was kept"
            );
        }
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let created = owner
            .register_queue()
            .created(Entered::Returned, queue_buffers(&owner, &scripted))
            .expect("a created queue");
        let mut asked = Vec::new();
        created.abandon(0, |given| {
            asked.push(given);
            Entered::Returned
        });
        assert_eq!(asked, vec![0]);
        assert_eq!(only_queue(&owner.snapshot()), None);
    }

    /// A commit target that records what it was asked and what the owner said at that moment.
    struct ScriptedCommit<'a> {
        owner: &'a Arc<AllocationRetention>,
        scripted: &'a ScriptedNativeCalls,
        calls: Vec<String>,
        seen: Vec<(Option<QueueEntry>, DrainOutcome)>,
    }

    impl ScriptedCommit<'_> {
        fn observe(&mut self) {
            let entry = only_queue(&self.owner.snapshot());
            let outcome = self
                .owner
                .retire_parked_with(&mut self.scripted.retirement());
            self.seen.push((entry, outcome));
        }
    }

    impl CommitTarget for ScriptedCommit<'_> {
        fn fence(&mut self) {
            self.calls.push("fence".to_owned());
        }

        fn write_pointer(
            &mut self,
            _permit: &CommitPermit<'_>,
            write_index: u64,
        ) -> io::Result<()> {
            self.calls.push(format!("write_pointer({write_index})"));
            self.observe();
            Ok(())
        }

        fn ring(&mut self, _permit: &CommitPermit<'_>, submitted_index: u64) {
            self.calls.push(format!("ring({submitted_index})"));
            self.observe();
        }
    }

    /// **W25: a commit is recorded before the write pointer or the doorbell is touched** (F3).
    ///
    /// **Mutation.** Record `Committed` after the ring (a compile error through `CommitPermit`, or
    /// this assertion); ring before the write pointer; check the index after recording: this
    /// fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w25_a_commit_is_recorded_before_the_device_can_see_it() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let (usage, _buffers) = live_queue(&owner, &scripted);
        drop(buffer(&owner, &scripted, 4096, MemoryKind::DeviceData));
        let mut target = ScriptedCommit {
            owner: &owner,
            scripted: &scripted,
            calls: Vec::new(),
            seen: Vec::new(),
        };
        commit_recorded(&usage, &mut target, 6, 7).expect("a commit");
        assert_eq!(
            target.calls,
            vec!["fence", "write_pointer(7)", "fence", "ring(6)"]
        );
        let blocked = DrainOutcome::NotQuiescent {
            creating: 0,
            committed: 1,
            wait_failed: 0,
            frozen: 0,
        };
        let committed = Some(QueueEntry::Live(QueueUseState::Committed { through: 6 }));
        assert_eq!(
            target.seen,
            vec![(committed, blocked), (committed, blocked)]
        );

        // A mismatched index is refused with today's message, before anything is recorded.
        let (owner, scripted) = (self::owner(), ScriptedNativeCalls::default());
        let (usage, _buffers) = live_queue(&owner, &scripted);
        let mut target = ScriptedCommit {
            owner: &owner,
            scripted: &scripted,
            calls: Vec::new(),
            seen: Vec::new(),
        };
        let error = commit_recorded(&usage, &mut target, 6, 9).expect_err("a stale commit");
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(
            error.to_string(),
            "deferred queue commit does not end at the current write index"
        );
        assert!(target.calls.is_empty());
        assert_eq!(
            only_queue(&owner.snapshot()),
            Some(QueueEntry::Live(QueueUseState::Idle))
        );
        usage.destroy_through(|| Entered::Returned);
    }

    /// A probe that answers from a script and fails the test on any read it was not given.
    #[derive(Default)]
    struct ScriptedProbe {
        signals: VecDeque<io::Result<u64>>,
        reads: VecDeque<io::Result<u64>>,
        faults: VecDeque<Option<String>>,
        slices: VecDeque<io::Result<bool>>,
        clock: VecDeque<Instant>,
        yields: usize,
    }

    impl CompletionProbe for ScriptedProbe {
        fn signal(&mut self) -> io::Result<u64> {
            self.signals.pop_front().expect("a scripted signal read")
        }

        fn read_index(&mut self) -> io::Result<u64> {
            self.reads.pop_front().expect("a scripted read-index read")
        }

        fn standing_fault(&mut self) -> Option<String> {
            self.faults.pop_front().expect("a scripted fault read")
        }

        fn wait_slice(&mut self, timeout_ms: u32) -> io::Result<bool> {
            assert_eq!(timeout_ms, 50);
            self.slices.pop_front().expect("a scripted wait slice")
        }

        fn fence(&mut self) {}

        fn yield_now(&mut self) {
            self.yields += 1;
        }

        fn now(&mut self) -> Instant {
            self.clock.pop_front().expect("a scripted clock read")
        }
    }

    /// **W26: every exit of the completion wait is recorded** (F3).
    ///
    /// **Mutation.** Move any read or exit outside `wait_through` (a partial wrap); record before the
    /// loop ends; return `Ok` before recording: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w26_every_exit_of_the_wait_is_recorded() {
        let start = Instant::now();
        let later = start + Duration::from_secs(1);
        let timeout = Duration::from_millis(500);
        let failed = |message: &'static str| Err::<u64, _>(io::Error::other(message));
        let committed = |index: u64| QueueEntry::Live(QueueUseState::Committed { through: index });
        let wait_failed =
            |index: u64| QueueEntry::Live(QueueUseState::WaitFailed { through: index });
        struct Case {
            name: &'static str,
            probe: ScriptedProbe,
            expected: Result<(), (io::ErrorKind, String)>,
        }
        let cases = vec![
            Case {
                name: "the first signal read fails",
                probe: ScriptedProbe {
                    clock: [start].into(),
                    signals: [failed("signal unreadable")].into(),
                    ..ScriptedProbe::default()
                },
                expected: Err((io::ErrorKind::Other, "signal unreadable".to_owned())),
            },
            Case {
                name: "the first read-index read fails",
                probe: ScriptedProbe {
                    clock: [start].into(),
                    signals: [Ok(0)].into(),
                    reads: [failed("read index unreadable")].into(),
                    ..ScriptedProbe::default()
                },
                expected: Err((io::ErrorKind::Other, "read index unreadable".to_owned())),
            },
            Case {
                name: "a standing fault",
                probe: ScriptedProbe {
                    clock: [start].into(),
                    signals: [Ok(1), Ok(1)].into(),
                    reads: [Ok(3)].into(),
                    faults: [Some("memory fault at 0x10".to_owned())].into(),
                    ..ScriptedProbe::default()
                },
                expected: Err((
                    io::ErrorKind::TimedOut,
                    "stopped waiting for AQL completion: submitted_index=2 read_index=3 signal=1 \
                     standing=memory fault at 0x10"
                        .to_owned(),
                )),
            },
            Case {
                name: "the deadline",
                probe: ScriptedProbe {
                    clock: [start, later].into(),
                    signals: [Ok(1), Ok(1)].into(),
                    reads: [Ok(2)].into(),
                    faults: [None].into(),
                    ..ScriptedProbe::default()
                },
                expected: Err((
                    io::ErrorKind::TimedOut,
                    "stopped waiting for AQL completion: submitted_index=2 read_index=2 signal=1 \
                     standing=nothing"
                        .to_owned(),
                )),
            },
            Case {
                name: "the wait slice fails",
                probe: ScriptedProbe {
                    clock: [start, start].into(),
                    signals: [Ok(1)].into(),
                    faults: [None].into(),
                    slices: [Err(io::Error::other("KFD WAIT_EVENTS returned an error"))].into(),
                    ..ScriptedProbe::default()
                },
                expected: Err((
                    io::ErrorKind::Other,
                    "KFD WAIT_EVENTS returned an error".to_owned(),
                )),
            },
            Case {
                name: "every packet consumed and the signal still live",
                probe: ScriptedProbe {
                    clock: [start, start].into(),
                    signals: [Ok(1), Ok(1), Ok(1)].into(),
                    reads: [Ok(3), Ok(3), Ok(3)].into(),
                    faults: [None].into(),
                    slices: [Ok(true)].into(),
                    ..ScriptedProbe::default()
                },
                expected: Err((
                    io::ErrorKind::Other,
                    "the queue consumed every packet and the completion signal is still live: \
                     submitted_index=2 read_index=3"
                        .to_owned(),
                )),
            },
            Case {
                name: "a read inside an error message fails",
                probe: ScriptedProbe {
                    clock: [start, later].into(),
                    signals: [Ok(1)].into(),
                    reads: [failed("read index unreadable in the message")].into(),
                    faults: [None].into(),
                    ..ScriptedProbe::default()
                },
                expected: Err((
                    io::ErrorKind::Other,
                    "read index unreadable in the message".to_owned(),
                )),
            },
            Case {
                name: "success after one slice",
                probe: ScriptedProbe {
                    clock: [start, start].into(),
                    signals: [Ok(1), Ok(0), Ok(0)].into(),
                    reads: [Ok(3)].into(),
                    faults: [None].into(),
                    slices: [Ok(true)].into(),
                    ..ScriptedProbe::default()
                },
                expected: Ok(()),
            },
        ];
        for mut case in cases {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            let (usage, _buffers) = live_queue(&owner, &scripted);
            usage.commit_through(2, |_| Ok(())).expect("a commit");
            assert_eq!(only_queue(&owner.snapshot()), Some(committed(2)));
            let result = wait_recorded(&usage, &mut case.probe, 2, timeout);
            let (state, after) = (only_queue(&owner.snapshot()), &case.probe);
            match (&case.expected, result) {
                (Ok(()), Ok(())) => assert_eq!(
                    state,
                    Some(QueueEntry::Live(QueueUseState::Idle)),
                    "{}",
                    case.name
                ),
                (Err((kind, message)), Err(error)) => {
                    assert_eq!(error.kind(), *kind, "{}", case.name);
                    assert_eq!(error.to_string(), *message, "{}", case.name);
                    assert_eq!(state, Some(wait_failed(2)), "{}", case.name);
                }
                (expected, result) => {
                    panic!("{}: expected {expected:?}, got {result:?}", case.name)
                }
            }
            assert!(
                after.signals.is_empty()
                    && after.reads.is_empty()
                    && after.slices.is_empty()
                    && after.faults.is_empty()
                    && after.clock.is_empty(),
                "{}: the wait did not read everything its exit reads",
                case.name
            );
            usage.destroy_through(|| Entered::Returned);
        }
    }

    // ---- ADR-0033 producer witnesses ----

    /// The production source of one file, whitespace removed, with its test modules cut.
    fn normalized(name: &str) -> String {
        use crate::memory::retention::tests::production_sources;
        production_sources()
            .into_iter()
            .find(|(each, _)| each == name)
            .map(|(_, text)| text.split_whitespace().collect())
            .unwrap_or_else(|| panic!("{name} is a crate source"))
    }

    /// The same, with every line comment cut, so a statement order can be read exactly.
    fn code(name: &str) -> String {
        use crate::memory::retention::tests::production_sources;
        production_sources()
            .into_iter()
            .find(|(each, _)| each == name)
            .map(|(_, text)| {
                text.lines()
                    .map(|line| line.split("//").next().unwrap_or(""))
                    .collect::<Vec<&str>>()
                    .join("\n")
                    .split_whitespace()
                    .collect()
            })
            .unwrap_or_else(|| panic!("{name} is a crate source"))
    }

    fn only(text: &str, needle: &str) -> usize {
        let found: Vec<usize> = text.match_indices(needle).map(|(at, _)| at).collect();
        assert_eq!(found.len(), 1, "`{needle}` occurs {} times", found.len());
        found[0]
    }

    /// **EV7 (census): a completion signal's two device words come from `completion_words`, and it
    /// remembers the event it names.**
    ///
    /// **Mutation.** Write the mailbox or the trigger from anything else; drop the stored event:
    /// this fails.
    #[test]
    fn ev7_a_signal_holds_only_its_own_wake_events_words() {
        use crate::memory::retention::tests::body_after;
        let queue = normalized("queue/mod.rs");
        let (start, end) = body_after(
            &queue,
            &format!("fn{}(", "create"),
            queue
                .find("implCompletionSignal{")
                .expect("the signal impl"),
        );
        let body = &queue[start..end];
        assert!(
            body.contains(&format!(
                "letwords={}(events.page_va(),wake);",
                "completion_words"
            )),
            "the signal's words do not come from `completion_words`: {body}"
        );
        assert!(body.contains("write_u64_volatile(16,words.mailbox)?;"));
        assert!(body.contains("write_u32_volatile(24,words.trigger)?;"));
        assert!(
            body.contains("Ok(Self{buffer,wake})"),
            "the signal does not remember its event"
        );
        assert_eq!(queue.matches("write_u64_volatile(16,").count(), 1);
        assert_eq!(queue.matches("write_u32_volatile(24,").count(), 1);
        assert_eq!(
            only(&queue, &format!("{}(", "completion_words")),
            start
                + body
                    .find(&format!("{}(", "completion_words"))
                    .expect("the call")
        );
    }

    /// **EV13: the queue wiring is in the order the event-set design states.**
    ///
    /// **Mutation.** Read the fault mark at the wait instead of the commit; wait on a fault event;
    /// put the admission behind the first allocation or through `contextual`; take the wake event
    /// after `register_queue`; drop the signal check; set the watch outside `CommitWatch::enter`;
    /// forget the report's `covered`; do the watch plumbing or the retirement anywhere but the two
    /// seams `wait_watched` and `retire_queue`, which EV15(g) and EV6b witness: this fails.
    #[test]
    fn ev13_the_queue_wiring_follows_the_event_set_design() {
        use crate::memory::retention::tests::body_after;
        let queue = code("queue/mod.rs");
        let events = code("queue/events.rs");
        let inside = |(start, end): (usize, usize), at: usize| start < at && at < end;

        // Neither entry may allocate before the common constructor admits the card.
        for (entry, priority) in [
            ("pubfncreate", "7"),
            (
                "pub(crate)fncreate_preferred",
                "uapi::KFD_MAX_QUEUE_PRIORITY",
            ),
        ] {
            let (start, end) = body_after(&queue, &format!("{entry}(context:&NativeContext)"), 0);
            assert_eq!(
                &queue[start + 1..end],
                format!("Self::at_priority(context,{priority})")
            );
        }
        let create = body_after(
            &queue,
            "fnat_priority(context:&NativeContext,priority:u32)",
            0,
        );
        let body = &queue[create.0..create.1];
        assert!(body.contains("queue_priority:priority,"));
        let first_allocation = body
            .find("MemoryBuffer::allocate(")
            .expect("the first buffer");
        let shared = body.find("ProcessEvents::shared(").expect("the shared set");
        let admit = body.find(&format!(".{}(", "admit")).expect("the admission");
        let ends = admit + body[admit..].find(';').expect("the admission ends") + 1;
        assert!(
            shared < first_allocation && admit < first_allocation,
            "the event set is opened after an allocation"
        );
        assert_eq!(
            &body[admit..ends],
            ".admit(context.retention(),&context.profile().bdf,|handle|{ProcessEvents::map_into(context,handle)}).map_err(io::Error::from)?;",
            "the admission is not the typed refusal, before any allocation"
        );
        let take_wake = body
            .find(&format!(
                ".{}(&mut{}::new(context.kfd()))",
                "take_wake", "KfdEventCalls"
            ))
            .expect("the wake lease");
        let last_allocation = body
            .rfind("MemoryBuffer::allocate(")
            .expect("the last buffer");
        let register = body.find("register_queue()").expect("the registration");
        assert!(
            last_allocation < take_wake && take_wake < register,
            "the wake event is not leased between the buffers and the registration"
        );
        let live = only(&queue, &format!(".{}()", "live"));
        assert!(
            inside(create, live) && queue[..live].ends_with("wake:Some(wake"),
            "the lease is made live somewhere else"
        );
        assert!(create.0 + body.find("into_live()").expect("into_live") < live);

        // commit: the mark before the record, the watch under the permit.
        let commit = body_after(&queue, &format!("pubfn{}(", "commit_deferred"), 0);
        let mark = queue[commit.0..commit.1]
            .find("self.events.fault_mark();")
            .expect("the mark");
        let recorded = queue[commit.0..commit.1]
            .find("commit_recorded(")
            .expect("the record");
        assert!(mark < recorded, "the fault mark is read after the record");
        let watch = only(
            &queue,
            &format!(
                "{}::new(&self.unwaited,mark,submitted_index)",
                "CommitWatch"
            ),
        );
        assert!(
            inside(commit, watch),
            "the watch is constructed outside `commit_deferred`"
        );
        assert!(
            queue.contains("LiveCommit{descriptor:&mutself.descriptor,doorbell:&self.doorbell,watch:CommitWatch::new(&self.unwaited,mark,submitted_index),}"),
            "the watch is not the live commit's third field"
        );
        let write_pointer = body_after(
            &queue,
            &format!("fn{}(", "write_pointer"),
            queue
                .find("implCommitTargetforLiveCommit")
                .expect("the live commit"),
        );
        assert!(
            queue[write_pointer.0..].starts_with("{self.watch.enter(permit);"),
            "the watch is not applied first, under the permit: {}",
            &queue[write_pointer.0..write_pointer.0 + 80]
        );
        assert!(
            write_pointer.0
                < queue[write_pointer.0..write_pointer.1]
                    .find("descriptor.write_u64_volatile(")
                    .expect("the write")
                    + write_pointer.0
        );
        let enter = body_after(
            &queue,
            &format!("fn{}(&self,_entered:&CommitPermit<'_>)", "enter"),
            0,
        );
        assert!(
            inside(enter, only(&queue, &format!("{}(", "watch_commit"))),
            "`watch_commit` is called outside `CommitWatch::enter`"
        );
        let updates: Vec<usize> = queue
            .match_indices("unwaited.set(")
            .map(|(at, _)| at)
            .collect();
        assert_eq!(
            updates.len(),
            2,
            "the fault watch is written {} times",
            updates.len()
        );
        assert!(
            inside(enter, updates[0]),
            "the first write of the watch is outside `CommitWatch::enter`"
        );

        // wait: the signal check, then the whole watch plumbing through the one seam.
        let wait = body_after(&queue, &format!("fn{}(", "wait_completion_counting"), 0);
        let body = &queue[wait.0..wait.1];
        let refusal = body.find("require_own_signal(").expect("the signal check");
        let watched = body
            .find(&format!(
                "{}(&self.unwaited,self.events,submitted_index,|fault_seen|{{",
                "wait_watched"
            ))
            .expect("the watched wait");
        assert!(
            refusal < watched,
            "the wait is not in the stated order: the signal check does not come first"
        );
        assert!(
            body.contains(
                "letresult=wait_recorded(usage,&mutprobe,submitted_index,timeout);(result,probe.reported)})"
            ),
            "the wait does not hand its result and its report back to the seam: {body}"
        );
        // the seam: the standing watch read once, given to the wait, and its update stored back.
        let seam = body_after(&queue, &format!("fn{}(", "wait_watched"), 0);
        let body = &queue[seam.0..seam.1];
        let pending = body
            .find(&format!("let{}=unwaited.get();", "pending"))
            .expect("the standing watch");
        let wait_mark = body
            .find("wait(wait_mark(pending,events.fault_mark()))")
            .expect("the mark");
        let after = body
            .find("unwaited.set(after_wait(pending,submitted_index,outcome));")
            .expect("the update");
        assert!(
            pending < wait_mark && wait_mark < after,
            "the seam is not in the stated order"
        );
        assert!(
            body.contains("WaitOutcome::Failed{reported},"),
            "the outcome does not carry the report"
        );
        assert!(
            inside(seam, updates[1]),
            "the second write of the watch is outside `wait_watched`"
        );
        assert_eq!(
            queue.matches(&format!("{}(", "wait_watched")).count()
                - queue.matches(&format!("fn{}(", "wait_watched")).count(),
            1,
            "`wait_watched` is called somewhere else too"
        );
        assert_eq!(
            queue.matches("wait_recorded(").count()
                - queue.matches(&format!("fn{}(", "wait_recorded")).count(),
            1
        );
        assert!(
            queue.contains("self.wait_completion_counting(signal,submitted_index,timeout,None)"),
            "`wait_completion` does not run the counted body"
        );

        // probe: this queue's own events, and the report's `covered` kept.
        let live_probe = queue
            .find("implCompletionProbeforLiveProbe")
            .expect("the live probe");
        let probe = body_after(
            &queue,
            &format!("fn{}(&mutself)->Option<String>", "standing_fault"),
            live_probe,
        );
        let body = &queue[probe.0..probe.1];
        assert!(
            body.contains("self.fault_seen,")
                && body.contains("self.reported=Some(fault.covered);"),
            "the probe does not record what its report covered"
        );
        let slice = body_after(
            &queue,
            &format!("fn{}(&mutself,timeout_ms:u32)", "wait_slice"),
            live_probe,
        );
        assert!(
            queue[slice.0..slice.1].contains("self.queue.events.wait_wake(self.queue.own_wake()?,"),
            "the wait slice does not name this queue's own wake event"
        );
        let unsubmitted = body_after(&queue, &format!("pubfn{}(", "wait_unsubmitted_timeout"), 0);
        let body = &queue[unsubmitted.0..unsubmitted.1];
        assert!(
            body.starts_with("{require_own_signal("),
            "the unsubmitted wait does not check the signal first"
        );
        assert!(
            body.contains("self.events.wait_wake(self.own_wake()?,"),
            "the unsubmitted wait does not name this queue's own wake event"
        );
        let wake_wait = body_after(&events, &format!("pub(super)fn{}(", "wait_wake"), 0);
        assert!(
            events[wake_wait.0..wake_wait.1].contains("calls.wait(wake,timeout_ms,false)?"),
            "`wait_wake` waits on something other than the event it was given"
        );

        // drop: the whole retirement is the one seam, and only it settles a wake event.
        let queue_drop = body_after(
            &queue,
            &format!("fn{}(&mutself)", "drop"),
            queue
                .find("implDropforNativeQueue{")
                .expect("the queue's drop"),
        );
        assert!(
            queue[queue_drop.0..queue_drop.1].contains(&format!(
                "{}(usage,self.queue_id,self.wake.take(),|id|{{destroy_queue(kfd,id)}});",
                "retire_queue"
            )),
            "the queue is retired outside `retire_queue`: {}",
            &queue[queue_drop.0..queue_drop.1]
        );
        let retire = body_after(&queue, &format!("fn{}(", "retire_queue"), 0);
        assert!(
            queue[retire.0..retire.1].contains(
                "letreply=destroy_recorded(usage,queue_id,destroy);ifletSome(wake)=wake{wake.settle(reply);}"
            ),
            "the wake event is not settled with the reply the destroy entered: {}",
            &queue[retire.0..retire.1]
        );
        assert!(
            inside(retire, only(&queue, ".settle(")),
            "a wake event is settled outside `retire_queue`"
        );
        assert_eq!(
            queue.matches(&format!("{}(", "destroy_recorded")).count()
                - queue.matches(&format!("fn{}(", "destroy_recorded")).count(),
            1,
            "`destroy_recorded` is called somewhere other than the retirement"
        );
        assert_eq!(
            queue.matches(&format!("{}(", "retire_queue")).count()
                - queue.matches(&format!("fn{}(", "retire_queue")).count(),
            1,
            "`retire_queue` is called somewhere else too"
        );
    }

    /// A commit target that applies the production fault watch exactly as `LiveCommit` does.
    struct WatchedCommit<'a> {
        watch: CommitWatch<'a>,
        fail_write: bool,
        calls: Vec<String>,
    }

    impl CommitTarget for WatchedCommit<'_> {
        fn fence(&mut self) {
            self.calls.push("fence".to_owned());
        }

        fn write_pointer(&mut self, permit: &CommitPermit<'_>, write_index: u64) -> io::Result<()> {
            self.watch.enter(permit);
            self.calls.push(format!("write_pointer({write_index})"));
            if self.fail_write {
                return Err(io::Error::other("the write pointer refused"));
            }
            Ok(())
        }

        fn ring(&mut self, _permit: &CommitPermit<'_>, submitted_index: u64) {
            self.calls.push(format!("ring({submitted_index})"));
        }
    }

    /// **EV15 (e): a commit applies its fault watch only once its record is entered.**
    ///
    /// **Mutation.** Apply the watch when the watch is constructed, or before `commit_recorded`
    /// instead of under the permit: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn ev15e_a_commit_applies_its_fault_watch_only_once_its_record_is_entered() {
        use crate::memory::retention::{QueueEntry, QueueUseState};
        fn watch<'a>(
            cell: &'a Cell<Option<FaultWatch>>,
            mark: u64,
            index: u64,
            fail_write: bool,
        ) -> WatchedCommit<'a> {
            WatchedCommit {
                watch: CommitWatch::new(cell, mark, index),
                fail_write,
                calls: Vec::new(),
            }
        }
        let entry = |owner: &Arc<AllocationRetention>| only_queue(&owner.snapshot());
        let committed = |index: u64| {
            Some(QueueEntry::Live(QueueUseState::Committed {
                through: index,
            }))
        };

        // (1) A commit the index check refuses leaves no watch and touches nothing.
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let (usage, _buffers) = live_queue(&owner, &scripted);
        let cell = Cell::new(None);
        let mut target = watch(&cell, 7, 6, false);
        let error = commit_recorded(&usage, &mut target, 6, 9).expect_err("a stale commit");
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(cell.get(), None, "a refused commit set a watch");
        assert!(target.calls.is_empty());

        // (2) And it leaves a standing watch as it was.
        let standing = FaultWatch {
            mark: 2,
            through: 3,
        };
        cell.set(Some(standing));
        let mut target = watch(&cell, 7, 6, false);
        commit_recorded(&usage, &mut target, 6, 9).expect_err("a stale commit");
        assert_eq!(
            cell.get(),
            Some(standing),
            "a refused commit changed the watch"
        );

        // (3) An entered commit is watched with the mark read before its record.
        cell.set(None);
        let mut target = watch(&cell, 7, 6, false);
        commit_recorded(&usage, &mut target, 6, 7).expect("a commit");
        assert_eq!(
            cell.get(),
            Some(FaultWatch {
                mark: 7,
                through: 6
            })
        );
        assert_eq!(entry(&owner), committed(6));

        // (4) A later commit keeps the older mark and raises the index.
        cell.set(Some(standing));
        let mut target = watch(&cell, 7, 6, false);
        commit_recorded(&usage, &mut target, 6, 7).expect("a commit");
        assert_eq!(
            cell.get(),
            Some(FaultWatch {
                mark: 2,
                through: 6
            })
        );

        // (5) An entered commit whose write pointer then fails is watched all the same.
        cell.set(None);
        let mut target = watch(&cell, 7, 6, true);
        commit_recorded(&usage, &mut target, 6, 7).expect_err("the write pointer refused");
        assert_eq!(
            cell.get(),
            Some(FaultWatch {
                mark: 7,
                through: 6
            })
        );
        assert_eq!(entry(&owner), committed(6));
        usage.destroy_through(|| Entered::Returned);

        // (6) A commit on a queue whose wait failed is watched too: the device is still rung.
        let (owner, scripted) = (self::owner(), ScriptedNativeCalls::default());
        let (usage, _buffers) = live_queue(&owner, &scripted);
        usage
            .wait_through(8, || Err::<(), _>(io::Error::other("a failed wait")))
            .expect_err("a failed wait");
        let cell = Cell::new(None);
        let mut target = watch(&cell, 7, 8, false);
        commit_recorded(&usage, &mut target, 8, 9).expect("a commit on a failed queue");
        assert_eq!(
            cell.get(),
            Some(FaultWatch {
                mark: 7,
                through: 8
            })
        );
        usage.destroy_through(|| Entered::Returned);
    }

    /// **EV18 (b): a queue has exactly one waiting thread.**
    ///
    /// `NativeQueue: !Sync` is checked by compilation: the ambiguous implementation below resolves
    /// only for a type that is not `Sync`. An `unsafe impl Sync for NativeQueue` stops this file
    /// compiling, and removing the marker fails the census.
    ///
    /// **Mutation.** `unsafe impl Sync for NativeQueue {}`; delete `_one_waiter`: this fails.
    #[test]
    fn ev18_a_native_queue_is_not_sync() {
        trait AmbiguousIfSync<A> {
            fn some_item() {}
        }
        struct Invalid;
        impl<T: ?Sized> AmbiguousIfSync<()> for T {}
        impl<T: ?Sized + Sync> AmbiguousIfSync<Invalid> for T {}
        let _ = <NativeQueue as AmbiguousIfSync<_>>::some_item;

        let queue = normalized("queue/mod.rs");
        let marker = only(&queue, "_one_waiter:PhantomData<Cell<()>>,");
        assert!(
            queue[..marker].contains("**Not`Sync`,onpurpose.**"),
            "the single-waiter marker has lost the reason it exists"
        );
    }

    #[test]
    fn queue_sizes_satisfy_the_public_uapi() {
        assert!(RING_BYTES.is_power_of_two());
        assert!(RING_BYTES >= u64::from(uapi::KFD_MIN_QUEUE_RING_SIZE));
        assert_eq!(RING_BYTES / 64, 131_072);
        assert_eq!(CWSR_DEBUG_BYTES, 65_536);
    }
}

/// **A queue's turns**, as the driver takes them when the queues of several processes share the card: `UPDATE_QUEUE` takes a
/// queue off the card, saving the waves that run, and puts it back.
#[cfg(test)]
pub(crate) mod turns_for_a_test {
    use super::{NativeQueue, RING_BYTES};
    use crate::uapi::{self, KfdIoctlUpdateQueueArgs};
    use std::fs::File;
    use std::io;

    pub(crate) struct Turns {
        kfd: File,
        queue: KfdIoctlUpdateQueueArgs,
    }

    impl Turns {
        pub(super) fn of(queue: &NativeQueue) -> io::Result<Self> {
            Ok(Self {
                kfd: queue.context.kfd().try_clone()?,
                queue: KfdIoctlUpdateQueueArgs {
                    ring_base_address: queue.ring.va(),
                    queue_id: queue.queue_id,
                    ring_size: RING_BYTES as u32,
                    queue_percentage: 100,
                    queue_priority: 7,
                },
            })
        }

        pub(crate) fn take(&self) -> io::Result<()> {
            uapi::update_queue(&self.kfd, self.queue)
        }
    }
}

/// **Whether a wave of this backend can enter the trap handler.** A diagnostic, run by hand:
/// `TF_WILD_STORE_VA=0x700000000000 cargo test -p tenta-backend-amd --features amd
/// --lib -- --ignored wild_store_probe --nocapture`. It faults and resets the card on purpose.
///
/// A store to an address nothing maps makes the wave trap. Under the reference runtime the trap
/// handler runs and the fault is reported at the store's own address; in this backend the handler's
/// first instruction fetch faults at `0x0000ffffffbf0000` and the card resets, which is the whole
/// signature of the 2026-09-21 serving incident. `evidence/TF-P02-029/raw/page-fault-investigation/`.
#[cfg(test)]
pub(crate) mod trap_probe {
    use super::NativeQueue;
    use crate::aql::KernelDispatchPacket;
    use crate::emitter::Emitter;
    use crate::memory::{MemoryBuffer, MemoryKind};
    use crate::submit::NativeContext;
    use std::time::Duration;

    /// **What a store to an address nothing maps reports**: the store's own page, or the trap
    /// handler's base. Run by hand like the probe below.
    #[test]
    #[ignore = "faults the card on purpose; run by hand"]
    fn wild_store_probe() {
        let Some(target) = std::env::var("TF_WILD_STORE_VA")
            .ok()
            .and_then(|value| u64::from_str_radix(value.trim_start_matches("0x"), 16).ok())
        else {
            return;
        };
        let context = NativeContext::open_primary().expect("context");
        let module = Emitter::gfx1201().emit_proof().expect("proof module");
        let mut code = MemoryBuffer::allocate(
            &context,
            (module.image.len() as u64).next_multiple_of(4096),
            MemoryKind::DeviceCode,
        )
        .expect("code");
        code.zero().expect("zero");
        code.write(0, &module.image).expect("upload");
        let mut kernargs =
            MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData).expect("kernargs");
        kernargs.zero().expect("zero");
        kernargs.write(0, &target.to_le_bytes()).expect("va");
        kernargs.write(8, &7u32.to_le_bytes()).expect("value");
        let mut queue = NativeQueue::create(&context).expect("queue");
        let signal = queue.create_signal().expect("signal");
        let packet = KernelDispatchPacket::new(
            [64, 1, 1],
            [64, 1, 1],
            code.va() + module.descriptor_offset,
            kernargs.va(),
            signal.va(),
        )
        .expect("packet");
        let index = queue.publish(packet).expect("publish");
        let outcome = queue.wait_completion(&signal, index, Duration::from_secs(10));
        eprintln!("wild_store_probe target={target:#x} outcome={outcome:?}");
    }

    /// The driver's trap handler's first page, through its sign-extended address: the kernel places
    /// it at `0x0000ffffffbf0000`, above the address-space hole; the constant assumes this card's
    /// 48-bit address space.
    pub(crate) const HANDLER: u64 = 0xffff_ffff_ffbf_0000;

    /// **The first four words of the driver's trap handler, read by a wave of `queue` on
    /// `context`'s card**: one copy program's vector load of the handler's first page, its first
    /// sixteen bytes written to a host buffer.
    ///
    /// Mapped, the load answers the handler's first instructions; unmapped, it faults at that page
    /// from the `TCP` client and the card resets the process's queues, which is what a context
    /// save of this process would have met. There is no load of the page that does not fault when
    /// it is absent, so a red answer costs the card a queue reset (no `MODE1` reset was seen in the
    /// eleven red runs of 2026-09-25 and 2026-11-20).
    ///
    /// # Errors
    ///
    /// Every allocation, upload or publish refused, the wave not completing (the fault), or the
    /// page reading back as zero, each as a sentence.
    pub(crate) fn handler_words(
        context: &NativeContext,
        queue: &mut NativeQueue,
    ) -> Result<[u32; 4], String> {
        fn failed(what: &'static str) -> impl Fn(std::io::Error) -> String {
            move |error| format!("{what}: {error}")
        }
        let module = Emitter::gfx1201()
            .emit_copy_flat()
            .map_err(|error| format!("the copy module: {error:?}"))?;
        let mut code = MemoryBuffer::allocate(
            context,
            (module.image.len() as u64).next_multiple_of(4096),
            MemoryKind::DeviceCode,
        )
        .map_err(failed("the code"))?;
        code.zero().map_err(failed("the code's zero"))?;
        code.write(0, &module.image).map_err(failed("the upload"))?;
        let mut out =
            MemoryBuffer::allocate(context, 4096, MemoryKind::HostData).map_err(failed("out"))?;
        out.zero().map_err(failed("out's zero"))?;
        let mut kernargs = MemoryBuffer::allocate(context, 4096, MemoryKind::HostData)
            .map_err(failed("the kernargs"))?;
        kernargs.zero().map_err(failed("the kernargs' zero"))?;
        kernargs
            .write(0, &out.va().to_le_bytes())
            .map_err(failed("the destination"))?;
        kernargs
            .write(8, &HANDLER.to_le_bytes())
            .map_err(failed("the source"))?;
        kernargs
            .write(16, &16u32.to_le_bytes())
            .map_err(failed("the quads"))?;
        let signal = queue.create_signal().map_err(failed("the signal"))?;
        let packet = KernelDispatchPacket::new(
            [256, 1, 1],
            [256, 1, 1],
            code.va() + module.descriptor_offset,
            kernargs.va(),
            signal.va(),
        )
        .map_err(|error| format!("the packet: {error:?}"))?;
        let index = queue.publish(packet).map_err(failed("the publish"))?;
        queue
            .wait_completion(&signal, index, Duration::from_secs(10))
            .map_err(failed("the load of the handler's page did not complete"))?;
        let mut first = [0u8; 16];
        out.read(0, &mut first).map_err(failed("the read"))?;
        let words = first
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect::<Vec<_>>();
        let words: [u32; 4] = words.try_into().expect("sixteen bytes are four words");
        if words == [0; 4] {
            return Err("the handler's page read back empty".to_string());
        }
        Ok(words)
    }

    /// **Whether the driver's trap handler is mapped in this process's address space.** A
    /// diagnostic, run by hand, one process per run and nothing else on the card:
    /// `TF_TRAP_HANDLER_PROBE=1 cargo test -p tenta-backend-amd --features amd
    /// --lib -- --ignored trap_handler_page_probe --nocapture`. [`handler_words`] on the primary
    /// card; the permanent card tests over every card and idle stretch are
    /// `plugin::trap_handler_card_tests`.
    /// `evidence/TF-P02-068/kv-in-host-fault-2026-09-25.md` ran it across processes before and
    /// after `crate::submit::RENDER_OPEN_SETTLE`.
    #[test]
    #[ignore = "faults the card when the handler is unmapped; run by hand"]
    fn trap_handler_page_probe() {
        if std::env::var_os("TF_TRAP_HANDLER_PROBE").is_none() {
            return;
        }
        let context = NativeContext::open_primary().expect("context");
        let mut queue = NativeQueue::create(&context).expect("queue");
        let outcome = handler_words(&context, &mut queue);
        eprintln!("trap_handler_page_probe outcome={outcome:08x?}");
        outcome.expect("the handler's page answered a load");
    }
}
