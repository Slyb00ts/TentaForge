// =============================================================================
// File: host_copy.rs
// Description: The one CopyQueue of a device without a copy engine (ADR-0069, design 2b-3b section 8 point 3: the Apple GPU, the CPU): a host copy thread a queue that runs each submission's copies as host memcpys between places the device resolves, and fills a place from a host source (a disk read into a staging slot) off the caller's thread, under monotonic fences and a card's count of batches in flight.
// Example: let mut queue = HostCopyQueue::start(device, places, HostCopyLimits::default(), &card)?; let fence = queue.try_submit(&copies)?; jobs.advance_at(&mut queue, BatchAt::Elsewhere)?;
// =============================================================================

//! **One copy thread a queue, one FIFO, one fence a submission.** A device whose every copy is a
//! host `memcpy` (the Apple GPU's shared storage, the CPU's memory) has no copy engine to submit to,
//! so the crate carries one [`CopyQueue`] over a host thread for any such device, and the shared
//! [`crate::Jobs`] table runs over it unchanged.
//!
//! **What the device supplies.** The queue resolves every place on the caller's thread through the
//! device's own [`Resolve`] (its [`HostCopyDevice`]), and hands the copy thread addresses only. The
//! thread reads and writes memory through the device's [`HostPlaces`], which is the device's
//! `unsafe` (this crate holds none): it answers which ranges it holds, copies between two of them,
//! and lends one range's bytes to a fill. A [`HostPlaces`] keeps alive what it resolves for as long
//! as the thread holds it (the device's buffers held by reference count), so a queue given up while
//! a copy runs never writes freed memory.
//!
//! **The contract of [`CopyQueue`], as this queue keeps it:**
//!
//! - **one call's copies are independent, successive calls ordered**: the thread runs submissions
//!   in the order they were made, each to its end before the next, so a submission reads what every
//!   earlier one wrote;
//! - **monotonic fences**: submission `n` completes at fence `n`, and the thread completes them in
//!   order, so completing `n` completes every `m <= n`;
//! - **the card's count** ([`HostCopyCard`]): every queue of one device submits through one count of
//!   batches in flight; a submission past it answers [`Submitted::Full`] with nothing queued, and
//!   [`CopyQueue::batches_held_on_card`] answers that count, over every queue of the device;
//! - **a failure**: a copy the places refuse, or a panic, stops the thread's writing; every later
//!   submission is skipped and never completes, so its fence answers [`FenceState::Failed`].
//!   [`CopyQueue::lose`] answers [`Failure::MoveFailed`] where no copy is running (the thread
//!   checks, under the same lock, before every copy, so it writes nothing more), and
//!   [`Failure::DeviceLost`] where one is (it may still write what it named); after `DeviceLost`
//!   [`CopyQueue::settle_staging`] refuses, now and at every later call;
//! - **the stall**: [`CopyQueue::stall_is_loss`] is the device's figure ([`HostCopyLimits`]).
//!
//! **A fill** ([`HostCopyQueue::submit_fill`]) writes one place from a host source the caller hands
//! in as a closure: a disk read into a staging slot (`tenta_spill`'s read of a streamed unit, the
//! disk tier's window), a copy from a host buffer. It runs on the copy thread in the same order as
//! the copies, so a disk-tier fill is read ahead off the step's road: the step submits it, goes on,
//! and polls its fence before the pass that reads the slot. A fill that fails (a read, a leaf that
//! does not match) fails itself alone: its fence completes, the error is kept for
//! [`HostCopyQueue::take_fill_error`], and the queue goes on.
//!
//! **The key/value disk tier** ([`HostCopyQueue::with_disk`], ADR-0069's B2). A queue given a
//! [`KvDisk`] answers the block ids it holds itself: [`Resolve::pieces`] and [`Resolve::resolve`]
//! name a disk block by its file range (an address in a space no device answers,
//! [`DISK_SPACE`]), so the one expansion of a spill job's moves cuts it as any other block, and
//! [`CopyQueue::try_submit`] runs a copy to a disk block as a sealed write of the bytes the
//! device's places lend ([`HostPlaces::read_with`]) and a copy from one as a read opened into
//! them ([`HostPlaces::write_with`]), on the copy thread, in the submission's order. So a spill to
//! disk, a fill back and a layer's stream into a window are jobs of the same table as every other
//! move, and nothing of the spill roads knows the tier. A read that does not open under its seal
//! fails the queue, as a refused copy does.
//!
//! **The disk tier's hands** (2026-11-23, the Apple GPU's streamed decode: one thread opened every
//! block of a seat below the card for every token, 135 MB in 67 ms). A queue over a tier keeps
//! the host's threads for a copy of it ([`disk_threads_of`], at most [`DISK_THREADS_MOST`]; a
//! write is cut into at most [`DISK_WRITE_THREADS_MOST`] pieces, past which the file's writes
//! queue on one another and it runs no faster): the copy thread cuts each disk copy on the
//! tier's block grid into pieces of at least [`DISK_PIECE_BYTES_LEAST`], hands all but one to its
//! hands, runs the last itself and waits for every piece before the next copy. A piece is whole
//! blocks of its own (but the copy's first and last), so no two pieces seal, open or name one
//! block or one byte of the device's memory; the copies of a submission stay in their order, and a
//! submission's fence completes only once every piece of it ended, as the copy thread's own work
//! does. A piece that fails fails the queue with the first failing piece's error in the copy's
//! order; the pieces beside it may have written what they named, as a copy running at a loss may.
//! A memory copy of such a queue whose two ranges share no byte is cut the same way, on
//! [`MEMORY_PIECE_GRAIN`] (a streamed step copies the seat's card blocks into the window beside
//! the tier's: 103 MB a token in the same cell); one whose ranges overlap is a `memmove` and
//! stays whole.
//!
//! **Slots an open batch reads** (W1's `StreamStep::CutFirst`): the queue never rewrites a place on
//! its own; a caller rewrites a slot only after the work reading it finished. [`CopyQueue::after_compute`]
//! is the device's [`HostCopyDevice::finish_compute`]: a device whose open work borrows the slots'
//! memory (a Metal command buffer encoding over a set that holds them) finishes that work there, as
//! it does at `CutFirst`, and the engine asks it before a fill or a batch that rewrites such a slot;
//! the reverse order (no pass reads a slot before its fill's fence is done) is the engine's poll.

use crate::card_jobs::JobQueue;
use crate::device::{BatchAt, CopyQueue, DeviceErrors, Failure, FenceState, Resolve, Submitted};
use crate::jobs::JobError;
use crate::kv_disk::{KvDisk, KvDiskGeometry};
use crate::place::{ArenaId, CopyOp, DeviceAddr, Fence, Loc};
use crate::refusal::PoolRefusal;
use crate::transfer::CopyDirection;
use std::collections::BTreeMap;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, SyncSender, TrySendError, channel, sync_channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// **The memory a device without a copy engine lends its copy thread**: host-addressable ranges
/// named by the addresses its [`Resolve`] answers. The device's own `unsafe` backs it; the copy
/// thread holds one of its borrows at a time, and over a disk tier each of the queue's hands holds
/// one beside it: borrows of ranges that share no byte (the pieces of one copy), never two of one.
pub trait HostPlaces: Send + Sync {
    /// Whether `bytes` from `at` lie whole inside one range this memory holds now.
    fn holds(&self, at: DeviceAddr, bytes: u64) -> bool;

    /// **Copies `bytes` from `src` to `dst`** (a `memmove`: the two may overlap).
    ///
    /// # Errors
    /// A range this memory does not hold now; the queue fails.
    fn copy(&self, dst: DeviceAddr, src: DeviceAddr, bytes: u64) -> io::Result<()>;

    /// **Lends `bytes` at `src` to `read`** (a spill to the disk tier seals and writes them).
    ///
    /// # Errors
    /// A range this memory does not hold now, or `read`'s own error; the queue fails.
    fn read_with(
        &self,
        src: DeviceAddr,
        bytes: u64,
        read: &mut dyn FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<()>;

    /// **Lends `bytes` at `dst` to `write`** (a fill writes them).
    ///
    /// # Errors
    /// A range this memory does not hold now (the queue fails), or `write`'s own error (the fill
    /// alone fails).
    fn write_with(
        &self,
        dst: DeviceAddr,
        bytes: u64,
        write: &mut dyn FnMut(&mut [u8]) -> io::Result<()>,
    ) -> io::Result<()>;
}

/// **What the queue asks of the device on the caller's thread**: where a place is, its error type,
/// and the finish of compute work that reads what a move writes.
pub trait HostCopyDevice: Resolve + DeviceErrors {
    /// **Finishes the compute work already queued that reads or writes a place a move names**
    /// ([`CopyQueue::after_compute`]): nothing on a device whose compute work is done when its call
    /// returns (the CPU), the open command buffer's end and wait on the Apple GPU, as at W1's
    /// `CutFirst`.
    ///
    /// # Errors
    /// The compute work's failure.
    fn finish_compute(&mut self) -> Result<(), Self::Error>;

    /// The device's error for a refusal of the card's job table ([`JobQueue::job_refused`]).
    fn job_refused(error: JobError<Self::Error>) -> Self::Error
    where
        Self: Sized;

    /// The device's error for a queue lost without a certain retirement ([`JobQueue::lost`]).
    fn lost(detail: String) -> Self::Error
    where
        Self: Sized;
}

/// **The address space of the disk tier's blocks** ([`HostCopyQueue::with_disk`]): a disk block's
/// piece is its file offset under this bit, which no device's memory answers, so a job's touches
/// order moves of disk slots as they order any block's.
pub const DISK_SPACE: u64 = 1 << 63;

/// **The most threads a queue runs one copy on** (the copy thread and its hands). Measured on a
/// host of 32 threads, 134 MB of a sealed tier read and opened: 49 ms on one thread, 6.8 on
/// eight, 4.4 on thirty-two (diagnostic, 2026-11-23).
pub const DISK_THREADS_MOST: u32 = 32;

/// **The most pieces a write to the disk tier is cut into**: the same measurement sealed and wrote
/// 134 MB in 10.8 ms in eight pieces and 13.9 ms in thirty-two (the file's writes queue on one
/// another). What [`crate::KvDiskGeometry::resident_bytes`] prices a queue's scratch for.
pub const DISK_WRITE_THREADS_MOST: u32 = 8;

/// **The least bytes of a piece of a disk copy**: a shorter copy is not worth a hand's wake.
pub const DISK_PIECE_BYTES_LEAST: u64 = 256 << 10;

/// **The grain a memory copy's pieces are cut on**: every device's cell and block is a divisor of
/// it or a multiple (a piece of a copy between whole cells is whole cells).
pub const MEMORY_PIECE_GRAIN: u64 = 4096;

/// **The threads a queue runs a copy of the disk tier on, on a host of `parallelism` threads**:
/// all of them (a step that waits for a copy computes nothing meanwhile), at least one, at most
/// [`DISK_THREADS_MOST`].
#[must_use]
pub const fn disk_threads_of(parallelism: usize) -> u32 {
    if parallelism == 0 {
        1
    } else if parallelism > DISK_THREADS_MOST as usize {
        DISK_THREADS_MOST
    } else {
        parallelism as u32
    }
}

/// One copy as the thread runs it.
enum Step {
    /// A host `memmove` between two places of the device.
    Memory {
        dst: DeviceAddr,
        src: DeviceAddr,
        bytes: u64,
    },
    /// The device's bytes sealed and written to the disk tier.
    ToDisk {
        arena: ArenaId,
        block: u32,
        offset: u64,
        src: DeviceAddr,
        bytes: u64,
    },
    /// The disk tier's bytes read and opened into the device's.
    FromDisk {
        dst: DeviceAddr,
        arena: ArenaId,
        block: u32,
        offset: u64,
        bytes: u64,
    },
}

/// One side of a copy: the device's memory, or a range of the disk tier's blocks.
enum Side {
    Memory(DeviceAddr),
    Disk {
        arena: ArenaId,
        block: u32,
        offset: u64,
    },
}

/// **A device's count of batches in flight over every queue it holds** ([`CopyQueue::batches_in_flight`]):
/// one a device, cloned into each of its queues.
#[derive(Clone, Debug)]
pub struct HostCopyCard(Arc<CardSlots>);

#[derive(Debug)]
struct CardSlots {
    limit: usize,
    held: AtomicUsize,
}

impl HostCopyCard {
    /// A device that holds at most `batches` batches in flight at once (at least one).
    #[must_use]
    pub fn new(batches: usize) -> Self {
        Self(Arc::new(CardSlots {
            limit: batches.max(1),
            held: AtomicUsize::new(0),
        }))
    }

    /// The batches in flight now, over every queue of the device.
    #[must_use]
    pub fn held(&self) -> usize {
        self.0.held.load(Ordering::Acquire)
    }

    /// The most batches in flight at once.
    #[must_use]
    pub fn limit(&self) -> usize {
        self.0.limit
    }

    // `fetch_update` is named `try_update` past the workspace's MSRV; a newer toolchain's deprecation is not a fault here
    #[allow(deprecated)]
    fn claim(&self) -> bool {
        self.0
            .held
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                (held < self.0.limit).then_some(held + 1)
            })
            .is_ok()
    }

    // `fetch_update` is named `try_update` past the workspace's MSRV; a newer toolchain's deprecation is not a fault here
    #[allow(deprecated)]
    fn release(&self) {
        let _ = self
            .0
            .held
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                Some(held.saturating_sub(1))
            });
    }
}

/// **A host queue's figures**, the device's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostCopyLimits {
    /// The most bytes one copy carries ([`CopyQueue::copy_bytes_most`]).
    pub copy_bytes_most: u64,
    /// The most copies one submission carries ([`CopyQueue::copies_a_submission`]).
    pub copies_a_submission: usize,
    /// The most bytes one batch carries, `None` for no cap ([`CopyQueue::max_batch_bytes`]): a
    /// memcpy device has no host copy queue a batch could hold up, so the same figure everywhere.
    pub max_batch_bytes: Option<u64>,
    /// How long the queue may move nothing with copies in flight before it is lost: far past what a disk that other
    /// processes keep busy holds one write for (seconds), because a lost queue takes its tier with it.
    pub stall_is_loss: Duration,
}

impl Default for HostCopyLimits {
    /// 64 MiB a copy, 1,024 copies a submission (AMD's figure), no batch cap, 60 s (AMD's
    /// `TRANSFER_WAIT`).
    fn default() -> Self {
        Self {
            copy_bytes_most: 64 << 20,
            copies_a_submission: 1024,
            max_batch_bytes: None,
            stall_is_loss: Duration::from_secs(60),
        }
    }
}

/// **A fill's host source**: writes the place's bytes (a disk read, a copy from a host buffer).
pub type Fill = Box<dyn FnOnce(&mut [u8]) -> io::Result<()> + Send>;

enum Work {
    Copies {
        fence: u64,
        copies: Vec<Step>,
        disk: Option<Arc<KvDisk>>,
        hands: Option<Arc<DiskHands>>,
    },
    Fill {
        fence: u64,
        dst: DeviceAddr,
        bytes: u64,
        fill: Fill,
    },
}

impl Work {
    const fn fence(&self) -> u64 {
        match self {
            Self::Copies { fence, .. } | Self::Fill { fence, .. } => *fence,
        }
    }
}

#[derive(Default)]
struct State {
    /// The last fence completed.
    done: u64,
    /// Why the thread stopped writing, once it has.
    failure: Option<String>,
    /// A copy or fill running now.
    running: bool,
    /// The queue was given up: the thread runs nothing more.
    cancelled: bool,
    /// The fills that failed, by fence, until taken.
    fills: BTreeMap<u64, io::Error>,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// What one piece of work answered on the thread.
enum Ran {
    Done,
    FillFailed(io::Error),
    Failed(String),
}

/// **The one [`CopyQueue`] of a device without a copy engine**: a host copy thread over the
/// device's [`HostPlaces`], fed in order, under the device's [`HostCopyCard`].
pub struct HostCopyQueue<D: HostCopyDevice> {
    device: D,
    places: Arc<dyn HostPlaces>,
    limits: HostCopyLimits,
    card: HostCopyCard,
    /// The disk tier whose block ids this queue answers itself.
    disk: Option<Arc<KvDisk>>,
    /// The threads a copy of the tier is cut over beside the copy thread, where the host has them.
    hands: Option<Arc<DiskHands>>,
    work: Option<SyncSender<Work>>,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    /// The last fence handed out.
    next: u64,
    lost: Option<Failure>,
}

impl<D: HostCopyDevice> HostCopyQueue<D> {
    /// **Starts the queue's copy thread** over `places`, on `card`'s count.
    ///
    /// # Errors
    /// The thread's spawn refused.
    pub fn start(
        device: D,
        places: Arc<dyn HostPlaces>,
        limits: HostCopyLimits,
        card: &HostCopyCard,
    ) -> io::Result<Self> {
        let (sender, receiver) = sync_channel(card.limit());
        let shared = Arc::new(Shared::default());
        let thread = std::thread::Builder::new()
            .name("tenta-host-copy".to_owned())
            .spawn({
                let (shared, places, card) =
                    (Arc::clone(&shared), Arc::clone(&places), card.clone());
                move || copy_thread(&receiver, &shared, &places, &card)
            })?;
        Ok(Self {
            device,
            places,
            limits,
            card: card.clone(),
            disk: None,
            hands: None,
            work: Some(sender),
            shared,
            thread: Some(thread),
            next: 0,
            lost: None,
        })
    }

    /// **The queue over the key/value disk tier `disk`**: a copy naming a block the tier holds is a
    /// sealed write or an opened read on the copy thread and its hands (the module's doc), as
    /// many threads as [`disk_threads_of`] the host's.
    #[must_use]
    pub fn with_disk(self, disk: Arc<KvDisk>) -> Self {
        let parallelism = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        self.with_disk_on(disk, disk_threads_of(parallelism))
    }

    /// [`Self::with_disk`] on `threads` threads (the copy thread one of them).
    fn with_disk_on(mut self, disk: Arc<KvDisk>, threads: u32) -> Self {
        self.disk = Some(disk);
        self.hands = DiskHands::start(threads.saturating_sub(1) as usize);
        self
    }

    /// The disk tier this queue answers, if any.
    #[must_use]
    pub const fn disk(&self) -> Option<&Arc<KvDisk>> {
        self.disk.as_ref()
    }

    /// **A reader of this queue's tier into a window** ([`WindowReader`]): the tier and the
    /// queue's own hands, `None` for a queue over no tier.
    #[must_use]
    pub(crate) fn window_reader(&self) -> Option<WindowReader> {
        self.disk.as_ref().map(|disk| WindowReader {
            disk: Arc::clone(disk),
            hands: self.hands.clone(),
        })
    }

    /// The device the queue resolves places through.
    pub const fn device(&self) -> &D {
        &self.device
    }

    /// The device, mutably.
    pub const fn device_mut(&mut self) -> &mut D {
        &mut self.device
    }

    fn refused(detail: String) -> D::Error {
        D::pool_refusal(PoolRefusal::Fault { detail })
    }

    /// **Resolves `place` for `bytes` on the caller's thread**: the device's address, held whole by
    /// the places, or the refusal that names it.
    fn resolved(&self, place: Loc, bytes: u64) -> Result<DeviceAddr, D::Error> {
        let Some(at) = self.device.resolve(place) else {
            return Err(Self::refused(format!(
                "host_copy: {place:?} is not a place this device resolves"
            )));
        };
        if !self.places.holds(at, bytes) {
            return Err(Self::refused(format!(
                "host_copy: {bytes} B at {:#x} ({place:?}) are not memory the device holds",
                at.0
            )));
        }
        Ok(at)
    }

    /// **One side of a copy of `bytes`**: a range of the disk tier's blocks where the block the
    /// place's offset lands in is on the tier (a copy of a run names the run's first block and an
    /// offset past it, and a run may begin on the card or in a host store and go on into the tier:
    /// the review of this change, its High), the whole range on disk or refused; the device's
    /// memory otherwise, never reaching into the tier's ids.
    fn side(&self, place: Loc, bytes: u64) -> Result<Side, D::Error> {
        let (
            Some(disk),
            Loc::Block {
                arena,
                block,
                offset,
            },
        ) = (self.disk.as_ref(), place)
        else {
            return self.resolved(place, bytes).map(Side::Memory);
        };
        let geometry = disk.geometry();
        let Some(block_bytes) = geometry.block_bytes_of(arena).filter(|size| *size > 0) else {
            return self.resolved(place, bytes).map(Side::Memory);
        };
        let past = |blocks: u64| {
            u32::try_from(blocks)
                .ok()
                .and_then(|blocks| block.checked_add(blocks))
        };
        let refused = || {
            Self::refused(format!(
                "host_copy: {bytes} B at {place:?} lie across the key/value disk tier's edge"
            ))
        };
        let lands = past(offset / block_bytes).ok_or_else(refused)?;
        if geometry.slot_of(lands).is_some() {
            let within = offset % block_bytes;
            if !geometry.holds(arena, lands, within, bytes) {
                return Err(refused());
            }
            return Ok(Side::Disk {
                arena,
                block: lands,
                offset: within,
            });
        }
        // the device's memory: its last byte's block is not the tier's either
        let last = offset
            .checked_add(bytes.max(1) - 1)
            .and_then(|end| past(end / block_bytes))
            .ok_or_else(refused)?;
        if lands < geometry.first && last >= geometry.first {
            return Err(refused());
        }
        self.resolved(place, bytes).map(Side::Memory)
    }

    /// **Queues `work` under a slot of the card**, or answers full with nothing queued.
    fn queue(&mut self, make: impl FnOnce(u64) -> Work) -> Result<Submitted, D::Error> {
        if self.lost.is_some() {
            return Err(Self::refused(
                "host_copy: the queue was given up".to_owned(),
            ));
        }
        let Some(work) = self.work.as_ref() else {
            return Err(Self::refused(
                "host_copy: the queue was given up".to_owned(),
            ));
        };
        if !self.card.claim() {
            return Ok(Submitted::Full);
        }
        let fence = self.next + 1;
        match work.try_send(make(fence)) {
            Ok(()) => {
                self.next = fence;
                Ok(Submitted::At(Fence(fence)))
            }
            Err(TrySendError::Full(_)) => {
                self.card.release();
                Ok(Submitted::Full)
            }
            Err(TrySendError::Disconnected(_)) => {
                self.card.release();
                Err(Self::refused(
                    "host_copy: the copy thread is gone".to_owned(),
                ))
            }
        }
    }

    /// **Fills `bytes` of `dst` from a host source on the copy thread**, after every submission
    /// before it: a disk read into a staging slot read ahead off the step's road. Its fence completes
    /// whether `fill` succeeds or not; its error, if any, is [`Self::take_fill_error`]'s.
    ///
    /// # Errors
    /// A place the device does not resolve or hold, or a queue given up; [`Submitted::Full`] with
    /// nothing queued past the card's count (`fill` is then dropped: the caller makes it again).
    pub fn submit_fill(&mut self, dst: Loc, bytes: u64, fill: Fill) -> Result<Submitted, D::Error> {
        let dst = self.resolved(dst, bytes)?;
        self.queue(|fence| Work::Fill {
            fence,
            dst,
            bytes,
            fill,
        })
    }

    /// **The error of the fill at `fence`**, once it completed and failed; taken once.
    pub fn take_fill_error(&mut self, fence: Fence) -> Option<io::Error> {
        self.shared.lock().fills.remove(&fence.0)
    }
}

/// **The copy thread**: every piece of work in order, the card's slot given back for each, the
/// fence completed, the first failure stopping every later write.
fn copy_thread(
    receiver: &Receiver<Work>,
    shared: &Shared,
    places: &Arc<dyn HostPlaces>,
    card: &HostCopyCard,
) {
    for work in receiver {
        let fence = work.fence();
        {
            let mut state = shared.lock();
            if state.cancelled || state.failure.is_some() {
                drop(state);
                card.release();
                shared.changed.notify_all();
                continue;
            }
            state.running = true;
        }
        let ran = catch_unwind(AssertUnwindSafe(|| run(work, places)))
            .unwrap_or_else(|_| Ran::Failed("host_copy: a copy panicked".to_owned()));
        {
            let mut state = shared.lock();
            state.running = false;
            match ran {
                Ran::Done => state.done = fence,
                Ran::FillFailed(error) => {
                    state.fills.insert(fence, error);
                    state.done = fence;
                }
                Ran::Failed(why) => state.failure = Some(why),
            }
        }
        card.release();
        shared.changed.notify_all();
    }
}

fn run(work: Work, places: &Arc<dyn HostPlaces>) -> Ran {
    match work {
        Work::Copies {
            copies,
            disk,
            hands,
            ..
        } => {
            for step in copies {
                let ran = match (hands.as_deref(), disk.as_ref()) {
                    (Some(hands), Some(disk)) => hands.run(step, places, disk),
                    _ => run_step(step, &**places, disk.as_deref()),
                };
                if let Err(why) = ran {
                    return Ran::Failed(why);
                }
            }
            Ran::Done
        }
        Work::Fill {
            dst, bytes, fill, ..
        } => {
            let mut fill = Some(fill);
            let mut own = None;
            // the fill's own error is kept as it is; the places see a marker in its stead, so a
            // refusal of the places is told from the fill's
            let placed = places.write_with(dst, bytes, &mut |slot| match fill
                .take()
                .map_or(Ok(()), |fill| fill(slot))
            {
                Ok(()) => Ok(()),
                Err(error) => {
                    own = Some(error);
                    Err(io::Error::other("host_copy: the fill failed"))
                }
            });
            match (placed, own) {
                (Ok(()), _) => Ran::Done,
                (Err(_), Some(error)) => Ran::FillFailed(error),
                (Err(error), None) => Ran::Failed(format!(
                    "host_copy: a fill of {bytes} B at {:#x}: {error}",
                    dst.0
                )),
            }
        }
    }
}

/// One piece of a disk copy as a hand runs it, and where its answer goes.
struct Piece {
    order: usize,
    step: Step,
    places: Arc<dyn HostPlaces>,
    disk: Arc<KvDisk>,
    done: Sender<(usize, Result<(), String>)>,
}

/// **The hands of a queue over the disk tier** (the module's doc): threads that run the pieces of
/// one disk copy beside the copy thread. They end when the queue and its work in flight are gone.
struct DiskHands {
    pieces: Sender<Piece>,
    count: usize,
}

impl DiskHands {
    /// `count` hands, or as many as the system gives; `None` for none (the copy thread alone runs
    /// every copy whole, as a queue without hands does).
    fn start(count: usize) -> Option<Arc<Self>> {
        let (pieces, receiver) = channel::<Piece>();
        let receiver = Arc::new(Mutex::new(receiver));
        let started = (0..count)
            .filter(|_| {
                let receiver = Arc::clone(&receiver);
                std::thread::Builder::new()
                    .name("tenta-host-copy-hand".to_owned())
                    .spawn(move || hand(&receiver))
                    .is_ok()
            })
            .count();
        (started > 0).then(|| {
            Arc::new(Self {
                pieces,
                count: started,
            })
        })
    }

    /// **Runs one copy**: cut into pieces over the hands and this thread ([`cut`]), every piece
    /// waited for; a copy that is not cut here, whole.
    fn run(
        &self,
        step: Step,
        places: &Arc<dyn HostPlaces>,
        disk: &Arc<KvDisk>,
    ) -> Result<(), String> {
        self.run_all(vec![step], places, disk)
    }

    /// **Runs several copies that share no byte together** (a window's runs): each cut as one
    /// copy is, every piece of every one handed out at once and waited for.
    fn run_all(
        &self,
        steps: Vec<Step>,
        places: &Arc<dyn HostPlaces>,
        disk: &Arc<KvDisk>,
    ) -> Result<(), String> {
        let mut pieces: Vec<Step> = steps
            .into_iter()
            .flat_map(|step| cut(step, disk.geometry(), self.count + 1))
            .collect();
        let Some(own) = pieces.pop() else {
            return Ok(());
        };
        let own_order = pieces.len();
        let (done, answers) = channel();
        let mut handed = 0_usize;
        let mut failed: BTreeMap<usize, String> = BTreeMap::new();
        for (order, step) in pieces.into_iter().enumerate() {
            let piece = Piece {
                order,
                step,
                places: Arc::clone(places),
                disk: Arc::clone(disk),
                done: done.clone(),
            };
            match self.pieces.send(piece) {
                Ok(()) => handed += 1,
                // no hand is left: the piece runs here
                Err(back) => {
                    if let Err(why) = guarded(back.0.step, &**places, disk) {
                        failed.insert(order, why);
                    }
                }
            }
        }
        drop(done);
        if let Err(why) = guarded(own, &**places, disk) {
            failed.insert(own_order, why);
        }
        // every piece handed out is waited for whatever another answered: a hand may still write
        // what its piece named, so the copy is not over before each of them is
        for _ in 0..handed {
            match answers.recv() {
                Ok((_, Ok(()))) => {}
                Ok((order, Err(why))) => {
                    failed.insert(order, why);
                }
                Err(_) => {
                    failed
                        .entry(usize::MAX)
                        .or_insert_with(|| "host_copy: a hand of the disk tier is gone".to_owned());
                    break;
                }
            }
        }
        failed.into_values().next().map_or(Ok(()), Err)
    }
}

/// **A reader of the disk tier into a window of host memory, beside the queue's jobs** (ADR-0069's
/// amendment of 2026-11-23, decision 8). A staged seat's blocks on the tier are read one arena
/// at a time into a window whose slot `s` lies `s` blocks past the window's first byte, the
/// blocks and the slots being the runs a staged table names
/// ([`crate::stream_plan::window_plan`]'s `stage_in`).
///
/// **It is no job of the card's table.** The blocks it reads are blocks of the tier a row names
/// now, which no sink writes (a sink writes slots no row names before the settle that commits
/// it) and no rise frees while the row names them, and the window is the caller's alone: the
/// caller orders a read of a window against whatever reads that window. It reads on the
/// caller's thread and the queue's hands, every run cut over them as a rise's copy is, so it
/// runs beside the queue's own copies and shares its hands with them.
#[derive(Clone)]
pub(crate) struct WindowReader {
    disk: Arc<KvDisk>,
    hands: Option<Arc<DiskHands>>,
}

impl std::fmt::Debug for WindowReader {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WindowReader")
            .field("hands", &self.hands.as_ref().map_or(0, |hands| hands.count))
            .finish_non_exhaustive()
    }
}

impl WindowReader {
    /// **Reads `runs` of `arena` into the window at `window`**: run by run, its `count` blocks
    /// of the tier from block `store_first` into the window's slots from `slot_first`, opened
    /// under the tier's seal where it has one. `places` holds the window.
    ///
    /// # Errors
    /// An arena the tier does not hold, a run past the tier or past a word, a window `places`
    /// does not hold, a block never written or one that does not open, or the file's refusal.
    /// What other runs read by then stays read: the window is the caller's to give up.
    pub(crate) fn read(
        &self,
        arena: ArenaId,
        runs: &[crate::stream_plan::StagedRun],
        window: DeviceAddr,
        places: &Arc<dyn HostPlaces>,
    ) -> io::Result<()> {
        let block = self
            .disk
            .geometry()
            .block_bytes_of(arena)
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| {
                io::Error::other(format!(
                    "host_copy: arena {} is no arena of the key/value disk tier",
                    arena.0
                ))
            })?;
        let steps = runs
            .iter()
            .filter(|run| run.count > 0)
            .map(|run| {
                let dst = u64::from(run.slot_first)
                    .checked_mul(block)
                    .and_then(|at| window.0.checked_add(at));
                let bytes = u64::from(run.count).checked_mul(block);
                match (dst, bytes) {
                    (Some(dst), Some(bytes)) => Ok(Step::FromDisk {
                        dst: DeviceAddr(dst),
                        arena,
                        block: run.store_first,
                        offset: 0,
                        bytes,
                    }),
                    _ => Err(io::Error::other(format!(
                        "host_copy: a window run of {} blocks from slot {} is past a word",
                        run.count, run.slot_first
                    ))),
                }
            })
            .collect::<io::Result<Vec<Step>>>()?;
        if steps.is_empty() {
            return Ok(());
        }
        match self.hands.as_ref() {
            Some(hands) => hands.run_all(steps, places, &self.disk),
            None => steps
                .into_iter()
                .try_for_each(|step| guarded(step, &**places, &self.disk)),
        }
        .map_err(io::Error::other)
    }
}

/// One step run to its answer, a panic an answer too.
fn guarded(step: Step, places: &dyn HostPlaces, disk: &KvDisk) -> Result<(), String> {
    catch_unwind(AssertUnwindSafe(|| run_step(step, places, Some(disk))))
        .unwrap_or_else(|_| Err("host_copy: a copy panicked".to_owned()))
}

/// **A hand**: every piece handed to the queue's hands, one at a time, until the queue is gone.
fn hand(pieces: &Mutex<Receiver<Piece>>) {
    loop {
        let piece = pieces.lock().unwrap_or_else(PoisonError::into_inner).recv();
        let Ok(Piece {
            order,
            step,
            places,
            disk,
            done,
        }) = piece
        else {
            return;
        };
        let ran = guarded(step, &*places, &disk);
        // the places and the tier are let go before the answer: a copy that ended holds neither
        drop((places, disk));
        let _ = done.send((order, ran));
    }
}

/// **Cuts a copy into pieces for the queue's hands**: `most` shares of the copy, no share under
/// [`DISK_PIECE_BYTES_LEAST`]. **A copy of the disk tier** is cut on the tier's block grid, each
/// share in whole blocks (so one piece more where the copy begins inside a block, and fewer where
/// a block is larger than a share): a piece ends where a block of the tier ends or with the copy,
/// so two pieces never hold one block (a block held in part is read back, patched and sealed
/// whole, [`KvDisk::write`]). **A memory copy** whose ranges share no byte is cut on
/// [`MEMORY_PIECE_GRAIN`]. A memory copy whose ranges overlap, a copy too short to cut or figures
/// past a word: the copy whole. The pieces are in the copy's order and are the copy's bytes, each
/// once.
fn cut(step: Step, geometry: &crate::KvDiskGeometry, most: usize) -> Vec<Step> {
    let (offset, bytes, grain) = match step {
        Step::Memory { dst, src, bytes } => {
            let apart = dst
                .0
                .checked_add(bytes)
                .zip(src.0.checked_add(bytes))
                .is_some_and(|(dst_end, src_end)| dst_end <= src.0 || src_end <= dst.0);
            if !apart {
                return vec![step];
            }
            (0, bytes, Some(MEMORY_PIECE_GRAIN))
        }
        Step::ToDisk {
            arena,
            offset,
            bytes,
            ..
        }
        | Step::FromDisk {
            arena,
            offset,
            bytes,
            ..
        } => (
            offset,
            bytes,
            geometry.block_bytes_of(arena).filter(|size| *size > 0),
        ),
    };
    let most = match step {
        Step::ToDisk { .. } => most.min(DISK_WRITE_THREADS_MOST as usize),
        _ => most,
    };
    let count = (bytes / DISK_PIECE_BYTES_LEAST).min(most as u64);
    let Some(grain) = grain else {
        return vec![step];
    };
    if count < 2 {
        return vec![step];
    }
    // a piece's bytes: the copy's share, in whole grains
    let Some((share, end)) = bytes
        .div_ceil(count)
        .div_ceil(grain)
        .checked_mul(grain)
        .zip(offset.checked_add(bytes))
    else {
        return vec![step];
    };
    let mut pieces = Vec::new();
    let mut from = offset;
    while from < end {
        // the range's bytes from the copy's first block on: a piece ends on the grid or with the copy
        let Some(until) = from
            .checked_add(share)
            .map(|reach| (reach / grain * grain).min(end))
        else {
            return vec![step];
        };
        let (past, bytes) = (from - offset, until - from);
        let Some(piece) = step.part(from, past, bytes) else {
            return vec![step];
        };
        pieces.push(piece);
        from = until;
    }
    pieces
}

impl Step {
    /// **The part of a copy `past` bytes into it**, `bytes` of it: a disk copy's at `offset` past
    /// its first block, a memory copy's `past` bytes into both of its ranges; `None` for an
    /// address past a word.
    fn part(&self, offset: u64, past: u64, bytes: u64) -> Option<Self> {
        match *self {
            Self::Memory { dst, src, .. } => Some(Self::Memory {
                dst: DeviceAddr(dst.0.checked_add(past)?),
                src: DeviceAddr(src.0.checked_add(past)?),
                bytes,
            }),
            Self::ToDisk {
                arena, block, src, ..
            } => Some(Self::ToDisk {
                arena,
                block,
                offset,
                src: DeviceAddr(src.0.checked_add(past)?),
                bytes,
            }),
            Self::FromDisk {
                dst, arena, block, ..
            } => Some(Self::FromDisk {
                dst: DeviceAddr(dst.0.checked_add(past)?),
                arena,
                block,
                offset,
                bytes,
            }),
        }
    }
}

/// One copy on the thread: a `memmove`, a sealed write to the disk tier or an opened read from it.
fn run_step(step: Step, places: &dyn HostPlaces, disk: Option<&KvDisk>) -> Result<(), String> {
    let no_disk = || io::Error::other("no key/value disk tier");
    match step {
        Step::Memory { dst, src, bytes } => places.copy(dst, src, bytes).map_err(|error| {
            format!(
                "host_copy: {bytes} B from {:#x} to {:#x}: {error}",
                src.0, dst.0
            )
        }),
        Step::ToDisk {
            arena,
            block,
            offset,
            src,
            bytes,
        } => places
            .read_with(src, bytes, &mut |from| {
                disk.ok_or_else(no_disk)?.write(arena, block, offset, from)
            })
            .map_err(|error| {
                format!(
                    "host_copy: {bytes} B from {:#x} to disk block {block} of arena {}: {error}",
                    src.0, arena.0
                )
            }),
        Step::FromDisk {
            dst,
            arena,
            block,
            offset,
            bytes,
        } => places
            .write_with(dst, bytes, &mut |to| {
                disk.ok_or_else(no_disk)?.read(arena, block, offset, to)
            })
            .map_err(|error| {
                format!(
                    "host_copy: {bytes} B from disk block {block} of arena {} to {:#x}: {error}",
                    arena.0, dst.0
                )
            }),
    }
}

/// **A run's pieces over a device and a disk tier**: the device's own pieces, the run's blocks on
/// the tier one piece at their file range under [`DISK_SPACE`] (an arena's slots are contiguous in
/// the file). What a queue over the tier answers, and what a device whose table has slots on the
/// tier answers for them itself, so a job's touches order moves of those slots on every queue of
/// the card alike.
pub fn pieces_over_disk<R: Resolve + ?Sized>(
    geometry: &KvDiskGeometry,
    device: &R,
    arena: ArenaId,
    first: u32,
    count: u32,
) -> Vec<(DeviceAddr, u64)> {
    let (start, end) = (u64::from(first), u64::from(first) + u64::from(count));
    let disk_start = u64::from(geometry.first);
    let disk_end = disk_start + u64::from(geometry.slots);
    let from = start.max(disk_start).min(end);
    let to = end.min(disk_end).max(from);
    if from == to {
        return device.pieces(arena, first, count);
    }
    let narrow = |blocks: u64| u32::try_from(blocks).unwrap_or(u32::MAX);
    let mut pieces = Vec::new();
    if start < from {
        pieces.extend(device.pieces(arena, first, narrow(from - start)));
    }
    if let Some((offset, bytes)) = geometry.run(arena, narrow(from), narrow(to - from))
        && bytes > 0
    {
        pieces.push((DeviceAddr(DISK_SPACE | offset), bytes));
    }
    if to < end {
        pieces.extend(device.pieces(arena, narrow(to), narrow(end - to)));
    }
    pieces
}

/// **A place over a device and a disk tier** ([`pieces_over_disk`]): a block the tier holds at its
/// file offset under [`DISK_SPACE`], every other place where the device resolves it.
pub fn resolve_over_disk<R: Resolve + ?Sized>(
    geometry: &KvDiskGeometry,
    device: &R,
    place: Loc,
) -> Option<DeviceAddr> {
    if let Loc::Block {
        arena,
        block,
        offset,
    } = place
        && geometry.slot_of(block).is_some()
    {
        let (start, _) = geometry.run(arena, block, 1)?;
        return start
            .checked_add(offset)
            .map(|at| DeviceAddr(DISK_SPACE | at));
    }
    device.resolve(place)
}

/// **Whether `copy` reads or writes a block of the disk tier** (the block either place's offset
/// lands in, as the queue's own sides are told apart): what a device with a second copy queue asks
/// to send a submission to the queue over the tier. A sink's copies and a rise's all do; no copy
/// of a spill, a fill or a relocation on a device whose tier lies below a host store does.
#[must_use]
pub fn copy_names_disk(geometry: &KvDiskGeometry, copy: &CopyOp) -> bool {
    let on_disk = |place: Loc| {
        let Loc::Block {
            arena,
            block,
            offset,
        } = place
        else {
            return false;
        };
        let lands = match geometry.block_bytes_of(arena).filter(|size| *size > 0) {
            Some(size) => u32::try_from(offset / size)
                .ok()
                .and_then(|past| block.checked_add(past)),
            None => Some(block),
        };
        lands.is_some_and(|block| geometry.slot_of(block).is_some())
    };
    on_disk(copy.src) || on_disk(copy.dst)
}

impl<D: HostCopyDevice> Resolve for HostCopyQueue<D> {
    /// The device's pieces, a run's blocks on the disk tier under [`DISK_SPACE`]
    /// ([`pieces_over_disk`]).
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        match self.disk.as_ref() {
            Some(disk) => pieces_over_disk(disk.geometry(), &self.device, arena, first, count),
            None => self.device.pieces(arena, first, count),
        }
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        match self.disk.as_ref() {
            Some(disk) => resolve_over_disk(disk.geometry(), &self.device, place),
            None => self.device.resolve(place),
        }
    }
}

impl<D: HostCopyDevice> JobQueue for HostCopyQueue<D> {
    fn job_refused(error: JobError<Self::Error>) -> Self::Error {
        D::job_refused(error)
    }

    fn lost(detail: String) -> Self::Error {
        D::lost(detail)
    }
}

impl<D: HostCopyDevice> DeviceErrors for HostCopyQueue<D> {
    type Error = D::Error;

    fn pool_refusal(refusal: PoolRefusal) -> Self::Error {
        D::pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &Self::Error) -> bool {
        D::is_ordinary_busy(error)
    }

    fn torn(error: Self::Error) -> Self::Error {
        D::torn(error)
    }
}

impl<D: HostCopyDevice> CopyQueue for HostCopyQueue<D> {
    /// A queue over a disk tier is the only road to its blocks.
    fn store_only_behind_the_queue(&self) -> bool {
        self.disk.is_some()
    }

    fn copy_bytes_most(&self) -> u64 {
        self.limits.copy_bytes_most
    }

    fn copies_a_submission(&self) -> usize {
        self.limits.copies_a_submission
    }

    fn batches_in_flight(&self) -> Option<usize> {
        Some(self.card.limit())
    }

    fn max_batch_bytes(&self, _toward: CopyDirection, _at: BatchAt) -> Option<u64> {
        self.limits.max_batch_bytes
    }

    fn batches_held_on_card(&self) -> usize {
        self.card.held()
    }

    fn after_compute(&mut self) -> Result<(), Self::Error> {
        self.device.finish_compute()
    }

    fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, Self::Error> {
        if copies.len() > self.limits.copies_a_submission {
            return Err(Self::refused(format!(
                "host_copy: {} copies past a submission's {}",
                copies.len(),
                self.limits.copies_a_submission
            )));
        }
        let mut resolved = Vec::with_capacity(copies.len());
        for copy in copies {
            if copy.bytes > self.limits.copy_bytes_most {
                return Err(Self::refused(format!(
                    "host_copy: a copy of {} B past {} B",
                    copy.bytes, self.limits.copy_bytes_most
                )));
            }
            let bytes = copy.bytes;
            resolved.push(
                match (self.side(copy.dst, bytes)?, self.side(copy.src, bytes)?) {
                    (Side::Memory(dst), Side::Memory(src)) => Step::Memory { dst, src, bytes },
                    (
                        Side::Disk {
                            arena,
                            block,
                            offset,
                        },
                        Side::Memory(src),
                    ) => Step::ToDisk {
                        arena,
                        block,
                        offset,
                        src,
                        bytes,
                    },
                    (
                        Side::Memory(dst),
                        Side::Disk {
                            arena,
                            block,
                            offset,
                        },
                    ) => Step::FromDisk {
                        dst,
                        arena,
                        block,
                        offset,
                        bytes,
                    },
                    (Side::Disk { .. }, Side::Disk { .. }) => {
                        return Err(Self::refused(format!(
                            "host_copy: a copy between two blocks of the key/value disk tier                              ({:?} to {:?})",
                            copy.src, copy.dst
                        )));
                    }
                },
            );
        }
        if resolved.is_empty() {
            return Ok(Submitted::Done);
        }
        let (disk, hands) = (self.disk.clone(), self.hands.clone());
        self.queue(|fence| Work::Copies {
            fence,
            copies: resolved,
            disk,
            hands,
        })
    }

    fn poll(&mut self, fence: Fence) -> FenceState {
        let state = self.shared.lock();
        if fence.0 <= state.done {
            FenceState::Done
        } else if state.failure.is_some() || state.cancelled {
            FenceState::Failed(Failure::MoveFailed)
        } else {
            FenceState::Pending
        }
    }

    fn wait(&mut self, fence: Fence, timeout: Duration) -> Result<(), Self::Error> {
        let until = Instant::now() + timeout;
        let mut state = self.shared.lock();
        loop {
            if fence.0 <= state.done {
                return Ok(());
            }
            if let Some(why) = &state.failure {
                return Err(Self::refused(why.clone()));
            }
            if state.cancelled {
                return Err(Self::refused(
                    "host_copy: the queue was given up".to_owned(),
                ));
            }
            let now = Instant::now();
            if now >= until {
                return Err(Self::refused(format!(
                    "host_copy: fence {} not complete within {timeout:?}",
                    fence.0
                )));
            }
            state = self
                .shared
                .changed
                .wait_timeout(state, until - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    fn stall_is_loss(&self) -> Duration {
        self.limits.stall_is_loss
    }

    fn lose(&mut self) -> Failure {
        if let Some(lost) = self.lost {
            return lost;
        }
        let lost = {
            let mut state = self.shared.lock();
            state.cancelled = true;
            // a copy running now may still write what it named; none running, the thread checks the
            // cancel under this lock before its next and writes nothing more
            if state.running {
                Failure::DeviceLost
            } else {
                Failure::MoveFailed
            }
        };
        self.shared.changed.notify_all();
        self.work = None;
        self.lost = Some(lost);
        lost
    }

    fn settle_staging(&mut self) -> Result<(), Self::Error> {
        if self.lost == Some(Failure::DeviceLost) {
            return Err(Self::refused(
                "host_copy: the queue was lost with a copy running: no block may move".to_owned(),
            ));
        }
        Ok(())
    }
}

impl<D: HostCopyDevice> Drop for HostCopyQueue<D> {
    /// **Gives the thread up**: every piece of work not begun is skipped, and the thread is joined,
    /// unless it was lost with a copy running (it may never end; it holds the places itself, so
    /// nothing it writes is freed under it).
    fn drop(&mut self) {
        self.shared.lock().cancelled = true;
        self.shared.changed.notify_all();
        self.work = None;
        if let Some(thread) = self.thread.take()
            && self.lost != Some(Failure::DeviceLost)
        {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
#[path = "host_copy_tests.rs"]
pub(crate) mod tests;
