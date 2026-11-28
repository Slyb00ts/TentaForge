// =============================================================================
// File: jobs.rs
// Description: A card's copy-queue job table (ADR-0069 step 3, slice 3a-0 = 2b-3a): the host's group 44 tickets, the engine's spill and fill jobs and the pool's own submissions under one scheduler a card, fed in batches through a CopyQueue (engine jobs first, a full queue stopping every job going the way it refused), each job's progress counted from the batches seen complete, and a block move ordered behind every job that touches it.
// Example: jobs.add(JobKey::Host(ticket), Some(CopyDirection::Out), copies, touches)?; jobs.advance_at(&mut queue, BatchAt::Elsewhere)?; let done = jobs.get(JobKey::Host(ticket)).map(CardJob::progress);
// =============================================================================

//! **One table a model's engine on a card, three clients** (host tickets, engine jobs, pool
//! submissions); only the device's [`CopyQueue::batches_in_flight`] counter is the card's, over
//! every model's table. AMD's `kernels/transfer.rs` held this table until
//! slice 3a-0 (`evidence/TF-P02-104/adr0069-step3-transfer-engine-20261120.md` §5, the 2b plan's
//! 2b-3a): every statement of its feeding, its batch cut, its stall rule and its drain is the same,
//! the copies held as [`CopyOp`]s in place of AMD's packets (the device builds its packets in
//! [`CopyQueue::try_submit`]). What the table adds is what a device states: a batch ends at
//! [`CopyQueue::max_batch_bytes`] (asked with the job's direction and the point the caller feeds at,
//! [`Jobs::advance_at`]) as well as at [`CopyQueue::copies_a_submission`] copies, the table
//! submits nothing while it holds [`CopyQueue::batches_in_flight`] batches (the device answers
//! [`Submitted::Full`] past the card's count over every model), a batch [`Submitted::Done`] at its
//! submission counts at once, and [`Jobs::order_before`] answers where [`Jobs::drain`] would wait.
//! With both caps `None` and no `Done` (AMD), every submission is the one the AMD table made.
//!
//! **A job of the disk tier is no job of the card's queue** ([`JobWay::Tier`]: a sink and a rise,
//! whose every copy is between host memory and the tier's file, on the tier's own queue,
//! [`crate::deep_queue::DeepQueue`]). Its batches are cut at [`crate::deep_queue::DEEP_BATCH_BYTES`]
//! and held back by that queue's own [`Submitted::Full`] alone: never cut at the card's
//! [`CopyQueue::max_batch_bytes`], never counted against [`CopyQueue::batches_in_flight`], and a
//! card job is never held back by one. (Cut and counted as the card's, a sink left an RTX 3090
//! one 16 MiB batch a word, 512 blocks in 13.7 s, though none of its copies touched the card: the
//! 3090's reading of 2026-11-24.)
//!
//! **The stall rule** (the coordinator's Q3 of 2026-11-22): a table counts a stall only while it
//! holds a batch in flight and nothing moved for [`CopyQueue::stall_is_loss`]; a table whose jobs
//! wait with no batch of their own (answered [`Submitted::Full`] because another model's table holds
//! the card's slot) is waiting, not stalled. **The guard**: a table answered full for as long while
//! no queue of the card holds a batch ([`CopyQueue::batches_held_on_card`] zero: a slot leaked)
//! counts as stalled too, so nothing waits forever; that clock starts at the first advance that sees
//! the card hold no batch.

use crate::deep_queue::DEEP_BATCH_BYTES;
use crate::device::{BatchAt, CopyQueue, Failure, FenceState, Submitted};
use crate::place::{CopyOp, DeviceAddr, Fence};
use crate::refusal::PoolRefusal;
use crate::transfer::CopyDirection;
use std::collections::VecDeque;
use std::fmt;
use std::time::{Duration, Instant};

/// **What a job answers to a poll** (ABI 54 group 44 on one card).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobState {
    /// Copies still to submit, or submitted and not complete.
    Pending,
    /// Every copy submitted and complete.
    Done,
    /// Cancelled, and every copy it submitted complete: nothing more of it moves.
    Cancelled,
    /// The card's copy queue failed under it.
    Failed,
}

/// **A job's state and the bytes its completed copies moved.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobProgress {
    pub state: JobState,
    pub bytes_moved: u64,
}

/// **Whose a card's job is**: the host's, under the ticket its group 44 word named, or the engine's
/// own (a spill or fill of blocks to or from the host store), under an id the engine numbers. The
/// two never meet: a host ticket never names an engine job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobKey {
    Host(u64),
    Engine(u64),
    /// **A submission the shared pool manager made through the card's copy queue**
    /// ([`Jobs::submit_tracked`]), under its fence: wholly fed when it is added, kept so a block
    /// move is ordered behind its copies, forgotten once it completed.
    Pool(u64),
    /// **A bank's copy of a synchronous image word's stream** ([`crate::transfer::BankStream`]),
    /// under the bank's number: a card moves one stream at a time, so a bank has one job at most.
    Stream(u64),
}

impl From<u64> for JobKey {
    fn from(ticket: u64) -> Self {
        Self::Host(ticket)
    }
}

/// **Which queue a job's copies are, and which way they go** ([`Jobs::add`]): what the table cuts
/// its batches by and counts them against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobWay {
    /// **Copies of the card's queue**: to the card ([`CopyDirection::In`]) or to the host
    /// ([`CopyDirection::Out`]); `None` for a job of copies both ways (a spill and a fill in one
    /// engine job, which no road makes today), held to the smaller of the two directions' caps.
    Card(Option<CopyDirection>),
    /// **Copies of the disk tier's queue**, every one between host memory and the tier (a sink, a
    /// rise): the module's note.
    Tier,
}

impl From<Option<CopyDirection>> for JobWay {
    fn from(toward: Option<CopyDirection>) -> Self {
        Self::Card(toward)
    }
}

impl From<CopyDirection> for JobWay {
    fn from(toward: CopyDirection) -> Self {
        Self::Card(Some(toward))
    }
}

/// **One job of a card**: its copies, where they go, how far they are fed, and the batches in flight.
#[derive(Debug)]
pub struct CardJob {
    key: JobKey,
    /// Which queue the copies are and which way they go.
    way: JobWay,
    copies: Vec<CopyOp>,
    /// The device ranges the copies read or write.
    touches: Vec<(DeviceAddr, DeviceAddr)>,
    /// Copies submitted so far.
    fed: usize,
    /// The batches in flight, `(fence, bytes)`, oldest first.
    in_flight: VecDeque<(Fence, u64)>,
    /// The bytes of the batches seen complete.
    moved: u64,
    cancelled: bool,
    failed: bool,
}

impl CardJob {
    /// The job's key.
    #[must_use]
    pub fn key(&self) -> JobKey {
        self.key
    }

    /// **Its state**: a cancelled job answers `Cancelled` once its submitted batches drain, fed or
    /// not (ABI 54 point 5).
    #[must_use]
    pub fn state(&self) -> JobState {
        if self.failed {
            JobState::Failed
        } else if !self.in_flight.is_empty() {
            JobState::Pending
        } else if self.cancelled {
            JobState::Cancelled
        } else if self.fed == self.copies.len() {
            JobState::Done
        } else {
            JobState::Pending
        }
    }

    /// Its state and the bytes its completed batches moved.
    #[must_use]
    pub fn progress(&self) -> JobProgress {
        JobProgress {
            state: self.state(),
            bytes_moved: self.moved,
        }
    }

    /// Which queue the copies are and which way they go.
    #[must_use]
    pub fn way(&self) -> JobWay {
        self.way
    }

    /// Whether more copies wait to be submitted.
    fn feeding(&self) -> bool {
        !self.failed && !self.cancelled && self.fed < self.copies.len()
    }

    /// **Where the next batch ends**: at `most` copies, and where the next copy would carry the batch
    /// past `cap` bytes (never before one copy: the codec cuts no copy past the cap).
    fn batch_end(&self, most: usize, cap: Option<u64>) -> usize {
        let end = (self.fed + most).min(self.copies.len());
        let Some(cap) = cap else {
            return end;
        };
        let (mut cut, mut bytes) = (self.fed, 0_u64);
        while cut < end {
            let next = self.copies.get(cut).map_or(0, |copy| copy.bytes);
            if cut > self.fed && bytes.saturating_add(next) > cap {
                break;
            }
            bytes = bytes.saturating_add(next);
            cut += 1;
        }
        cut
    }
}

/// **Where a block move stands against the jobs that touch it** ([`Jobs::order_before`]); it never
/// waits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ordered {
    /// No touching job holds copies: the blocks may move.
    Clear,
    /// **Every touching copy is submitted**, the oldest touching batch at this fence: ask again once
    /// it is done ([`Jobs::drain`] waits it, as AMD's drain always did).
    Behind(Fence),
    /// **A touching job still has copies to submit**: ask again after this fence (the oldest
    /// touching batch, else another job's oldest, which frees the queue), or at once with `None`.
    Unfed(Option<Fence>),
}

/// **Why the table refused, or the queue's own error.**
#[derive(Debug, PartialEq, Eq)]
pub enum JobError<E> {
    /// The queue's error (a submission refused, a wait failed).
    Queue(E),
    /// A batch's fence answered failed: the caller gives the queue up ([`CopyQueue::lose`]).
    Failed(Failure),
    /// A job already holds this key.
    InFlight(JobKey),
    /// **This table's batches in flight and nothing moved for the queue's
    /// [`CopyQueue::stall_is_loss`]**, or its jobs answered full for as long while no queue of the
    /// card held a batch (a leaked slot, [`CopyQueue::batches_held_on_card`] zero).
    Stalled(Duration),
    /// More copies, or more bytes, than one submission carries.
    PastSubmission {
        copies: usize,
        most: usize,
        bytes: u64,
        cap: Option<u64>,
    },
}

impl<E: fmt::Debug> fmt::Display for JobError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Queue(error) => write!(f, "{error:?}"),
            Self::Failed(failure) => write!(f, "a transfer batch failed ({failure:?})"),
            Self::InFlight(key) => {
                write!(
                    f,
                    "transfer ticket {key:?} is already in flight on this card"
                )
            }
            Self::Stalled(wait) => write!(f, "a transfer job moved nothing for {wait:?}"),
            Self::PastSubmission {
                copies, most, cap, ..
            } if cap.is_none() || copies > most => {
                write!(f, "{copies} copies in one submission (at most {most})")
            }
            Self::PastSubmission { bytes, cap, .. } => write!(
                f,
                "{bytes} bytes in one submission (at most {})",
                cap.unwrap_or(u64::MAX)
            ),
        }
    }
}

/// **A card's jobs**, in the order they were enqueued, when one last moved (or the stall clock
/// last started), and whether the last advance waited behind another table's batch.
#[derive(Debug)]
pub struct Jobs {
    jobs: Vec<CardJob>,
    progressed: Instant,
    behind: bool,
}

impl Default for Jobs {
    fn default() -> Self {
        Self {
            jobs: Vec::new(),
            progressed: Instant::now(),
            behind: false,
        }
    }
}

impl Jobs {
    /// **The batches of the card's queue this table holds in flight**: what
    /// [`CopyQueue::batches_in_flight`] bounds. A batch of the disk tier's queue is none of them.
    fn card_batches_held(&self) -> usize {
        self.jobs
            .iter()
            .filter(|job| job.way != JobWay::Tier)
            .map(|job| job.in_flight.len())
            .sum()
    }

    /// **Adds a job of `copies` under `key`, going `way`** (to the card or the host, `None` both
    /// ways, or the disk tier's: [`JobWay`]); refused for a key a job already holds.
    ///
    /// # Errors
    /// [`JobError::InFlight`].
    pub fn add<E>(
        &mut self,
        key: impl Into<JobKey>,
        way: impl Into<JobWay>,
        copies: Vec<CopyOp>,
        touches: Vec<(DeviceAddr, DeviceAddr)>,
    ) -> Result<(), JobError<E>> {
        let key = key.into();
        if self.jobs.iter().any(|job| job.key == key) {
            return Err(JobError::InFlight(key));
        }
        if self.pending() == 0 {
            self.progressed = Instant::now();
        }
        self.jobs.push(CardJob {
            key,
            way: way.into(),
            copies,
            touches,
            fed: 0,
            in_flight: VecDeque::new(),
            moved: 0,
            cancelled: false,
            failed: false,
        });
        Ok(())
    }

    /// **Moves every job on without waiting, the engine's jobs fed first** (a step's room waits on
    /// them, a host move does not; first among the jobs going each way: a host job going the other
    /// way is fed beside an engine job its way's full answer holds back, `Fed`), every batch fed `at` the point the caller names ([`BatchAt`]:
    /// [`BatchAt::FeedPoint`] right after a word's last host copy, [`BatchAt::Elsewhere`] for every
    /// other caller, what `advance` was): [`Self::advance_first`] over [`JobKey::Engine`].
    ///
    /// # Errors
    /// As [`Self::advance_first`].
    pub fn advance_at<Q: CopyQueue>(
        &mut self,
        queue: &mut Q,
        at: BatchAt,
    ) -> Result<(), JobError<Q::Error>> {
        self.advance_first(queue, at, |job| matches!(job.key, JobKey::Engine(_)))
    }

    /// **Moves every job on without waiting, feeding the jobs `first` names before the others**:
    /// each batch seen complete is counted, then the jobs still feeding submit what the queue takes,
    /// oldest job first after the named ones, in batches of at most [`CopyQueue::copies_a_submission`]
    /// copies and [`CopyQueue::max_batch_bytes`] bytes (of the job's direction, fed `at`). **A queue
    /// that answers full ends the feeding of the jobs going that way** (`Fed`: a device may hold
    /// a window of batches a way, and one full toward the host holds back no batch toward the card;
    /// a job of copies both ways is ended by either and ends both); this table holding
    /// [`CopyQueue::batches_in_flight`] batches ends the feeding of every job of the card. The disk
    /// tier's jobs ([`JobWay::Tier`]) are fed beside them, cut at [`DEEP_BATCH_BYTES`] and ended by
    /// their own queue's full answer alone (the module's note). A queue that refuses, a failed fence, or a stall (the module's rule: this table's
    /// batches in flight and nothing moved for [`CopyQueue::stall_is_loss`], or its jobs held back
    /// for as long while no queue of the card holds a batch) is the queue's failure: the caller gives
    /// the queue up and every job fails. Jobs that wait behind another table's batch are no stall.
    ///
    /// # Errors
    /// The queue's refusal, a failed fence, or the stall.
    pub fn advance_first<Q: CopyQueue>(
        &mut self,
        queue: &mut Q,
        at: BatchAt,
        first: impl Fn(&CardJob) -> bool,
    ) -> Result<(), JobError<Q::Error>> {
        let mut moved = false;
        for job in &mut self.jobs {
            while let Some(&(fence, bytes)) = job.in_flight.front() {
                match queue.poll(fence) {
                    FenceState::Pending => break,
                    FenceState::Done => {}
                    FenceState::Failed(failure) => return Err(JobError::Failed(failure)),
                }
                job.in_flight.pop_front();
                job.moved += bytes;
                moved = true;
            }
        }
        let (most, batches) = (queue.copies_a_submission(), queue.batches_in_flight());
        let mut order: Vec<usize> = (0..self.jobs.len()).collect();
        order.sort_by_key(|&index| !self.jobs.get(index).is_some_and(&first));
        // the card's slots hold the card's batches alone; each queue ends its own jobs' feeding,
        // the card's a way
        let mut held = self.card_batches_held();
        let mut fed = Fed::default();
        for index in order {
            let Some(job) = self.jobs.get_mut(index) else {
                continue;
            };
            let (way, tier) = (job.way, job.way == JobWay::Tier);
            // asked once a job, and only of a job that feeds (a device's figure is its own to count)
            let mut cap = None;
            while job.feeding() {
                if !tier && batches.is_some_and(|batches| held >= batches) {
                    fed.end_card();
                }
                if fed.ended(way) {
                    break;
                }
                let cap = *cap.get_or_insert_with(|| batch_cap(&*queue, way, at));
                let end = job.batch_end(most, cap);
                let part = job.copies.get(job.fed..end).unwrap_or_default();
                let bytes = part.iter().map(|copy| copy.bytes).sum();
                match queue.try_submit(part).map_err(JobError::Queue)? {
                    Submitted::At(fence) => {
                        job.in_flight.push_back((fence, bytes));
                        job.fed = end;
                        held += usize::from(!tier);
                        moved = true;
                    }
                    Submitted::Done => {
                        job.moved += bytes;
                        job.fed = end;
                        moved = true;
                    }
                    Submitted::Full => fed.end(way),
                }
            }
        }
        let holds = self.jobs.iter().any(|job| !job.in_flight.is_empty());
        let behind = self.behind;
        self.behind = false;
        if moved || self.pending() == 0 {
            self.progressed = Instant::now();
        } else if holds {
            // a batch of this table's that moves nothing: the clock runs
            if self.progressed.elapsed() > queue.stall_is_loss() {
                return Err(JobError::Stalled(queue.stall_is_loss()));
            }
        } else if queue.batches_held_on_card() > 0 {
            // **waiting for another table's batch** (the card's slot held elsewhere): no stall of
            // this table's
            self.behind = true;
        } else if behind {
            // jobs held back while the card holds no batch, first seen now: the clock starts here
            self.progressed = Instant::now();
        } else if self.progressed.elapsed() > queue.stall_is_loss() {
            // held back as long while the card holds no batch at all: a leaked slot
            return Err(JobError::Stalled(queue.stall_is_loss()));
        }
        Ok(())
    }

    /// **Where a move of the blocks at `moved` stands, without waiting** (every job with `None`):
    /// the device's staging settled ([`CopyQueue::settle_staging`]), the touching jobs fed first,
    /// then [`Ordered`]. A job that touches none of them keeps running.
    ///
    /// # Errors
    /// The staging's or the advance's failure.
    pub fn order_before<Q: CopyQueue>(
        &mut self,
        queue: &mut Q,
        moved: Option<&[(DeviceAddr, DeviceAddr)]>,
    ) -> Result<Ordered, JobError<Q::Error>> {
        queue.settle_staging().map_err(JobError::Queue)?;
        let named = |job: &CardJob| moved.is_none_or(|moved| overlaps(&job.touches, moved));
        self.advance_first(queue, BatchAt::Elsewhere, named)?;
        let waiting = self
            .jobs
            .iter()
            .filter(|job| named(job))
            .filter_map(|job| job.in_flight.front().map(|(fence, _)| *fence))
            .min();
        if self.jobs.iter().any(|job| named(job) && job.feeding()) {
            // a named job still to feed behind a queue the others fill: the oldest batch in flight
            return Ok(Ordered::Unfed(waiting.or_else(|| {
                self.jobs
                    .iter()
                    .filter_map(|job| job.in_flight.front().map(|(fence, _)| *fence))
                    .min()
            })));
        }
        Ok(waiting.map_or(Ordered::Clear, Ordered::Behind))
    }

    /// **Runs every job whose copies touch `moved` to its end, waiting** (every job with `None`):
    /// [`Self::order_before`] in a loop with [`CopyQueue::wait`], what a word that moves blocks does
    /// first (a spill, a relocation), so no copy reads or writes a block after it moved.
    ///
    /// # Errors
    /// As [`Self::order_before`], or the wait's failure.
    pub fn drain<Q: CopyQueue>(
        &mut self,
        queue: &mut Q,
        moved: Option<&[(DeviceAddr, DeviceAddr)]>,
    ) -> Result<(), JobError<Q::Error>> {
        loop {
            match self.order_before(queue, moved)? {
                Ordered::Clear => return Ok(()),
                Ordered::Behind(fence) | Ordered::Unfed(Some(fence)) => {
                    let wait = queue.stall_is_loss();
                    queue.wait(fence, wait).map_err(JobError::Queue)?;
                }
                Ordered::Unfed(None) => {}
            }
        }
    }

    /// **Advances every job until none is pending, before a re-cut** (a device whose arenas move,
    /// [`crate::DeviceCaps::arenas_move`], ADR-0069 2b-A): [`Self::advance_at`] (elsewhere) again while it moves a
    /// job to its end (on a device whose every submission is [`Submitted::Done`] one advance ends
    /// them all). A finished job stays in the table until it is retired or collected: it reads
    /// nothing, so it is no obstacle. What a device's [`crate::ComputeOrder::settle_copy_jobs`]
    /// answers through its own job-error mapping (AMD's is `job_error`).
    ///
    /// **The device's staging is settled first** ([`CopyQueue::settle_staging`], as
    /// [`Self::order_before`] does): AMD's banks are waited, and a queue lost without a certain
    /// retirement refuses here, now and at every later re-cut (ADR-0032: its copies may still write
    /// the old addresses, though the table holds no job any more).
    ///
    /// **An advance that fails is the queue's failure, as [`Self::advance_first`]'s contract says**:
    /// the queue is given up ([`CopyQueue::lose`]) and every job fails, then the error is answered.
    /// Where the loss is uncertain ([`Failure::DeviceLost`]) and the advance's error is a fence or a
    /// stall, the answer is `JobError::Failed(Failure::DeviceLost)`, which says more than the fence's
    /// provisional kind, so a device tells a certain retirement from an uncertain one; the queue's own
    /// error (`JobError::Queue`) is answered as it is.
    ///
    /// **A job still pending once an advance ends none** is answered as the queue's error
    /// [`PoolRefusal::Fault`] (`recut_jobs: N copy jobs are still pending ...`), never waited out:
    /// its copies were resolved to addresses the re-cut replaces, and on a device whose every copy
    /// completes at its submission (the Apple GPU until step 3) a job left pending is a broken
    /// invariant. **A device whose copies are really asynchronous at a re-cut must not answer
    /// this**: it answers the ordinary `BUSY` and asks the re-cut again once its copies landed (step
    /// 3's transfer engine), so it does not call this until then.
    ///
    /// # Errors
    /// The staging's refusal as `JobError::Queue`; the advance's [`JobError`], the queue given up; a
    /// job still pending as `JobError::Queue` of the device's [`PoolRefusal::Fault`].
    pub fn settle_for_recut<Q: CopyQueue>(
        &mut self,
        queue: &mut Q,
    ) -> Result<(), JobError<Q::Error>> {
        queue.settle_staging().map_err(JobError::Queue)?;
        let mut pending = self.pending();
        while pending > 0 {
            if let Err(error) = self.advance_at(queue, BatchAt::Elsewhere) {
                let lost = queue.lose();
                self.fail_all();
                return Err(match error {
                    JobError::Failed(_) | JobError::Stalled(_) if lost == Failure::DeviceLost => {
                        JobError::Failed(Failure::DeviceLost)
                    }
                    error => error,
                });
            }
            let left = self.pending();
            if left >= pending {
                return Err(JobError::Queue(Q::pool_refusal(PoolRefusal::Fault {
                    detail: format!(
                        "recut_jobs: {left} copy jobs are still pending after the job table's \
                         advance; an arena that moves is never re-cut under a copy in flight"
                    ),
                })));
            }
            pending = left;
        }
        Ok(())
    }

    /// The jobs whose copies are not all complete.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.jobs
            .iter()
            .filter(|job| job.state() == JobState::Pending)
            .count()
    }

    /// The jobs this table holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.jobs.len()
    }

    /// Whether the table holds no job.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    /// Every job, in the order they were enqueued.
    pub fn iter(&self) -> impl Iterator<Item = &CardJob> {
        self.jobs.iter()
    }

    /// `key`'s job, `None` for no such job.
    pub fn get(&self, key: impl Into<JobKey>) -> Option<&CardJob> {
        let key = key.into();
        self.jobs.iter().find(|job| job.key == key)
    }

    /// **Stops feeding `key`'s copies**; those submitted still complete. `false` for no such job.
    pub fn cancel(&mut self, key: impl Into<JobKey>) -> bool {
        let key = key.into();
        match self.jobs.iter_mut().find(|job| job.key == key) {
            Some(job) => {
                job.cancelled = true;
                true
            }
            None => false,
        }
    }

    /// **Waits what `key`'s job has in flight on the queue, feeding nothing**: its newest fence (a
    /// queue completes its fences in order, so every batch of the job before it is complete then);
    /// nothing for a job with nothing in flight or no such job. What a rollback waits before the
    /// blocks a cancelled job wrote go back: no other job is fed or run to its end for it.
    ///
    /// # Errors
    /// The wait's failure.
    pub fn wait_in_flight<Q: CopyQueue>(
        &mut self,
        queue: &mut Q,
        key: impl Into<JobKey>,
    ) -> Result<(), JobError<Q::Error>> {
        let key = key.into();
        let newest = self
            .jobs
            .iter()
            .find(|job| job.key == key)
            .and_then(|job| job.in_flight.back().map(|(fence, _)| *fence));
        if let Some(fence) = newest {
            let wait = queue.stall_is_loss();
            queue.wait(fence, wait).map_err(JobError::Queue)?;
        }
        Ok(())
    }

    /// **Removes `key`'s job once nothing of it is in flight**, answering its last progress;
    /// `None` for no such job, `Some(Pending)` (kept) while copies are in flight.
    pub fn retire(&mut self, key: impl Into<JobKey>) -> Option<JobProgress> {
        let key = key.into();
        let at = self.jobs.iter().position(|job| job.key == key)?;
        let progress = self.jobs.get(at)?.progress();
        if progress.state != JobState::Pending {
            self.jobs.remove(at);
        }
        Some(progress)
    }

    /// **Submits `copies`, going `toward` the card or the host and fed `at`, as one submission and
    /// keeps it as a job** ([`JobKey::Pool`] under its fence, every copy fed, `touches` the ranges
    /// they read and write), so [`Self::drain`] orders a block move behind it as behind every job; the
    /// byte cap is [`CopyQueue::max_batch_bytes`] of that direction and point. [`Submitted::Full`] with nothing written or kept when
    /// the queue takes nothing now (its own answer, or this table already holding
    /// [`CopyQueue::batches_in_flight`] batches); [`Submitted::Done`] is complete and not kept. The
    /// pool submissions already seen complete are forgotten first.
    ///
    /// # Errors
    /// More copies or bytes than a submission carries, or the queue's refusal.
    pub fn submit_tracked<Q: CopyQueue>(
        &mut self,
        queue: &mut Q,
        toward: Option<CopyDirection>,
        at: BatchAt,
        copies: Vec<CopyOp>,
        touches: Vec<(DeviceAddr, DeviceAddr)>,
    ) -> Result<Submitted, JobError<Q::Error>> {
        self.jobs
            .retain(|job| !matches!(job.key, JobKey::Pool(_)) || job.state() == JobState::Pending);
        let way = JobWay::Card(toward);
        let (most, cap) = (queue.copies_a_submission(), batch_cap(&*queue, way, at));
        let bytes: u64 = copies.iter().map(|copy| copy.bytes).sum();
        if copies.len() > most || cap.is_some_and(|cap| bytes > cap) {
            return Err(JobError::PastSubmission {
                copies: copies.len(),
                most,
                bytes,
                cap,
            });
        }
        // the table's own count, its batches seen complete read first (as an advance reads them),
        // so a cap is never answered full by a batch already done
        if let Some(batches) = queue.batches_in_flight() {
            for job in &mut self.jobs {
                while let Some(&(fence, bytes)) = job.in_flight.front() {
                    match queue.poll(fence) {
                        FenceState::Pending => break,
                        FenceState::Done => {}
                        FenceState::Failed(failure) => return Err(JobError::Failed(failure)),
                    }
                    job.in_flight.pop_front();
                    job.moved += bytes;
                }
            }
            // (a batch of the disk tier's queue holds none of the card's slots)
            if self.card_batches_held() >= batches {
                return Ok(Submitted::Full);
            }
        }
        let fence = match queue.try_submit(&copies).map_err(JobError::Queue)? {
            Submitted::At(fence) => fence,
            other => return Ok(other),
        };
        if self.pending() == 0 {
            self.progressed = Instant::now();
        }
        self.jobs.push(CardJob {
            key: JobKey::Pool(fence.0),
            way,
            fed: copies.len(),
            copies,
            touches,
            in_flight: VecDeque::from([(fence, bytes)]),
            moved: 0,
            cancelled: false,
            failed: false,
        });
        Ok(Submitted::At(fence))
    }

    /// Every job fails: its queue is gone, and nothing of it is in flight any more.
    pub fn fail_all(&mut self) {
        for job in &mut self.jobs {
            job.failed = true;
            job.in_flight.clear();
        }
    }
}

/// **Which feedings of one advance have ended** ([`Jobs::advance_first`]): toward the card, toward
/// the host, and the disk tier's queue's, each ended by a [`Submitted::Full`] answered to a job
/// going that way.
///
/// **Why the card's is two.** A device may bound what it holds a way (NVIDIA's copy window: the
/// batches in flight toward the host and those toward the card each have their own bytes), so its
/// full answer to a demote says nothing of an import. One flag for the card left the import, or the
/// fill a step waits for, unfed for that advance behind a full window the other way. A device
/// with one queue for both ways answers the second way full itself, with nothing written, so its
/// batches go out as before; only a batch small enough to fit where the refused one did not goes
/// ahead of it, and the refused job is still the first one asked at the next advance.
#[derive(Clone, Copy, Debug, Default)]
struct Fed {
    to_card: bool,
    to_host: bool,
    tier: bool,
}

impl Fed {
    /// Whether the feeding of a job going `way` has ended: a job of copies both ways by either.
    const fn ended(self, way: JobWay) -> bool {
        match way {
            JobWay::Tier => self.tier,
            JobWay::Card(Some(CopyDirection::In)) => self.to_card,
            JobWay::Card(Some(CopyDirection::Out)) => self.to_host,
            JobWay::Card(None) => self.to_card || self.to_host,
        }
    }

    /// A job going `way` was answered full: that way's feeding ends, both of the card's for a job
    /// of copies both ways (its refusal names neither).
    const fn end(&mut self, way: JobWay) {
        match way {
            JobWay::Tier => self.tier = true,
            JobWay::Card(Some(CopyDirection::In)) => self.to_card = true,
            JobWay::Card(Some(CopyDirection::Out)) => self.to_host = true,
            JobWay::Card(None) => self.end_card(),
        }
    }

    /// The table holds every batch the card lets it: the feeding of every job of the card ends.
    const fn end_card(&mut self) {
        self.to_card = true;
        self.to_host = true;
    }
}

/// **A job's batch cap**: [`CopyQueue::max_batch_bytes`] of its direction fed `at`, for a job of
/// copies both ways the smaller of the two directions' (no cap only where neither has one), and
/// for a job of the disk tier's queue that queue's [`DEEP_BATCH_BYTES`] at every point.
fn batch_cap<Q: CopyQueue + ?Sized>(queue: &Q, way: JobWay, at: BatchAt) -> Option<u64> {
    match way {
        JobWay::Tier => Some(DEEP_BATCH_BYTES),
        JobWay::Card(Some(toward)) => queue.max_batch_bytes(toward, at),
        JobWay::Card(None) => {
            let (out, into) = (
                queue.max_batch_bytes(CopyDirection::Out, at),
                queue.max_batch_bytes(CopyDirection::In, at),
            );
            match (out, into) {
                (Some(out), Some(into)) => Some(out.min(into)),
                (one, other) => one.or(other),
            }
        }
    }
}

/// Whether any of `ranges` overlaps any of `others`.
fn overlaps(ranges: &[(DeviceAddr, DeviceAddr)], others: &[(DeviceAddr, DeviceAddr)]) -> bool {
    ranges
        .iter()
        .any(|(start, end)| others.iter().any(|(from, to)| start < to && from < end))
}
