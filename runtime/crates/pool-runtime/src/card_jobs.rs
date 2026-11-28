// =============================================================================
// File: card_jobs.rs
// Description: A card's jobs over any copy queue (ADR-0069, moved from AMD's kernels/transfer.rs CardTransfer): the one table of a card's host jobs (group 44's moves) and engine jobs (a pool's spills and fills), enqueued, moved on, waited, retired, cancelled and abandoned over a queue lent for the call, the queue given up where it fails, and the lent pair as the spill roads' SpillQueue and BlockMoveOrder.
// Example: let mut card = CardJobs::default(); card.enqueue(&mut queue, BatchAt::Elsewhere, JobKey::Engine(1), Some(CopyDirection::Out), copies, touches)?; card.lent(&mut queue).advance_jobs();
// =============================================================================

//! **One table a card.** Every model of a card and every road (a host's ticket, a spill job, a
//! relocation's order) reads the same [`Jobs`], so a second model's word moves the first's job on
//! and no block moves under a copy. The engine holds one [`CardJobs`] a card for its life and lends
//! its copy queue for each call ([`CardJobs::lent`]): the queue's views are built per word (they
//! borrow the engine's pool to resolve places), the table outlives them.
//!
//! **Statement for statement AMD's** (`CardTransfer`'s job functions before the move): a job is
//! added and what the queue takes now is fed; every word advances without waiting; a queue that
//! fails an advance, a drain or a wait is given up ([`CopyQueue::lose`]) and every job fails; where
//! the device may still write what its copies named ([`Failure::DeviceLost`]) the card is marked
//! lost uncertainly for the engine's life: no job is enqueued and no block moves on it again
//! (ADR-0032). What a device adds is its own staging (AMD's banks) around these calls.

use crate::device::{BatchAt, CopyQueue, DeviceErrors, Failure, FenceState, Resolve, Submitted};
use crate::jobs::{CardJob, JobError, JobKey, JobProgress, JobState, JobWay, Jobs};
use crate::place::{ArenaId, CopyOp, DeviceAddr, Fence, Loc};
use crate::refusal::PoolRefusal;
use crate::spill_roads::SpillQueue;
use crate::staged_legs::TierStaging;
use crate::transfer::CopyDirection;
use crate::views::BlockMoveOrder;
use std::time::{Duration, Instant};

/// **What a copy queue answers the job table's refusals with**: the device's own errors, so each
/// backend keeps its texts and classes.
pub trait JobQueue: CopyQueue {
    /// The device's error for a refusal of the job table (a key in flight, a stall, a submission
    /// past the queue's, a failed job, the queue's own error as it is).
    fn job_refused(error: JobError<Self::Error>) -> Self::Error
    where
        Self: Sized;

    /// **The device's error for a card whose queue was lost without a certain retirement**,
    /// `detail` the sentence that names it (it fences the model).
    fn lost(detail: String) -> Self::Error
    where
        Self: Sized;
}

/// **A card's jobs**: the table, whether its queue was lost uncertainly, and what the table gave the
/// queue up for.
#[derive(Debug, Default)]
pub struct CardJobs {
    jobs: Jobs,
    uncertain: bool,
    /// The first failure this table gave its queue up for ([`Self::gave_up`]).
    gave_up: Option<String>,
}

impl CardJobs {
    /// The table (a diagnostic reads it).
    #[must_use]
    pub const fn jobs(&self) -> &Jobs {
        &self.jobs
    }

    /// The table, for a device's own staging that submits through it ([`Jobs::submit_tracked`]).
    pub const fn jobs_mut(&mut self) -> &mut Jobs {
        &mut self.jobs
    }

    /// **Whether the card's queue was lost without a certain retirement**: its copies may still
    /// write anything they named.
    #[must_use]
    pub const fn uncertain(&self) -> bool {
        self.uncertain
    }

    /// **What this table gave its queue up for, at the card's last loss**: the failure of a word of
    /// its own (a refused submission, a failed fence, a stall, a wait that failed), in the error's
    /// words; `None` while no queue was lost, and where the last loss was the device's own
    /// ([`Self::fail`], [`Self::lose`]: it knows its own reason, and an earlier queue's failure is
    /// not this one's). **Once the card is lost uncertainly the cause stands for the engine's
    /// life**: it is what the fence names, and a later failure on the dead queue does not replace
    /// it. Until 2026-11-26 the failure was dropped where the queue was given up, so a fenced card
    /// said that its queue was lost and never why.
    #[must_use]
    pub fn gave_up(&self) -> Option<&str> {
        self.gave_up.as_deref()
    }

    /// **The sentence of a card whose queue was lost without a certain retirement**: that it was,
    /// `effect` (what the refused word does not do), and what the table gave the queue up for
    /// where it knows ([`Self::gave_up`]). One sentence for this table's refusals and a device's
    /// own beside them.
    #[must_use]
    pub fn lost_detail(&self, effect: &str) -> String {
        let lost = "a transfer queue was lost without a certain retirement";
        match &self.gave_up {
            Some(cause) => format!("{lost}: {effect} (the queue was given up for: {cause})"),
            None => format!("{lost}: {effect}"),
        }
    }

    /// Gives the queue up for `cause`, which becomes this loss's ([`Self::gave_up`]) unless the
    /// card was already lost uncertainly.
    pub(crate) fn give_up<Q: CopyQueue>(&mut self, queue: &mut Q, cause: &dyn std::fmt::Display) {
        let already_lost = self.uncertain;
        self.lose(queue);
        if !already_lost {
            self.gave_up = Some(cause.to_string());
        }
    }

    /// Whether no job of this card has a copy pending.
    #[must_use]
    pub fn jobs_idle(&self) -> bool {
        self.jobs.pending() == 0
    }

    /// **Whether a host job of this card has copies pending** (an import or export of group 44): an
    /// engine job enqueued now runs behind the copies already in the queue.
    #[must_use]
    pub fn host_jobs_pending(&self) -> bool {
        self.jobs
            .iter()
            .any(|job| matches!(job.key(), JobKey::Host(_)) && job.state() == JobState::Pending)
    }

    /// The job's state and bytes moved, `None` for no such job on this card.
    #[must_use]
    pub fn job(&self, key: impl Into<JobKey>) -> Option<JobProgress> {
        self.jobs.get(key).map(CardJob::progress)
    }

    /// Stops feeding the job's copies; `false` for no such job on this card.
    pub fn cancel(&mut self, key: impl Into<JobKey>) -> bool {
        self.jobs.cancel(key)
    }

    /// **Gives the queue up**: every job fails, and the card is marked where the device may still
    /// write what the copies named. Answers what the queue said of its copies.
    pub fn lose<Q: CopyQueue>(&mut self, queue: &mut Q) -> Failure {
        let failure = queue.lose();
        self.fail(failure);
        failure
    }

    /// **The queue was given up by the device itself** (its own staging failed): every job fails,
    /// and the card is marked for [`Failure::DeviceLost`]. What the table gave an earlier queue up
    /// for is forgotten (a card not yet lost uncertainly): this loss is not that one's.
    pub fn fail(&mut self, failure: Failure) {
        if !self.uncertain {
            self.gave_up = None;
        }
        if failure == Failure::DeviceLost {
            self.uncertain = true;
        }
        self.jobs.fail_all();
    }

    /// **Moves every job on without waiting** (each completion read once, what the queue takes
    /// submitted, each batch cut for the point `at` the caller names; the engine's spills are fed
    /// first): what a poll and any other word of the model does. A queue that fails is given up
    /// and every job fails; the failure is kept ([`Self::gave_up`]).
    ///
    /// **The caller says where in its word it stands** ([`BatchAt`]): the device's settle right
    /// after its word's last host copy says [`BatchAt::FeedPoint`], every other caller
    /// [`BatchAt::Elsewhere`]. This table never guesses, and it said `Elsewhere` for every caller
    /// until 2026-11-24, so a device's larger feed-point batch was never asked (the GB10's fill:
    /// one 32 MiB batch a word where its table allows 256 MiB).
    pub fn advance<Q: CopyQueue>(&mut self, queue: &mut Q, at: BatchAt) {
        if let Err(error) = self.jobs.advance_at(queue, at) {
            self.give_up(queue, &error);
        }
    }

    /// **Enqueues a job of `copies` under `key`, going `way`** (to the card or the host, `None`
    /// both ways, or the disk tier's: [`JobWay`]), and feeds what the queue takes now, `at` the
    /// point the caller names ([`Self::advance`]). Nothing of the job runs when this refuses.
    ///
    /// # Errors
    /// A key in flight on this card, or a card whose queue was lost uncertainly.
    pub fn enqueue<Q: JobQueue>(
        &mut self,
        queue: &mut Q,
        at: BatchAt,
        key: impl Into<JobKey>,
        way: impl Into<JobWay>,
        copies: Vec<CopyOp>,
        touches: Vec<(DeviceAddr, DeviceAddr)>,
    ) -> Result<(), Q::Error> {
        if self.uncertain {
            return Err(Q::lost(self.lost_detail("no job is enqueued")));
        }
        self.jobs
            .add(key, way, copies, touches)
            .map_err(Q::job_refused)?;
        self.advance(queue, at);
        Ok(())
    }

    /// **Removes the job once nothing of it is in flight**, answering its last progress (kept,
    /// `Pending`, while copies are in flight); `None` for no such job. The jobs are moved on first.
    pub fn retire<Q: CopyQueue>(
        &mut self,
        queue: &mut Q,
        key: impl Into<JobKey>,
    ) -> Option<JobProgress> {
        self.advance(queue, BatchAt::Elsewhere);
        self.jobs.retire(key)
    }

    /// **Ends the job now**: no more of it is fed, the copies it has in flight on the queue are
    /// waited ([`Jobs::wait_in_flight`]: no other job is fed or run to its end for it; the queue
    /// given up if the wait fails), and the job is removed: what a rollback does before the blocks
    /// the job wrote go back. `false` for no such job.
    pub fn abandon<Q: CopyQueue>(&mut self, queue: &mut Q, key: impl Into<JobKey>) -> bool {
        let key = key.into();
        if !self.jobs.cancel(key) {
            return false;
        }
        if let Err(error) = self.jobs.wait_in_flight(queue, key) {
            self.give_up(queue, &error);
        }
        // what the wait covered is counted, and the job, with nothing in flight, goes
        self.advance(queue, BatchAt::Elsewhere);
        let _ = self.jobs.retire(key);
        true
    }

    /// **Polls the job until it is no longer pending or `deadline` passes**, moving every job on
    /// meanwhile (each completion read without a blocking wait, whose timeout would give the queue
    /// up); its progress, `None` for no such job.
    pub fn wait<Q: CopyQueue>(
        &mut self,
        queue: &mut Q,
        key: impl Into<JobKey>,
        deadline: Instant,
    ) -> Option<JobProgress> {
        let key = key.into();
        loop {
            self.advance(queue, BatchAt::Elsewhere);
            let progress = self.job(key)?;
            if progress.state != JobState::Pending || Instant::now() >= deadline {
                return Some(progress);
            }
            std::thread::sleep(Duration::from_micros(50));
        }
    }

    /// **Orders a move of the blocks at `touched` after every copy that names them**: every job
    /// whose copies touch them run to its end (a spill or a relocation would otherwise move a block
    /// a copy still reads or writes); a job that touches none keeps running beside the move. A
    /// failure gives the queue up.
    ///
    /// # Errors
    /// A card whose queue was lost without a certain retirement, now or before: no block may move
    /// or be freed; the caller refuses the word, which fences the model.
    pub fn order_before_block_moves<Q: JobQueue>(
        &mut self,
        queue: &mut Q,
        touched: &[(DeviceAddr, DeviceAddr)],
    ) -> Result<(), Q::Error> {
        if !self.uncertain
            && let Err(error) = self.jobs.drain(queue, Some(touched))
        {
            self.give_up(queue, &error);
        }
        if self.uncertain {
            return Err(Q::lost(self.lost_detail("no block moves")));
        }
        Ok(())
    }

    /// **The table and `queue` as one**: the spill roads' [`SpillQueue`] and a relocation's
    /// [`BlockMoveOrder`] for this call.
    pub const fn lent<'a, Q: JobQueue>(&'a mut self, queue: &'a mut Q) -> LentJobs<'a, Q> {
        LentJobs { card: self, queue }
    }
}

/// **A card's jobs and its copy queue, lent together for a call** ([`CardJobs::lent`]): the queue's
/// own [`CopyQueue`], and over the table the [`SpillQueue`] and [`BlockMoveOrder`] every backend's
/// spill device answers.
#[derive(Debug)]
pub struct LentJobs<'a, Q: JobQueue> {
    card: &'a mut CardJobs,
    queue: &'a mut Q,
}

impl<Q: JobQueue> LentJobs<'_, Q> {
    /// The card's jobs.
    #[must_use]
    pub const fn card(&self) -> &CardJobs {
        self.card
    }

    /// The queue.
    pub const fn queue(&mut self) -> &mut Q {
        self.queue
    }
}

impl<Q: JobQueue> DeviceErrors for LentJobs<'_, Q> {
    type Error = Q::Error;

    fn pool_refusal(refusal: PoolRefusal) -> Self::Error {
        Q::pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &Self::Error) -> bool {
        Q::is_ordinary_busy(error)
    }

    fn torn(error: Self::Error) -> Self::Error {
        Q::torn(error)
    }
}

impl<Q: JobQueue> Resolve for LentJobs<'_, Q> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.queue.pieces(arena, first, count)
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        self.queue.resolve(place)
    }
}

impl<Q: JobQueue> CopyQueue for LentJobs<'_, Q> {
    fn store_only_behind_the_queue(&self) -> bool {
        self.queue.store_only_behind_the_queue()
    }

    fn copy_bytes_most(&self) -> u64 {
        self.queue.copy_bytes_most()
    }

    fn tier_copy_bytes_most(&self) -> u64 {
        self.queue.tier_copy_bytes_most()
    }

    fn copies_a_submission(&self) -> usize {
        self.queue.copies_a_submission()
    }

    fn batches_in_flight(&self) -> Option<usize> {
        self.queue.batches_in_flight()
    }

    fn max_batch_bytes(&self, toward: CopyDirection, at: BatchAt) -> Option<u64> {
        self.queue.max_batch_bytes(toward, at)
    }

    fn batches_held_on_card(&self) -> usize {
        self.queue.batches_held_on_card()
    }

    fn after_compute(&mut self) -> Result<(), Self::Error> {
        self.queue.after_compute()
    }

    fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, Self::Error> {
        self.queue.try_submit(copies)
    }

    fn poll(&mut self, fence: Fence) -> FenceState {
        self.queue.poll(fence)
    }

    fn wait(&mut self, fence: Fence, timeout: Duration) -> Result<(), Self::Error> {
        self.queue.wait(fence, timeout)
    }

    fn stall_is_loss(&self) -> Duration {
        self.queue.stall_is_loss()
    }

    fn lose(&mut self) -> Failure {
        self.card.lose(self.queue)
    }

    fn settle_staging(&mut self) -> Result<(), Self::Error> {
        self.queue.settle_staging()
    }
}

impl<Q: JobQueue> BlockMoveOrder for LentJobs<'_, Q> {
    fn jobs_idle(&self) -> bool {
        self.card.jobs_idle()
    }

    fn order_before_block_moves(
        &mut self,
        touched: &[(DeviceAddr, DeviceAddr)],
    ) -> Result<(), Self::Error> {
        self.card.order_before_block_moves(self.queue, touched)
    }
}

impl<Q: JobQueue> SpillQueue for LentJobs<'_, Q> {
    fn lost_uncertainly(&self) -> bool {
        self.card.uncertain()
    }

    fn enqueue_engine_job(
        &mut self,
        id: u64,
        way: JobWay,
        copies: Vec<CopyOp>,
        touches: Vec<(DeviceAddr, DeviceAddr)>,
    ) -> Result<(), Self::Error> {
        self.card.enqueue(
            self.queue,
            BatchAt::Elsewhere,
            JobKey::Engine(id),
            way,
            copies,
            touches,
        )
    }

    fn advance_jobs(&mut self) {
        self.card.advance(self.queue, BatchAt::Elsewhere);
    }

    fn engine_job(&self, id: u64) -> Option<JobProgress> {
        self.card.job(JobKey::Engine(id))
    }

    fn retire_engine_job(&mut self, id: u64) -> Option<JobProgress> {
        self.card.retire(self.queue, JobKey::Engine(id))
    }

    fn wait_engine_job(&mut self, id: u64, deadline: Instant) -> Option<JobProgress> {
        self.card.wait(self.queue, JobKey::Engine(id), deadline)
    }

    fn host_jobs_pending(&self) -> bool {
        self.card.host_jobs_pending()
    }

    fn lost(detail: String) -> Self::Error {
        Q::lost(detail)
    }
}

/// **A device that can lend its card's jobs and copy queue only for the length of one call**: its
/// views reach the engine through one shared handle (NVIDIA's pool device behind a
/// `Rc<RefCell<..>>`, a queue that borrows the engine's resolve), so no value holding both can be
/// returned by reference ([`SpillDevice::queue_mut`](crate::SpillDevice::queue_mut) must answer
/// one). The device writes [`Self::with`] alone; [`JobsPerCall`] is every trait the roads ask over
/// it, written once here.
///
/// **The contract of [`Self::with`]**: it takes `&self`, so the handle's own borrow of the engine
/// is taken inside it and given back before it returns; it must never be entered while another
/// view of the same engine holds its borrow across the call (NVIDIA's arena and compute views
/// borrow for one method body only). It cannot fail: what the queue needs (a stream, an event) is
/// made with the engine, never at the first call.
pub trait LendJobs {
    /// The device's error.
    type Error: std::fmt::Debug;
    /// The copy queue of one call.
    type Queue<'a>: JobQueue<Error = Self::Error>
    where
        Self: 'a;

    /// Lends the card's jobs and its copy queue to `call`.
    fn with<R>(&self, call: impl for<'a> FnOnce(&mut CardJobs, &mut Self::Queue<'a>) -> R) -> R;

    /// The device's error for a refusal of the pool manager ([`DeviceErrors::pool_refusal`]).
    fn pool_refusal(refusal: PoolRefusal) -> Self::Error;

    /// Whether `error` is the ordinary `BUSY` ([`DeviceErrors::is_ordinary_busy`]).
    fn is_ordinary_busy(error: &Self::Error) -> bool;

    /// The device's error for a failure after a cut moved blocks ([`DeviceErrors::torn`]).
    fn torn(error: Self::Error) -> Self::Error;

    /// The device's error for a queue lost uncertainly ([`JobQueue::lost`]).
    fn lost(detail: String) -> Self::Error;

    /// **Where in its word the device stands while it lends** ([`BatchAt`]): what
    /// [`JobsPerCall`] feeds the pool's jobs at, at their enqueue and at every advance (a settle's
    /// fill-back and spill ahead, a room road's spill). A lender made for the settle a device runs
    /// right after its word's last host copy answers [`BatchAt::FeedPoint`]; every other lender,
    /// and a device with one batch figure, keeps the default.
    fn fed_at(&self) -> BatchAt {
        BatchAt::Elsewhere
    }

    /// **Whether the device's queue below the host store was given up**
    /// ([`SpillQueue::deep_lost`], which [`JobsPerCall`] answers from here): the lender is what
    /// knows a disk tier's own queue failed or was lost. `false` for a device with no such queue
    /// or a whole one.
    fn deep_lost(&self) -> bool {
        false
    }

    /// **The staging the device's two-leg moves cross** ([`SpillQueue::tier_staging`], which
    /// [`JobsPerCall`] answers from here): the lender is what knows the device's spill sets.
    /// `None` for a device whose one queue reaches the card's blocks and the store.
    fn tier_staging(&self) -> Option<TierStaging> {
        None
    }
}

/// **A card's jobs and copy queue, lent anew for every word** ([`LendJobs`]): the queue's own
/// [`CopyQueue`], and over the table the [`SpillQueue`] and [`BlockMoveOrder`] of the spill roads,
/// each word [`CardJobs::lent`]'s over the pair of that call.
#[derive(Debug)]
pub struct JobsPerCall<L: LendJobs>(pub L);

impl<L: LendJobs> DeviceErrors for JobsPerCall<L> {
    type Error = L::Error;

    fn pool_refusal(refusal: PoolRefusal) -> Self::Error {
        L::pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &Self::Error) -> bool {
        L::is_ordinary_busy(error)
    }

    fn torn(error: Self::Error) -> Self::Error {
        L::torn(error)
    }
}

impl<L: LendJobs> Resolve for JobsPerCall<L> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.0.with(|_, queue| queue.pieces(arena, first, count))
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        self.0.with(|_, queue| queue.resolve(place))
    }
}

impl<L: LendJobs> CopyQueue for JobsPerCall<L> {
    fn store_only_behind_the_queue(&self) -> bool {
        self.0.with(|_, queue| queue.store_only_behind_the_queue())
    }

    fn copy_bytes_most(&self) -> u64 {
        self.0.with(|_, queue| queue.copy_bytes_most())
    }

    fn tier_copy_bytes_most(&self) -> u64 {
        self.0.with(|_, queue| queue.tier_copy_bytes_most())
    }

    fn copies_a_submission(&self) -> usize {
        self.0.with(|_, queue| queue.copies_a_submission())
    }

    fn batches_in_flight(&self) -> Option<usize> {
        self.0.with(|_, queue| queue.batches_in_flight())
    }

    fn max_batch_bytes(&self, toward: CopyDirection, at: BatchAt) -> Option<u64> {
        self.0.with(|_, queue| queue.max_batch_bytes(toward, at))
    }

    fn batches_held_on_card(&self) -> usize {
        self.0.with(|_, queue| queue.batches_held_on_card())
    }

    fn after_compute(&mut self) -> Result<(), Self::Error> {
        self.0.with(|_, queue| queue.after_compute())
    }

    fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, Self::Error> {
        self.0.with(|_, queue| queue.try_submit(copies))
    }

    fn poll(&mut self, fence: Fence) -> FenceState {
        self.0.with(|_, queue| queue.poll(fence))
    }

    fn wait(&mut self, fence: Fence, timeout: Duration) -> Result<(), Self::Error> {
        self.0.with(|_, queue| queue.wait(fence, timeout))
    }

    fn stall_is_loss(&self) -> Duration {
        self.0.with(|_, queue| queue.stall_is_loss())
    }

    fn lose(&mut self) -> Failure {
        self.0.with(|card, queue| card.lose(queue))
    }

    fn settle_staging(&mut self) -> Result<(), Self::Error> {
        self.0.with(|_, queue| queue.settle_staging())
    }
}

impl<L: LendJobs> BlockMoveOrder for JobsPerCall<L> {
    fn jobs_idle(&self) -> bool {
        self.0.with(|card, _| card.jobs_idle())
    }

    fn order_before_block_moves(
        &mut self,
        touched: &[(DeviceAddr, DeviceAddr)],
    ) -> Result<(), Self::Error> {
        self.0
            .with(|card, queue| card.order_before_block_moves(queue, touched))
    }
}

impl<L: LendJobs> SpillQueue for JobsPerCall<L> {
    fn lost_uncertainly(&self) -> bool {
        self.0.with(|card, _| card.uncertain())
    }

    fn deep_lost(&self) -> bool {
        self.0.deep_lost()
    }

    fn tier_staging(&self) -> Option<TierStaging> {
        self.0.tier_staging()
    }

    fn enqueue_engine_job(
        &mut self,
        id: u64,
        way: JobWay,
        copies: Vec<CopyOp>,
        touches: Vec<(DeviceAddr, DeviceAddr)>,
    ) -> Result<(), Self::Error> {
        let at = self.0.fed_at();
        self.0
            .with(|card, queue| card.enqueue(queue, at, JobKey::Engine(id), way, copies, touches))
    }

    fn advance_jobs(&mut self) {
        let at = self.0.fed_at();
        self.0.with(|card, queue| card.advance(queue, at));
    }

    fn engine_job(&self, id: u64) -> Option<JobProgress> {
        self.0.with(|card, _| card.job(JobKey::Engine(id)))
    }

    fn retire_engine_job(&mut self, id: u64) -> Option<JobProgress> {
        self.0
            .with(|card, queue| card.retire(queue, JobKey::Engine(id)))
    }

    fn wait_engine_job(&mut self, id: u64, deadline: Instant) -> Option<JobProgress> {
        self.0
            .with(|card, queue| card.wait(queue, JobKey::Engine(id), deadline))
    }

    fn host_jobs_pending(&self) -> bool {
        self.0.with(|card, _| card.host_jobs_pending())
    }

    fn lost(detail: String) -> Self::Error {
        L::lost(detail)
    }
}
