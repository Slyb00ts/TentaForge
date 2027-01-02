// =============================================================================
// File: pool_views.rs
// Description: The engine views of the shared pool manager (ADR-0069 step 2b-1) a served NVIDIA model answers: what holds
//              blocks in flight, the engine's hooks, what a transfer holds and the record pools' demand on the one byte
//              budget; and the model as the manager's pool host (its seat pool beside the device its engine hands out),
//              over which `tenta_pool_runtime::back_kv` backs the pool, and as the spill and room roads' host, over which
//              `SeatPool::card_room_for` makes a step's room.
// Example: let backing = tenta_pool_runtime::back_kv(&mut served, blocks)?;
// =============================================================================
#![allow(dead_code)] // the views the shared manager's roads do not ask yet (the hooks, a host region) stay declared

//! | View | Today's state it reads |
//! |---|---|
//! | `in_flight` | the chained greedy tickets live (group 41), a decode step left in flight (group 35) counted with them, and a verified run waiting for its commit (group 22); no draft runs ahead on NVIDIA |
//! | `EngineHooks` | `note_promise` tells the drafter the seats between requests, as `reserve_seat` does; there is no draft run ahead to settle and a streamed pass never stays in flight past its word |
//! | `MoveHolds` | group 44's book and imports: the seats its moves name, the blocks its imports took; while a batch's room is made, the seats of the batch whose steps write below their keep tails |
//! | `RecordDemand` | the one budget's granule, one seat's recurrent page and drafter ring, the pages the promised seats still map past the spare ones (the shared demand over the engine's page table), the drafter's spare rings as the spare records; the give-back is `trim_state_pages` (the pages past the highest held and the spare rings) |
//! | `PoolHost` | the seat pool's shared pool beside [`ServedPoolDevice`], the device the engine hands out ([`StepEngine::pool_device`]): the hybrid engine's and the dense engine's [`NvidiaPoolDevice`] on one card; none for every other engine |
//! | `SpillHost`, `RoomHost` | the same device as arenas and compute order ([`ServedSpillDevice`]) with the card's jobs and copy queue lent per call ([`CardJobsLender`]), the store rule's keep tail and quantum ([`room_constants`]), the promised seats' pages, and the promises' hold |

use super::{ServedModel, StepEngine};
use crate::engine::copy_queue::NvidiaCopies;
use crate::engine::pool_device::{
    NvidiaPoolDevice, nvidia_caps, nvidia_pool_constants, ordinary_busy, pool_refusal,
};
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::seats::SpillRule;
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;
use std::sync::Arc;
use tenta_cache::device_ledger::Account;
use tenta_cache::one_budget::Shortfall;
use tenta_pool_runtime::transfer::CopyDirection;
use tenta_pool_runtime::{
    ArenaGeometry, ArenaId, ComputeOrder, CopyOp, CutDone, CutError, DeviceAddr, DeviceCaps,
    DeviceErrors, EngineHooks, ExtentsMapped, InFlight, Loc, MapOutcome, MoveHolds, PoolArena,
    PoolConstants, PoolCut, PoolHost, PoolRefusal, RecordCharges, RecordDemand, RelocationRule,
    Resolve, RoomHost, RowTable, SeatPool, SpillDevice, SpillHost,
};
use tenta_pool_runtime::{
    BatchAt, CardJobs, CopyQueue, Failure, Fence, FenceState, JobError, JobQueue, JobsPerCall,
    LendJobs, Submitted,
};

/// **The device a served engine hands the shared pool manager** ([`StepEngine::pool_device`]): one card's hybrid engine,
/// one card's dense engine, or none, whose every map is refused by name (the manager backs a pool only where it is cut
/// in extents, which no engine without a device is).
pub(crate) enum ServedPoolDevice<'a> {
    Card(NvidiaPoolDevice<'a>),
    /// The dense llama engine's pools on its card (no scratch block, no host store).
    Dense(NvidiaPoolDevice<'a, crate::dense::DenseEngine>),
    /// The `Stream` engine's pools and indexer lanes on its card (arenas of two block sizes, no scratch block, no host
    /// store).
    Stream(NvidiaPoolDevice<'a, crate::stream::NvidiaStreamEngine>),
    /// NemoChonk Nano's cache on its card: one arena of every layer's planes, no scratch block, no host store.
    Nano(NvidiaPoolDevice<'a, crate::plugin::nano::CudaNanoEngine>),
    /// The host tests' scripted arenas ([`scripted::ScriptedArenas`]).
    #[cfg(test)]
    Scripted(&'a mut scripted::ScriptedArenas),
    None,
}

/// The refusal of a pool word on an engine with no pool device.
fn no_device() -> NvidiaRefusal {
    NvidiaRefusal::NotComputed("this engine's pool is not backed in extents".to_owned())
}

/// `$body` over the device a [`ServedPoolDevice`] holds, `$none` where it holds none.
macro_rules! on_device {
    ($device:expr, $inner:ident => $body:expr, $none:expr) => {
        match $device {
            ServedPoolDevice::Card($inner) => $body,
            ServedPoolDevice::Dense($inner) => $body,
            ServedPoolDevice::Stream($inner) => $body,
            ServedPoolDevice::Nano($inner) => $body,
            #[cfg(test)]
            ServedPoolDevice::Scripted($inner) => $body,
            ServedPoolDevice::None => $none,
        }
    };
}

impl DeviceErrors for ServedPoolDevice<'_> {
    type Error = NvidiaRefusal;

    fn pool_refusal(refusal: PoolRefusal) -> NvidiaRefusal {
        pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &NvidiaRefusal) -> bool {
        ordinary_busy(error)
    }

    fn torn(error: NvidiaRefusal) -> NvidiaRefusal {
        crate::engine::pool_device::torn(error)
    }
}

impl PoolArena for ServedPoolDevice<'_> {
    /// NVIDIA's rule ([`RelocationRule::RenumberBelow`]), the device's own where it holds one.
    fn relocates_by(&self) -> RelocationRule {
        on_device!(self, device => device.relocates_by(), RelocationRule::RenumberBelow)
    }

    fn caps(&self) -> DeviceCaps {
        on_device!(self, device => device.caps(), nvidia_caps(false, false, false, false))
    }

    fn geometry(&self) -> Vec<ArenaGeometry> {
        on_device!(self, device => device.geometry(), Vec::new())
    }

    fn account(&self) -> Option<&Account> {
        on_device!(self, device => device.account(), None)
    }

    fn map_extent(&mut self, index: u32) -> NvidiaResult<MapOutcome> {
        on_device!(self, device => device.map_extent(index), Err(no_device()))
    }

    /// The device's own range map (NVIDIA's one map a pool over the whole range), never the trait's extent by extent.
    fn map_extents(&mut self, first: u32, count: u32) -> NvidiaResult<ExtentsMapped> {
        on_device!(self, device => device.map_extents(first, count), Err(no_device()))
    }

    fn unmap_extent(&mut self, index: u32) -> NvidiaResult<bool> {
        on_device!(self, device => device.unmap_extent(index), Ok(false))
    }

    fn map_host_extent(&mut self, index: u32) -> NvidiaResult<bool> {
        on_device!(self, device => device.map_host_extent(index), Err(no_device()))
    }

    fn retired(&mut self) -> u64 {
        on_device!(self, device => device.retired(), 0)
    }

    fn free_now(&mut self) -> u64 {
        on_device!(self, device => device.free_now(), 0)
    }
}

impl Resolve for ServedPoolDevice<'_> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        on_device!(self, device => device.pieces(arena, first, count), Vec::new())
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        on_device!(self, device => device.resolve(place), None)
    }
}

impl ComputeOrder for ServedPoolDevice<'_> {
    fn quiesce(&mut self) -> NvidiaResult<()> {
        on_device!(self, device => device.quiesce(), Ok(()))
    }

    fn in_flight(&self) -> InFlight {
        on_device!(self, device => device.in_flight(), InFlight::default())
    }

    fn settle_copy_jobs(&mut self) -> NvidiaResult<()> {
        on_device!(self, device => device.settle_copy_jobs(), Ok(()))
    }

    fn copy_now(&mut self, copies: &[CopyOp]) -> NvidiaResult<()> {
        on_device!(
            self,
            device => device.copy_now(copies),
            if copies.is_empty() { Ok(()) } else { Err(no_device()) }
        )
    }

    fn send_row(&mut self, table: RowTable, at: usize, bytes: &[u8]) -> NvidiaResult<()> {
        on_device!(self, device => device.send_row(table, at, bytes), Err(no_device()))
    }
}

/// The cut of the device it holds (the in-place cut on NVIDIA), refused by name without one.
impl PoolCut for ServedPoolDevice<'_> {
    fn cut_to(
        &mut self,
        cut: tenta_pool_runtime::Cut<'_>,
    ) -> Result<CutDone, CutError<NvidiaRefusal>> {
        on_device!(
            self,
            device => device.cut_to(cut),
            Err(CutError::Device(no_device()))
        )
    }
}

/// **A served model as the shared pool manager's host** (ADR-0069 step 2b-2's `PoolHost`): its seat pool's shared pool
/// beside the device its engine hands out, read with what holds blocks in flight now ([`ServedModel::pool_in_flight`]).
impl<E: StepEngine> PoolHost for ServedModel<E> {
    type Arena<'a>
        = ServedPoolDevice<'a>
    where
        Self: 'a;

    fn pool_mut(&mut self) -> &mut SeatPool {
        self.seats.shared_mut()
    }

    fn pool_and_arena(&mut self) -> (&mut SeatPool, ServedPoolDevice<'_>) {
        let in_flight = self.pool_in_flight();
        (self.seats.shared_mut(), self.engine.pool_device(in_flight))
    }

    /// **Never asked**: NVIDIA's arenas never move (`DeviceCaps::arenas_move` is false).
    fn recut_wait(&mut self) -> NvidiaResult<()> {
        Ok(())
    }
}

/// **The served engine's device as the shared spill and room roads reach it** (`SpillDevice`, ADR-0069 N1): the device the
/// engine hands out ([`ServedPoolDevice`]) seen as its arenas, as its compute order and as its card's jobs and copy queue
/// ([`CardJobsLender`], lent per call: an engine that streams a host store spills as jobs on it, `SpillRoad::CopyQueueJobs`),
/// and the pool's constants. The three views are one engine, so they share it ([`SharedDevice`]) and each call borrows it
/// for its own length.
pub(crate) struct ServedSpillDevice<'a> {
    arena: SpillArena<'a>,
    compute: SpillCompute<'a>,
    queue: JobsPerCall<CardJobsLender<'a>>,
    constants: PoolConstants,
}

/// The one device both views of a [`ServedSpillDevice`] read and write.
type SharedDevice<'a> = Rc<RefCell<ServedPoolDevice<'a>>>;

/// **The arenas of a [`ServedSpillDevice`]**, with the account the pool's grants are charged to (the one the device's maps
/// are grants of, held here so the view can lend it).
pub(crate) struct SpillArena<'a> {
    device: SharedDevice<'a>,
    account: Option<Arc<Account>>,
}

/// **The compute order of a [`ServedSpillDevice`]**.
pub(crate) struct SpillCompute<'a> {
    device: SharedDevice<'a>,
}

/// **The card's jobs and copy queue of a [`ServedSpillDevice`], lent per call** (`LendJobs`): the engine's one job table
/// and its transfer side ([`NvidiaPoolDevice::with_jobs`]); a device with no card (no pool device, the host tests'
/// scripted arenas) lends a table of its own beside a queue that takes no copy ([`SpillCopies::Empty`]).
pub(crate) struct CardJobsLender<'a> {
    device: SharedDevice<'a>,
    cardless: RefCell<CardJobs>,
    /// Whether the lender is made for the advance at the end of a word whose own host copies are all done and which
    /// leaves no step of its own in flight ([`ServedModel::feed_the_pool_jobs_at_the_words_end`], `LendJobs::fed_at`).
    at_the_words_end: bool,
}

/// **What a host test sees of a word, in order**: the word's own host copies (the fake engine's step and its rows
/// down) and every point the pool's queue was fed at (`LendJobs::fed_at` as `JobsPerCall` asks it, at an enqueue or an
/// advance of the pool's jobs).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Seen {
    WordCopy,
    Fed(BatchAt),
}

#[cfg(test)]
thread_local! {
    /// What the host tests saw, in order ([`Seen`]).
    pub(crate) static SEEN: RefCell<Vec<Seen>> = const { RefCell::new(Vec::new()) };
}

impl CardJobsLender<'_> {
    /// The point this lender feeds at ([`LendJobs::fed_at`] without the tests' record).
    fn point(&self) -> BatchAt {
        if self.at_the_words_end {
            crate::engine::copy_queue::words_end_fed_at(self.card_target())
        } else {
            BatchAt::Elsewhere
        }
    }

    /// The target of the card the lender's copy queue is: the card's on a card, `None` for a device with no card.
    fn card_target(&self) -> Option<crate::kernel::Target> {
        match &mut *self.device.borrow_mut() {
            ServedPoolDevice::Card(card) => card.with_jobs(|_, queue| queue.target()),
            ServedPoolDevice::Dense(card) => card.with_jobs(|_, queue| queue.target()),
            ServedPoolDevice::Stream(card) => card.with_jobs(|_, queue| queue.target()),
            ServedPoolDevice::Nano(card) => card.with_jobs(|_, queue| queue.target()),
            #[cfg(test)]
            ServedPoolDevice::Scripted(arenas) => arenas.target,
            ServedPoolDevice::None => None,
        }
    }
}

/// **The copy queue one call of [`CardJobsLender`] is lent**: the card's transfer side, or for a device with no card one that
/// holds no copy, takes none and is never lost.
pub(crate) enum SpillCopies<'a> {
    Card(NvidiaCopies<'a>),
    Empty,
}

impl LendJobs for CardJobsLender<'_> {
    type Error = NvidiaRefusal;
    type Queue<'q>
        = SpillCopies<'q>
    where
        Self: 'q;

    fn with<R>(&self, call: impl for<'q> FnOnce(&mut CardJobs, &mut SpillCopies<'q>) -> R) -> R {
        let mut device = self.device.borrow_mut();
        match &mut *device {
            ServedPoolDevice::Card(card) => {
                card.with_jobs(|jobs, queue| call(jobs, &mut SpillCopies::Card(queue)))
            }
            ServedPoolDevice::Dense(card) => {
                card.with_jobs(|jobs, queue| call(jobs, &mut SpillCopies::Card(queue)))
            }
            ServedPoolDevice::Stream(card) => {
                card.with_jobs(|jobs, queue| call(jobs, &mut SpillCopies::Card(queue)))
            }
            ServedPoolDevice::Nano(card) => {
                card.with_jobs(|jobs, queue| call(jobs, &mut SpillCopies::Card(queue)))
            }
            _ => call(&mut self.cardless.borrow_mut(), &mut SpillCopies::Empty),
        }
    }

    /// **The point the pool's jobs are fed at** (`LendJobs::fed_at`, read by `JobsPerCall` at their enqueue and every
    /// advance): the card's feed point only for the lender of the advance at the end of a word whose own host copies
    /// are all done and which leaves no step of its own in flight, and only where the card's target states a larger
    /// batch there ([`crate::engine::copy_queue::words_end_fed_at`]: the GB10); elsewhere for every other lender (the
    /// settle at a word's start among them, which runs before the word's own copies), for sm_86 and sm_89 by target,
    /// and for a device with no card.
    fn fed_at(&self) -> BatchAt {
        let at = self.point();
        #[cfg(test)]
        SEEN.with(|seen| seen.borrow_mut().push(Seen::Fed(at)));
        at
    }

    /// **The staging the two-leg road crosses** (`SpillQueue::tier_staging`, forwarded by `JobsPerCall`): the one-depth
    /// tier's spill sets ([`crate::engine::transfer::TransferJobs::tier_staging`]); `None` on a discrete card, a card with
    /// no tier, the dense engine and a device with no card. The card's resolve names the one-depth tier exactly where
    /// this is answered (`TransferJobs::deep_geometry`).
    fn tier_staging(&self) -> Option<tenta_pool_runtime::TierStaging> {
        match &*self.device.borrow() {
            ServedPoolDevice::Card(card) => card.tier_staging(),
            ServedPoolDevice::Dense(card) => card.tier_staging(),
            ServedPoolDevice::Stream(card) => card.tier_staging(),
            ServedPoolDevice::Nano(card) => card.tier_staging(),
            #[cfg(test)]
            ServedPoolDevice::Scripted(arenas) => arenas.tier_staging.clone(),
            ServedPoolDevice::None => None,
        }
    }

    /// **The card's disk tier's queue was given up** (`engine::deep_store`): no sink is planned onto it; a rise onto it
    /// is refused by name at its enqueue (`DeepQueue::takes`).
    fn deep_lost(&self) -> bool {
        match &*self.device.borrow() {
            ServedPoolDevice::Card(card) => card.deep_lost(),
            ServedPoolDevice::Dense(card) => card.deep_lost(),
            ServedPoolDevice::Stream(card) => card.deep_lost(),
            ServedPoolDevice::Nano(card) => card.deep_lost(),
            _ => false,
        }
    }

    fn pool_refusal(refusal: PoolRefusal) -> NvidiaRefusal {
        pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &NvidiaRefusal) -> bool {
        ordinary_busy(error)
    }

    fn torn(error: NvidiaRefusal) -> NvidiaRefusal {
        crate::engine::pool_device::torn(error)
    }

    fn lost(detail: String) -> NvidiaRefusal {
        <NvidiaCopies<'_> as JobQueue>::lost(detail)
    }
}

/// The refusal of a copy on a device with no card.
fn no_copy_queue() -> NvidiaRefusal {
    NvidiaRefusal::NotComputed("this engine has no card copy queue: it runs no job".to_owned())
}

/// `call` on the card's queue, `empty` on a device with no card.
macro_rules! on_copies {
    ($copies:expr, $queue:ident => $call:expr, $empty:expr) => {
        match $copies {
            SpillCopies::Card($queue) => $call,
            SpillCopies::Empty => $empty,
        }
    };
}

impl Resolve for SpillCopies<'_> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        on_copies!(self, queue => queue.pieces(arena, first, count), Vec::new())
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        on_copies!(self, queue => queue.resolve(place), None)
    }
}

impl CopyQueue for SpillCopies<'_> {
    fn copy_bytes_most(&self) -> u64 {
        on_copies!(self, queue => queue.copy_bytes_most(), u64::MAX)
    }

    fn tier_copy_bytes_most(&self) -> u64 {
        on_copies!(self, queue => queue.tier_copy_bytes_most(), u64::MAX)
    }

    fn store_only_behind_the_queue(&self) -> bool {
        on_copies!(self, queue => queue.store_only_behind_the_queue(), false)
    }

    fn copies_a_submission(&self) -> usize {
        on_copies!(self, queue => queue.copies_a_submission(), 0)
    }

    fn batches_in_flight(&self) -> Option<usize> {
        on_copies!(self, queue => queue.batches_in_flight(), Some(0))
    }

    fn max_batch_bytes(&self, toward: CopyDirection, at: BatchAt) -> Option<u64> {
        on_copies!(self, queue => queue.max_batch_bytes(toward, at), Some(0))
    }

    fn batches_held_on_card(&self) -> usize {
        on_copies!(self, queue => queue.batches_held_on_card(), 0)
    }

    fn after_compute(&mut self) -> NvidiaResult<()> {
        on_copies!(self, queue => queue.after_compute(), Ok(()))
    }

    fn try_submit(&mut self, copies: &[CopyOp]) -> NvidiaResult<Submitted> {
        on_copies!(self, queue => queue.try_submit(copies), Err(no_copy_queue()))
    }

    fn poll(&mut self, fence: Fence) -> FenceState {
        on_copies!(self, queue => queue.poll(fence), FenceState::Done)
    }

    fn wait(&mut self, fence: Fence, timeout: std::time::Duration) -> NvidiaResult<()> {
        on_copies!(self, queue => queue.wait(fence, timeout), Ok(()))
    }

    fn stall_is_loss(&self) -> std::time::Duration {
        on_copies!(self, queue => queue.stall_is_loss(), std::time::Duration::MAX)
    }

    fn lose(&mut self) -> Failure {
        on_copies!(self, queue => queue.lose(), Failure::DeviceLost)
    }

    fn settle_staging(&mut self) -> NvidiaResult<()> {
        on_copies!(self, queue => queue.settle_staging(), Ok(()))
    }
}

impl JobQueue for SpillCopies<'_> {
    fn job_refused(error: JobError<NvidiaRefusal>) -> NvidiaRefusal {
        <NvidiaCopies<'_> as JobQueue>::job_refused(error)
    }

    fn lost(detail: String) -> NvidiaRefusal {
        <NvidiaCopies<'_> as JobQueue>::lost(detail)
    }
}

/// `DeviceErrors` of a view as NVIDIA's.
macro_rules! nvidia_errors {
    ($($view:ty),*) => {$(
        impl DeviceErrors for $view {
            type Error = NvidiaRefusal;

            fn pool_refusal(refusal: PoolRefusal) -> NvidiaRefusal {
                pool_refusal(refusal)
            }

            fn is_ordinary_busy(error: &NvidiaRefusal) -> bool {
                ordinary_busy(error)
            }

            fn torn(error: NvidiaRefusal) -> NvidiaRefusal {
                crate::engine::pool_device::torn(error)
            }
        }
    )*};
}

nvidia_errors!(
    SpillArena<'_>,
    SpillCompute<'_>,
    ServedSpillDevice<'_>,
    SpillCopies<'_>
);

impl PoolArena for SpillArena<'_> {
    fn relocates_by(&self) -> RelocationRule {
        self.device.borrow().relocates_by()
    }

    fn caps(&self) -> DeviceCaps {
        self.device.borrow().caps()
    }

    fn geometry(&self) -> Vec<ArenaGeometry> {
        self.device.borrow().geometry()
    }

    fn account(&self) -> Option<&Account> {
        self.account.as_deref()
    }

    fn map_extent(&mut self, index: u32) -> NvidiaResult<MapOutcome> {
        self.device.borrow_mut().map_extent(index)
    }

    fn map_extents(&mut self, first: u32, count: u32) -> NvidiaResult<ExtentsMapped> {
        self.device.borrow_mut().map_extents(first, count)
    }

    fn unmap_extent(&mut self, index: u32) -> NvidiaResult<bool> {
        self.device.borrow_mut().unmap_extent(index)
    }

    fn map_host_extent(&mut self, index: u32) -> NvidiaResult<bool> {
        self.device.borrow_mut().map_host_extent(index)
    }

    fn retired(&mut self) -> u64 {
        self.device.borrow_mut().retired()
    }

    fn free_now(&mut self) -> u64 {
        self.device.borrow_mut().free_now()
    }
}

impl Resolve for SpillArena<'_> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.device.borrow().pieces(arena, first, count)
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        self.device.borrow().resolve(place)
    }
}

impl Resolve for SpillCompute<'_> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.device.borrow().pieces(arena, first, count)
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        self.device.borrow().resolve(place)
    }
}

impl ComputeOrder for SpillCompute<'_> {
    fn quiesce(&mut self) -> NvidiaResult<()> {
        self.device.borrow_mut().quiesce()
    }

    fn in_flight(&self) -> InFlight {
        self.device.borrow().in_flight()
    }

    fn settle_copy_jobs(&mut self) -> NvidiaResult<()> {
        self.device.borrow_mut().settle_copy_jobs()
    }

    fn copy_now(&mut self, copies: &[CopyOp]) -> NvidiaResult<()> {
        self.device.borrow_mut().copy_now(copies)
    }

    fn send_row(&mut self, table: RowTable, at: usize, bytes: &[u8]) -> NvidiaResult<()> {
        self.device.borrow_mut().send_row(table, at, bytes)
    }
}

impl<'a> SpillDevice for ServedSpillDevice<'a> {
    type Arena = SpillArena<'a>;
    type Compute = SpillCompute<'a>;
    type Queue = JobsPerCall<CardJobsLender<'a>>;

    fn arena(&self) -> &SpillArena<'a> {
        &self.arena
    }

    fn compute(&self) -> &SpillCompute<'a> {
        &self.compute
    }

    fn compute_mut(&mut self) -> &mut SpillCompute<'a> {
        &mut self.compute
    }

    fn queue(&self) -> &JobsPerCall<CardJobsLender<'a>> {
        &self.queue
    }

    fn queue_mut(&mut self) -> &mut JobsPerCall<CardJobsLender<'a>> {
        &mut self.queue
    }

    fn constants(&self) -> &PoolConstants {
        &self.constants
    }

    fn split_mut(
        &mut self,
    ) -> (
        &mut SpillArena<'a>,
        &mut SpillCompute<'a>,
        &mut JobsPerCall<CardJobsLender<'a>>,
    ) {
        (&mut self.arena, &mut self.compute, &mut self.queue)
    }
}

/// **The pool constants the room road reads, from the host store's rule** ([`SpillRule`]): the keep tail is the blocks one
/// step can write (`rule.keep`, the widest pass's blocks and one more, carried as the prompt pass whose blocks and one more
/// it is) and a spill's least blocks the rule's quantum (one split of the window's longest row); no spill waits, since the
/// spills ride the compute stream. The extents' and the store's figures are the cut's (the shared pool's `KvExtents` and
/// table), which the room road does not read here. A pool without a store spills nothing, its rule none.
pub(crate) fn room_constants(rule: Option<SpillRule>) -> PoolConstants {
    let rule = rule.unwrap_or(SpillRule {
        keep: 1,
        quantum: 0,
    });
    nvidia_pool_constants(
        0,
        0,
        rule.keep.saturating_sub(1) * crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize,
        rule.quantum,
        None,
    )
}

/// **A served model as the shared spill roads' host** (ADR-0069 N1): its seat pool beside its engine's device as the spill
/// device, the records the free room is read past (the promised seats' state pages; the drafter rings ride no promise
/// here), and the line the store's first blocks print.
impl<E: StepEngine> SpillHost for ServedModel<E> {
    type Device<'a>
        = ServedSpillDevice<'a>
    where
        Self: 'a;

    fn spill_parts(&mut self) -> (&mut SeatPool, ServedSpillDevice<'_>) {
        self.spill_parts_at(false)
    }

    fn records_beside_the_free_room(&self, optional: bool) -> u64 {
        self.records_still_wanted(None, optional)
    }

    fn first_blocks_stored(&mut self, seat: usize) {
        eprintln!("tenta-backend-nvidia kv_store streaming=on at=spill seat={seat}");
    }
}

impl<E: StepEngine> ServedModel<E> {
    /// Whether the model holds a step of its own in flight: a plain step, a chained round or a verify waiting for its
    /// commit.
    fn holds_a_step(&self) -> bool {
        self.flight.is_live() || self.chained.is_live() || !self.pending.is_empty()
    }

    /// **The model's step in flight, written into its card's record** ([`crate::driver::CardSteps`]) at the end of every
    /// word it runs (`ServedCell::with_unsettled`), and taken out at its retire.
    pub(crate) fn note_steps_on_the_card(&self) {
        if let Some(steps) = self.engine.card_steps() {
            steps.set(self.card_key, self.holds_a_step());
        }
    }

    /// The model's key taken out of its card's record of steps in flight (its retire).
    pub(crate) fn leave_the_card(&self) {
        if let Some(steps) = self.engine.card_steps() {
            steps.set(self.card_key, false);
        }
    }

    /// **The model's spill parts** ([`SpillHost::spill_parts`]), their lender made for the advance at a word's end
    /// where `words_end` ([`Self::feed_the_pool_jobs_at_the_words_end`]); every road the shared crate drives takes them
    /// with `false`.
    fn spill_parts_at(&mut self, words_end: bool) -> (&mut SeatPool, ServedSpillDevice<'_>) {
        let in_flight = self.pool_in_flight();
        let account = self
            .budget
            .as_ref()
            .and_then(|budget| budget.account.clone());
        let constants = room_constants(self.seats.spill_rule());
        let device = Rc::new(RefCell::new(self.engine.pool_device(in_flight)));
        (
            self.seats.shared_mut(),
            ServedSpillDevice {
                arena: SpillArena {
                    device: Rc::clone(&device),
                    account,
                },
                compute: SpillCompute {
                    device: Rc::clone(&device),
                },
                queue: JobsPerCall(CardJobsLender {
                    device,
                    cardless: RefCell::new(CardJobs::default()),
                    at_the_words_end: words_end,
                }),
                constants,
            },
        )
    }

    /// **The pool's jobs advanced at the end of a word** (`SpillQueue::advance_jobs` over the lender of
    /// [`Self::spill_parts_at`] with `true`), at the card's feed point: only where the word's own host copies are all
    /// done (its ids up and its pick or rows down, all synchronous on this road) and the model leaves no step of its own
    /// in flight (no plain step, chained round or verify waiting for its commit), so no copy of the word queues behind
    /// the batch, and only on a card whose target states a larger batch there (the GB10). An enqueue word leaves its
    /// step on the card and feeds nothing here; its collect, once the pick came down, does. The settle at a word's start
    /// runs before the word's copies and feeds elsewhere. One advance a word. **No model on the card may hold a step in
    /// flight**: every model writes its own into the card's record at each word's end ([`Self::note_steps_on_the_card`],
    /// this word's first), and a batch fed here would queue ahead of another model's step on the same copy queue, so a
    /// card with any step in flight feeds nothing here.
    pub(crate) fn feed_the_pool_jobs_at_the_words_end(&mut self) {
        self.note_steps_on_the_card();
        if self.holds_a_step()
            || self
                .engine
                .card_steps()
                .is_some_and(crate::driver::CardSteps::any)
        {
            return;
        }
        use tenta_pool_runtime::SpillQueue;
        let (_, mut device) = self.spill_parts_at(true);
        if device.queue.0.point() != BatchAt::FeedPoint {
            return;
        }
        device.queue.advance_jobs();
    }
}

/// **A served model as the shared room road's host** ([`SeatPool::card_room_for`]): no draft runs ahead on NVIDIA, the
/// engine that hands a device is one card's (a tensor group hands none and keeps its own spill road), the promises' hold is
/// [`ServedModel::hold_promises`], and a store that cannot take an import's lead is the room short now.
impl<E: StepEngine> RoomHost for ServedModel<E> {
    fn settle_ahead(&mut self) {}

    fn whole_on_one_card(&self) -> bool {
        true
    }

    fn hold_promised_records(&self) -> Result<(), Shortfall> {
        self.hold_promises()
    }

    fn store_registered_bytes(&self) -> u64 {
        self.engine.store_registered_bytes()
    }

    fn seats_rewind(&self) -> bool {
        self.seats.rewinds()
    }

    fn store_refused(detail: String) -> NvidiaRefusal {
        NvidiaRefusal::pool_short(detail)
    }
}

/// The bytes the one budget charges records in: a card's granule (every allocation of a card is whole granules).
const RECORD_GRANULE: u64 = 2 << 20;

impl<E: StepEngine> ServedModel<E> {
    /// **The one relocation over the spill views** (`SeatPool::relocate_and_cut_moving`): the arenas and the compute order
    /// as one cut device under NVIDIA's rule, which the arenas state (`relocates_by`: `RelocationRule::RenumberBelow`, shared and frozen blocks move too), ordered
    /// against the card's jobs (a job's copies naming a moved block finish first), the device and the jobs one engine.
    ///
    /// # Errors
    /// As `SeatPool::relocate_and_cut_moving`.
    pub(crate) fn relocate_over_jobs(
        &mut self,
        boundary: Option<usize>,
        give: tenta_pool_runtime::Give,
        chain_blocks: &BTreeSet<u32>,
    ) -> NvidiaResult<tenta_pool_runtime::CutMoves> {
        let (pool, mut device) = SpillHost::spill_parts(self);
        let (arena, compute, jobs) = device.split_mut();
        pool.relocate_and_cut_moving(
            &mut tenta_pool_runtime::Paired::new(arena, compute),
            jobs,
            boundary,
            give,
            chain_blocks,
            (0, true),
        )
    }

    /// **What holds blocks in flight now**: the chained tickets and a decode step left in flight, and a pending verify.
    pub(crate) fn pool_in_flight(&self) -> InFlight {
        InFlight {
            chained: self.chained.live() + usize::from(self.flight.is_live()),
            ahead: false,
            pending_verify: !self.pending.is_empty(),
        }
    }
}

impl<E: StepEngine> DeviceErrors for ServedModel<E> {
    type Error = NvidiaRefusal;

    fn pool_refusal(refusal: PoolRefusal) -> NvidiaRefusal {
        pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &NvidiaRefusal) -> bool {
        ordinary_busy(error)
    }

    fn torn(error: NvidiaRefusal) -> NvidiaRefusal {
        crate::engine::pool_device::torn(error)
    }
}

impl<E: StepEngine> EngineHooks for ServedModel<E> {
    /// No draft runs ahead on NVIDIA.
    fn settle_ahead(&mut self) {}

    /// Tells the drafter every seat between requests (no promise), `seat` among them where `promised` is `false`.
    fn note_promise(&mut self, seat: usize, promised: bool) {
        let idle: Vec<usize> = (0..self.taken.len())
            .filter(|&other| {
                if other == seat {
                    !promised
                } else {
                    self.seats.promised_blocks(other) == 0
                }
            })
            .collect();
        self.engine.dflash_note_idle(&idle);
    }

    /// A streamed pass waits its copies inside its word (a failure there is a lost context): nothing to take back.
    fn recover_ring(&mut self) {}
}

/// **What the image moves hold** ([`super::transfer_async::NvidiaTransfers`] and the synchronous imports being received,
/// AMD's `importing`): the seats their moves name and the blocks their imports took, which no room, spill or relocation
/// road moves (a synchronous import's drains may still be in flight between its windows).
impl<E: StepEngine> MoveHolds for ServedModel<E> {
    fn holds_seat(&self, seat: usize) -> bool {
        self.transfers.holds_seat(seat) || self.synchronous_imports().any(|(held, _)| held == seat)
    }

    fn chain_blocks(&self) -> BTreeSet<u32> {
        let mut blocks = self.transfers.chain_blocks();
        blocks.extend(self.parked.lost_targets());
        for (_, taken) in self.synchronous_imports() {
            blocks.extend(taken.iter().copied());
        }
        blocks
    }
}

impl<E: StepEngine> ServedModel<E> {
    /// The seats groups 30 and 43 are receiving images into, and the blocks each import's stream writes.
    fn synchronous_imports(&self) -> impl Iterator<Item = (usize, &[u32])> {
        self.transfer
            .receiving_into()
            .into_iter()
            .chain(self.seat_image.receiving_into())
    }
}

impl<E: StepEngine> RecordDemand for ServedModel<E> {
    fn record_granule(&self) -> Option<u64> {
        self.budget.as_ref().map(|_| RECORD_GRANULE)
    }

    /// **The drafter's spare rings** (ruling 2's hysteresis, ADR-0069 step 4b's serving part): mapped, held by no seat,
    /// given back by [`Self::give_back_spare_records`], **Gemma 4's drafter's context extents no block holds**, and what the room
    /// for prompts has past the promised ones. The
    /// spare state pages below the highest one held are not counted: no give-back frees them (the frontier's trim gives
    /// back only the pages past the highest held).
    fn spare_record_bytes(&self, _granule: u64) -> u64 {
        self.engine.dflash_spare_ring_bytes()
            + self.engine.drafter_spare_context_bytes()
            + self.prompt_room_spare()
    }

    /// **The state pages the promised seats (`region` among them) will still map**: the shared demand over the engine's
    /// page table (ADR-0069 step 4b's serving part, `StepEngine::state_records_still_wanted`: one page's bytes for each such
    /// seat that holds none, past the free pages still mapped; a seat takes the lowest free page, so a spare one costs
    /// nothing more); zero outside the one budget. A drafter ring is mapped at an opening promise's grant (`reserve_seat`)
    /// or found at the request's first pass among the idle seats' rings (`take_idle_ring`), never mapped for a promise
    /// later, so `optional` adds nothing. The streaming rings a promise was priced at and that are not made yet are
    /// counted too (`ServedModel::rings_priced`): they are the promised request's, made at its first streamed batch.
    fn records_still_wanted(&self, region: Option<usize>, _optional: bool) -> u64 {
        if self.budget.is_none() {
            return 0;
        }
        let promised: Vec<usize> = (0..self.taken.len())
            .filter(|&seat| Some(seat) == region || self.seats.promised_blocks(seat) > 0)
            .collect();
        // (Gemma 4's drafter's contexts of the promised seats, records of `P` by the one-pool rule of 2026-12-08)
        self.engine.state_records_still_wanted(&promised)
            + self
                .rings_priced
                .saturating_sub(self.engine.streamed_device_bytes())
            + self
                .engine
                .drafter_contexts_wanted(&self.seats.promised_positions())
            + self.prompt_room_wanted()
    }

    fn verify_records_of(&self, seat: usize) -> u64 {
        if self.budget.is_none() {
            return 0;
        }
        let promised: Vec<usize> = (0..self.taken.len())
            .filter(|&other| other == seat || self.seats.promised_blocks(other) > 0)
            .collect();
        self.engine.state_verify_records_of(&promised, seat)
    }

    /// One seat's recurrent page and drafter ring as records of `P` (its verify lane is allocated beside the pool, not a
    /// record of it); zero outside the one budget.
    fn seat_record_charges(&self) -> RecordCharges {
        if self.budget.is_none() {
            return RecordCharges::default();
        }
        RecordCharges {
            state: self.engine.state_page_bytes(),
            shadow: 0,
            ring: self.engine.one_budget_ring_record(),
        }
    }

    /// The recurrent pages above the highest held one given back, and the drafter's spare rings (`trim_state_pages`), and
    /// Gemma 4's drafter's context extents no block holds.
    fn give_back_spare_records(&mut self) -> NvidiaResult<()> {
        self.engine
            .give_back_drafter_contexts()
            .map_err(|error| NvidiaRefusal::NotComputed(error.0))?;
        self.give_back_prompt_room()?;
        self.engine.trim_state_pages().map(|_| ())
    }
}

impl<E: StepEngine> ServedModel<E> {
    /// What the room for prompts has at least: what the promised seats need, or a pass that stands.
    fn prompt_room_least(&self) -> u64 {
        let promised = self.seats.promised_positions();
        let [_, stands] = self.engine.prompt_room();
        self.engine.prompt_room_bytes(&promised).max(stands)
    }

    /// **The bytes that the room for the promised seats' prompts still lacks** ([`StepEngine::prompt_room_bytes`]), a record of `P`
    /// that they share; zero outside the one budget.
    pub(crate) fn prompt_room_wanted(&self) -> u64 {
        if self.budget.is_none() {
            return 0;
        }
        let [mapped, _] = self.engine.prompt_room();
        self.prompt_room_least().saturating_sub(mapped)
    }

    /// What this room has past the promised seats' need: lent to a pass of many seats, or left by a longer prompt.
    pub(crate) fn prompt_room_spare(&self) -> u64 {
        if self.budget.is_none() {
            return 0;
        }
        let [mapped, _] = self.engine.prompt_room();
        mapped.saturating_sub(self.prompt_room_least())
    }

    fn size_prompt_room(&mut self, bytes: u64) -> NvidiaResult<bool> {
        self.engine
            .size_prompt_room(bytes)
            .map_err(super::engine_failed("engine-size-prompt-room"))
    }

    /// Maps what the promised seats' prompts lack (at a promise, so that a pass finds it): `false` where the budget has no place.
    pub(crate) fn back_prompt_room(&mut self) -> NvidiaResult<bool> {
        if self.prompt_room_wanted() == 0 {
            return Ok(true);
        }
        self.size_prompt_room(self.prompt_room_least())
    }

    /// Gives [`Self::prompt_room_spare`] back to `P`. Answers whether there was any.
    pub(crate) fn give_back_prompt_room(&mut self) -> NvidiaResult<bool> {
        Ok(self.prompt_room_spare() > 0 && self.size_prompt_room(self.prompt_room_least())?)
    }

    /// One Nano request needs its own record, whole cache extents and its
    /// gathering room. Idle and lent slots can go back, so they cannot lower the
    /// permanent limit. Other engines have no gathering room.
    pub(crate) fn blocks_beside_prompt_room(&self, blocks: usize) -> usize {
        let pool = self.seats.shared();
        let Some((extents, account)) = pool.extents.zip(self.account()) else {
            return blocks;
        };
        let positions = self.seats.block();
        if self.engine.prompt_room_bytes(&[positions]) == 0 {
            return blocks;
        }
        let blocks = self.seats.pool_blocks();
        let all = account
            .reach()
            .saturating_sub(self.engine.state_page_bytes());
        let charge = pool.extent_charge(Some(account));
        let fits = |own: usize| {
            let room = self.engine.prompt_room_bytes(&[own * positions]);
            let cache = (extents.extents_for(own) as u64).saturating_mul(charge);
            cache.saturating_add(room) <= all
        };
        if fits(blocks) {
            return blocks;
        }
        let (mut most, mut past) = (0, blocks);
        while past - most > 1 {
            let own = most.midpoint(past);
            if fits(own) {
                most = own;
            } else {
                past = own;
            }
        }
        most
    }

    /// **Tells the engine what of the one budget nobody was promised** ([`StepEngine::lend_spare_room`]): what the account has
    /// free beside every hold ahead (the records that the promised seats still map), less the blocks that were promised and
    /// have no memory yet. So a state that only saves work never takes the block of a promise, and what it does take goes
    /// back where a promise falls short (`trim_state_pages`).
    pub(crate) fn lend_spare_room(&mut self) {
        let Some(account) = self.account() else {
            return;
        };
        let pool = self.seats.shared();
        let asked = self
            .seats
            .held_anywhere()
            .saturating_add(self.seats.promised_unheld());
        let blocks = if let Some(extents) = pool.extents {
            let more = extents.extents_for(asked).saturating_sub(extents.backed);
            pool.more_extents_charge(Some(account), more)
        } else {
            let backed = self.engine.pool_mapped_blocks();
            asked.saturating_sub(backed) as u64 * self.seats.block_bytes()
        };
        // Any grant can draw down our own hold. Count the promises that still
        // stand even if an earlier loan has drawn from it since the last reserve.
        let records = pool.with_stored_hold(self.records_still_wanted(None, false));
        let free = tenta_pool_runtime::budget_free(Some(account))
            .saturating_sub(records)
            .min(account.free());
        self.engine.lend_spare_room(free.saturating_sub(blocks));
    }
}

/// **The host tests' scripted pool device**: arenas whose extents are mapped against the account a test hands them and a
/// card room it sets, the scratch block's extent mapped at the cut, and every quiesce, copy and row sent counted, so the
/// shared manager's roads run over a served model without a card.
#[cfg(test)]
pub(crate) mod scripted {
    use super::{
        Account, ArenaGeometry, ArenaId, ComputeOrder, CopyOp, DeviceAddr, DeviceCaps,
        DeviceErrors, InFlight, Loc, MapOutcome, NvidiaRefusal, NvidiaResult, PoolArena, PoolCut,
        PoolRefusal, RelocationRule, Resolve, RowTable, nvidia_caps, ordinary_busy, pool_refusal,
    };
    use std::collections::BTreeSet;
    use std::sync::Arc;
    use tenta_pool_runtime::{ArenaKind, Short};

    /// **A pool's arenas on a scripted card**: two a layer (keys, values), `extent_blocks` blocks of `block_bytes` an
    /// extent, spanning `card` blocks and the scratch block after them.
    pub(crate) struct ScriptedArenas {
        pub geometry: Vec<ArenaGeometry>,
        /// Each arena's mapped extents.
        pub mapped: Vec<BTreeSet<u32>>,
        /// The account every map is a grant of (`None`: maps charge nothing).
        pub account: Option<Arc<Account>>,
        /// The bytes the card can still map (`None`: unbounded); a map past it is the card's refusal.
        pub card_room: Option<u64>,
        /// What holds blocks in flight, as the view is made.
        pub in_flight: InFlight,
        pub quiesces: usize,
        pub copies: Vec<CopyOp>,
        /// The rows sent (`at`, bytes), in order.
        pub rows: Vec<(usize, Vec<u8>)>,
        /// **The host store** (`(first id, slots)`, the ids past the card's blocks): its slots resolve to a range of host
        /// memory of their own a side, so a spill's copies land there; `None`: no store.
        pub store: Option<(u32, u32)>,
        /// Every copy is refused (a copy the card refused after a spill renamed the table).
        pub refuse_copies: bool,
        /// The staging the lender answers (`SpillQueue::tier_staging`): a one-depth tier's, `None` otherwise.
        pub tier_staging: Option<tenta_pool_runtime::TierStaging>,
        /// The card's target the lender reads for its feed point (`LendJobs::fed_at`), `None`: no card.
        pub target: Option<crate::kernel::Target>,
    }

    /// **The extents the scratch block's bytes lie in** (first byte's to last byte's, over every arena), as the device
    /// finds them: a block may cross an extent's edge where the extent holds no whole number of blocks.
    fn scratch_extents(geometry: &[ArenaGeometry]) -> Option<std::ops::RangeInclusive<u32>> {
        geometry
            .iter()
            .filter_map(|arena| {
                let start = u64::from(arena.scratch_block?).checked_mul(arena.block_bytes)?;
                let last = start.checked_add(arena.block_bytes.checked_sub(1)?)?;
                let index = |byte: u64| u32::try_from(byte.checked_div(arena.extent_bytes)?).ok();
                Some((index(start)?, index(last)?))
            })
            .reduce(|(first, last), (start, end)| (first.min(start), last.max(end)))
            .map(|(first, last)| first..=last)
    }

    impl ScriptedArenas {
        /// `layers` attention layers' arenas over `card` blocks in extents of `extent_blocks`, the scratch block's extent
        /// mapped (charged before the account, as the cut maps it before the pool joins the ledger).
        pub(crate) fn new(
            layers: usize,
            extent_blocks: usize,
            card: usize,
            block_bytes: u64,
            account: Option<Arc<Account>>,
        ) -> Self {
            let extents = u32::try_from((card + 1).div_ceil(extent_blocks)).unwrap_or(u32::MAX);
            let scratch = u32::try_from(card).ok();
            let geometry: Vec<ArenaGeometry> = (0..2 * layers)
                .map(|arena| {
                    let layer = u32::try_from(arena / 2).unwrap_or(u32::MAX);
                    ArenaGeometry {
                        kind: if arena % 2 == 0 {
                            ArenaKind::Key { layer }
                        } else {
                            ArenaKind::Value { layer }
                        },
                        base: DeviceAddr((arena as u64 + 1) << 32),
                        block_bytes,
                        extent_bytes: extent_blocks as u64 * block_bytes,
                        extents,
                        host_extents: 0,
                        scratch_block: scratch,
                    }
                })
                .collect();
            let scratch: BTreeSet<u32> = scratch_extents(&geometry).into_iter().flatten().collect();
            Self {
                mapped: vec![scratch; geometry.len()],
                geometry,
                account,
                card_room: None,
                in_flight: InFlight::default(),
                quiesces: 0,
                copies: Vec::new(),
                rows: Vec::new(),
                store: None,
                refuse_copies: false,
                tier_staging: None,
                target: None,
            }
        }

        /// **A host store of `slots` slots** from the first id past the card's blocks (and the scratch block, the table's
        /// `store_base`, `base`).
        pub(crate) fn with_store(mut self, base: u32, slots: u32) -> Self {
            self.store = Some((base, slots));
            self
        }

        /// **`lanes` lanes of `lane_bytes` a block past the keys and values** (the `Stream` engine's indexer lanes): arenas
        /// of no extent (mapped whole, never an extent at a time) whose blocks a move copies with every other arena's.
        pub(crate) fn with_lanes(mut self, lanes: usize, lane_bytes: u64) -> Self {
            let sides = self.geometry.len();
            for lane in 0..lanes {
                let Some(first) = self.geometry.first().copied() else {
                    break;
                };
                self.geometry.push(ArenaGeometry {
                    kind: ArenaKind::Key {
                        layer: u32::try_from(lane).unwrap_or(u32::MAX),
                    },
                    base: DeviceAddr(((sides + lane) as u64 + 1) << 32),
                    block_bytes: lane_bytes,
                    extent_bytes: 0,
                    scratch_block: None,
                    ..first
                });
                self.mapped.push(BTreeSet::new());
            }
            self
        }

        /// The host address of store id `id` in `arena`: a range of its own past every card arena's.
        fn store_address(&self, arena: ArenaId, id: u32) -> Option<DeviceAddr> {
            let (base, slots) = self.store?;
            let geometry = self.geometry.get(arena.0 as usize)?;
            (id >= base && id < base + slots).then(|| {
                DeviceAddr(
                    (1 << 48)
                        + (u64::from(arena.0) << 32)
                        + u64::from(id - base) * geometry.block_bytes,
                )
            })
        }

        /// The extents every arena maps now, in order.
        pub(crate) fn mapped_in_every_arena(&self) -> Vec<u32> {
            let Some(first) = self.mapped.first() else {
                return Vec::new();
            };
            first
                .iter()
                .copied()
                .filter(|extent| self.mapped.iter().all(|arena| arena.contains(extent)))
                .collect()
        }
    }

    impl DeviceErrors for ScriptedArenas {
        type Error = NvidiaRefusal;

        fn pool_refusal(refusal: PoolRefusal) -> NvidiaRefusal {
            pool_refusal(refusal)
        }

        fn is_ordinary_busy(error: &NvidiaRefusal) -> bool {
            ordinary_busy(error)
        }

        fn torn(error: NvidiaRefusal) -> NvidiaRefusal {
            crate::engine::pool_device::torn(error)
        }
    }

    impl PoolArena for ScriptedArenas {
        /// NVIDIA's rule, renumbering every held block past a boundary ([`RelocationRule::RenumberBelow`]).
        fn relocates_by(&self) -> RelocationRule {
            RelocationRule::RenumberBelow
        }

        fn caps(&self) -> DeviceCaps {
            nvidia_caps(true, self.store.is_some(), false, false)
        }

        fn geometry(&self) -> Vec<ArenaGeometry> {
            self.geometry.clone()
        }

        fn account(&self) -> Option<&Account> {
            self.account.as_deref()
        }

        /// Maps extent `index` arena by arena: the card's room first (`Short::Device` past it), then a grant of the
        /// account (`Short::Ledger` with its shortfall), each arena's slot kept as it is mapped.
        fn map_extent(&mut self, index: u32) -> NvidiaResult<MapOutcome> {
            let mut mapped = false;
            for arena in 0..self.geometry.len() {
                let geometry = &self.geometry[arena];
                if index >= geometry.extents {
                    return Err(NvidiaRefusal::InvalidCall("an extent past the pool"));
                }
                if self.mapped[arena].contains(&index) {
                    continue;
                }
                let bytes = geometry.extent_bytes;
                let needs_room = |short| MapOutcome::NeedsRoom {
                    arena: ArenaId(u32::try_from(arena).unwrap_or(u32::MAX)),
                    short,
                };
                if self.card_room.is_some_and(|room| room < bytes) {
                    return Ok(needs_room(Short::Device));
                }
                if let Some(account) = self.account.as_deref() {
                    match account.request(bytes) {
                        Ok(grant) => account.mapped(grant),
                        Err(shortfall) => return Ok(needs_room(Short::Ledger(shortfall))),
                    }
                }
                if let Some(room) = self.card_room.as_mut() {
                    *room -= bytes;
                }
                self.mapped[arena].insert(index);
                mapped = true;
            }
            Ok(if mapped {
                MapOutcome::Mapped
            } else {
                MapOutcome::WasMapped
            })
        }

        /// Gives extent `index` back in every arena that maps it (its bytes to the account and the card); an extent
        /// holding a byte of the scratch block is refused by name, as NVIDIA's is.
        fn unmap_extent(&mut self, index: u32) -> NvidiaResult<bool> {
            if scratch_extents(&self.geometry).is_some_and(|extents| extents.contains(&index)) {
                return Err(NvidiaRefusal::InvalidCall(
                    "an extent holding a byte of the scratch block is never given back",
                ));
            }
            let mut any = false;
            for arena in 0..self.geometry.len() {
                if self.mapped[arena].remove(&index) {
                    let bytes = self.geometry[arena].extent_bytes;
                    if let Some(account) = self.account.as_deref() {
                        account.unmapped(bytes);
                    }
                    if let Some(room) = self.card_room.as_mut() {
                        *room += bytes;
                    }
                    any = true;
                }
            }
            Ok(any)
        }

        fn map_host_extent(&mut self, _index: u32) -> NvidiaResult<bool> {
            Err(NvidiaRefusal::NotComputed(
                "a scripted pool has no host store".to_owned(),
            ))
        }

        fn retired(&mut self) -> u64 {
            0
        }

        fn free_now(&mut self) -> u64 {
            self.card_room.unwrap_or(u64::MAX)
        }
    }

    impl Resolve for ScriptedArenas {
        /// A run of mapped card blocks is one piece of its arena, a run of store slots one piece of the store's range;
        /// a run past what is mapped is no place.
        fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
            let Some(geometry) = self.geometry.get(arena.0 as usize) else {
                return Vec::new();
            };
            if self.store.is_some_and(|(base, _)| first >= base) {
                let Some(start) = self.store_address(arena, first) else {
                    return Vec::new();
                };
                let last = first.saturating_add(count.saturating_sub(1));
                return if count > 0 && self.store_address(arena, last).is_some() {
                    vec![(start, u64::from(count) * geometry.block_bytes)]
                } else {
                    Vec::new()
                };
            }
            let extent_blocks =
                u32::try_from(geometry.extent_bytes / geometry.block_bytes.max(1)).unwrap_or(1);
            // an arena of no extent (a lane) is mapped whole
            let mapped = extent_blocks == 0
                || (first..first.saturating_add(count))
                    .all(|block| self.mapped[arena.0 as usize].contains(&(block / extent_blocks)));
            if count == 0 || !mapped {
                return Vec::new();
            }
            vec![(
                DeviceAddr(geometry.base.0 + u64::from(first) * geometry.block_bytes),
                u64::from(count) * geometry.block_bytes,
            )]
        }

        fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
            let Loc::Block {
                arena,
                block,
                offset,
            } = place
            else {
                return None;
            };
            let geometry = self.geometry.get(arena.0 as usize)?;
            Some(DeviceAddr(
                geometry.base.0 + u64::from(block) * geometry.block_bytes + offset,
            ))
        }
    }

    impl ComputeOrder for ScriptedArenas {
        fn quiesce(&mut self) -> NvidiaResult<()> {
            self.quiesces += 1;
            Ok(())
        }

        fn in_flight(&self) -> InFlight {
            self.in_flight
        }

        fn settle_copy_jobs(&mut self) -> NvidiaResult<()> {
            Ok(())
        }

        fn copy_now(&mut self, copies: &[CopyOp]) -> NvidiaResult<()> {
            if self.refuse_copies {
                return Err(NvidiaRefusal::InvalidCall(
                    "a copy the scripted card refused",
                ));
            }
            self.copies.extend_from_slice(copies);
            Ok(())
        }

        fn send_row(&mut self, table: RowTable, at: usize, bytes: &[u8]) -> NvidiaResult<()> {
            if table != RowTable::Pool {
                return Err(NvidiaRefusal::NotComputed(
                    "no grid append table on this card".to_owned(),
                ));
            }
            self.rows.push((at, bytes.to_vec()));
            Ok(())
        }
    }

    /// NVIDIA's cut.
    impl PoolCut for ScriptedArenas {}
}
