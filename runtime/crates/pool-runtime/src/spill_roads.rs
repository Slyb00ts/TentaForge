// =============================================================================
// File: spill_roads.rs
// Description: The roads of a pool's spill and fill jobs (ADR-0069 slice 2b-3b, commit 3b-2): whether a pool's spills run as jobs, the blocks they will free and the host's leaving figure, a job started from seats' oldest blocks or a dead prefix's, the fill-back of promised seats' store blocks, the free-room watermark's spill ahead of need, a job's copies enqueued on the card's copy queue, and the advance, landing, commit at rest and failure of the jobs in flight, with the per-card settle every word of a model runs; over the device's arenas, compute order and spill queue (SpillDevice) and the engine as their host (SpillHost).
// Example: SeatPool::settle(&mut host, true)?; let planned = pool.start_spill_job(&mut device, &[(seat, before)], 64, SpillCause::Step)?;
// =============================================================================

//! **The state machine is AMD's** (`backends/amd/src/kernels/schedule/spill_jobs.rs` until commit
//! 3b-2, `evidence/TF-P02-104/adr0069-2b3b-design-20261121.md` §1): **plan** (the block table's
//! `plan_spill_in_order`, `plan_handle_spill` or `plan_fill`: the store slots reserved, the card
//! blocks held, the rows unchanged, so every pass reads the blocks where they are; nothing below a
//! keep tail is planned, and a release or a truncation voids its blocks' moves), **copy** (the
//! compute order quiesced, the moves expanded by [`crate::expand_moves`] over the device's
//! [`crate::Resolve::pieces`], the copies one engine job on the card's copy queue,
//! [`SpillQueue::enqueue_engine_job`]), **land** (a word waits only through
//! [`SeatPool::land_spill_jobs`]) and **commit at rest** (no chained pass in flight, the compute
//! order quiesced, every copy touching the moved blocks landed,
//! [`crate::BlockMoveOrder::order_before_block_moves`]; then each plan committed, a seat a move holds
//! cancelled instead, and every moved row sent). A job the queue failed is cancelled, one whose queue
//! was lost uncertainly abandoned, and its reach floors every later give-back
//! ([`crate::SpillJobs::lost_reach`]).
//!
//! **Byte for byte AMD's.** Each road is the statement sequence of AMD's before the move: the same
//! gates in the same order, the same amounts, the same refusals and the same log lines (their
//! prefix [`PoolConstants::log_prefix`]). What changed is only where the calls go: the compute
//! queue's drain is [`ComputeOrder::quiesce`], the copy queue's jobs are [`SpillQueue`]'s words, the
//! rows go through [`ComputeOrder::send_row`], and what only the engine knows (a move's holds, the
//! records' bytes, the backing past them, the `kv_store` line) is the host's ([`SpillHost`]).
//!
//! **Why the host and not the pool alone.** The roads that read the records or back the pool
//! (`fill_ahead`'s backing past the promised seats' records, the watermark's free room past them)
//! and the commit (a move's holds read after the rest, the `kv_store` line) need the engine whole,
//! as [`crate::back_kv`] does; they are associated functions of [`SeatPool`] over the host, which
//! lends the pool and the device views anew for each step ([`SpillHost::spill_parts`]). The roads
//! that need only the pool and the device are methods over a [`SpillDevice`].
//!
//! **No give rule is assumed here** (the design's §8, binding for 3b-3): a commit frees card
//! *blocks* in the block table and gives no device memory back; what a backend's room road gives
//! back after a spill, and how (an extent unmapped in place, or a re-cut with its transient peak),
//! is that road's ([`SeatPool::give_back_kv_past`] and the cut). A device without a copy engine
//! (the Apple GPU, the CPU) implements [`SpillQueue`] over [`crate::Jobs`] and a host-thread
//! [`CopyQueue`] the same way.

use crate::caps::SpillRoad;
use crate::constants::PoolConstants;
use crate::device::{ComputeOrder, CopyQueue, DeviceErrors, PoolArena, Resolve};
use crate::expand::expand_moves;
use crate::jobs::{JobProgress, JobState, JobWay};
use crate::place::{ArenaId, CopyOp, DeviceAddr};
use crate::refusal::PoolRefusal;
use crate::seat_pool::{PoolHost, SeatPool, back_kv_past_records};
use crate::spill_jobs::{
    SpillCause, SpillJob, job_moves, release_moves, release_shifts, shift_moves,
};
use crate::staged_legs::{Legs, TierStaging};
use crate::transfer::{CopyDirection, block_runs};
use crate::views::{BlockMoveOrder, MoveHolds, RowTable};
use std::time::Instant;
use tenta_cache::device_ledger::Account;
use tenta_cache::{BlockTable, PlannedFill, PlannedShift, PlannedSpill};

/// **The card's copy queue as a pool's spill jobs use it** (AMD: the card's transfer, its job table
/// and its SDMA queue): one engine job a spill or a fill, keyed [`crate::JobKey::Engine`], polled,
/// waited and retired by the job's id. A device without a copy engine implements it over the
/// crate's [`crate::Jobs`] and a host-thread [`CopyQueue`].
pub trait SpillQueue: CopyQueue + BlockMoveOrder {
    /// **Whether the queue was lost without a certain retirement** (ADR-0032): its copies may still
    /// write anything they named, so no job is started and every block it named stays held.
    fn lost_uncertainly(&self) -> bool;

    /// **Whether the queue below the host store was given up** (a disk tier whose own copy queue
    /// failed or was lost, on a device that keeps one beside its card's): no sink is planned onto
    /// it ([`SeatPool::start_sink_job`] answers none, with nothing drained), and a rise is refused
    /// by the device, by name, at its enqueue. `false` for a device with no such queue or a whole
    /// one.
    fn deep_lost(&self) -> bool {
        false
    }

    /// **The staging a spill and a fill cross in two legs**, on a device whose card blocks and
    /// store no one queue reaches together (a one-memory device whose card memory the host cannot
    /// address, with the disk tier as its store: [`crate::staged_legs`]): its spill sets, pinned
    /// and priced at start. `None`, the default, for a device one queue of which runs a whole
    /// move.
    fn tier_staging(&self) -> Option<TierStaging> {
        None
    }

    /// **Enqueues engine job `id` of `copies` going `way`** (a spill [`CopyDirection::Out`], a fill
    /// [`CopyDirection::In`], `None` for a job of both; a sink and a rise [`JobWay::Tier`]: the
    /// disk tier's queue's, cut and counted as that queue's, [`crate::jobs`]' note; at the device's
    /// places, cut at [`CopyQueue::copy_bytes_most`]) with
    /// the device ranges they `touches`, and feeds what the queue takes now; the queue is made if the
    /// card has none. Nothing of the job runs when this refuses.
    ///
    /// # Errors
    /// An id in flight, a place the device does not resolve, a queue the system refuses, or a queue
    /// lost uncertainly.
    fn enqueue_engine_job(
        &mut self,
        id: u64,
        way: JobWay,
        copies: Vec<CopyOp>,
        touches: Vec<(DeviceAddr, DeviceAddr)>,
    ) -> Result<(), Self::Error>;

    /// **Moves every job of the card on without waiting** (each completion read once, what the queue
    /// takes submitted); a queue that fails is given up and every job fails.
    fn advance_jobs(&mut self);

    /// Engine job `id`'s state and bytes moved, `None` for no such job.
    fn engine_job(&self, id: u64) -> Option<JobProgress>;

    /// **Removes engine job `id` once nothing of it is in flight**, answering its last progress
    /// (kept, `Pending`, while copies are in flight); `None` for no such job.
    fn retire_engine_job(&mut self, id: u64) -> Option<JobProgress>;

    /// **Polls engine job `id` until it is no longer pending or `deadline` passes**, moving every job
    /// on meanwhile; its progress, `None` for no such job.
    fn wait_engine_job(&mut self, id: u64, deadline: Instant) -> Option<JobProgress>;

    /// **Whether a host transfer's copies are pending on the queue** (AMD's group 30, 43 and 44
    /// moves): a step's room road does not wait its spill jobs behind them, since the queue's ring
    /// runs them first ([`SeatPool::card_room_for`]).
    fn host_jobs_pending(&self) -> bool;

    /// **The device's error for a spill job whose queue was lost uncertainly**, `detail` the
    /// sentence that names it (AMD: a plain `io::Error::other` of it, which fences the model).
    fn lost(detail: String) -> Self::Error
    where
        Self: Sized;
}

/// **The device views a spill road reaches at once**: the arenas (what the device has, the account
/// the pool draws on, the arenas' count), the compute order (the drain, what is in flight, the rows),
/// the spill queue and the pool's constants. AMD's is its pool device of three views over disjoint
/// fields of the engine.
pub trait SpillDevice: DeviceErrors {
    /// The arenas.
    type Arena: PoolArena<Error = Self::Error>;
    /// The compute order.
    type Compute: ComputeOrder<Error = Self::Error>;
    /// The copy queue the jobs ride.
    type Queue: SpillQueue<Error = Self::Error>;

    /// The arenas.
    fn arena(&self) -> &Self::Arena;

    /// The compute order.
    fn compute(&self) -> &Self::Compute;

    /// The compute order, to drain and send rows.
    fn compute_mut(&mut self) -> &mut Self::Compute;

    /// The spill queue.
    fn queue(&self) -> &Self::Queue;

    /// The spill queue, to enqueue, advance and retire.
    fn queue_mut(&mut self) -> &mut Self::Queue;

    /// The pool's constants (the keep tail, the free marks, the log prefix).
    fn constants(&self) -> &PoolConstants;

    /// **The three views at once**, to cut (the arenas and the compute order as one
    /// [`crate::Paired`] device) ordered by the copy queue.
    fn split_mut(&mut self) -> (&mut Self::Arena, &mut Self::Compute, &mut Self::Queue);
}

/// **The engine as the host of a pool's spill roads**: the pool and its device views lent
/// together, the seats a move holds, the records' bytes beside the free room, and the line the
/// store's first blocks print. The backing past the records is [`PoolHost`]'s.
/// **Whether a transfer holds the seat `region` is a lane of** ([`MoveHolds::holds_seat`] over
/// [`crate::SeatLanes::seat_of`]): the one way a road that reads a table region asks it, since a
/// move holds a seat, every lane of it (one lane: the region is the seat).
pub(crate) fn holds_region<H: SpillHost + ?Sized>(host: &mut H, region: usize) -> bool {
    let seat = host.pool_mut().lanes.seat_of(region);
    host.holds_seat(seat)
}

pub trait SpillHost: PoolHost + MoveHolds {
    /// The device views, borrowed from the engine's own fields.
    type Device<'a>: SpillDevice<Error = Self::Error>
    where
        Self: 'a;

    /// **The pool and the device's views**, from disjoint fields of the engine; what is in flight
    /// is read when they are built.
    fn spill_parts(&mut self) -> (&mut SeatPool, Self::Device<'_>);

    /// **The record bytes the free room is read past** (the promised seats' records still unbacked,
    /// their drafter rings too with `optional`): AMD leaves the rings riding promises out here, as
    /// its placement report's `free` does (`records_still_wanted_riding(None, optional, false)`).
    fn records_beside_the_free_room(&self, optional: bool) -> u64;

    /// **The store's first blocks were committed from `seat`**: AMD prints its `kv_store ...
    /// at=spill seat=..` line.
    fn first_blocks_stored(&mut self, seat: usize);
}

/// The arenas of a device, in its declaration order (what a job's moves expand over).
fn arena_ids<A: PoolArena>(arena: &A) -> Vec<ArenaId> {
    (0..arena.geometry().len())
        .filter_map(|index| u32::try_from(index).ok().map(ArenaId))
        .collect()
}

/// **The byte ranges of `cards` in every arena** as the copy queue resolves them (one range a run of blocks): what a
/// commit that frees the blocks orders behind ([`CopyQueue::order_before_block_moves`]).
fn card_pieces<D: SpillDevice>(device: &D, cards: &[u32]) -> Vec<(DeviceAddr, DeviceAddr)> {
    let mut cards = cards.to_vec();
    cards.sort_unstable();
    let runs = block_runs(&cards);
    let arenas = arena_ids(device.arena());
    let queue = device.queue();
    arenas
        .iter()
        .flat_map(|&arena| {
            runs.iter().flat_map(move |&(first, count)| {
                queue
                    .pieces(arena, first, u32::try_from(count).unwrap_or(u32::MAX))
                    .into_iter()
                    .map(|(start, bytes)| (start, DeviceAddr(start.0 + bytes)))
            })
        })
        .collect()
}

/// A block table refusal as the device's error.
fn table_error<D: DeviceErrors>(refusal: tenta_cache::CapacityRefusal) -> D::Error {
    D::pool_refusal(PoolRefusal::Table(refusal))
}

impl SeatPool {
    /// **Whether this pool's spills run as jobs**: a host store, a device whose spills ride its copy
    /// queue as jobs ([`SpillRoad::CopyQueueJobs`]: AMD, one whole card's model; a tensor group's
    /// ranks and a span's stages keep the synchronous spill, which every rank makes alike in the
    /// same word), and a copy queue not lost uncertainly.
    pub fn spills_as_jobs<D: SpillDevice>(&self, device: &D) -> bool {
        self.table.has_store()
            && device.arena().caps().spill_road == Some(SpillRoad::CopyQueueJobs)
            && !device.queue().lost_uncertainly()
    }

    /// **The card blocks the spills in flight will free at their commits.**
    #[must_use]
    pub fn landing_blocks(&self) -> usize {
        self.table.held_by_spills()
    }

    /// **The card blocks leaving in spill jobs the host's words asked for** (ABI 62's `leaving`,
    /// [`crate::leaving_of`]): zero on a pool whose spills are not jobs, which land inside the
    /// word.
    #[must_use]
    ///
    /// **On a device that gives memory only by re-cutting** ([`crate::GiveRule::ReCut`]) the
    /// blocks such a job committed stay leaving until a cut gives their extents back
    /// ([`Self::recut_owed`]): a commit frees card blocks, and the memory comes only when the cut
    /// lands, so the host never reads zero as room given before it. Always the jobs' figure alone on
    /// a device that unmaps in place.
    pub fn leaving_blocks(&self) -> usize {
        self.spill_jobs
            .leaving(|plan| self.table.held_by_spill(plan))
            .saturating_add(self.recut_owed())
    }

    /// **The card's free blocks for a promise past `wanted` bytes of records**: the backed free
    /// blocks and the blocks the budget can still back past them, whole extents only; the backed
    /// free blocks for a pool cut at its size ([`Self::card_free_blocks_past`] over a record view's
    /// figure).
    #[must_use]
    pub fn card_free_blocks_beside(&self, account: Option<&Account>, wanted: u64) -> usize {
        let free = self.table.free_blocks();
        let Some(extents) = self.extents else {
            return free;
        };
        // the stored blocks' card parts are records of `P` beside the seats' (ADR-0069 amendment of 2026-12-13)
        let spare = crate::budget_free(account).saturating_sub(self.with_stored_hold(wanted));
        let backable = extents.backed + self.extents_a_spare_backs(account, spare);
        free + extents
            .limit(backable)
            .saturating_sub(extents.limit(extents.backed))
    }

    /// **The free-room marks of the spills ahead of need** (`(low, high)` card blocks): the low mark
    /// is one widest pass's blocks and one more ([`PoolConstants::keep_tail_blocks`], what one
    /// prefill chunk of any seat writes) and the promised seats' verify shadows (`shadow` bytes a
    /// seat) in blocks of the one budget (a shadow's record is made from extents the card's free
    /// blocks let go); the high mark twice it ([`PoolConstants::free_marks`]).
    #[must_use]
    pub fn free_marks(
        &self,
        account: Option<&Account>,
        constants: &PoolConstants,
        shadow: u64,
    ) -> (usize, usize) {
        let block = self.bytes_for_blocks(1, account).unwrap_or(0).max(1);
        let promised = self.granted.iter().filter(|granted| **granted > 0).count() as u64;
        let shadows = usize::try_from((promised * shadow).div_ceil(block)).unwrap_or(usize::MAX);
        constants.free_marks(shadows)
    }

    /// **The card blocks a cut for `records` bytes of records needs free**: the whole extents whose
    /// charge covers what the budget's free bytes do not, in blocks; nothing for a pool cut at its
    /// size or a budget that holds the bytes. What the fill-back leaves beside its floor
    /// ([`Self::fill_ahead`]).
    #[must_use]
    pub fn blocks_a_record_cut_frees(&self, account: Option<&Account>, records: u64) -> usize {
        let Some(extents) = self.extents else {
            return 0;
        };
        let short = records.saturating_sub(crate::budget_free(account));
        usize::try_from(short.div_ceil(self.extent_charge(account).max(1)))
            .unwrap_or(usize::MAX)
            .saturating_mul(extents.extent_blocks)
    }

    /// **Starts a spill of up to `count` blocks of `seats` on the copy queue** (`(seat, before)`, in
    /// the order given, each below its own block, [`BlockTable::plan_spill_in_order`]), `cause`
    /// naming what asked for it on the commit's line, at most the store's free slots. Answers the
    /// blocks planned: none for a pool whose spills are not jobs, a full store, or seats with nothing
    /// below their tails.
    ///
    /// # Errors
    /// A plan the table refuses, a drain refused, or a queue refused.
    pub fn start_spill_job<D: SpillDevice>(
        &mut self,
        device: &mut D,
        seats: &[(usize, usize)],
        count: usize,
        cause: SpillCause,
    ) -> Result<usize, D::Error> {
        if count == 0 || seats.is_empty() || !self.spills_as_jobs(device) {
            return Ok(0);
        }
        let count = count.min(self.store_room());
        if count == 0 {
            return Ok(0);
        }
        // nothing to plan: no wait for the compute queue
        if self.table.spillable(seats).map_err(table_error::<D>)? == 0 {
            return Ok(0);
        }
        // every pass that wrote the blocks has finished (an idle seat's last pass is long done; the
        // asking seat's tail, which its pass writes, is never planned)
        device.compute_mut().quiesce()?;
        let (written, _) = self.commit_landed_copies(device, seats, count)?;
        if written == count {
            return Ok(written);
        }
        let plans = self
            .table
            .plan_spill_in_order(seats, count - written)
            .map_err(table_error::<D>)?;
        self.enqueue_moves(device, plans, Vec::new(), cause)
            .map(|planned| written + planned)
    }

    /// **A spill of `seats` takes the blocks a write-through copied first, with no copy** (the 3090's 120K turn after two
    /// cached 64K turns of 2026-12-09: the staging windows' room was the seat's own attached prefix, whose card blocks had
    /// landed copies): each block the spill would pick whose landed copy stands is committed to the copy's slot now, the
    /// rows sent and the handles renamed in the table's `take_renamed` ([`BlockTable::commit_row_mirrors`]), after every
    /// copy job that reads the freed blocks. **The caller has drained the compute order.** Answers the blocks moved, up to
    /// `count` (the rest is the spill's own), and the region of the first row moved.
    ///
    /// # Errors
    /// An ordering behind a copy or a row the device refuses (torn where the table moved), or a table refusal.
    pub fn commit_landed_copies<D: SpillDevice>(
        &mut self,
        device: &mut D,
        seats: &[(usize, usize)],
        count: usize,
    ) -> Result<(usize, Option<usize>), D::Error> {
        let cards = self
            .table
            .row_mirrors(seats, count)
            .map_err(table_error::<D>)?;
        if cards.is_empty() {
            return Ok((0, None));
        }
        let touched = card_pieces(&*device, &cards);
        device.queue_mut().order_before_block_moves(&touched)?;
        let spilled = self
            .table
            .commit_row_mirrors(seats, count)
            .map_err(table_error::<D>)?;
        let moved: usize = spilled.iter().map(|(_, moves)| moves.len()).sum();
        for (row, _) in &spilled {
            if let Some(bytes) = row.to_send() {
                device
                    .compute_mut()
                    .send_row(RowTable::Pool, row.at(), bytes)
                    .map_err(D::torn)?;
            }
        }
        self.kv_use.spilled += moved as u64;
        self.spill_jobs.note_committed(moved, moved, 0);
        eprintln!(
            "{} spill_seat written_through={moved} card_free={} store_held={}",
            device.constants().log_prefix,
            self.table.free_blocks(),
            self.table.store_held(),
        );
        Ok((moved, spilled.first().map(|(row, _)| row.region())))
    }

    /// **Starts a spill of up to `count` of a cached prefix's `blocks` that only prefix handles hold**
    /// (a prefix whose seat is gone, `spill_prefix`), at most the store's free slots, in three parts:
    ///
    /// 1. **the blocks whose write-through copy landed** ([`Self::start_write_through`]) are committed
    ///    in the call, with no copy: every holder moves to the copy's slot and the card block is free
    ///    now, after the copy jobs that read it ([`BlockTable::commit_mirrors`]);
    /// 2. **a write-through still in flight** that copies any of them is made a prefix spill, which
    ///    commits at its landing and is ABI 62's `leaving` until then;
    /// 3. **the rest** is planned as a job on the copy queue ([`BlockTable::plan_handle_spill`]):
    ///    every holder moves with each block at the commit.
    ///
    /// The handles naming a moved block name its store slot from then on (the table's
    /// `take_renamed`; the caller renames after the call, part 1's at once). Answers the blocks
    /// committed and planned: none on a pool whose spills are not jobs, beside a chained pass, or where
    /// no block moves.
    ///
    /// # Errors
    /// As [`Self::start_spill_job`], and an ordering behind a copy refused.
    pub fn start_prefix_spill<D: SpillDevice>(
        &mut self,
        device: &mut D,
        blocks: &[u32],
        count: usize,
    ) -> Result<usize, D::Error> {
        if count == 0
            || blocks.is_empty()
            || !self.spills_as_jobs(device)
            || device.compute().in_flight().chained > 0
        {
            return Ok(0);
        }
        let count = count.min(self.store_room());
        if count == 0 {
            return Ok(0);
        }
        // every pass that wrote the prefix's blocks has finished (a prompt chunk left pending in the
        // runner may have written its last ones before its seat gave them up), and none reads a block
        // part 1 frees
        device.compute_mut().quiesce()?;
        let landed = self.table.committable_mirrors(blocks, count);
        if !landed.is_empty() {
            let touched = card_pieces(&*device, &landed);
            device.queue_mut().order_before_block_moves(&touched)?;
        }
        let committed = self.table.commit_mirrors(&landed, count).len();
        if committed > 0 {
            self.kv_use.spilled += committed as u64;
            self.spill_jobs.note_committed(committed, committed, 0);
            eprintln!(
                "{} spill_prefix written_through={committed} card_free={} store_held={}",
                device.constants().log_prefix,
                self.table.free_blocks(),
                self.table.store_held(),
            );
        }
        let coming = self.spill_jobs.spill_the_writes_of(
            &mut self.table,
            blocks,
            count.saturating_sub(committed),
        );
        let rest = count.saturating_sub(committed + coming);
        if rest == 0 {
            return Ok(committed + coming);
        }
        let plan = self
            .table
            .plan_handle_spill(blocks, rest)
            .map_err(table_error::<D>)?;
        if plan.is_empty() {
            self.table.cancel_spill(plan);
            return Ok(committed + coming);
        }
        let planned = self.enqueue_moves(device, vec![plan], Vec::new(), SpillCause::Prefix)?;
        Ok(committed + coming + planned)
    }

    /// **Starts the write-through of a published prefix's `blocks` into the host store** (the room
    /// road's copy made before anyone asks: vLLM 0.34's offloading stores each completed block behind
    /// the forward that wrote it, `wait_stream` on its transfer stream): a copy of each card block a
    /// handle holds that has none yet, at most [`Self::write_through_room`] (of the device's opening
    /// `padding`) and [`WRITE_THROUGH_BLOCKS_A_WORD`], as a job on the copy queue ordered behind the
    /// compute work already queued ([`CopyQueue::after_compute`]), with no wait and beside a chained
    /// pass: a published block never changes while a holder stands. The card blocks stay every
    /// holder's; the job lands as copies ([`BlockTable::land_mirror`]) and frees nothing. Answers the
    /// blocks planned: none on a pool whose spills are not jobs, past the room, or where every block
    /// has its copy; a caller whose answer is the chunk's whole asks again at its next word.
    ///
    /// # Errors
    /// The compute order refused, a plan the table refuses, or a queue refused.
    pub fn start_write_through<D: SpillDevice>(
        &mut self,
        device: &mut D,
        blocks: &[u32],
        padding: usize,
    ) -> Result<usize, D::Error> {
        if blocks.is_empty() || !self.spills_as_jobs(device) {
            return Ok(0);
        }
        let room = self
            .write_through_room(padding)
            .min(WRITE_THROUGH_BLOCKS_A_WORD);
        if room == 0 {
            return Ok(0);
        }
        let plan = self
            .table
            .plan_handle_mirror(blocks, room)
            .map_err(table_error::<D>)?;
        if plan.is_empty() {
            self.table.cancel_spill(plan);
            return Ok(0);
        }
        if let Err(error) = device.queue_mut().after_compute() {
            self.table.cancel_spill(plan);
            return Err(error);
        }
        self.enqueue_moves(device, vec![plan], Vec::new(), SpillCause::WriteThrough)
    }

    /// **What a write-through may take of the store** ([`prefix_store_room`]): its free slots that
    /// hold nothing (a landed copy's slot left out) past one whole served window of every full lane
    /// ([`window_reach`] of a region's positions and the device's opening `padding`, in blocks), which
    /// a live request's blocks that may go below the card keep: the reach the serving layer keeps free
    /// of its prefix spills. A store of one window gives a write-through nothing.
    #[must_use]
    pub fn write_through_room(&self, padding: usize) -> usize {
        let full_lanes = (0..self.lanes.lanes())
            .filter(|&lane| self.lanes.window(lane).is_none())
            .count();
        let block = self.lanes.block().max(1);
        let reach = window_reach(self.table.blocks_per_region() * block, padding).div_ceil(block);
        prefix_store_room(
            self.table
                .store_slots()
                .saturating_sub(self.table.store_held() + self.table.mirrored_slots()),
            (1, 1),
            full_lanes.saturating_mul(reach),
        )
    }

    /// **Enqueues the copies of `plans` (card -> store) and `fills` (store -> card) as one job on
    /// the copy queue**, cancelling them where the queue refuses; answers the blocks they move. The
    /// copies are the crate's one expansion of the job's moves ([`job_moves`], [`expand_moves`] over
    /// the queue's [`crate::Resolve::pieces`], cut at its [`CopyQueue::copy_bytes_most`]); a run the
    /// device does not resolve is the device's [`PoolRefusal::Fault`].
    ///
    /// # Errors
    /// A run not resolved, or the queue's refusal.
    pub fn enqueue_moves<D: SpillDevice>(
        &mut self,
        device: &mut D,
        plans: Vec<PlannedSpill>,
        fills: Vec<PlannedFill>,
        cause: SpillCause,
    ) -> Result<usize, D::Error> {
        if plans.is_empty() && fills.is_empty() {
            return Ok(0);
        }
        // each copy reads its first block and writes its second
        let moves = job_moves(&plans, &fills);
        let arenas = arena_ids(device.arena());
        if let Some(staging) = device.queue().tier_staging() {
            return self.enqueue_in_legs(device, (plans, fills), &staging, cause);
        }
        let id = self.spill_jobs.next_id();
        // a spill goes to the host, a fill to the card; a job of both (no road makes one) both ways
        let way = JobWay::Card(match (plans.is_empty(), fills.is_empty()) {
            (false, true) => Some(CopyDirection::Out),
            (true, false) => Some(CopyDirection::In),
            _ => None,
        });
        let queue = device.queue_mut();
        let most = queue.copy_bytes_most();
        let enqueued = expand_moves(&moves, &arenas, &*queue, most)
            .map_err(|run| {
                D::pool_refusal(PoolRefusal::Fault {
                    detail: run.to_string(),
                })
            })
            .and_then(|expansion| {
                queue.enqueue_engine_job(id, way, expansion.copies, expansion.touches)
            });
        if let Err(error) = enqueued {
            release_moves(&mut self.table, plans, fills, false);
            return Err(error);
        }
        self.spill_jobs.push(SpillJob::new(id, plans, fills, cause));
        Ok(moves.len())
    }

    /// **[`Self::enqueue_moves`] on a device whose moves cross its spill sets in two legs**
    /// ([`crate::staged_legs`]): the job's pairs cut over `staging`, its ids reserved (the job's,
    /// then two a pair), and its first pair started where a set is free. A queue that refuses that
    /// first leg cancels the plans with nothing of the job in flight; every later leg is moved on
    /// where the pool polls its jobs ([`SpillJobs::state_at`]).
    ///
    /// # Errors
    /// A run not resolved, a job of spills and fills together (no road makes one), or the queue's
    /// refusal.
    fn enqueue_in_legs<D: SpillDevice>(
        &mut self,
        device: &mut D,
        (plans, fills): (Vec<PlannedSpill>, Vec<PlannedFill>),
        staging: &TierStaging,
        cause: SpillCause,
    ) -> Result<usize, D::Error> {
        let moves = job_moves(&plans, &fills);
        let arenas = arena_ids(device.arena());
        let fault = |detail: String| D::pool_refusal(PoolRefusal::Fault { detail });
        let queue = device.queue_mut();
        let most = (queue.copy_bytes_most(), queue.tier_copy_bytes_most());
        let cut = if plans.is_empty() || fills.is_empty() {
            Legs::cut(&moves, fills.is_empty(), staging, &arenas, &*queue, most)
                .map_err(|refused| fault(refused.to_string()))
        } else {
            Err(fault(
                "a job of spills and fills together has no two-leg road".to_owned(),
            ))
        };
        let started = cut.and_then(|legs| {
            let id = self.spill_jobs.reserve_ids(1 + legs.ids());
            let mut legs = legs.numbered(id + 1);
            legs.start(queue, self.spill_jobs.sets_mut())?;
            Ok((id, legs))
        });
        match started {
            Ok((id, legs)) => {
                self.spill_jobs
                    .push(SpillJob::new(id, plans, fills, cause).in_legs(legs));
                Ok(moves.len())
            }
            Err(error) => {
                release_moves(&mut self.table, plans, fills, false);
                Err(error)
            }
        }
    }

    /// **Starts a sink of up to `count` store slots of `seats` into the deep slots behind the store**
    /// (`(seat, before)`, in the order given, each seat's oldest slots first and below its own block
    /// `before`, [`tenta_cache::BlockTable::plan_sink`]), as a job on the copy queue, at most the
    /// deep slots free. The rows are unchanged until the job's commit, so every pass reads the store
    /// slots where they are meanwhile; the store slots are a spill's to take once it committed.
    /// Answers the slots planned: none on a table without deep slots, on a pool whose spills are not
    /// jobs, or where nothing of the seats can sink (a slot a prefix handle holds stays). A promised
    /// ring among `seats` is passed over, never refused: it stays on the card
    /// ([`tenta_cache::CapacityRefusal::RingOnCard`] answers only a direct ask of its one region).
    ///
    /// # Errors
    /// A plan the table refuses, a drain refused, or a queue refused.
    pub fn start_sink_job<D: SpillDevice>(
        &mut self,
        device: &mut D,
        seats: &[(usize, usize)],
        count: usize,
    ) -> Result<usize, D::Error> {
        let count = count.min(self.table.deep_free());
        if count == 0
            || seats.is_empty()
            || !self.spills_as_jobs(device)
            || device.queue().deep_lost()
        {
            return Ok(0);
        }
        let mut shifts = Vec::new();
        let mut planned = 0;
        for &(seat, before) in seats {
            if planned == count {
                break;
            }
            let shift = match self.table.plan_sink(seat, count - planned, before) {
                Ok(shift) => shift,
                // a promised ring stays on the card (ADR-0069 amendment of 2026-12-05, decision 9): passed over
                // here as every seat with nothing to sink, so one live ring never holds back the others' sinks
                Err(tenta_cache::CapacityRefusal::RingOnCard { .. }) => continue,
                Err(refusal) => {
                    release_shifts(&mut self.table, shifts, false);
                    return Err(table_error::<D>(refusal));
                }
            };
            planned += shift.moves().len();
            if shift.is_empty() {
                self.table.cancel_shift(shift);
            } else {
                shifts.push(shift);
            }
        }
        // nothing to sink: no wait for the compute queue (a plan changes no row and no copy has
        // started)
        if shifts.is_empty() {
            return Ok(0);
        }
        // every pass that wrote the slots has finished before a copy reads them (as a spill's)
        if let Err(error) = device.compute_mut().quiesce() {
            release_shifts(&mut self.table, shifts, false);
            return Err(error);
        }
        self.enqueue_shifts(device, shifts, SpillCause::Sink)
    }

    /// **Starts a rise of up to `count` of `seat`'s deep slots into the store** (oldest first,
    /// [`tenta_cache::BlockTable::plan_rise`]), as a job on the copy queue, at most the store's free
    /// slots: what a seat needs before a pass maps its row. The compute order is drained before the
    /// copies are enqueued (a plan of nothing drains nothing). Answers the slots planned: none where
    /// the seat holds no deep slot, the store has no free slot, or the pool's spills are not jobs.
    ///
    /// # Errors
    /// A plan the table refuses, a drain refused, or a queue refused.
    pub fn start_rise_job<D: SpillDevice>(
        &mut self,
        device: &mut D,
        seat: usize,
        count: usize,
    ) -> Result<usize, D::Error> {
        if count == 0 || self.table.deep_slots() == 0 || !self.spills_as_jobs(device) {
            return Ok(0);
        }
        let shift = self
            .table
            .plan_rise(seat, count)
            .map_err(table_error::<D>)?;
        if shift.is_empty() {
            self.table.cancel_shift(shift);
            return Ok(0);
        }
        // the store slots a rise writes may be ones a release or a cut just freed under a pass still
        // pending, which reads them in place (as a fill's card blocks): every pass has finished
        // before a copy writes them
        if let Err(error) = device.compute_mut().quiesce() {
            self.table.cancel_shift(shift);
            return Err(error);
        }
        self.enqueue_shifts(device, vec![shift], SpillCause::Rise)
    }

    /// **Enqueues the copies of `shifts` as one job on the copy queue** (each move's `from` slot into
    /// its `to`, expanded as a spill's moves are), cancelling them where the queue refuses; answers
    /// the slots they move. Neither end of such a copy is the card, so the job is the disk tier's
    /// queue's ([`JobWay::Tier`]): the table cuts and counts its batches as that queue's, and a
    /// device with deep slots routes a copy by its places (the store's memory and the disk tier
    /// through its host copy queue, as the Apple GPU's queue routes by the kind of place).
    ///
    /// # Errors
    /// A run not resolved, or the queue's refusal.
    fn enqueue_shifts<D: SpillDevice>(
        &mut self,
        device: &mut D,
        shifts: Vec<PlannedShift>,
        cause: SpillCause,
    ) -> Result<usize, D::Error> {
        if shifts.is_empty() {
            return Ok(0);
        }
        let moves = shift_moves(&shifts);
        let arenas = arena_ids(device.arena());
        let id = self.spill_jobs.next_id();
        let queue = device.queue_mut();
        // (a sink and a rise are the tier queue's jobs: its copy size)
        let most = queue.tier_copy_bytes_most();
        let enqueued = expand_moves(&moves, &arenas, &*queue, most)
            .map_err(|run| {
                D::pool_refusal(PoolRefusal::Fault {
                    detail: run.to_string(),
                })
            })
            .and_then(|expansion| {
                // a sink's and a rise's copies are the disk tier's queue's, every one
                queue.enqueue_engine_job(id, JobWay::Tier, expansion.copies, expansion.touches)
            });
        if let Err(error) = enqueued {
            release_shifts(&mut self.table, shifts, false);
            return Err(error);
        }
        self.spill_jobs.push(SpillJob::of_shifts(id, shifts, cause));
        Ok(moves.len())
    }

    /// **Ends a spill the queue failed or cancelled**: its plans cancelled (the card blocks the rows'
    /// as they were), named once a job. Where the queue was lost uncertainly (ADR-0032) the plans are
    /// abandoned (their slots never handed out again), the blocks its copies read stay a floor no
    /// extent is given back below, and the answer is the error that fences the model by name
    /// ([`SpillQueue::lost`]).
    ///
    /// # Errors
    /// The queue lost without a certain retirement.
    pub fn end_failed_spill_job<D: SpillDevice>(
        &mut self,
        device: &D,
        job: SpillJob,
    ) -> Result<(), D::Error> {
        let uncertain = device.queue().lost_uncertainly();
        let (id, cause, blocks) = (job.id(), job.cause().name(), job.blocks());
        // the floor where the queue was lost uncertainly, the plans abandoned or cancelled, counted
        self.spill_jobs.end_failed(job, &mut self.table, uncertain);
        eprintln!(
            "{} spill_job id={id} cause={cause} blocks={blocks} failed=true uncertain={uncertain}",
            device.constants().log_prefix
        );
        if uncertain {
            return Err(<D::Queue as SpillQueue>::lost(format!(
                "spill job {id}'s transfer queue was lost without a certain retirement: its copies \
                 may still read the card's blocks and write the host store"
            )));
        }
        Ok(())
    }

    /// **The settle every word of a model runs on each of its cards** (AMD's per-card advance in its
    /// plugin, `advance_spill_jobs_and`): every spill that landed committed and every failed one
    /// ended ([`Self::advance_spill_jobs`]), then, with `ahead`, the watermark's spill ahead of need
    /// ([`Self::spill_ahead`]) and the fill-back ([`Self::fill_ahead`]). A word that only reads (a
    /// placement report) settles without `ahead`.
    ///
    /// # Errors
    /// As the three roads.
    pub fn settle<H: SpillHost>(host: &mut H, ahead: bool) -> Result<(), H::Error> {
        // a word starts: the seats of the last word's step are no step's any more
        host.pool_mut().step_seats.clear();
        // a seat whose pass ran, or that holds no block any more (released, cancelled, swapped
        // or preempted out), is owed no step
        {
            let pool = host.pool_mut();
            let stepped = std::mem::take(&mut pool.stepped_seats);
            let table = &pool.table;
            pool.rising_seats.retain(|&seat| {
                !stepped.contains(&seat) && table.held(seat).is_ok_and(|held| held > 0)
            });
        }
        Self::advance_jobs(host, true)?;
        if ahead {
            Self::spill_ahead(host)?;
            Self::fill_ahead(host)?;
            Self::sink_ahead(host)?;
        }
        Ok(())
    }

    /// **Commits every spill that landed, ends every one that failed**, without waiting (what every
    /// word of the model does at its settling, and every room road before it counts): a landed spill
    /// waits for rest first (no chained pass in flight), and is left for a later word where one is.
    ///
    /// **A landed sink is committed only by [`Self::settle`]**, at a word's start, and left by every
    /// road inside a word (ADR-0069 amendment of 2026-11-23, decision 3): a sink's commit renames a
    /// row to deep slots no pass maps, and a road inside a step's word runs after seats of that step
    /// were found whole ([`Self::rise_before_step`]), so it must not rename their rows before their
    /// pass. A device with deep slots therefore settles each word through [`Self::settle`] before
    /// any seat's rise is asked. (A failed sink is ended here as any job is.)
    ///
    /// # Errors
    /// A drain of the compute order, an ordering behind a copy, or a row the device refuses; a queue
    /// lost uncertainly ([`Self::end_failed_spill_job`]).
    pub fn advance_spill_jobs<H: SpillHost>(host: &mut H) -> Result<(), H::Error> {
        Self::advance_jobs(host, false)
    }

    /// [`Self::advance_spill_jobs`]'s work; `at_settle` commits the landed sinks too. **A landed
    /// write-through lands at once**, beside a chained pass and inside any word: it moves nothing
    /// ([`BlockTable::land_mirror`]).
    fn advance_jobs<H: SpillHost>(host: &mut H, at_settle: bool) -> Result<(), H::Error> {
        if host.pool_mut().spill_jobs.is_empty() {
            return Ok(());
        }
        {
            let (_, mut device) = host.spill_parts();
            device.queue_mut().advance_jobs();
        }
        let mut at = 0;
        loop {
            let ended = {
                let (pool, mut device) = host.spill_parts();
                let Some(job) = pool.spill_jobs.get(at) else {
                    break;
                };
                let (id, in_legs) = (job.id(), job.in_legs_of_its_own());
                let sink = job.cause() == SpillCause::Sink;
                let written = job.cause() == SpillCause::WriteThrough;
                let chained = device.compute().in_flight().chained;
                match pool.spill_jobs.state_at(at, device.queue_mut()) {
                    Some(JobState::Pending) => {
                        at += 1;
                        None
                    }
                    Some(JobState::Done) if chained > 0 && !written => {
                        at += 1;
                        None
                    }
                    // a landed sink waits for the word's settle (the function's doc)
                    Some(JobState::Done) if sink && !at_settle => {
                        at += 1;
                        None
                    }
                    state => pool.spill_jobs.remove(at).map(|job| {
                        // (a job in legs has retired each of them)
                        if !in_legs {
                            let _ = device.queue_mut().retire_engine_job(id);
                        }
                        (job, state == Some(JobState::Done))
                    }),
                }
            };
            match ended {
                Some((job, true)) if job.cause() == SpillCause::WriteThrough => {
                    let (pool, device) = host.spill_parts();
                    let (id, blocks, started) = (job.id(), job.blocks(), job.started());
                    let landed: usize = job
                        .into_moves()
                        .0
                        .into_iter()
                        .map(|plan| pool.table.land_mirror(plan))
                        .sum();
                    eprintln!(
                        "{} spill_job id={id} cause=write-through blocks={blocks} landed={landed} ms={:.1} \
                         mirrored={}",
                        device.constants().log_prefix,
                        started.elapsed().as_secs_f64() * 1e3,
                        pool.table.mirrored_slots(),
                    );
                }
                Some((job, true)) => Self::commit_spill_job(host, job)?,
                Some((job, false)) => {
                    let (pool, device) = host.spill_parts();
                    pool.end_failed_spill_job(&device, job)?;
                }
                None => {}
            }
        }
        Ok(())
    }

    /// **Waits every spill in flight until it lands or `deadline` passes**, committing each that
    /// lands: a step's room, or a synchronous import's, that depends on them. Answers whether every
    /// spill landed.
    ///
    /// # Errors
    /// As [`Self::advance_spill_jobs`].
    pub fn land_spill_jobs<H: SpillHost>(
        host: &mut H,
        deadline: Instant,
    ) -> Result<bool, H::Error> {
        {
            let (pool, mut device) = host.spill_parts();
            pool.spill_jobs.wait_all(device.queue_mut(), deadline);
        }
        Self::advance_spill_jobs(host)?;
        Ok(host.pool_mut().spill_jobs.is_empty())
    }

    /// **Commits a landed spill**: every pass of the compute order finished and every copy touching
    /// the moved card blocks landed (an export reading a frozen block the commit renames), then each
    /// plan committed (a seat a move holds now is cancelled instead) and every moved row sent; the
    /// `spill_job` line, and the host's `kv_store` line where the store's first blocks came in.
    ///
    /// # Errors
    /// The rest refused (the job released: cancelled, or abandoned where the queue was lost
    /// uncertainly), a plan the table refuses, or a row the device refuses.
    pub fn commit_spill_job<H: SpillHost>(host: &mut H, mut job: SpillJob) -> Result<(), H::Error> {
        let (first, rest_ms) = {
            let (pool, mut device) = host.spill_parts();
            let first = pool.table.store_held() == job.blocks();
            // the card blocks the commit frees, as runs of every arena (one range a run)
            // (a fill gives its store slots back: a host transfer still reading them lands first)
            let mut cards: Vec<u32> = job
                .plans()
                .iter()
                .flat_map(|plan| plan.moves().iter().map(|moved| moved.card))
                .chain(
                    job.fills()
                        .iter()
                        .flat_map(|fill| fill.moves().iter().map(|moved| moved.store)),
                )
                // (a sink or a rise gives the slot it left back the same way)
                .chain(
                    job.shifts()
                        .iter()
                        .flat_map(|shift| shift.moves().iter().map(|moved| moved.from)),
                )
                .collect();
            cards.sort_unstable();
            let runs = block_runs(&cards);
            let arenas = arena_ids(device.arena());
            let touched: Vec<(DeviceAddr, DeviceAddr)> = {
                let queue = device.queue();
                arenas
                    .iter()
                    .flat_map(|&arena| {
                        runs.iter().flat_map(move |&(first, count)| {
                            queue
                                .pieces(arena, first, u32::try_from(count).unwrap_or(u32::MAX))
                                .into_iter()
                                .map(|(start, bytes)| (start, DeviceAddr(start.0 + bytes)))
                        })
                    })
                    .collect()
            };
            let resting = Instant::now();
            let at_rest = device
                .compute_mut()
                .quiesce()
                .and_then(|()| device.queue_mut().order_before_block_moves(&touched));
            let rest_ms = resting.elapsed().as_secs_f64() * 1e3;
            if let Err(error) = at_rest {
                // nothing moved: the card blocks stay the rows'; where the queue was lost uncertainly
                // a copy may still write the slots, which are then never handed out again
                let uncertain = device.queue().lost_uncertainly();
                job.release(&mut pool.table, uncertain);
                return Err(error);
            }
            // the write-through copies riding the job land as copies: they free nothing
            for plan in job.take_mirrors() {
                pool.table.land_mirror(plan);
            }
            (first, rest_ms)
        };
        // the seats a move holds now, read at rest
        let held_plans: Vec<bool> = job
            .plans()
            .iter()
            .map(|plan| holds_region(host, plan.region()))
            .collect();
        let held_fills: Vec<bool> = job
            .fills()
            .iter()
            .map(|fill| holds_region(host, fill.region()))
            .collect();
        let held_shifts: Vec<bool> = job
            .shifts()
            .iter()
            .map(|shift| holds_region(host, shift.region()))
            .collect();
        let (committed, region, failure) = {
            let (pool, mut device) = host.spill_parts();
            let (id, cause, blocks, started) = (job.id(), job.cause(), job.blocks(), job.started());
            let (plans, fills, shifts) = job.into_moves();
            let mut committed = 0;
            let mut region = None;
            let mut failure = None;
            for (plan, held) in plans.into_iter().zip(held_plans) {
                // a plan left after a refusal, or of a seat a move holds now, moves nothing
                if failure.is_some() || held {
                    pool.table.cancel_spill(plan);
                    continue;
                }
                match pool.table.commit_spill(plan) {
                    Ok((row, moves)) => {
                        committed += moves.len();
                        if row.region() != BlockTable::NO_REGION {
                            region.get_or_insert(row.region());
                        }
                        if let Some(bytes) = row.to_send()
                            && let Err(error) =
                                device
                                    .compute_mut()
                                    .send_row(RowTable::Pool, row.at(), bytes)
                        {
                            failure = Some(error);
                        }
                    }
                    Err(refusal) => failure = Some(table_error::<H>(refusal)),
                }
            }
            let mut filled = 0;
            for (fill, held) in fills.into_iter().zip(held_fills) {
                // a fill left after a refusal, or of a seat a move holds now, moves nothing
                if failure.is_some() || held {
                    pool.table.cancel_fill(fill);
                    continue;
                }
                match pool.table.commit_fill(fill) {
                    Ok((row, moves)) => {
                        filled += moves.len();
                        if let Some(bytes) = row.to_send()
                            && let Err(error) =
                                device
                                    .compute_mut()
                                    .send_row(RowTable::Pool, row.at(), bytes)
                        {
                            failure = Some(error);
                        }
                    }
                    Err(refusal) => failure = Some(table_error::<H>(refusal)),
                }
            }
            committed += filled;
            // **a sink or a rise**: the row renamed to the slot of the other depth and sent, the slot
            // it left given back; a seat a move holds now, or a plan left after a refusal, moves nothing
            let mut shifted = 0;
            for (shift, held) in shifts.into_iter().zip(held_shifts) {
                if failure.is_some() || held {
                    pool.table.cancel_shift(shift);
                    continue;
                }
                match pool.table.commit_shift(shift) {
                    Ok((row, moves)) => {
                        shifted += moves.len();
                        if let Some(bytes) = row.to_send()
                            && let Err(error) =
                                device
                                    .compute_mut()
                                    .send_row(RowTable::Pool, row.at(), bytes)
                        {
                            failure = Some(error);
                        }
                    }
                    Err(refusal) => failure = Some(table_error::<H>(refusal)),
                }
            }
            // **on a device that gives memory only by re-cutting** (the design's section 8 point 2) a
            // commit frees card blocks, not memory: what the host's words asked stays leaving until a
            // cut gives its extents back ([`SeatPool::leaving_blocks`])
            if cause.leaves_for_the_host()
                && device.arena().caps().give_rule() == crate::caps::GiveRule::ReCut
            {
                pool.owe_a_recut(committed.saturating_sub(filled));
            }
            pool.kv_use.spilled += committed.saturating_sub(filled) as u64;
            let shifting = matches!(cause, SpillCause::Sink | SpillCause::Rise);
            if shifting {
                pool.spill_jobs.note_shifted(blocks, shifted);
            } else {
                pool.spill_jobs.note_committed(blocks, committed, filled);
            }
            if !shifting {
                eprintln!(
                    "{} spill_job id={} cause={} blocks={} committed={committed} ms={:.1} \
                     rest_ms={rest_ms:.1} card_free={} store_held={}",
                    device.constants().log_prefix,
                    id,
                    cause.name(),
                    blocks,
                    started.elapsed().as_secs_f64() * 1e3,
                    pool.table.free_blocks(),
                    pool.table.store_held(),
                );
            } else {
                eprintln!(
                    "{} spill_job id={} cause={} blocks={} committed={shifted} ms={:.1} \
                     rest_ms={rest_ms:.1} store_free={} deep_free={}",
                    device.constants().log_prefix,
                    id,
                    cause.name(),
                    blocks,
                    started.elapsed().as_secs_f64() * 1e3,
                    pool.table.store_slots() - pool.table.store_held(),
                    pool.table.deep_free(),
                );
            }
            (committed, region, failure)
        };
        // the store's first blocks named with the seat they came from (a prefix's plan names none)
        if first
            && committed > 0
            && let Some(region) = region
        {
            let seat = host.pool_mut().lanes.seat_of(region);
            host.first_blocks_stored(seat);
        }
        failure.map_or(Ok(()), Err)
    }

    /// **Spills idle seats ahead of need** (the free-room watermark): where the card's free blocks
    /// (and the blocks the budget can still back past the promised seats' records,
    /// [`SpillHost::records_beside_the_free_room`]) fall below the low mark ([`Self::free_marks`])
    /// with no spill in flight, the seats nobody promised, least recently used first, unpinned and no
    /// move's, spill their oldest blocks below their own tails as a job, up to the high mark, at most
    /// the store's free slots. Nothing beside a chained pass, or on a pool whose spills are not jobs.
    ///
    /// # Errors
    /// As [`Self::start_spill_job`].
    pub fn spill_ahead<H: SpillHost>(host: &mut H) -> Result<(), H::Error> {
        // read without the device first: a pool with no store or a job in flight asks nothing more
        {
            let pool = host.pool_mut();
            if !pool.table.has_store() || pool.spill_jobs.moving() {
                return Ok(());
            }
        }
        {
            let (pool, device) = host.spill_parts();
            if !pool.spills_as_jobs(&device)
                || pool.spill_jobs.moving()
                || device.compute().in_flight().chained > 0
            {
                return Ok(());
            }
        }
        let shadow = host.seat_record_charges().shadow;
        let beside = host.records_beside_the_free_room(false);
        let (low, high, free, keep, candidates) = {
            let (pool, device) = host.spill_parts();
            let account = device.arena().account();
            let (low, high) = pool.free_marks(account, device.constants(), shadow);
            let free = pool.card_free_blocks_beside(account, beside);
            let keep = device.constants().keep_tail_blocks();
            // the seats nobody promised, least recently used first, unpinned (a move's are read next)
            let candidates: Vec<usize> = pool
                .kv_use
                .least_recent_first(usize::MAX)
                .into_iter()
                .filter(|&seat| {
                    let promised = pool.granted.get(seat).is_some_and(|granted| *granted > 0);
                    !promised && !pool.kv_use.is_pinned(seat)
                })
                .collect();
            (low, high, free, keep, candidates)
        };
        if free >= low {
            return Ok(());
        }
        let candidates: Vec<usize> = candidates
            .into_iter()
            .filter(|&region| !holds_region(host, region))
            .collect();
        let (pool, mut device) = host.spill_parts();
        let mut idle = Vec::new();
        for seat in candidates {
            let held = pool.table.held(seat).map_err(table_error::<H>)?;
            if held > keep {
                idle.push((seat, held - keep));
            }
        }
        if idle.is_empty() {
            return Ok(());
        }
        pool.start_spill_job(&mut device, &idle, high - free, SpillCause::Ahead)?;
        Ok(())
    }

    /// **Moves the promised seats' store blocks back onto the card ahead of need** (the fill-back,
    /// the reverse of [`Self::spill_ahead`]; AMD's RAM cell of 2026-11-18, whose 155K turn attached a
    /// cached prefix the room road had spilled whole and decoded it from the store at 14 tok/s): where
    /// no spill or fill is in flight and no chained pass is, the seats in a request (a promise), most
    /// recently used first and no move's, have their store blocks planned back onto free card blocks,
    /// newest block first ([`BlockTable::plan_fill`]), as one job on the copy queue, once the compute
    /// order has drained (the card blocks a fill writes may be ones a release or a cut just freed
    /// under a pass still pending: the drain, timed on the `fill_start` line, is the word's only
    /// wait). The rows read the store blocks in place until the commit at rest renames them, so no
    /// bit moves, and no step waits on the copies.
    ///
    /// **No ping-pong.** A fill takes only the card's free blocks past the high free-room mark
    /// ([`Self::free_marks`]) and past the card blocks the promises still map (the table's
    /// `fill_keeps`, which its plan also keeps: beside a tiered request only the card's part of its
    /// promise, the rest being the store's; **from the tiered request's own fill, all it still
    /// writes**, since it writes each block on the card and a block its fill took is one its next
    /// pass spills again, the GB10's cell of 2026-11-24), and only a promised seat's, **the tiered
    /// request's after every other's** (it is the one that gives way): after it the card
    /// still holds the high mark free beside every promise, so the watermark's spill (below the low
    /// mark) does not start and no promised seat's step finds its room short, and a promised seat is
    /// spilled only after every idle one. **Nor the blocks a record's cut needs free**
    /// ([`Self::blocks_a_record_cut_frees`]): where the promised seats' records still want bytes the
    /// budget does not hold, a device makes them by spilling blocks off its top extents and cutting
    /// those extents at its next word, and a fill between the two took the same blocks back (AMD's
    /// served run of 2026-11-23: a verify shadow's spill of 450 blocks and the fill of the same 450,
    /// 25 times over two answers, no run verified). Idle seats and handles no seat holds keep their store
    /// blocks. **Only a pool alone on its card fills**: beside another workspace its free blocks are
    /// given back to the card's budget, and a spill on the host's word made them for another
    /// account (`fill_held reason=shared-card` where that turns).
    ///
    /// # Errors
    /// A drain refused, a queue refused, a plan the table refuses, or the backing's refusal.
    pub fn fill_ahead<H: SpillHost>(host: &mut H) -> Result<(), H::Error> {
        // read without the device first: a pool with no store or a job in flight asks nothing more (the push-out ledger
        // forgets its settled askers first, whatever the fill does)
        {
            let pool = host.pool_mut();
            pool.forget_settled_push_outs();
            if !pool.table.has_store() || pool.spill_jobs.moving() || pool.table.store_held() == 0 {
                return Ok(());
            }
        }
        {
            let (pool, device) = host.spill_parts();
            if !pool.spills_as_jobs(&device)
                || pool.spill_jobs.moving()
                || device.compute().in_flight().chained > 0
                || pool.table.store_held() == 0
            {
                return Ok(());
            }
            // **beside another workspace of the card the free blocks are the card's to give back**
            // (a spill on the host's word for another account's want): a fill would take them again.
            // Open: several models on one card want the fill-back too, with a rule between the
            // accounts
            let shared = pool.shares_its_card(device.arena().account());
            if pool.spill_jobs.fill_held_turns(shared) {
                eprintln!(
                    "{} fill_held reason=shared-card held={shared} store_held={}",
                    device.constants().log_prefix,
                    pool.table.store_held()
                );
            }
            if shared {
                return Ok(());
            }
        }
        let shadow = host.seat_record_charges().shadow;
        let records = host.records_still_wanted(None, true);
        let (base, promised) = {
            let (pool, device) = host.spill_parts();
            let account = device.arena().account();
            let (_, high) = pool.free_marks(account, device.constants(), shadow);
            // (the promises' side is each seat's own figure, `fill_keeps`, read at its plan)
            let base = high.saturating_add(
                pool.blocks_a_record_cut_frees(account, pool.with_stored_hold(records)),
            );
            let mut seats = pool.kv_use.least_recent_first(usize::MAX);
            seats.reverse();
            seats.retain(|&seat| pool.granted.get(seat).is_some_and(|granted| *granted > 0));
            // (stable: the others stay most recently used first)
            let tiered = pool.table.tiered_region();
            seats.sort_by_key(|&seat| Some(seat) == tiered);
            (base, seats)
        };
        // **a seat pushed out for another promised seat fills back only once that seat's promise ends**
        // ([`SeatPool::push_out_idle_seats`]): its fill would take the room the push-out made
        let seats: Vec<usize> = promised
            .into_iter()
            .filter(|&region| {
                !holds_region(host, region) && !host.pool_mut().pushed_for_a_standing_seat(region)
            })
            .collect();
        // **the fill backs the extents its promised seats' store blocks need, from the budget's free
        // bytes past every record the promised seats still want, their rings too** (whole extents
        // only): a pool backed close to its use (a record, shadow or ring that found the budget
        // short took back top extents) has no backed free blocks past the high mark for them; idle
        // seats' and unheld handles' store blocks are not filled, so they back nothing
        let wanted = {
            let (pool, _device) = host.spill_parts();
            let store_from = pool.table.store_base();
            seats.iter().try_fold(0_usize, |sum, &seat| {
                let held = pool.table.held(seat).map_err(table_error::<H>)?;
                let blocks = pool
                    .table
                    .region_blocks(seat, held)
                    .map_err(table_error::<H>)?;
                Ok::<_, H::Error>(
                    sum + blocks
                        .iter()
                        .filter(|&&block| block as usize >= store_from)
                        .count(),
                )
            })?
        };
        // **a block only cached handles hold whose write-through copy landed is the fill's room** (the 3090's 64K first
        // turn of 2026-12-09, 3.7 % slower to decode with the cache on: the published prefix's ring blocks its seat had
        // moved past held 140 card blocks the fill took off): as vLLM 0.34's free queue hands out a cached block no
        // request holds, the copy is committed, every handle renamed to its slot, and the card block is free, no copy made
        if wanted > 0 {
            let (pool, mut device) = host.spill_parts();
            let lack = base
                .saturating_add(pool.table.promised_card_unmapped())
                .saturating_add(wanted)
                .saturating_sub(pool.table.free_blocks());
            let cards = pool.table.unmapped_mirrors(lack);
            if !cards.is_empty() {
                let touched = card_pieces(&device, &cards);
                device.queue_mut().order_before_block_moves(&touched)?;
                let committed = pool.table.commit_mirrors(&cards, lack).len();
                pool.kv_use.spilled += committed as u64;
                pool.spill_jobs.note_committed(committed, committed, 0);
                eprintln!(
                    "{} fill_room written_through={committed} card_free={} store_held={}",
                    device.constants().log_prefix,
                    pool.table.free_blocks(),
                    pool.table.store_held(),
                );
            }
        }
        let short = {
            let (pool, _device) = host.spill_parts();
            let short = base
                .saturating_add(pool.table.promised_card_unmapped())
                .saturating_add(wanted)
                .saturating_sub(pool.table.free_blocks());
            (wanted > 0 && short > 0).then_some(short)
        };
        if let Some(short) = short {
            let _ = back_kv_past_records(host, short, true)?;
            // **what the backing leaves short, idle seats give** (vLLM 0.34 hands a cached block no request holds to a
            // live request before it is degraded): pushed out by one job for the promised seats whose stored blocks are
            // all they lack, each writing no more than a keep tail (a decode's quantum: a prompt still to write supplies
            // its own floor, and a block its fill took is one its next pass spills again), filled at a later settle.
            // **Each asks no more than its fill could take once the push-out landed** (the review of 44aab14f8, its
            // Medium 3): the card's free blocks and those the push-out frees, past the high mark (`base`), the card side
            // of the promises (`fill_keeps`) and what the seats asked before it, the fill's own rule; asked whole, every
            // settle pushed every idle seat down to its last block for room the fill never takes
            let candidates: Vec<usize> = {
                let pool = host.pool_mut();
                let mut candidates = Vec::new();
                for &region in &seats {
                    let seat = pool.lanes.seat_of(region);
                    if !candidates.contains(&seat) {
                        candidates.push(seat);
                    }
                }
                candidates
            };
            let reach = Self::pushable_blocks(host, &candidates)?;
            let (askers, asking) = {
                let (pool, device) = host.spill_parts();
                let keep = device.constants().keep_tail_blocks();
                let store_from = pool.table.store_base();
                let reach = pool
                    .table
                    .free_blocks()
                    .saturating_add(pool.landing_blocks())
                    .saturating_add(reach)
                    .saturating_sub(base);
                let mut askers = Vec::new();
                let mut asking = 0_usize;
                for &region in &seats {
                    let held = pool.table.held(region).map_err(table_error::<H>)?;
                    let writes = pool
                        .table
                        .promised(region)
                        .unwrap_or(0)
                        .saturating_sub(held);
                    if writes > keep {
                        continue;
                    }
                    let stored = pool
                        .table
                        .region_blocks(region, held)
                        .map_err(table_error::<H>)?
                        .iter()
                        .filter(|&&block| block as usize >= store_from)
                        .count();
                    let room = reach
                        .saturating_sub(pool.table.fill_keeps(region))
                        .saturating_sub(asking);
                    let stored = stored.min(room);
                    let seat = pool.lanes.seat_of(region);
                    if stored > 0 && !askers.contains(&seat) {
                        askers.push(seat);
                    }
                    asking += stored;
                }
                (askers, asking)
            };
            let still = {
                let pool = host.pool_mut();
                base.saturating_add(pool.table.promised_card_unmapped())
                    .saturating_add(asking)
                    .saturating_sub(pool.table.free_blocks())
            };
            // (not over a store with deep slots behind it: its free slots are the rises' and the exchange's, which
            // already take an idle seat's blocks for a promised seat's, `exchange_for_rise`)
            let deep = host.pool_mut().table.deep_slots() > 0;
            // **the fill starts at a later settle, once the push-out landed** (the review of 44aab14f8, its Medium 4): a
            // job in flight asks nothing more, and the push-out's room is what the fill takes
            if asking > 0
                && still > 0
                && !deep
                && Self::push_out_idle_seats(host, &askers, still, false)? > 0
            {
                return Ok(());
            }
        }
        let (pool, mut device) = host.spill_parts();
        let free = pool.table.free_blocks().saturating_sub(base);
        let mut taken = 0_usize;
        let mut fills = Vec::new();
        for seat in seats {
            // **each seat's fill leaves the card's side of the promises** (`BlockTable::fill_keeps`:
            // the tiered request's own fill leaves all it still writes)
            let room = free
                .saturating_sub(pool.table.fill_keeps(seat))
                .saturating_sub(taken);
            if room == 0 {
                continue;
            }
            let fill = pool.table.plan_fill(seat, room).map_err(table_error::<H>)?;
            if fill.is_empty() {
                pool.table.cancel_fill(fill);
                continue;
            }
            taken += fill.moves().len();
            fills.push(fill);
        }
        if fills.is_empty() {
            return Ok(());
        }
        // **every pass that may still write the card blocks has finished** before the copies write
        // them (the lowest free blocks are often ones a release or a cut just freed, under a prompt
        // chunk the runner holds pending), as a spill drains before it reads its blocks
        let draining = Instant::now();
        if let Err(error) = device.compute_mut().quiesce() {
            for fill in fills {
                pool.table.cancel_fill(fill);
            }
            return Err(error);
        }
        let blocks: usize = fills.iter().map(|fill| fill.moves().len()).sum();
        eprintln!(
            "{} fill_start blocks={blocks} seats={} drain_ms={:.1}",
            device.constants().log_prefix,
            fills.len(),
            draining.elapsed().as_secs_f64() * 1e3
        );
        pool.enqueue_moves(&mut device, Vec::new(), fills, SpillCause::Fill)
            .map(|_| ())
    }
}

/// **The most blocks one write-through job copies** ([`SeatPool::start_write_through`], the review of 2f32b6b5a, its
/// Medium 2): a step's spill rides the same copy queue behind it, so it waits for one chunk at most (128 blocks of the
/// 31B, about 70 ms on a 3090's link), never for a whole published prompt's copies; vLLM 0.34 cuts its stores by what
/// each step computed. A device asks the rest at its next words.
pub const WRITE_THROUGH_BLOCKS_A_WORD: usize = 128;

/// **Positions a request is promised beyond what it needs now**, and tops up by.
///
/// Every request is promised its prompt, the prefill's padding and this much, not its whole reach
/// (ADR-0055). Sixteen blocks of sixteen positions: a top-up is a host-side count on the pool (no
/// step), asked a few hundred tokens apart, and a request of a long answer holds no more than this
/// past what it wrote. It was 512 (ADR-0039 amendment of 2026-10-21) while only requests naming no
/// `max_tokens` grew; with every request growing and a pool that runs dry swapping one out, the
/// smaller grant admits more requests per pool.
pub const TOP_UP_QUANTUM: usize = 256;

/// **The positions one whole served window of `window` reaches**: the window, an opening's `padding` (the placement's
/// `admission_padding`, the executor's least prefill chunk or the configured chunk) and the quantum every request is
/// promised past what it holds ([`TOP_UP_QUANTUM`], ADR-0055). The one reach a host key/value store is sized by, and
/// the one both the serving layer's prefix spills and a device's write-throughs keep free of cached prefixes
/// ([`prefix_store_room`], [`SeatPool::write_through_room`]).
#[must_use]
pub const fn window_reach(window: usize, padding: usize) -> usize {
    window
        .saturating_add(padding)
        .saturating_add(TOP_UP_QUANTUM)
}

/// **The card blocks a cached prefix may take of a host store** (the review of 6ea2bfba6; the host's spill of a cached
/// prefix and the device's write-through of a published one read it alike): the store's free blocks (`store_free`, in the
/// store's blocks) past `reach`, the store blocks one whole served window of a live request may take below the card,
/// in the card's blocks (`store` and `card` are the two blocks' positions; a spill counts card blocks), rounded down.
/// Zero with no block. A store of one window (the owner's default of 2026-12-04) keeps every slot for live requests; a
/// store a written `--ram` enlarged gives prefixes what lies past one window. Counted against the free blocks, not the
/// store's whole, so a live request's own blocks already in the store keep a window's more beside them: a prefix gives
/// way first.
#[must_use]
pub fn prefix_store_room(store_free: usize, (store, card): (usize, usize), reach: usize) -> usize {
    if store == 0 || card == 0 {
        return 0;
    }
    let past = store_free.saturating_sub(reach);
    if store == card {
        past
    } else {
        past.saturating_mul(store) / card
    }
}
