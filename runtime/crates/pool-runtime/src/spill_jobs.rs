// =============================================================================
// File: spill_jobs.rs
// Description: The state of a pool's spill and fill jobs (ADR-0069 slice 2b-3b, commit 3b-1; the roads over it are spill_roads.rs's since 3b-2): what asked for a job (SpillCause) and ABI 62's leaving figure of it, one job's plans and the card blocks its copies reach, a card's jobs in flight with the reach a lost queue leaves and their counters, and the moves a job's copies expand from.
// Example: let moves = job_moves(&plans, &fills); let expansion = expand_moves(&moves, &arenas, &resolve, most)?; jobs.push(SpillJob::new(jobs.next_id(), plans, fills, SpillCause::Ahead));
// =============================================================================

//! **A spill job** moves a seat's key/value blocks between the card and the pool's host store on a
//! card's copy queue, beside the steps (AMD's `kernels/schedule/spill_jobs.rs` until slice 3b-1,
//! `evidence/TF-P02-104/adr0069-2b3b-design-20261121.md` §1). Its two phases are the block table's
//! ([`tenta_cache::BlockTable::plan_spill`]): a start plans the moves (the store slots reserved, the
//! card blocks held, the rows unchanged, so every pass keeps reading the blocks in place), the
//! copies of every arena run on the copy queue under the card's job table ([`crate::Jobs`],
//! [`crate::JobKey::Engine`]), and the first word that finds the job done commits it at rest. A job
//! the queue failed is cancelled (its card blocks the rows' as they were); one whose queue was lost
//! uncertainly is abandoned, its store slots never handed out again and the card blocks its copies
//! read a floor no extent is given back below (ADR-0032, [`SpillJobs::lost_reach`]).
//!
//! **What is here and what is not.** This module holds the jobs' state and the arithmetic over it;
//! the roads that start, land and commit a job (`start_spill_job`, `fill_ahead`,
//! `advance_spill_jobs`, `commit_spill_job` and the rest) are [`crate::spill_roads`]'s since commit
//! 3b-2, the jobs the pool's ([`crate::SeatPool::spill_jobs`]). A job's copies are the crate's one
//! expansion of its moves ([`job_moves`], then [`crate::expand_moves`] over the device's
//! [`crate::Resolve::pieces`]).

use crate::jobs::JobState;
use crate::spill_roads::SpillQueue;
use crate::staged_legs::{Legs, SPILL_SETS};
use std::time::Instant;
use tenta_cache::kv_table::KvTable;
use tenta_cache::{PlannedFill, PlannedShift, PlannedSpill};

/// **What asked for a spill job** (named on its `spill_job` line as `cause=`), which decides whether
/// its card blocks are ABI 62's `leaving` ([`Self::leaves_for_the_host`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpillCause {
    /// A seat's step making its own room (the room road's `card_room_for`).
    Step,
    /// An import's card share (`prepare_import_room`).
    Import,
    /// A record's bytes given back from the top extents (`make_kv_room_for`).
    Record,
    /// The free-room watermark's spill ahead of need (`spill_ahead`).
    Ahead,
    /// A dead prefix's blocks on the host's word (`spill_prefix`, `start_prefix_spill`).
    Prefix,
    /// The fill-back of promised seats' store blocks onto the card (`fill_ahead`).
    Fill,
    /// Store slots sunk into the deep slots behind the store (`start_sink_job`, ADR-0069 amendment
    /// of 2026-11-23).
    Sink,
    /// A seat's deep slots raised into the store before its step (`start_rise_job`).
    Rise,
    /// The exchange a rise asks where the store alone cannot take the seat (`exchange_for_rise`):
    /// the stepping seat's own store blocks filled onto the card, and other seats' card blocks
    /// spilled into the store on their way to the deep slots.
    Exchange,
    /// What a rewinding seat's step waits for (`write_ready_before_step`, ADR-0069 amendment of
    /// 2026-11-25): the block its base lies inside filled back onto the card, or one block of the
    /// seat's own spilled for that fill's card block.
    Write,
    /// **A published prefix's blocks copied into the store while they stay on the card**
    /// (`start_write_through`): it lands as copies beside the card blocks and frees nothing; the room
    /// road commits a landed copy with no copy of its own (`start_prefix_spill`).
    WriteThrough,
    /// **Idle seats' blocks pushed out for a promised seat's room** (`push_out_idle_seats`): a fill-back short of card
    /// blocks, or a record a device maps for the promised seat.
    PushOut,
}

impl SpillCause {
    /// The word its `spill_job` line names.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Step => "step",
            Self::Import => "import",
            Self::Record => "record",
            Self::Ahead => "ahead",
            Self::Prefix => "prefix",
            Self::Fill => "fill",
            Self::Sink => "sink",
            Self::Rise => "rise",
            Self::Exchange => "exchange",
            Self::Write => "write",
            Self::WriteThrough => "write-through",
            Self::PushOut => "push-out",
        }
    }

    /// **Whether its card blocks are the placement report's `leaving`** (ABI 62, the amendment's
    /// narrowed meaning of 2026-11-19): the jobs a host word asked for room nobody has claimed,
    /// `spill_prefix`'s (`spill_seat` lands inside its word on AMD, so it plans no job; a job it
    /// starts joins this list). A step's, an import's or a record's spill is room the word that
    /// started it claims (counted, it would hold the host's import window zero behind a seat's own
    /// growth), the watermark's spill ahead of need is the backend's own and no host word's, and a
    /// fill moves blocks onto the card. An exchange is a step's own (its seat's rise asked it).
    #[must_use]
    pub const fn leaves_for_the_host(self) -> bool {
        matches!(self, Self::Prefix)
    }
}

/// **ABI 62's `leaving` of one card**: the card blocks the plans of every job whose cause leaves for
/// the host still hold (their moves not voided by a release or a cut), so it falls to zero exactly
/// when each has committed, failed, been cancelled or been voided (a job ended is no longer listed).
/// `held` is the block table's [`tenta_cache::BlockTable::held_by_spill`].
pub fn leaving_of<'a>(
    jobs: impl IntoIterator<Item = (SpillCause, &'a [PlannedSpill])>,
    held: impl Fn(&PlannedSpill) -> usize,
) -> usize {
    jobs.into_iter()
        .filter(|(cause, _)| cause.leaves_for_the_host())
        .flat_map(|(_, plans)| plans.iter())
        .map(held)
        .sum()
}

/// **The block moves of a job's copies, in order** `(from, to)`: every spill's `(card, store)`,
/// then every fill's `(store, card)` (each copy reads its first block and writes its second), the
/// list [`crate::expand_moves`] makes the job's copies of.
#[must_use]
pub fn job_moves(plans: &[PlannedSpill], fills: &[PlannedFill]) -> Vec<(u32, u32)> {
    plans
        .iter()
        .flat_map(|plan| plan.moves().iter().map(|moved| (moved.card, moved.store)))
        .chain(
            fills
                .iter()
                .flat_map(|fill| fill.moves().iter().map(|moved| (moved.store, moved.card))),
        )
        .collect()
}

/// **The block moves of a job's sinks and rises, in order** `(from, to)`: each copy reads the slot
/// its row names and writes the slot of the other depth taken for it.
#[must_use]
pub fn shift_moves(shifts: &[PlannedShift]) -> Vec<(u32, u32)> {
    shifts
        .iter()
        .flat_map(|shift| shift.moves().iter().map(|moved| (moved.from, moved.to)))
        .collect()
}

/// **Ends a job's sinks and rises that move nothing**: cancelled (each destination slot back, each
/// row as it was), or abandoned where the queue was lost uncertainly (a copy may still write the
/// destinations, which are never handed out again, ADR-0032).
pub fn release_shifts(table: &mut KvTable, shifts: Vec<PlannedShift>, uncertain: bool) {
    for shift in shifts {
        if uncertain {
            table.abandon_shift(shift);
        } else {
            table.cancel_shift(shift);
        }
    }
}

/// **Ends a job's plans and fills that move nothing**, spills first: cancelled (each store slot back,
/// each card block the row's as it was), or abandoned where the queue was lost uncertainly
/// (`uncertain`: a copy may still write the store slots, which are never handed out again, and the
/// fills' card blocks, ADR-0032).
pub fn release_moves(
    table: &mut KvTable,
    plans: Vec<PlannedSpill>,
    fills: Vec<PlannedFill>,
    uncertain: bool,
) {
    for plan in plans {
        if uncertain {
            table.abandon_spill(plan);
        } else {
            table.cancel_spill(plan);
        }
    }
    for fill in fills {
        if uncertain {
            table.abandon_fill(fill);
        } else {
            table.cancel_fill(fill);
        }
    }
}

/// **One spill in flight on the card's copy queue**: its job id, its plans (one a seat), the fills,
/// the blocks they move, when it started and what asked for it.
#[derive(Debug)]
pub struct SpillJob {
    id: u64,
    plans: Vec<PlannedSpill>,
    /// **The fills it moves back onto the card** ([`tenta_cache::BlockTable::plan_fill`]): a job is
    /// spills or fills, never both.
    fills: Vec<PlannedFill>,
    /// **The sinks or rises it moves between the store's two depths**
    /// ([`tenta_cache::BlockTable::plan_sink`], [`tenta_cache::BlockTable::plan_rise`]): a job of
    /// these has no spill and no fill.
    shifts: Vec<PlannedShift>,
    /// **The write-through copies riding it** ([`SpillJobs::spill_the_writes_of`]): a write-through whose asked copies
    /// were made this spill's plans keeps its other copies here, landed as copies at the commit
    /// ([`tenta_cache::BlockTable::land_mirror`]), never committed.
    mirrors: Vec<PlannedSpill>,
    blocks: usize,
    started: Instant,
    cause: SpillCause,
    /// **Its pairs of legs**, on a device whose moves cross its spill sets
    /// ([`crate::staged_legs`]): the job then has no engine job under its own id, and its state is
    /// its legs'.
    legs: Option<Legs>,
}

impl SpillJob {
    /// **A job under `id` of `plans` and `fills`, started now**: its blocks are every move of them
    /// ([`job_moves`]'s length).
    #[must_use]
    pub fn new(
        id: u64,
        plans: Vec<PlannedSpill>,
        fills: Vec<PlannedFill>,
        cause: SpillCause,
    ) -> Self {
        let blocks = plans.iter().map(|plan| plan.moves().len()).sum::<usize>()
            + fills.iter().map(|fill| fill.moves().len()).sum::<usize>();
        Self {
            id,
            plans,
            fills,
            shifts: Vec::new(),
            mirrors: Vec::new(),
            blocks,
            started: Instant::now(),
            cause,
            legs: None,
        }
    }

    /// **A job under `id` of `shifts`** (sinks, or rises), started now.
    #[must_use]
    pub fn of_shifts(id: u64, shifts: Vec<PlannedShift>, cause: SpillCause) -> Self {
        let blocks = shifts.iter().map(|shift| shift.moves().len()).sum();
        Self {
            id,
            plans: Vec::new(),
            fills: Vec::new(),
            shifts,
            mirrors: Vec::new(),
            blocks,
            started: Instant::now(),
            cause,
            legs: None,
        }
    }

    /// **The job moved in `legs`** (their ids the ones after its own).
    #[must_use]
    pub(crate) fn in_legs(mut self, legs: Legs) -> Self {
        self.legs = Some(legs);
        self
    }

    /// Whether it moves in legs (`Self::in_legs`).
    #[must_use]
    pub const fn in_legs_of_its_own(&self) -> bool {
        self.legs.is_some()
    }

    /// Its id, the key of its copies on the card's job table ([`crate::JobKey::Engine`]).
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Its spills' plans.
    pub fn plans(&self) -> &[PlannedSpill] {
        &self.plans
    }

    /// Its fills' plans.
    pub fn fills(&self) -> &[PlannedFill] {
        &self.fills
    }

    /// Its sinks' or rises' plans.
    pub fn shifts(&self) -> &[PlannedShift] {
        &self.shifts
    }

    /// The blocks its moves move.
    #[must_use]
    pub const fn blocks(&self) -> usize {
        self.blocks
    }

    /// When it started.
    #[must_use]
    pub const fn started(&self) -> Instant {
        self.started
    }

    /// What asked for it.
    #[must_use]
    pub const fn cause(&self) -> SpillCause {
        self.cause
    }

    /// **The write-through copies riding it**, for its commit to land ([`Self::mirrors`]'s field doc).
    pub fn take_mirrors(&mut self) -> Vec<PlannedSpill> {
        std::mem::take(&mut self.mirrors)
    }

    /// One past the highest card block its moves read or write (a voided one included).
    #[must_use]
    pub fn card_reach(&self) -> usize {
        self.plans
            .iter()
            .chain(&self.mirrors)
            .flat_map(|plan| plan.moves().iter())
            .chain(self.fills.iter().flat_map(|fill| fill.moves().iter()))
            .map(|moved| moved.card as usize + 1)
            .max()
            .unwrap_or(0)
    }

    /// **Its plans, fills and shifts**, for a commit that ends each.
    #[must_use]
    pub fn into_moves(self) -> (Vec<PlannedSpill>, Vec<PlannedFill>, Vec<PlannedShift>) {
        (self.plans, self.fills, self.shifts)
    }

    /// **Ends it moving nothing** ([`release_moves`]): cancelled, or abandoned where the queue was
    /// lost uncertainly.
    pub fn release(self, table: &mut KvTable, uncertain: bool) {
        release_moves(table, self.plans, self.fills, uncertain);
        release_moves(table, self.mirrors, Vec::new(), uncertain);
        release_shifts(table, self.shifts, uncertain);
    }
}

/// **The spills in flight on one card, and their counters** since the cut.
#[derive(Debug, Default)]
pub struct SpillJobs {
    jobs: Vec<SpillJob>,
    /// **One past the highest card block a job whose queue was lost uncertainly read** (ADR-0032):
    /// its copies may still read them, so no extent below it is ever given back.
    lost_reach: usize,
    next: u64,
    /// **The spill sets a pair of some job's legs holds** ([`crate::staged_legs`]): handed out
    /// here, so no two pairs of any jobs share one.
    sets: [bool; SPILL_SETS],
    /// The jobs started since the cut.
    pub started: u64,
    /// The blocks spills committed to the store since the cut.
    pub committed: u64,
    /// The blocks of jobs that moved nothing (cancelled, failed or voided) since the cut.
    pub cancelled: u64,
    /// The blocks fills committed back onto the card since the cut.
    pub filled: u64,
    /// The blocks sinks and rises committed between the store's two depths since the cut.
    pub shifted: u64,
    /// **Whether the last fill was held back because another workspace shares the card** (named on
    /// stderr when it turns, `fill_held reason=shared-card`).
    fill_held_by_sharing: bool,
}

impl SpillJobs {
    /// Whether no spill is in flight.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    /// **Whether a job that moves a block is in flight**: one beside the write-throughs, which copy a
    /// published prefix's blocks and move none (a road that waits for a spill's room or its rest
    /// does not wait for them).
    #[must_use]
    pub fn moving(&self) -> bool {
        self.jobs
            .iter()
            .any(|job| job.cause != SpillCause::WriteThrough)
    }

    /// **The asked copies of the write-throughs in flight, made prefix spills** (the room road asks a handle's `blocks`
    /// while their copies are on their way; the review of 2f32b6b5a, its Medium 1): of each write-through job, only the
    /// moves whose card block is among `blocks` and still has that copy live are split off
    /// ([`tenta_cache::BlockTable::split_mirror`]) and made the job's plans, which commit at its landing as a spill and are
    /// ABI 62's `leaving` until then; its other copies ride the job and land as copies. **A job made a prefix spill by an
    /// earlier ask** splits the asked copies off those riding it the same way, so another handle's spill takes its share
    /// of them (they are copies in flight, which [`tenta_cache::BlockTable::plan_handle_spill`] passes over). Answers the
    /// card blocks the asked plans' commits would free (the table's [`tenta_cache::BlockTable::held_by_spill`]), **at
    /// most `count` copies split** (the room asked): the asked copies past it ride their jobs and land as copies.
    pub fn spill_the_writes_of(
        &mut self,
        table: &mut KvTable,
        blocks: &[u32],
        count: usize,
    ) -> usize {
        let mut leaving = 0;
        let mut split = 0_usize;
        for job in &mut self.jobs {
            if split >= count {
                break;
            }
            let riding = match job.cause {
                SpillCause::WriteThrough => &mut job.plans,
                SpillCause::Prefix => &mut job.mirrors,
                _ => continue,
            };
            let mut asked: Vec<PlannedSpill> = Vec::new();
            for plan in riding.iter_mut() {
                if split >= count {
                    break;
                }
                if let Some(one) = table.split_mirror(plan, blocks, count - split) {
                    split += one.moves().len();
                    asked.push(one);
                }
            }
            if asked.is_empty() {
                continue;
            }
            leaving += asked
                .iter()
                .map(|plan| table.held_by_spill(plan))
                .sum::<usize>();
            if job.cause == SpillCause::WriteThrough {
                let rest = std::mem::replace(&mut job.plans, asked);
                job.mirrors.extend(rest);
                job.cause = SpillCause::Prefix;
            } else {
                job.plans.extend(asked);
            }
        }
        leaving
    }

    /// How many spills are in flight.
    #[must_use]
    pub fn len(&self) -> usize {
        self.jobs.len()
    }

    /// **One past the highest card block a spill in flight reads** (its moves as planned, a voided
    /// one included: its copy may still read the block), zero with none, and never below
    /// [`Self::lost_reach`]: no extent below it is unmapped while the copies run.
    #[must_use]
    pub fn card_reach(&self) -> usize {
        self.jobs
            .iter()
            .map(SpillJob::card_reach)
            .max()
            .unwrap_or(0)
            .max(self.lost_reach)
    }

    /// **The floor a job whose queue was lost uncertainly left** ([`Self::end_failed`]): one past the
    /// highest card block its copies read, for the pool's life.
    #[must_use]
    pub const fn lost_reach(&self) -> usize {
        self.lost_reach
    }

    /// **The id the next job takes**: each call numbers one, a job that never started included.
    pub fn next_id(&mut self) -> u64 {
        let id = self.next;
        self.next += 1;
        id
    }

    /// **The first of `count` ids no job takes again**: a job in legs', its own and its legs'.
    pub fn reserve_ids(&mut self, count: u64) -> u64 {
        let first = self.next;
        self.next += count.max(1);
        first
    }

    /// The spill sets in use, for a job in legs to take and give back.
    pub fn sets_mut(&mut self) -> &mut [bool; SPILL_SETS] {
        &mut self.sets
    }

    /// **The state of the job at `at`**, `None` past the last or for a job the queue does not
    /// know: its engine job's, or, for a job in legs, its legs' after they were moved on
    /// (`Legs::advance`).
    pub fn state_at<Q: SpillQueue>(&mut self, at: usize, queue: &mut Q) -> Option<JobState> {
        let job = self.jobs.get_mut(at)?;
        match job.legs.as_mut() {
            Some(legs) => Some(legs.advance(queue, &mut self.sets)),
            None => queue.engine_job(job.id).map(|progress| progress.state),
        }
    }

    /// **Waits every job until it is no longer pending or `deadline` passes**: each engine job
    /// waited, then the jobs in legs moved on and one leg in flight waited at a time, until none
    /// of them is pending, nothing of them is in flight, or a wait left its leg pending.
    pub fn wait_all<Q: SpillQueue>(&mut self, queue: &mut Q, deadline: Instant) {
        for job in &self.jobs {
            if job.legs.is_none() {
                let _ = queue.wait_engine_job(job.id, deadline);
            }
        }
        loop {
            let mut leg = None;
            for at in 0..self.jobs.len() {
                if self.jobs.get(at).is_none_or(|job| job.legs.is_none()) {
                    continue;
                }
                if self.state_at(at, queue) == Some(JobState::Pending) {
                    let flying = self
                        .jobs
                        .get(at)
                        .and_then(|job| job.legs.as_ref())
                        .and_then(|legs| legs.in_flight().next());
                    leg = leg.or(flying);
                }
            }
            let Some(id) = leg else {
                break;
            };
            let waited = queue.wait_engine_job(id, deadline);
            if waited.is_some_and(|progress| progress.state == JobState::Pending) {
                break;
            }
        }
    }

    /// **A job whose copies were enqueued joins the jobs in flight**, counted as started.
    pub fn push(&mut self, job: SpillJob) {
        self.started += 1;
        self.jobs.push(job);
    }

    /// The job at `at` in start order, `None` past the last.
    #[must_use]
    pub fn get(&self, at: usize) -> Option<&SpillJob> {
        self.jobs.get(at)
    }

    /// **Takes the job at `at` out of the jobs in flight**, `None` past the last.
    pub fn remove(&mut self, at: usize) -> Option<SpillJob> {
        (at < self.jobs.len()).then(|| self.jobs.remove(at))
    }

    /// The jobs in flight, in start order.
    pub fn iter(&self) -> impl Iterator<Item = &SpillJob> {
        self.jobs.iter()
    }

    /// The ids of the jobs in flight, in start order.
    #[must_use]
    pub fn ids(&self) -> Vec<u64> {
        self.jobs.iter().map(SpillJob::id).collect()
    }

    /// **ABI 62's `leaving` of the jobs in flight** ([`leaving_of`]), `held` the table's
    /// [`tenta_cache::BlockTable::held_by_spill`].
    pub fn leaving(&self, held: impl Fn(&PlannedSpill) -> usize) -> usize {
        leaving_of(
            self.jobs
                .iter()
                .map(|job| (job.cause, job.plans.as_slice())),
            held,
        )
    }

    /// **Counts a committed job of `blocks`**: `committed` of its moves committed, `filled` of them
    /// fills; the rest moved nothing.
    pub fn note_committed(&mut self, blocks: usize, committed: usize, filled: usize) {
        self.filled += filled as u64;
        self.committed += committed.saturating_sub(filled) as u64;
        self.cancelled += blocks.saturating_sub(committed) as u64;
    }

    /// **Counts a committed job of `blocks` sinks or rises**: `shifted` of its moves committed; the
    /// rest moved nothing.
    pub fn note_shifted(&mut self, blocks: usize, shifted: usize) {
        self.shifted += shifted as u64;
        self.cancelled += blocks.saturating_sub(shifted) as u64;
    }

    /// **Ends a job the queue failed or cancelled**: where the queue was lost uncertainly
    /// (`uncertain`, ADR-0032) the card blocks its copies read become a floor no extent is given back
    /// below ([`Self::lost_reach`]) and its plans are abandoned; otherwise they are cancelled. Every
    /// block of it is counted as moving nothing.
    pub fn end_failed(&mut self, job: SpillJob, table: &mut KvTable, uncertain: bool) {
        if uncertain {
            self.lost_reach = self.lost_reach.max(job.card_reach());
        }
        let blocks = job.blocks;
        job.release(table, uncertain);
        self.cancelled += blocks as u64;
    }

    /// **Whether the fill's hold beside another workspace turns** to `shared` (and it is noted):
    /// what the `fill_held` line is printed on.
    pub fn fill_held_turns(&mut self, shared: bool) -> bool {
        let turns = shared != self.fill_held_by_sharing;
        self.fill_held_by_sharing = shared;
        turns
    }
}
