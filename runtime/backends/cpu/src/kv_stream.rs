// =============================================================================
// File: kv_stream.rs
// Description: The CPU's streamed key/value history (ADR-0069 B3 step 3): a pass whose seats hold blocks on the disk tier walks the shared `tenta_pool_runtime::stream_plan::KvStreamPlan` (its rounds, its parts, its staged runs), stages each round's tier blocks of an attention layer from `Loc::Block` through the tier's one copy queue into the stream window, and reads them there; a seat past the window is attended in parts, its scores and sums kept from part to part.
// Example: if let Some(stream) = PassStream::of(&records, &rows)? { for group in stream.groups() { /* stage, attend */ } }
// =============================================================================

//! **Nothing here is the CPU's own plan.** Which blocks a step stages, the slot each takes, the
//! rounds whose windows fit at once and the parts of a seat past the window are
//! `KvStreamPlan::of`'s (NVIDIA's `begin_step` builds the same plan over its ring), from the pass's
//! rows and the CPU's figures: the tier's first block id, sixteen positions a block, the window's
//! slots, the rows a seat past it steps at once. The copies are the tier's `HostCopyQueue` (a disk
//! read, unsealed on the copy thread, into the window's cells through the arenas' `HostPlaces`). The
//! CPU supplies its device side: the window, and a split rule of one block (its attention has no
//! splits: every position's score and every value's weight is the row's own, summed in ascending
//! position, so any cut on a block edge is a split).
//!
//! **Where a block is read.** A card block is read in place, as on the card-only road; a block on
//! the tier is read from the window slot the plan's table names. The plan also gives the card
//! blocks of a seat's span slots (its window holds every block of a span); the CPU stages none of
//! them, so the kernels never read a copy of a block the pass wrote. A pass writes only card blocks
//! (the keep tail never spills), so nothing is written back.
//!
//! **Bits.** A row's runs name the same positions with the same bytes wherever they are read, and
//! the kernels' operations and order are a function of the positions alone, so a streamed row is
//! the in-place row bit for bit. **Parts**: the CPU's attention takes every score before any weight
//! (the softmax's peak is over the whole context), so a seat past the window is attended in two
//! sweeps of the plan's parts, one stage-in of each part's keys, then one of its values; each
//! part's scores land at their own positions and each part's values sum on from the sums the parts
//! before left (`hybrid_step::AttendPart`), the one loop's additions in its order.
//!
//! **A card-only pass builds nothing here**: [`PassStream::of`] answers `None` from one flag a seat
//! read at admission, and the pass takes today's road.

use crate::hybrid_step::{AttendPart, PartStep, attend_finish, attend_softmax};
use crate::kv_arena::{CpuKvArenas, KvRecord, KvRun, KvView, Reading, Side};
use crate::kv_tier::StreamSource;
use crate::placement::CPU_CACHE_BLOCK_POSITIONS as BLOCK;
use std::io;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tenta_cpu_simd::Isa;
use tenta_pool_runtime::stream_plan::{KvStreamPlan, Round, StreamGeometry, StreamRow};
use tenta_pool_runtime::{ArenaId, CopyOp, CopyQueue, Fence, Loc, Submitted};

fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.into())
}

/// **How long a stage-in waits its copies** (a disk read of one round's blocks of one layer): the tier's own wait.
const STAGE_WAIT: Duration = Duration::from_secs(10);

/// **One step of a streamed pass's attention, in the plan's order**: a round whose seats' spans fit the window at once,
/// or the consecutive rounds of one row group of a seat past the window (its parts).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Group {
    Whole(usize),
    Parts(Range<usize>),
}

/// **A streamed pass's plan** (the shared plan of its rows) and what it stages through.
pub(crate) struct PassStream {
    plan: KvStreamPlan,
    source: Arc<StreamSource>,
    pool: Arc<CpuKvArenas>,
    /// The entries a row of the plan's table holds.
    table_blocks: usize,
    /// Each pass row's record (the index the caller's records are named by).
    owner: Vec<usize>,
    groups: Vec<Group>,
}

impl PassStream {
    /// **The plan of a pass whose rows are `rows`** (each its record's index in `records` and its position, a record's
    /// rows consecutive), `None` where no record reaches the disk tier (the card-only road, nothing built). Refused by
    /// name where a record reaches the tier and the load holds no stream source, or the plan refuses the rows.
    ///
    /// # Errors
    /// No stream source, records of two pools, or the plan's refusal.
    pub(crate) fn of(records: &[&KvRecord], rows: &[(usize, usize)]) -> io::Result<Option<Self>> {
        if !records.iter().any(|record| record.on_tier()) {
            return Ok(None);
        }
        let pool = Arc::clone(
            records
                .first()
                .map(|record| record.pool())
                .ok_or_else(|| invalid("a streamed pass of no records"))?,
        );
        if records
            .iter()
            .any(|record| !Arc::ptr_eq(record.pool(), &pool))
        {
            return Err(invalid("a streamed pass's records are of one pool"));
        }
        let source = pool.stream_source().ok_or_else(|| {
            invalid("a seat with blocks on the key/value disk tier and no stream window to read them through")
        })?;
        let table_blocks = pool.capacity().div_ceil(BLOCK);
        let stream_rows = rows
            .iter()
            .map(|&(record, position)| {
                let record = records
                    .get(record)
                    .ok_or_else(|| invalid("a pass row of no record"))?;
                Ok(StreamRow {
                    slot: u32::try_from(record_index(records, record)).unwrap_or(u32::MAX),
                    position: u32::try_from(position)
                        .map_err(|_| invalid("a position past the stream plan's ids"))?,
                    table: record.blocks(),
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let geometry = StreamGeometry {
            store_first: source.store_first,
            block_positions: BLOCK as u32,
            window_slots: source.window_slots,
            part_rows: source.part_rows,
            table_blocks,
            max_rows: rows.len(),
        };
        // the CPU's split is one block: its attention cuts on any block edge with no change of a bit
        let Some(plan) = KvStreamPlan::of(&stream_rows, geometry, |_| BLOCK as u32)
            .map_err(|refusal| invalid(format!("the stream plan: {refusal}")))?
        else {
            return Ok(None);
        };
        // a pass writes card blocks only (the keep tail never spills), so nothing is written back
        if plan
            .rounds
            .iter()
            .flat_map(|round| &round.write_back)
            .any(|run| run.store_first + run.count > source.store_first)
        {
            return Err(invalid(crate::kv_arena::TIERED));
        }
        let groups = groups_of(&plan.rounds);
        Ok(Some(Self {
            plan,
            source,
            pool,
            table_blocks,
            owner: rows.iter().map(|(record, _)| *record).collect(),
            groups,
        }))
    }

    /// The pass's attention in the plan's order.
    pub(crate) fn groups(&self) -> &[Group] {
        &self.groups
    }

    /// The plan's round `round`.
    pub(crate) fn round(&self, round: usize) -> io::Result<&Round> {
        self.plan
            .rounds
            .get(round)
            .ok_or_else(|| invalid("a round past the stream plan"))
    }

    /// **The records round `round`'s rows belong to**, each once, in row order.
    pub(crate) fn records_of(&self, round: &Round) -> Vec<usize> {
        let mut records: Vec<usize> = Vec::new();
        for row in round.rows.0 as usize..round.rows.1 as usize {
            if let Some(&record) = self.owner.get(row)
                && records.last() != Some(&record)
            {
                records.push(record);
            }
        }
        records
    }

    /// **The plan's table row of record `record`'s rows in round `round`** (the window slot of each block of its span).
    fn slots(&self, round: &Round, record: usize) -> io::Result<&[u32]> {
        let row = (round.rows.0 as usize..round.rows.1 as usize)
            .find(|row| self.owner.get(*row) == Some(&record))
            .ok_or_else(|| invalid("a record with no row in its round"))?;
        self.plan
            .table
            .get(row * self.table_blocks..(row + 1) * self.table_blocks)
            .ok_or_else(|| invalid("a row past the stream plan's table"))
    }

    /// **The blocks of `record`'s row round `round` reads**: through its rows' longest context, or a part's own blocks
    /// (the first part with the resident prefix before the span).
    fn blocks_of(&self, round: &Round, record: usize, rows: &[(usize, usize)]) -> Range<usize> {
        let longest = (round.rows.0 as usize..round.rows.1 as usize)
            .filter(|row| self.owner.get(*row) == Some(&record))
            .filter_map(|row| rows.get(row).map(|(_, position)| position + 1))
            .max()
            .unwrap_or(0);
        let used = longest.div_ceil(BLOCK);
        match round.part {
            None => 0..used,
            Some(part) => {
                let from = if part.is_first {
                    0
                } else {
                    part.first as usize / BLOCK
                };
                from.min(used)..(part.end as usize / BLOCK).min(used)
            }
        }
    }

    /// **`record`'s runs of layer `layer`'s `side` in round `round`**: in place where the record holds no block on the
    /// tier, streamed otherwise ([`Reading::streamed_runs`], over the window `window` the round's stage-in filled).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn runs<'s>(
        &self,
        reading: &'s Reading<'_>,
        window: &'s [Vec<u16>],
        round: &Round,
        records: &[&KvRecord],
        record: usize,
        rows: &[(usize, usize)],
        layer: usize,
        side: Side,
    ) -> io::Result<Vec<KvRun<'s>>> {
        let held = records
            .get(record)
            .ok_or_else(|| invalid("a round's record past the pass's"))?;
        if !held.on_tier() && round.part.is_none() {
            return reading.runs(held, layer, side);
        }
        reading.streamed_runs(
            held,
            layer,
            side,
            window,
            self.slots(round, record)?,
            self.blocks_of(round, record, rows),
        )
    }

    /// **Stages round `round`'s tier blocks of layer `layer`'s `sides` into the window** (the plan's staged runs, each
    /// cut at the tier's first id: a card block of a span is read in place), through the tier's copy queue, and waits
    /// their copies.
    ///
    /// # Errors
    /// The queue's refusal or its failure, or copies that do not land in [`STAGE_WAIT`].
    pub(crate) fn stage(&self, round: &Round, layer: usize, sides: &[Side]) -> io::Result<()> {
        let pool = &self.pool;
        let source = &self.source;
        let block_bytes = pool.block_bytes();
        let mut queue = source.queue();
        let most = (queue.copy_bytes_most() / block_bytes.max(1)).max(1);
        let mut copies: Vec<CopyOp> = Vec::new();
        for run in &round.stage_in {
            // the run's ids on the tier, and the slots they take
            let skip = source
                .store_first
                .saturating_sub(run.store_first)
                .min(run.count);
            let (mut id, mut slot, mut left) = (
                run.store_first + skip,
                run.slot_first + skip,
                u64::from(run.count - skip),
            );
            while left > 0 {
                let count = left.min(most);
                for &side in sides {
                    let arena =
                        ArenaId(u32::try_from(pool.arena_of(layer, side)).unwrap_or(u32::MAX));
                    copies.push(CopyOp {
                        dst: Loc::Block {
                            arena,
                            block: source.window_first + slot,
                            offset: 0,
                        },
                        src: Loc::Block {
                            arena,
                            block: id,
                            offset: 0,
                        },
                        bytes: count * block_bytes,
                    });
                }
                let moved = u32::try_from(count).unwrap_or(u32::MAX);
                (id, slot, left) = (id + moved, slot + moved, left - count);
            }
        }
        let refused = |error: crate::encoder_load::CpuResidentError| {
            invalid(format!("the stream window's stage-in: {}", error.reason))
        };
        let until = Instant::now() + STAGE_WAIT;
        let mut last: Option<Fence> = None;
        let batch = queue.copies_a_submission().max(1);
        for copies in copies.chunks(batch) {
            loop {
                match queue.try_submit(copies).map_err(refused)? {
                    Submitted::At(fence) => {
                        last = Some(fence);
                        break;
                    }
                    Submitted::Done => break,
                    Submitted::Full => {
                        // the card's batches are the copy thread's: the oldest of this stage-in landed frees one
                        if Instant::now() >= until {
                            return Err(invalid(
                                "the stream window's stage-in found the copy queue full past its wait",
                            ));
                        }
                        match last {
                            Some(fence) => queue
                                .wait(fence, until.saturating_duration_since(Instant::now()))
                                .map_err(refused)?,
                            None => std::thread::yield_now(),
                        }
                    }
                }
            }
        }
        if let Some(fence) = last {
            queue
                .wait(fence, until.saturating_duration_since(Instant::now()))
                .map_err(refused)?;
        }
        Ok(())
    }

    /// The pool the pass streams from.
    pub(crate) fn pool(&self) -> &CpuKvArenas {
        &self.pool
    }
}

/// The index of `record` among `records` (by address: a pass names each record once).
fn record_index(records: &[&KvRecord], record: &KvRecord) -> usize {
    records
        .iter()
        .position(|held| std::ptr::eq(*held, record))
        .unwrap_or(usize::MAX)
}

/// **The plan's rounds as the pass walks them**: a round that holds whole spans alone, and the consecutive part rounds
/// of one row group (the same rows) together.
fn groups_of(rounds: &[Round]) -> Vec<Group> {
    let mut groups = Vec::new();
    let mut at = 0;
    while let Some(round) = rounds.get(at) {
        if round.part.is_none() {
            groups.push(Group::Whole(at));
            at += 1;
            continue;
        }
        let end = at
            + rounds[at..]
                .iter()
                .take_while(|next| next.part.is_some() && next.rows == round.rows)
                .count();
        groups.push(Group::Parts(at..end));
        at = end;
    }
    groups
}

/// **How a part's tasks run**: `count` tasks of a function of the task's index, on the caller's workers.
pub(crate) type TaskRunner<'a> = dyn FnMut(usize, &(dyn Fn(usize) + Sync)) + 'a;

/// **One query head of a row of a seat past the window**, as its parts are attended: its query, its output gate where
/// it has one, its key-value head's offset in a cache row and its context.
pub(crate) struct PartTask<'q> {
    pub(crate) query: &'q [f32],
    pub(crate) gate: Option<&'q [f32]>,
    pub(crate) offset: usize,
    pub(crate) context: usize,
}

/// **What [`attend_parts`] reads a seat through**: the pass's stream and reading, the seat's record among the pass's,
/// the pass's rows and the layer.
pub(crate) struct PartSource<'a, 'r> {
    pub(crate) stream: &'a PassStream,
    pub(crate) reading: &'a Reading<'r>,
    pub(crate) records: &'a [&'a KvRecord],
    pub(crate) record: usize,
    pub(crate) rows: &'a [(usize, usize)],
    pub(crate) layer: usize,
}

/// **The parts a row group's context is read in**, in position order: [`attend_parts`] reads every part's keys, then
/// every part's values.
pub(crate) trait PartViews {
    /// How many parts.
    fn count(&self) -> usize;

    /// Reads part `index`'s `side` and hands its view to `read`.
    ///
    /// # Errors
    /// A part that cannot be read (a stage-in).
    fn with(&self, index: usize, side: Side, read: &mut dyn FnMut(KvView<'_>)) -> io::Result<()>;
}

/// **A streamed seat's parts** (group `parts` of the plan): each staged into the window before it is read.
pub(crate) struct WindowParts<'a, 'r> {
    pub(crate) from: &'a PartSource<'a, 'r>,
    pub(crate) parts: Range<usize>,
    /// The elements of a cache row.
    pub(crate) row: usize,
}

impl PartViews for WindowParts<'_, '_> {
    fn count(&self) -> usize {
        self.parts.len()
    }

    fn with(&self, index: usize, side: Side, read: &mut dyn FnMut(KvView<'_>)) -> io::Result<()> {
        let from = self.from;
        let stream = from.stream;
        let round = stream.round(self.parts.start + index)?;
        stream.stage(round, from.layer, &[side])?;
        let window = stream.pool().window_read();
        let runs = stream.runs(
            from.reading,
            &window,
            round,
            from.records,
            from.record,
            from.rows,
            from.layer,
            side,
        )?;
        read(KvView {
            runs: &runs,
            row: self.row,
        });
        Ok(())
    }
}

/// **A seat in memory read in parts of `positions` positions**: its keys' and values' views cut at every multiple of
/// `positions` up to `context`, each part read in place.
pub(crate) struct InPlaceParts<'a> {
    pub(crate) keys: KvView<'a>,
    pub(crate) values: KvView<'a>,
    pub(crate) positions: usize,
    pub(crate) context: usize,
}

impl PartViews for InPlaceParts<'_> {
    fn count(&self) -> usize {
        self.context.div_ceil(self.positions.max(1))
    }

    fn with(&self, index: usize, side: Side, read: &mut dyn FnMut(KvView<'_>)) -> io::Result<()> {
        let view = match side {
            Side::Keys => self.keys,
            Side::Values => self.values,
        };
        let row = view.row.max(1);
        let part = self.positions.max(1);
        let span = index * part..((index + 1) * part).min(self.context);
        let runs: Vec<crate::kv_arena::KvRun<'_>> = view
            .spans(span)
            .map(|(positions, first, cells)| crate::kv_arena::KvRun {
                first: positions.start,
                cells: &cells[(positions.start - first) * row..(positions.end - first) * row],
            })
            .collect();
        read(KvView {
            runs: &runs,
            row: view.row,
        });
        Ok(())
    }
}

/// **The attention of one row group part by part** (a seat past the stream window, [`WindowParts`]; a long context
/// in memory, [`InPlaceParts`]): the keys of every part read and scored in turn (each score at its own position), each
/// row head's softmax, then the values of every part read and summed on in turn, each head finished and handed to `out`
/// (its task index and its values). `run` runs `count` tasks (the caller's workers); `isa` is the pass's level. Every
/// head is [`crate::hybrid_step::Attend`]'s bits over the whole context.
///
/// `scratch` holds every task's scores over `capacity` positions and its sums (`tasks × (capacity + width)` values):
/// the load's own ([`crate::hybrid_engine::HybridProgram::parts`], sized and charged at the seal), grown here only
/// where it is short (a test's program, a dense decoder's call). Nothing of it is read before this call wrote it: a
/// task's scores are written at every position below its context before its softmax, its sums started by its first
/// part.
///
/// # Errors
/// A part's read, a run or a scratch the allocator refuses.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_parts(
    from: &dyn PartViews,
    isa: Isa,
    scale: f32,
    capacity: usize,
    tasks: &[PartTask<'_>],
    scratch: &mut Vec<f32>,
    run: &mut TaskRunner<'_>,
    out: &mut dyn FnMut(usize, &[f32]),
) -> io::Result<()> {
    let width = tasks.first().map_or(0, |task| task.query.len());
    let need = capacity
        .checked_add(width)
        .and_then(|task| task.checked_mul(tasks.len()))
        .ok_or_else(|| invalid("a row group's scores are past a word"))?;
    if scratch.len() < need {
        scratch
            .try_reserve_exact(need - scratch.len())
            .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error.to_string()))?;
        scratch.resize(need, 0.0);
    }
    let (scores, sums) = scratch[..need].split_at_mut(tasks.len() * capacity);
    let mut totals = Vec::new();
    for (sweep, side) in [Side::Keys, Side::Values].into_iter().enumerate() {
        for index in 0..from.count() {
            let step = if sweep == 0 {
                PartStep::Scores
            } else {
                PartStep::Values { resume: index > 0 }
            };
            let cells: Vec<Mutex<(&mut [f32], &mut [f32])>> = scores
                .chunks_mut(capacity.max(1))
                .zip(sums.chunks_mut(width.max(1)))
                .map(Mutex::new)
                .collect();
            from.with(index, side, &mut |view| {
                run(tasks.len(), &|task| {
                    let (Some(head), Some(cell)) = (tasks.get(task), cells.get(task)) else {
                        return;
                    };
                    let Ok(mut cell) = cell.lock() else {
                        return;
                    };
                    let (scores, accumulator) = &mut *cell;
                    isa.dispatch(AttendPart {
                        query: head.query,
                        view,
                        offset: head.offset,
                        context: head.context,
                        scale,
                        step,
                        scores,
                        accumulator,
                    });
                });
            })?;
        }
        if sweep == 0 {
            // every score is in: each head's weights over its context, and their total, a head a task on the
            // caller's workers (a head's softmax reads and writes its own scores alone; one thread took most of a
            // streamed prompt's time here, the served cell of 2026-11-24)
            let cells: Vec<Mutex<(&mut [f32], Option<f32>)>> = scores
                .chunks_mut(capacity.max(1))
                .map(|scores| Mutex::new((scores, None)))
                .collect();
            run(tasks.len(), &|task| {
                let (Some(head), Some(cell)) = (tasks.get(task), cells.get(task)) else {
                    return;
                };
                let Ok(mut cell) = cell.lock() else {
                    return;
                };
                let (scores, total) = &mut *cell;
                if let Some(own) = scores.get_mut(..head.context) {
                    *total = Some(attend_softmax(own));
                }
            });
            totals = cells
                .into_iter()
                .map(|cell| {
                    cell.into_inner()
                        .ok()
                        .and_then(|(_, total)| total)
                        .ok_or_else(|| invalid("a streamed head's softmax did not run"))
                })
                .collect::<io::Result<Vec<f32>>>()?;
        }
    }
    for (task, head) in tasks.iter().enumerate() {
        let accumulator = &mut sums[task * width..(task + 1) * width];
        attend_finish(accumulator, totals[task], head.gate);
        out(task, accumulator);
    }
    Ok(())
}
