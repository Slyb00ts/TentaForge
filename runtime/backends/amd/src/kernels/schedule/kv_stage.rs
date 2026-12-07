// =============================================================================
// File: kv_stage.rs
// Description: The staged pass of a pool's one staged seat (ADR-0069's amendment of 2026-11-23, decision 8): the seat's row through a
//              staged table whose entries name the stage window's slots for its blocks on the disk tier, and a pass cut at every
//              attention layer, each layer's segment gated on the tier having read that layer's slice into the window.
// Example: cargo test -p tenta-backend-amd --lib kv_stage
// =============================================================================

//! **The row.** The one staged seat of a pool ([`tenta_cache::BlockTable::staged_region`]) keeps
//! blocks on the disk tier while it steps. Its row in the block table names them by their deep
//! ids, which no kernel reads. A pass takes the seat's row from the staged table instead: the
//! shared [`window_plan`] over the seat's blocks with the first deep id as the resident range, so
//! a card block and a store block keep their ids (read in place) and each deep block takes a
//! window slot, its entry the block of the arenas' stage window that slot lies at
//! ([`StageWindow::first_block`] plus the slot). Nothing is written back: a pass writes card
//! blocks only.
//!
//! **The order.** Every attention layer's arenas name the same window slots, and behind them lie
//! the pages of set `layer % 2`, so a set holds one layer's slice at a time. The pass is cut
//! before the first dispatch that names each attention layer's arenas, and the segment that
//! reads layer `a` is gated on the device by ready signal `a`. One thread of the host reads the
//! tier for the pass (the shared [`read_ahead`], a load an attention layer): layer `a`'s slice
//! of every deep block into set `a % 2` (keys and values, over the shared copy queue's hands),
//! then it lowers ready signal `a` ([`LayerSignals`]). It reads layer `a + 2` only after
//! consumed signal `a` fell (the handoff of the segment that read layer `a`), so a set a kernel
//! still reads is never written; the first two layers are read at once. Nothing waits on the
//! host between segments but that thread.
//!
//! **One rule** ([`stage_marks`]): the dense and the mixed engine's pass is read for the layer
//! each dispatch names by its arenas' addresses ([`stage_cuts`]); a program whose dispatches each
//! say which row of arenas they read, Gemma 4's on its own runner, names it itself
//! ([`StagedPublish`], [`StagedReads::run`]), and its loads are the shared
//! [`loads_of_rows`] of those rows: a row read again apart (the 12B's full layers share a row,
//! read six layers apart) is a load again, read from the tier again into the set its row's window
//! names, the pool's rows naming their sets by the program's own order (`KvRows::stage_sets`,
//! checked by [`staged_loads_fit`]). Over either list: every load is read, the
//! first readers of the loads come in the loads' order, and the last reader of load `a` comes
//! before the first reader of load `a + 2` (the one that takes its set). The gate of load `a`
//! stands before its first reader and its handoff after its last, so a load read again later
//! (Gemma's shared layers read the last two rows to the end of the pass) keeps its set until
//! then; a pass whose order breaks the rule is refused before anything is queued, never assumed.
//!
//! **Bits.** The kernels are the in-place road's over the same bytes at the same offsets of a
//! row, so every row is the resident run's bit for bit.
//!
//! **A failure.** A read the tier refuses opens every gate (the segments already queued run and
//! retire, their rows as unknown as a failed pass's) and fails the pass; a segment the queue
//! refuses ends the thread at its next wait and opens the gates the same way. Either is the
//! failure of a pass handed to the queue.

use super::{ScheduleEngine, shape_single_plan};
use crate::kernels::chunk::RowVa;
use crate::kernels::kv_ring::RingTable;
use crate::kernels::program::Dispatch;
use crate::kernels::ring_queue::{RingSignals, SignalWord};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tenta_pool_runtime::ArenaId;
use tenta_pool_runtime::stage_reads::{
    STAGE_SETS, StageOrder, StageTook, loads_of_rows, read_ahead, wait_polled,
};
use tenta_pool_runtime::stream_plan::{StagedRun, WindowGeometry, WindowRow, window_plan};

/// **How long a staged pass's last segment is waited for past its layers' reads**: a pass's
/// own bound.
const STAGED_PASS_WAIT: Duration = Duration::from_secs(120);

/// **How long one layer's read of the tier may take inside that wait**: the tier's own bound on
/// a copy (`transfer::TRANSFER_WAIT`).
const STAGED_LAYER_WAIT: Duration = crate::kernels::transfer::TRANSFER_WAIT;

/// **What a pool with a stage window keeps for its staged passes**: the staged table (the staged
/// seat's rows, one a full lane of the seat, in host memory the card reads), the ready and consumed signals of every
/// load (an attention layer's row; up to [`LOADS_A_ROW`] loads a row where a pass reads a row
/// again apart), the set each row's window names, and the runs the pass being planned reads.
pub(crate) struct KvStage {
    row: MemoryBuffer,
    entries: usize,
    /// The rows the staged table holds: a seat's full lanes ([`Self::hold_rows`]), one by default.
    rows: usize,
    /// The rows written for the pass being planned.
    written: usize,
    signals: RingSignals,
    layers: usize,
    /// The set each row's arenas name in the window ([`crate::kernels::deep_store::StageWindow::row_sets`]).
    row_sets: Vec<usize>,
    /// The runs of the tier the pass being planned reads: set where a row of the staged seat is
    /// mapped ([`ScheduleEngine::staged_row`]), taken at the pass's submission.
    pass: Option<Vec<StagedRun>>,
    /// What the staged passes took so far, said every sixteen passes ([`StageTook::pass`]).
    took: StageTook,
}

impl std::fmt::Debug for KvStage {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("KvStage")
            .field("entries", &self.entries)
            .field("layers", &self.layers)
            .finish_non_exhaustive()
    }
}

/// **The loads a staged pass may take a row of the pool**, on average: a pass that reads its rows
/// once takes one a row; Gemma 4's 12B reads two of its 42 rows four times (48 loads), the 31B
/// five of its 55 twice (60).
pub(crate) const LOADS_A_ROW: usize = 2;

impl KvStage {
    /// The staged table of `entries` blocks a seat and the signals of the loads of a pool whose
    /// rows' arenas name the window's sets `row_sets` (one a row).
    ///
    /// # Errors
    /// An allocation the card refuses, or a model of no attention layer.
    pub(crate) fn open(
        context: &NativeContext,
        entries: usize,
        row_sets: Vec<usize>,
    ) -> io::Result<Self> {
        let layers = row_sets.len();
        let mut row = MemoryBuffer::allocate(
            context,
            (row_entries(entries) * 4) as u64,
            MemoryKind::HostData,
        )?;
        row.zero()?;
        Ok(Self {
            row,
            entries,
            rows: 1,
            written: 0,
            signals: RingSignals::open(context, layers * LOADS_A_ROW * 2)?,
            layers,
            row_sets,
            pass: None,
            took: StageTook::default(),
        })
    }

    /// **Holds a staged table of `rows` rows**, one a full lane of a seat (a pool laid out in lanes stages a seat's
    /// full lanes together, `BlockTable::reserve_together`), allocated at the pool's cut, never while serving.
    ///
    /// # Errors
    /// An allocation the card refuses.
    pub(crate) fn hold_rows(&mut self, context: &NativeContext, rows: usize) -> io::Result<()> {
        let rows = rows.max(1);
        let mut row = MemoryBuffer::allocate(
            context,
            (rows * row_entries(self.entries) * 4) as u64,
            MemoryKind::HostData,
        )?;
        row.zero()?;
        self.row = row;
        self.rows = rows;
        self.pass = None;
        self.written = 0;
        Ok(())
    }

    /// Forgets the runs of a pass that was not submitted.
    pub(crate) fn forget(&mut self) {
        self.pass = None;
    }

    /// The staged table as the card addresses it, a row `row_entries` entries.
    fn table(&self) -> RingTable {
        RingTable {
            va: self.row.va(),
            row_bytes: (row_entries(self.entries) * 4) as u64,
        }
    }

    /// **The staged rows of the pass being planned**, where they were written for it
    /// ([`staged_rows_of`]) and its pass not yet submitted or forgotten.
    pub(crate) fn kept_rows(&self) -> Option<Vec<RowVa>> {
        self.pass.as_ref()?;
        let table = self.table();
        Some(
            (0..self.written)
                .map(|row| RowVa::staged(table.row(row)))
                .collect(),
        )
    }

    /// Whether a pass is being planned (its runs not yet taken).
    pub(crate) fn has_pass(&self) -> bool {
        self.pass.is_some()
    }

    /// The runs of the pass being planned, taken.
    pub(crate) fn take_pass(&mut self) -> Option<Vec<StagedRun>> {
        self.pass.take()
    }
}

/// **The entries of a staged row of `entries` blocks**: the blocks and the slack past them
/// (`BlockTable::SLACK_ENTRIES`), the entries the attention reads past a row's last block
/// (`TABLE_ENTRIES_READ_PAST`), as the pool's own rows hold.
fn row_entries(entries: usize) -> usize {
    entries.max(1) + tenta_cache::capacity::BlockTable::SLACK_ENTRIES
}

/// **A staged seat's rows** (one a full lane of the seat, all over one window): each row's
/// `blocks` with every id from `deep_base` on (a block of the tier) named as the window's block of
/// its slot, `first_block + slot` (the rows' distinct tier blocks share the window's slots in
/// ascending id), every other id as it is, then the slack entries past them repeating the row's
/// last block (the pool's rows' tail, `BlockTable::SLACK_ENTRIES`: the flash attention's read past
/// a chunk in the row's last block lands there), and the table's unmapped mark past those to
/// `entries` and its slack; beside them the runs of the tier the slots are read from.
///
/// # Errors
/// More distinct blocks on the tier than the window has slots, a window that starts below the
/// first deep id, or more blocks than a row holds.
pub(crate) fn staged_table(
    rows: &[&[u32]],
    deep_base: u32,
    (first_block, slots): (u32, u32),
    entries: usize,
) -> io::Result<(Vec<Vec<u32>>, Vec<StagedRun>)> {
    if let Some(blocks) = rows.iter().find(|blocks| blocks.len() > entries) {
        return Err(io::Error::other(format!(
            "a staged row of {} blocks past the table's {entries}",
            blocks.len()
        )));
    }
    if first_block < deep_base {
        return Err(io::Error::other(format!(
            "a stage window from block {first_block} below the tier's first id {deep_base}"
        )));
    }
    let window_rows: Vec<WindowRow<'_>> = rows
        .iter()
        .map(|blocks| WindowRow {
            table: blocks,
            used_blocks: blocks.len(),
            written: &(0..0),
        })
        .collect();
    let plan = window_plan(
        WindowGeometry {
            resident_blocks: deep_base,
            window_slots: slots,
        },
        &window_rows,
    )
    .map_err(|refusal| io::Error::other(format!("a staged seat's row: {refusal}")))?;
    let shift = first_block - deep_base;
    let slack = tenta_cache::capacity::BlockTable::SLACK_ENTRIES;
    let tables = rows
        .iter()
        .zip(&plan.tables)
        .map(|(blocks, named)| {
            let mut row = vec![tenta_cache::capacity::UNMAPPED; row_entries(entries)];
            for (entry, id) in row.iter_mut().zip(named).take(blocks.len()) {
                *entry = if *id >= deep_base { *id + shift } else { *id };
            }
            if let Some(last) = blocks
                .len()
                .checked_sub(1)
                .and_then(|last| row.get(last).copied())
            {
                for entry in row.iter_mut().skip(blocks.len()).take(slack) {
                    *entry = last;
                }
            }
            row
        })
        .collect();
    Ok((tables, plan.stage_in))
}

/// **Where a staged pass is cut, by the one rule** ([`stage_marks`]): each dispatch's load is the
/// attention layer whose key or value arena (`arenas[layer]`, the address ranges the card reads)
/// one of its arguments lies in, and the marks of that list are the pass's: the pass is cut
/// before each layer's first reader, and a layer's handoff follows the segment its last reader
/// lies in ([`segment_handoffs`]).
///
/// # Errors
/// A dispatch that names two layers' arenas, or a list the rule refuses.
pub(crate) fn stage_cuts(
    plan: &[Dispatch],
    arenas: &[[std::ops::Range<u64>; 2]],
) -> io::Result<StageMarks> {
    let mut reads = Vec::with_capacity(plan.len());
    for (index, dispatch) in plan.iter().enumerate() {
        let mut named = arenas.iter().enumerate().filter(|(_, ranges)| {
            dispatch
                .arguments
                .iter()
                .any(|(_, value)| ranges.iter().any(|range| range.contains(value)))
        });
        let load = named.next().map(|(layer, _)| layer);
        if named.next().is_some() {
            return Err(io::Error::other(format!(
                "dispatch {index} of a staged pass names two layers' caches"
            )));
        }
        reads.push(load);
    }
    stage_marks(&reads, arenas.len())
}

/// **The loads each segment of a pass cut at `marks.first` hands off after its last dispatch**:
/// segment `0` runs before load 0's first reader and segment `a + 1` from load `a`'s; a load hands
/// its set on after the segment its last reader lies in, where a later load takes that set
/// (`a + STAGE_SETS` below `loads`). A segment may hand off two loads (one read again past the next
/// load's first reader).
pub(crate) fn segment_handoffs(marks: &StageMarks) -> Vec<Vec<usize>> {
    let loads = marks.first.len();
    let mut handoffs = vec![Vec::new(); loads + 1];
    for (load, &last) in marks.last.iter().enumerate() {
        if load + STAGE_SETS < loads {
            handoffs[marks.first.partition_point(|&first| first <= last)].push(load);
        }
    }
    handoffs
}

/// **A staged pass's signals as the shared reading thread's order** ([`read_ahead`]): an
/// attention layer's ready signal is its load's gate (lowered to open it), and its consumed
/// signal falls at the handoff of the segment that read the layer's slice.
struct LayerSignals<'a> {
    ready: &'a [SignalWord],
    consumed: &'a [SignalWord],
}

impl StageOrder for LayerSignals<'_> {
    fn wait_consumed(&self, load: usize, abandon: &AtomicBool) {
        // (a layer with no signal is no layer of the pass: nothing reads its set)
        wait_polled(
            || self.consumed.get(load).is_none_or(|word| word.load() == 0),
            abandon,
        );
    }

    fn ready(&self, load: usize) {
        if let Some(word) = self.ready.get(load) {
            word.store(0);
        }
    }
}

/// **The staged table's rows for `regions` of a pool (a seat's region, or a seat's full lanes'),
/// where a pass must read them through the window**, over either engine: `None` unless every one
/// of `regions` is staged (any seat but the pool's staged one, and a seat's rings, which never
/// stage), and for the staged regions while none of their blocks is on the tier (their rows are
/// then the block table's, as any seat's). The table is written, a row a region in `regions`'
/// order, and the pass's reads are kept for its submission.
///
/// # Errors
/// Rows the window cannot hold, more rows than the stage holds, a staged seat on a pool that holds
/// no window, or the table's write refused.
pub(crate) fn staged_rows_of(
    table: &tenta_cache::kv_table::KvTable,
    window: Option<&crate::kernels::deep_store::StageWindow>,
    stage: Option<&mut KvStage>,
    regions: &[usize],
) -> io::Result<Option<Vec<RowVa>>> {
    let Some(stage) = stage else {
        return Ok(None);
    };
    if regions.is_empty() || !regions.iter().all(|region| table.is_staged(*region)) {
        return Ok(None);
    }
    if regions.len() > stage.rows {
        return Err(io::Error::other(format!(
            "a staged seat of {} rows over a staged table of {}",
            regions.len(),
            stage.rows
        )));
    }
    let blocks = regions
        .iter()
        .map(|region| {
            let held = table.held(*region)?;
            table.region_blocks(*region, held)
        })
        .collect::<Result<Vec<Vec<u32>>, _>>()
        .map_err(io::Error::other)?;
    let deep_base =
        u32::try_from(table.store_base() + table.store_slots()).map_err(io::Error::other)?;
    if !blocks.iter().flatten().any(|block| *block >= deep_base) {
        return Ok(None);
    }
    let window =
        window.ok_or_else(|| io::Error::other("a staged seat on a pool that holds no window"))?;
    let geometry = (
        u32::try_from(window.first_block()).map_err(io::Error::other)?,
        u32::try_from(window.slots()).map_err(io::Error::other)?,
    );
    let named: Vec<&[u32]> = blocks.iter().map(Vec::as_slice).collect();
    let (rows, runs) = staged_table(&named, deep_base, geometry, stage.entries)?;
    let raw: Vec<u8> = rows
        .iter()
        .flatten()
        .flat_map(|entry| entry.to_le_bytes())
        .collect();
    stage.row.write(0, &raw)?;
    stage.pass = Some(runs);
    stage.written = rows.len();
    let staged = stage.table();
    Ok(Some(
        (0..rows.len())
            .map(|row| RowVa::staged(staged.row(row)))
            .collect(),
    ))
}

/// **What a staged pass is submitted over**, of either engine: the card's runner, the weights'
/// tiers where the engine keeps them (told a submission and its completion), the pool's stage,
/// the tier's reads and every attention layer's key and value arena as the card addresses it.
pub(crate) struct StagedPass<'a> {
    pub(crate) runner: &'a mut crate::kernels::qwen::DispatchRunner,
    pub(crate) weights: Option<&'a mut crate::kernels::tiers::TieredWeights>,
    pub(crate) stage: &'a mut KvStage,
    pub(crate) reads: tenta_pool_runtime::stage_reads::StageReads,
    pub(crate) arenas: Vec<[std::ops::Range<u64>; 2]>,
}

/// **Every attention layer's arenas as a staged pass reads them** ([`StagedPass::arenas`]): the
/// key and the value arena of each layer over its slots; a layer whose arena is not cut in
/// extents is left out (the pass is then refused, its arenas not the stage window's).
pub(crate) fn staged_arenas(
    keys: &[crate::memory::CacheArena],
    values: &[crate::memory::CacheArena],
) -> Vec<[std::ops::Range<u64>; 2]> {
    keys.iter()
        .zip(values)
        .filter_map(|(keys, values)| {
            let span = |arena: &crate::memory::CacheArena| {
                let slots = arena.extents()?;
                let bytes = (slots.slots() as u64).checked_mul(slots.slot_bytes())?;
                Some(arena.va()..arena.va().checked_add(bytes)?)
            };
            Some([span(keys)?, span(values)?])
        })
        .collect()
}

/// **Submits a staged pass** (the module's order), over either engine: cut before every
/// attention layer's first dispatch by the one rule ([`stage_cuts`]), every segment shaped by
/// `shape` and published at once on the linked road, the segment that begins at layer `a`'s first
/// reader behind ready signal `a`, and the segment that holds its last reader lowering consumed
/// signal `a` where layer `a + 2` is read into its set, the tier read on a thread beside it, and
/// the last segment waited for. A refusal before anything reached the card is named; a failure
/// after opens every gate and is the failure of a pass handed to the queue.
///
/// # Errors
/// A pool whose arenas are not the stage window's, a pass past the argument arena, the queue's
/// refusal, or the tier's.
pub(crate) fn submit_staged_pass(
    pass: StagedPass<'_>,
    plan: &mut Vec<Dispatch>,
    runs: &[StagedRun],
    shape: impl Fn(&mut Vec<Dispatch>),
) -> io::Result<()> {
    let StagedPass {
        runner,
        mut weights,
        stage,
        reads,
        arenas,
    } = pass;
    let layers = stage.layers;
    if arenas.len() != layers || layers == 0 {
        return Err(io::Error::other(
            "a staged pass on a pool whose arenas are not the stage window's",
        ));
    }
    let marks = stage_cuts(plan, &arenas)?;
    let handoffs = segment_handoffs(&marks);
    let mut segments: Vec<Vec<Dispatch>> = Vec::with_capacity(layers + 1);
    let mut rest = std::mem::take(plan);
    for &cut in marks.first.iter().rev() {
        segments.push(rest.split_off(cut));
    }
    segments.push(rest);
    segments.reverse();
    // every segment shaped, and the pass held to the argument arena, before anything is queued
    for segment in &mut segments {
        shape(segment);
    }
    let dispatches: usize = segments.iter().map(Vec::len).sum();
    if dispatches > crate::kernels::program::MAX_DISPATCHES {
        *plan = segments.concat();
        return Err(io::Error::other(format!(
            "a staged pass of {dispatches} dispatches, past the {} the argument arena holds",
            crate::kernels::program::MAX_DISPATCHES
        )));
    }
    // nothing of an earlier pass is on the queue while the signals are armed again
    let armed = runner.finish_pending().and_then(|()| {
        (0..layers * 2).try_for_each(|signal| stage.signals.arm(signal))?;
        let words = |from: usize| {
            (from..from + layers)
                .map(|signal| stage.signals.word(signal))
                .collect::<io::Result<Vec<SignalWord>>>()
        };
        Ok((words(0)?, words(layers)?))
    });
    let (ready, consumed) = match armed {
        Ok(words) => words,
        Err(error) => {
            *plan = segments.concat();
            return Err(error);
        }
    };
    let ready_at: Vec<u64> = (0..layers).map(|layer| stage.signals.va(layer)).collect();
    let consumed_at: Vec<u64> = (0..layers)
        .map(|layer| stage.signals.va(layers + layer))
        .collect();
    let abandon = AtomicBool::new(false);
    let wait = STAGED_PASS_WAIT + STAGED_LAYER_WAIT * layers as u32;
    let began = Instant::now();
    if let Some(weights) = weights.as_mut() {
        weights.submitting();
    }
    let (ran, read) = std::thread::scope(|scope| {
        let reading = std::thread::Builder::new()
            .name("tenta-kv-stage".to_owned())
            .spawn_scoped(scope, || {
                // a layer's keys are arena `layer`, its values arena `layers + layer`
                let arena =
                    |index: usize| u32::try_from(index).map(ArenaId).map_err(io::Error::other);
                let signals = LayerSignals {
                    ready: &ready,
                    consumed: &consumed,
                };
                read_ahead(
                    &reads,
                    // (every attention layer reads the staged seat's whole span)
                    |_| runs,
                    layers,
                    |layer| Ok([arena(layer)?, arena(layers + layer)?]),
                    &signals,
                    &abandon,
                )
            });
        let reading = match reading {
            Ok(reading) => reading,
            // nothing was queued
            Err(error) => return (Err(error), Ok((Duration::ZERO, Duration::ZERO))),
        };
        let ran = (|| {
            let mut block = 0;
            let mut last = None;
            let count = segments.len();
            for (index, segment) in segments.iter().enumerate() {
                // segment `index` reads layer `index - 1`'s slice
                let read = index.checked_sub(1);
                let gate: Vec<u64> = read.map(|layer| ready_at[layer]).into_iter().collect();
                let handoff: Vec<u64> = handoffs[index]
                    .iter()
                    .map(|&layer| consumed_at[layer])
                    .collect();
                last = Some(runner.enqueue_linked(
                    segment,
                    block,
                    &gate,
                    &handoff,
                    index + 1 == count,
                )?);
                block += segment.len();
            }
            match last {
                Some(last) => runner.wait_enqueued(last, wait),
                None => Ok(()),
            }
        })();
        if ran.is_err() {
            // the thread ends at its next wait and opens every gate: what was queued retires
            abandon.store(true, Ordering::Release);
        }
        let read = reading.join().unwrap_or_else(|_| {
            for word in &ready {
                word.store(0);
            }
            Err(io::Error::other(
                "the staged pass's reading thread panicked",
            ))
        });
        (ran, read)
    });
    *plan = segments.concat();
    match (ran, read) {
        (Ok(()), Ok((read, gate))) => {
            if let Some(weights) = weights {
                weights.completed();
            }
            let line = stage
                .took
                .pass("tenta-backend-amd", runs, read, gate, began.elapsed());
            if let Some(line) = line {
                eprintln!("{line}");
            }
            Ok(())
        }
        (Err(error), _) | (Ok(()), Err(error)) => Err(io::Error::new(
            error.kind(),
            format!("a staged pass failed, the queue uncertain: {error}"),
        )),
    }
}

/// **Whether a staged pass's loads fall in the sets their rows' window names** (load `L` is read
/// into set `L % STAGE_SETS`, and the card reads row `r`'s staged blocks in set `row_sets[r]`), and
/// within the signals the stage holds.
///
/// # Errors
/// A load of a row past the pool's, in another set than its row's, or loads past
/// [`LOADS_A_ROW`] a row.
pub(crate) fn staged_loads_fit(row_sets: &[usize], rows_of: &[usize]) -> io::Result<()> {
    if rows_of.len() > row_sets.len() * LOADS_A_ROW {
        return Err(io::Error::other(format!(
            "a staged pass of {} loads over a pool of {} rows: past {LOADS_A_ROW} loads a row",
            rows_of.len(),
            row_sets.len()
        )));
    }
    for (load, row) in rows_of.iter().enumerate() {
        match row_sets.get(*row) {
            Some(set) if *set == load % STAGE_SETS => {}
            Some(set) => {
                return Err(io::Error::other(format!(
                    "load {load} of a staged pass reads row {row} into set {}, the window's set {set}",
                    load % STAGE_SETS
                )));
            }
            None => {
                return Err(io::Error::other(format!(
                    "load {load} of a staged pass reads row {row} of {}",
                    row_sets.len()
                )));
            }
        }
    }
    Ok(())
}

/// **Where a staged pass that names its loads is gated and handed off** ([`stage_marks`]): load
/// by load, the index of its first reader (its gate stands before it) and of its last (its
/// handoff follows it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StageMarks {
    pub(crate) first: Vec<usize>,
    pub(crate) last: Vec<usize>,
}

/// **The one rule of a staged pass whose dispatches name their loads** (the module's doc):
/// `reads[index]` the load dispatch `index` reads, if any, of `loads` loads. Every load is read,
/// first read in the loads' order, and the last reader of load `a` comes before the first reader
/// of load `a + STAGE_SETS`, which takes its set.
///
/// # Errors
/// A load past `loads`, a load no dispatch reads (its handoff would never come and the reading
/// thread would wait for ever), a load first read before the one before it, or a load read after
/// the load that takes its set began.
pub(crate) fn stage_marks(reads: &[Option<usize>], loads: usize) -> io::Result<StageMarks> {
    let mut first = vec![None; loads];
    let mut last = vec![0; loads];
    for (index, load) in reads.iter().enumerate() {
        let Some(load) = *load else {
            continue;
        };
        if load >= loads {
            return Err(io::Error::other(format!(
                "dispatch {index} of a staged pass reads load {load} of {loads}"
            )));
        }
        first[load].get_or_insert(index);
        last[load] = index;
    }
    let first = first
        .into_iter()
        .enumerate()
        .map(|(load, index)| {
            index.ok_or_else(|| {
                io::Error::other(format!(
                    "a staged pass reads no row of load {load} of its {loads}: its set would never \
                     be handed on"
                ))
            })
        })
        .collect::<io::Result<Vec<usize>>>()?;
    for load in 1..loads {
        if first[load] < first[load - 1] {
            return Err(io::Error::other(format!(
                "a staged pass reads load {load} before load {}: the loads are read in order",
                load - 1
            )));
        }
    }
    for load in 0..loads.saturating_sub(STAGE_SETS) {
        if last[load] > first[load + STAGE_SETS] {
            return Err(io::Error::other(format!(
                "dispatch {} of a staged pass reads load {load} after load {} took its set",
                last[load],
                load + STAGE_SETS
            )));
        }
    }
    Ok(StageMarks { first, last })
}

/// **A runner that publishes a staged pass whose dispatches name their loads** (Gemma 4's
/// `WhisperRunner`): the load each queued dispatch reads, and the queued pass published as one
/// chain with a barrier-AND on `ready_at[a]` before load `a`'s first reader and one that lowers
/// `consumed_at[a]` after its last (where the reading thread waits for it), waited for.
pub(crate) trait StagedPublish {
    /// The pool row each queued dispatch reads, in the queue's order ([`StagedReads::run`] takes
    /// its loads from them, [`loads_of_rows`]).
    fn staged_loads(&self) -> Vec<Option<usize>>;

    /// Publishes the queued dispatches gated and handed off by `marks` and waits for them, up to
    /// `wait`; the queue is empty after it whatever it answers.
    ///
    /// # Errors
    /// A packet the queue refuses, or a chain that faults or outlives `wait`.
    fn publish_staged(
        &mut self,
        marks: &StageMarks,
        ready_at: &[u64],
        consumed_at: &[Option<u64>],
        wait: Duration,
    ) -> io::Result<()>;

    /// Forgets every queued dispatch.
    fn discard_staged(&mut self);
}

/// **What a staged pass that names its loads reads the tier with**: the pool's stage, the tier's
/// reads and the runs of the staged seat's blocks on the tier.
pub(crate) struct StagedReads<'a> {
    pub(crate) stage: &'a mut KvStage,
    pub(crate) reads: tenta_pool_runtime::stage_reads::StageReads,
    pub(crate) runs: Vec<StagedRun>,
}

impl StagedReads<'_> {
    /// **Runs the pass `publisher` holds queued as a staged pass** (the module's rule over its
    /// loads, [`stage_marks`]): the signals armed, the tier read on a thread beside it (the
    /// shared [`read_ahead`], load `a` into set `a % 2`), the pass published gated and handed off
    /// and waited for. A pass the rule refuses is discarded before anything is queued; a failure
    /// after opens every gate and is the failure of a pass handed to the queue.
    ///
    /// # Errors
    /// The rule's refusal, the signals', the queue's or the tier's.
    pub(crate) fn run<P: StagedPublish>(&mut self, publisher: &mut P) -> io::Result<()> {
        // (the dispatches name the rows they read; a row read again apart is a load again)
        let (reads, rows_of) = loads_of_rows(&publisher.staged_loads());
        let layers = rows_of.len();
        let marks = match staged_loads_fit(&self.stage.row_sets, &rows_of)
            .and_then(|()| stage_marks(&reads, layers))
        {
            Ok(marks) => marks,
            Err(error) => {
                publisher.discard_staged();
                return Err(error);
            }
        };
        let rows = self.stage.layers;
        let stage = &mut *self.stage;
        let armed = (|| {
            (0..layers * 2).try_for_each(|signal| stage.signals.arm(signal))?;
            let words = |from: usize| {
                (from..from + layers)
                    .map(|signal| stage.signals.word(signal))
                    .collect::<io::Result<Vec<SignalWord>>>()
            };
            Ok::<_, io::Error>((words(0)?, words(layers)?))
        })();
        let (ready, consumed) = match armed {
            Ok(words) => words,
            Err(error) => {
                publisher.discard_staged();
                return Err(error);
            }
        };
        let ready_at: Vec<u64> = (0..layers).map(|layer| stage.signals.va(layer)).collect();
        // (a load whose set no later load takes hands nothing on)
        let consumed_at: Vec<Option<u64>> = (0..layers)
            .map(|layer| (layer + STAGE_SETS < layers).then(|| stage.signals.va(layers + layer)))
            .collect();
        let abandon = AtomicBool::new(false);
        let wait = STAGED_PASS_WAIT + STAGED_LAYER_WAIT * layers as u32;
        let began = Instant::now();
        let (reads, runs) = (&self.reads, self.runs.as_slice());
        let (ran, read) = std::thread::scope(|scope| {
            let reading = std::thread::Builder::new()
                .name("tenta-kv-stage".to_owned())
                .spawn_scoped(scope, || {
                    let arena =
                        |index: usize| u32::try_from(index).map(ArenaId).map_err(io::Error::other);
                    let row = |load: usize| {
                        rows_of
                            .get(load)
                            .copied()
                            .ok_or_else(|| io::Error::other("a staged load of no row"))
                    };
                    let signals = LayerSignals {
                        ready: &ready,
                        consumed: &consumed,
                    };
                    read_ahead(
                        reads,
                        |_| runs,
                        layers,
                        |load| {
                            let row = row(load)?;
                            Ok([arena(row)?, arena(rows + row)?])
                        },
                        &signals,
                        &abandon,
                    )
                });
            let reading = match reading {
                Ok(reading) => reading,
                Err(error) => {
                    publisher.discard_staged();
                    return (Err(error), Ok((Duration::ZERO, Duration::ZERO)));
                }
            };
            let ran = publisher.publish_staged(&marks, &ready_at, &consumed_at, wait);
            if ran.is_err() {
                // the thread ends at its next wait and opens every gate: what was queued retires
                abandon.store(true, Ordering::Release);
            }
            let read = reading.join().unwrap_or_else(|_| {
                for word in &ready {
                    word.store(0);
                }
                Err(io::Error::other(
                    "the staged pass's reading thread panicked",
                ))
            });
            (ran, read)
        });
        match (ran, read) {
            (Ok(()), Ok((read, gate))) => {
                let line =
                    self.stage
                        .took
                        .pass("tenta-backend-amd", runs, read, gate, began.elapsed());
                if let Some(line) = line {
                    eprintln!("{line}");
                }
                Ok(())
            }
            (Err(error), _) | (Ok(()), Err(error)) => Err(io::Error::new(
                error.kind(),
                format!("a staged pass failed, the queue uncertain: {error}"),
            )),
        }
    }
}

impl ScheduleEngine {
    /// [`staged_rows_of`] over this engine's pool, for a seat of one region.
    pub(super) fn staged_row(&mut self, seat: usize) -> io::Result<Option<RowVa>> {
        Ok(staged_rows_of(
            &self.pool.table,
            self.transfer.stage_window(),
            self.kv_stage.as_mut(),
            &[seat],
        )?
        .and_then(|rows| rows.first().copied()))
    }

    /// [`submit_staged_pass`] over this engine's card, each segment shaped as a plan of one card
    /// is (`shape_single_plan`).
    pub(super) fn submit_staged(
        &mut self,
        plan: &mut Vec<Dispatch>,
        runs: &[StagedRun],
        flat_rows: usize,
    ) -> io::Result<()> {
        let arenas = staged_arenas(&self.working.keys, &self.working.values);
        if arenas.len() != self.working.keys.len() {
            return Err(io::Error::other(
                "a staged pass on a pool whose arenas are not the stage window's",
            ));
        }
        let reads = self.transfer.stage_reads(self.working.keys.len())?;
        let stage = self
            .kv_stage
            .as_mut()
            .ok_or_else(|| io::Error::other("a staged pass with no stage"))?;
        submit_staged_pass(
            StagedPass {
                runner: &mut self.runner,
                weights: Some(&mut self.weights),
                stage,
                reads,
                arenas,
            },
            plan,
            runs,
            |segment| shape_single_plan(segment, flat_rows),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{
        StageMarks, segment_handoffs, stage_cuts, stage_marks, staged_loads_fit, staged_table,
    };
    use crate::kernels::program::{Dispatch, Program};
    use tenta_cache::capacity::UNMAPPED;
    use tenta_pool_runtime::stream_plan::StagedRun;

    /// **A staged seat's row names a window block for every block on the tier and nothing else
    /// moves**: card and store ids stay, the deep ids take slots in ascending id (so a run of the
    /// tier is a run of slots), their entries the window's block of the slot, the slack entry past
    /// them repeats the row's last block (even one the window names, and a row as long as the
    /// table) and the row ends in the table's unmapped mark. More deep blocks than slots, a window
    /// below the tier's first id and a row past the table are refused.
    ///
    /// **Mutation.** Name a slot from the first deep id instead of the window's first block, shift
    /// a store id too, leave the slack entry unmapped or the row's tail zero: each fails.
    #[test]
    fn a_staged_row_names_a_window_block_for_every_block_on_the_tier() {
        // card ids below 100, the store's [100, 140), the tier's from 140; the window from 160
        let blocks = [142, 141, 150, 120, 139, 7, 8];
        let (rows, runs) = staged_table(&[&blocks], 140, (160, 4), 10).expect("a row");
        let row = rows[0].clone();
        // slots in ascending id: 141 -> 0, 142 -> 1, 150 -> 2
        assert_eq!(
            row,
            [
                161, 160, 162, 120, 139, 7, 8, 8, UNMAPPED, UNMAPPED, UNMAPPED
            ]
        );
        assert_eq!(
            runs,
            [
                StagedRun {
                    store_first: 141,
                    slot_first: 0,
                    count: 2
                },
                StagedRun {
                    store_first: 150,
                    slot_first: 2,
                    count: 1
                },
            ]
        );
        // a row with no block on the tier is the row
        let (rows, runs) = staged_table(&[&[5, 139]], 140, (160, 4), 3).expect("a row");
        assert_eq!(
            (rows, runs),
            (vec![vec![5, 139, 139, UNMAPPED]], Vec::new())
        );
        // a row whose last block lies on the tier, as long as the table: its slack names the slot
        let (rows, _) = staged_table(&[&[5, 141]], 140, (160, 4), 2).expect("a row");
        assert_eq!(rows, [[5, 160, 160]]);
        // an empty row names nothing
        let (rows, _) = staged_table(&[&[]], 140, (160, 4), 2).expect("a row");
        assert_eq!(rows, [[UNMAPPED; 3]]);
        // **a seat's full lanes share the window**: their distinct tier blocks take its slots in
        // ascending id, a block of one lane never another's slot, one run list for the pass
        let (rows, runs) =
            staged_table(&[&[150, 7, 141], &[142, 8]], 140, (160, 4), 3).expect("two rows");
        // slots: 141 -> 0, 142 -> 1, 150 -> 2
        assert_eq!(rows, [vec![162, 7, 160, 160], vec![161, 8, 8, UNMAPPED]]);
        assert_eq!(
            runs,
            [
                StagedRun {
                    store_first: 141,
                    slot_first: 0,
                    count: 2
                },
                StagedRun {
                    store_first: 150,
                    slot_first: 2,
                    count: 1
                },
            ]
        );
        // the window counts the rows' blocks together
        assert!(
            staged_table(&[&[141, 142], &[143]], 140, (160, 2), 3)
                .expect_err("refused")
                .to_string()
                .contains("3 distinct blocks")
        );
        let refused = |blocks: &[u32], window: (u32, u32), entries: usize| {
            staged_table(&[blocks], 140, window, entries)
                .expect_err("refused")
                .to_string()
        };
        assert!(refused(&[140, 141, 142], (160, 2), 8).contains("3 distinct blocks"));
        assert!(refused(&[140], (139, 4), 8).contains("below the tier's first id"));
        assert!(refused(&[1, 2, 3], (160, 4), 2).contains("past the table's 2"));
    }

    fn dispatch(arguments: &[u64]) -> Dispatch {
        Dispatch {
            program: Program::CopyFlat,
            barrier: true,
            workgroups: 1,
            arguments: arguments
                .iter()
                .enumerate()
                .map(|(slot, value)| (slot * 8, *value))
                .collect(),
        }
    }

    /// **A staged pass is cut before each attention layer's first dispatch, the layers in
    /// order**, by the one rule ([`super::stage_marks`]): a dispatch that names an address inside a
    /// layer's key or value arena reads that layer; the pass is cut at each layer's first reader
    /// and a layer's set is handed on after the segment its last reader lies in. A layer read
    /// again inside the next layer's segment is admitted; one read after the layer that takes its
    /// set began, a skipped layer, two layers in one dispatch, a layer left out or layers first
    /// read out of order are refused.
    ///
    /// **Mutation.** Cut at a layer's every dispatch, match an arena's first address alone, or
    /// hand a layer off after its first reader's segment: each fails.
    #[test]
    fn a_staged_pass_is_cut_before_each_layers_first_dispatch_in_order() {
        let arenas = [
            [0x1000..0x2000, 0x2000..0x3000],
            [0x3000..0x4000, 0x4000..0x5000],
            [0x5000..0x6000, 0x6000..0x7000],
        ];
        let plan = [
            dispatch(&[1, 2]),
            dispatch(&[0x1000, 9]),
            dispatch(&[7, 0x2fff]),
            dispatch(&[3]),
            dispatch(&[0x4800]),
            dispatch(&[0x3000, 0x4000]),
            dispatch(&[0x6000]),
            dispatch(&[0x7000]),
        ];
        let marks = stage_cuts(&plan, &arenas).expect("cut");
        assert_eq!(marks.first, [1, 4, 6]);
        // only layer 0 hands a set on (layer 2 takes it); its last reader lies in segment 1
        assert_eq!(segment_handoffs(&marks), [vec![], vec![0], vec![], vec![]]);
        // layer 0 read again inside layer 1's segment: admitted, its handoff follows that segment
        let late = [
            dispatch(&[0x1000]),
            dispatch(&[0x3000]),
            dispatch(&[0x1800]),
            dispatch(&[0x5000]),
        ];
        let marks = stage_cuts(&late, &arenas).expect("cut");
        assert_eq!(marks.first, [0, 1, 3]);
        assert_eq!(segment_handoffs(&marks), [vec![], vec![], vec![0], vec![]]);
        let refused =
            |plan: &[Dispatch]| stage_cuts(plan, &arenas).expect_err("refused").to_string();
        let again = [
            dispatch(&[0x1000]),
            dispatch(&[0x3000]),
            dispatch(&[0x5000]),
            dispatch(&[0x1800]),
        ];
        assert!(refused(&again).contains("reads load 0 after load 2 took its set"));
        let skipped = [dispatch(&[0x1000]), dispatch(&[0x5000])];
        assert!(refused(&skipped).contains("reads no row of load 1"));
        let two = [dispatch(&[0x1000, 0x3000])];
        assert!(refused(&two).contains("names two layers' caches"));
        let short = [dispatch(&[0x1000]), dispatch(&[0x4000])];
        assert!(refused(&short).contains("reads no row of load 2 of its 3"));
        let disordered = [
            dispatch(&[0x3000]),
            dispatch(&[0x1000]),
            dispatch(&[0x5000]),
        ];
        assert!(refused(&disordered).contains("reads load 1 before load 0"));
    }

    /// **Two loads handed off by one segment**: load 0 read again past load 1's first reader
    /// and load 1 read last in the same segment both hand their sets on after it.
    #[test]
    fn a_segment_hands_off_every_load_whose_last_reader_lies_in_it() {
        let marks = StageMarks {
            first: vec![1, 3, 6, 8],
            last: vec![4, 5, 7, 9],
        };
        assert_eq!(
            segment_handoffs(&marks),
            [vec![], vec![], vec![0, 1], vec![], vec![]]
        );
    }

    /// **A staged pass that names its loads is gated before each load's first reader and handed
    /// off after its last**: Gemma 4's order (rows read in ascending order, the last two read
    /// again to the pass's end) is admitted, a load's first reader before the one before it, a
    /// load read after the load two on began, a load nobody reads and a load past the count are
    /// refused.
    ///
    /// **Mutation.** Mark a load's handoff at its first reader, allow a load read after the one
    /// that takes its set, or admit a load nobody reads: each fails.
    #[test]
    fn a_staged_pass_naming_its_loads_is_gated_and_handed_off_by_one_rule() {
        // loads 0..4: 0 and 1, then 2, then 3 read again among 2's readers' successors
        let reads = [
            None,
            Some(0),
            Some(0),
            Some(1),
            None,
            Some(2),
            Some(3),
            Some(2),
            Some(3),
            Some(2),
            None,
        ];
        assert_eq!(
            stage_marks(&reads, 4).expect("admitted"),
            StageMarks {
                first: vec![1, 3, 5, 6],
                last: vec![2, 3, 9, 8],
            }
        );
        let refused = |reads: &[Option<usize>], loads: usize| {
            stage_marks(reads, loads).expect_err("refused").to_string()
        };
        assert!(
            refused(&[Some(1), Some(0)], 2).contains("reads load 1 before load 0"),
            "first readers out of order"
        );
        assert!(
            refused(&[Some(0), Some(1), Some(2), Some(0)], 3)
                .contains("dispatch 3 of a staged pass reads load 0 after load 2 took its set")
        );
        assert!(refused(&[Some(0), Some(2)], 3).contains("reads no row of load 1 of its 3"));
        assert!(refused(&[Some(0), Some(3)], 3).contains("reads load 3 of 3"));
    }

    /// **Every Gemma 4 shape's staged pass is admitted by the one rule** (the review of
    /// 2026-12-05: with the rows packed by kind the 12B's full layers share row 5 and row 26, and
    /// a pass that took a row for a load read row 5 after row 7 took its set, every staged pass of
    /// the 12B refused). The rows a wave's dispatches name, as the program queues them (an owning
    /// layer's key norm with its value and query norms chained into it, and its attention; a
    /// shared layer's attention; the products and norms between naming none), taken as loads by
    /// the shared
    /// `loads_of_rows`, fall in the sets the rows' window names (`KvRows::stage_sets`) and pass
    /// `stage_marks`, for E2B, E4B, the 12B and the 31B; a pass that read each row as one load
    /// is refused on the 12B and the 31B, as it was.
    ///
    /// **Mutation.** A row read again apart continuing its first load, or the window naming row
    /// `r` in set `r % 2`: the 12B's pass is refused.
    #[test]
    fn every_gemma4_shapes_staged_pass_is_admitted_by_the_one_rule() {
        let shapes = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
        for ((shape, _), name) in shapes.iter().zip(["e2b", "e4b", "12b", "31b"]) {
            let rows = tenta_pool_runtime::KvRows::of(shape).expect("the rows");
            let sets = rows.stage_sets(&rows.one_lane()).expect("the rows' sets");
            let mut reads = vec![None, None];
            for layer in 0..shape.layers {
                let kv = shape.layer_kv(layer).expect("an attention layer");
                let row = rows.place(layer).expect("a place").row;
                reads.push(None);
                if kv.owns(layer) {
                    reads.extend([Some(row), Some(row)]);
                }
                reads.extend([None, Some(row), None, None]);
            }
            let (loads, rows_of) = tenta_pool_runtime::stage_reads::loads_of_rows(&reads);
            staged_loads_fit(&sets, &rows_of).unwrap_or_else(|error| panic!("{name}: {error}"));
            let marks = stage_marks(&loads, rows_of.len())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(marks.first.len(), rows_of.len(), "{name}");
            // the window's sets as the row's index would name them: refused where a row is read apart
            let parity: Vec<usize> = (0..rows.rows()).map(|row| row % 2).collect();
            let by_row = stage_marks(&reads, rows.rows());
            match name {
                "12b" | "31b" => {
                    assert!(by_row.is_err(), "{name}: a row a load");
                    assert!(
                        staged_loads_fit(&parity, &rows_of).is_err(),
                        "{name}: sets by parity"
                    );
                }
                _ => {
                    assert!(by_row.is_ok(), "{name}: a row a load");
                    assert_eq!(sets, parity, "{name}");
                }
            }
            // **laid out in lanes** (the rings on): an arena is a lane's slot, and only the full lanes' layers load
            // (`KvLanes::load_of_row`): the pass the program pushes is admitted over the slots' sets
            let lanes = rows.lanes();
            let slot_sets = rows
                .stage_sets(&lanes)
                .unwrap_or_else(|| panic!("{name}: no slot sets"));
            assert_eq!(slot_sets.len(), lanes.width(), "{name}");
            let mut reads = vec![None, None];
            let mut ring_layers = 0;
            for layer in 0..shape.layers {
                let kv = shape.layer_kv(layer).expect("an attention layer");
                let row = rows.place(layer).expect("a place").row;
                let load = lanes.load_of_row(row);
                ring_layers += usize::from(load.is_none());
                reads.push(None);
                if kv.owns(layer) {
                    reads.extend([load, load]);
                }
                reads.extend([None, load, None, None]);
            }
            assert!(ring_layers > 0, "{name}: a ring layer loads nothing");
            let (loads, rows_of) = tenta_pool_runtime::stage_reads::loads_of_rows(&reads);
            assert!(!rows_of.is_empty(), "{name}: the full lanes load");
            staged_loads_fit(&slot_sets, &rows_of)
                .unwrap_or_else(|error| panic!("{name} in lanes: {error}"));
            stage_marks(&loads, rows_of.len())
                .unwrap_or_else(|error| panic!("{name} in lanes: {error}"));
        }
    }
}
