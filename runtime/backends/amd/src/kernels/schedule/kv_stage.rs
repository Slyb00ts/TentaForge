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
use tenta_pool_runtime::stage_reads::{STAGE_SETS, StageOrder, StageTook, read_ahead, wait_polled};
use tenta_pool_runtime::stream_plan::{StagedRun, WindowGeometry, WindowRow, window_plan};

/// **How long a staged pass's last segment is waited for past its layers' reads**: a pass's
/// own bound.
const STAGED_PASS_WAIT: Duration = Duration::from_secs(120);

/// **How long one layer's read of the tier may take inside that wait**: the tier's own bound on
/// a copy (`transfer::TRANSFER_WAIT`).
const STAGED_LAYER_WAIT: Duration = crate::kernels::transfer::TRANSFER_WAIT;

/// **What a pool with a stage window keeps for its staged passes**: the staged table (one row,
/// the staged seat's, in host memory the card reads), the ready and consumed signals of every
/// attention layer, and the runs the pass being planned reads.
pub(crate) struct KvStage {
    row: MemoryBuffer,
    entries: usize,
    signals: RingSignals,
    layers: usize,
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

impl KvStage {
    /// The staged table of `entries` blocks a seat and the signals of `layers` attention layers.
    ///
    /// # Errors
    /// An allocation the card refuses, or a model of no attention layer.
    pub(crate) fn open(context: &NativeContext, entries: usize, layers: usize) -> io::Result<Self> {
        let mut row =
            MemoryBuffer::allocate(context, (entries.max(1) * 4) as u64, MemoryKind::HostData)?;
        row.zero()?;
        Ok(Self {
            row,
            entries,
            signals: RingSignals::open(context, layers * 2)?,
            layers,
            pass: None,
            took: StageTook::default(),
        })
    }

    /// Forgets the runs of a pass that was not submitted.
    pub(crate) fn forget(&mut self) {
        self.pass = None;
    }

    /// **The staged row of the pass being planned**, where one was written for it
    /// ([`staged_row_of`]) and its pass not yet submitted or forgotten.
    pub(crate) fn kept_row(&self) -> Option<RowVa> {
        self.pass.as_ref()?;
        let table = RingTable {
            va: self.row.va(),
            row_bytes: (self.entries * 4) as u64,
        };
        Some(RowVa::staged(table.row(0)))
    }

    /// The runs of the pass being planned, taken.
    pub(crate) fn take_pass(&mut self) -> Option<Vec<StagedRun>> {
        self.pass.take()
    }
}

/// **A staged seat's row**: the seat's `blocks` with every id from `deep_base` on (a block of
/// the tier) named as the window's block of its slot, `first_block + slot`, every other id as
/// it is, and `entries` long (the table's unmapped mark past the seat's blocks); beside it the
/// runs of the tier the slots are read from.
///
/// # Errors
/// More blocks on the tier than the window has slots, a window that starts below the first
/// deep id, or more blocks than a row holds.
pub(crate) fn staged_table(
    blocks: &[u32],
    deep_base: u32,
    (first_block, slots): (u32, u32),
    entries: usize,
) -> io::Result<(Vec<u32>, Vec<StagedRun>)> {
    if first_block < deep_base || blocks.len() > entries {
        return Err(io::Error::other(format!(
            "a stage window from block {first_block} below the tier's first id {deep_base}, or \
             a row of {} blocks past the table's {entries}",
            blocks.len()
        )));
    }
    let plan = window_plan(
        WindowGeometry {
            resident_blocks: deep_base,
            window_slots: slots,
        },
        &[WindowRow {
            table: blocks,
            used_blocks: blocks.len(),
            written: &(0..0),
        }],
    )
    .map_err(|refusal| io::Error::other(format!("a staged seat's row: {refusal}")))?;
    let shift = first_block - deep_base;
    let mut row = vec![tenta_cache::capacity::UNMAPPED; entries];
    for (entry, id) in row
        .iter_mut()
        .zip(plan.tables.first().into_iter().flatten())
    {
        *entry = if *id >= deep_base { *id + shift } else { *id };
    }
    Ok((row, plan.stage_in))
}

/// **Where a staged pass is cut**: before the first dispatch that names each attention layer's
/// arenas (`arenas[layer]` the address ranges of the layer's keys and values), one cut a layer in
/// the layers' order. A plan that names a layer's arenas anywhere but between that layer's cut
/// and the next one's is refused: outside it the window holds another layer's slice.
///
/// # Errors
/// A plan that names two layers in one dispatch, a layer out of order, or not every layer.
pub(crate) fn stage_cuts(
    plan: &[Dispatch],
    arenas: &[[std::ops::Range<u64>; 2]],
) -> io::Result<Vec<usize>> {
    let mut cuts = Vec::with_capacity(arenas.len());
    for (index, dispatch) in plan.iter().enumerate() {
        let mut named = arenas.iter().enumerate().filter(|(_, ranges)| {
            dispatch
                .arguments
                .iter()
                .any(|(_, value)| ranges.iter().any(|range| range.contains(value)))
        });
        let Some((layer, _)) = named.next() else {
            continue;
        };
        if named.next().is_some() {
            return Err(io::Error::other(format!(
                "dispatch {index} of a staged pass names two layers' caches"
            )));
        }
        if layer == cuts.len() {
            cuts.push(index);
        } else if layer + 1 != cuts.len() {
            return Err(io::Error::other(format!(
                "dispatch {index} of a staged pass names layer {layer}'s cache while layer {} \
                 is read: the window holds one layer's slice a set",
                cuts.len().saturating_sub(1)
            )));
        }
    }
    if cuts.len() != arenas.len() {
        return Err(io::Error::other(format!(
            "a staged pass names {} of its {} attention layers' caches",
            cuts.len(),
            arenas.len()
        )));
    }
    Ok(cuts)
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

/// **The staged table's row for `seat` of a pool, where a pass must read it through the window**,
/// over either engine: `None` for every seat but the pool's staged one, and for the staged seat
/// while none of its blocks is on the tier (its row is then the block table's, as any seat's).
/// The table is written and the pass's reads are kept for its submission.
///
/// # Errors
/// A row the window cannot hold, a staged seat on a pool that holds no window, or the table's
/// write refused.
pub(crate) fn staged_row_of(
    table: &tenta_cache::kv_table::KvTable,
    window: Option<&crate::kernels::deep_store::StageWindow>,
    stage: Option<&mut KvStage>,
    seat: usize,
) -> io::Result<Option<RowVa>> {
    let Some(stage) = stage else {
        return Ok(None);
    };
    if table.staged_region() != Some(seat) {
        return Ok(None);
    }
    let held = table.held(seat).map_err(io::Error::other)?;
    let blocks = table.region_blocks(seat, held).map_err(io::Error::other)?;
    let deep_base =
        u32::try_from(table.store_base() + table.store_slots()).map_err(io::Error::other)?;
    if !blocks.iter().any(|block| *block >= deep_base) {
        return Ok(None);
    }
    let window =
        window.ok_or_else(|| io::Error::other("a staged seat on a pool that holds no window"))?;
    let geometry = (
        u32::try_from(window.first_block()).map_err(io::Error::other)?,
        u32::try_from(window.slots()).map_err(io::Error::other)?,
    );
    let (row, runs) = staged_table(&blocks, deep_base, geometry, stage.entries)?;
    let raw: Vec<u8> = row.iter().flat_map(|entry| entry.to_le_bytes()).collect();
    stage.row.write(0, &raw)?;
    stage.pass = Some(runs);
    let table = RingTable {
        va: stage.row.va(),
        row_bytes: raw.len() as u64,
    };
    Ok(Some(RowVa::staged(table.row(0))))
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
/// attention layer's first dispatch, every segment shaped by `shape` and published at once on the
/// linked road, the segment that reads layer `a` behind ready signal `a` and lowering consumed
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
    let cuts = stage_cuts(plan, &arenas)?;
    let mut segments: Vec<Vec<Dispatch>> = Vec::with_capacity(layers + 1);
    let mut rest = std::mem::take(plan);
    for &cut in cuts.iter().rev() {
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
                let handoff = read
                    .filter(|layer| layer + STAGE_SETS < layers)
                    .map(|layer| consumed_at[layer]);
                last = Some(runner.enqueue_linked(
                    segment,
                    block,
                    &gate,
                    handoff,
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

impl ScheduleEngine {
    /// [`staged_row_of`] over this engine's pool.
    pub(super) fn staged_row(&mut self, seat: usize) -> io::Result<Option<RowVa>> {
        staged_row_of(
            &self.pool.table,
            self.transfer.stage_window(),
            self.kv_stage.as_mut(),
            seat,
        )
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
    use super::{stage_cuts, staged_table};
    use crate::kernels::program::{Dispatch, Program};
    use tenta_cache::capacity::UNMAPPED;
    use tenta_pool_runtime::stream_plan::StagedRun;

    /// **A staged seat's row names a window block for every block on the tier and nothing else
    /// moves**: card and store ids stay, the deep ids take slots in ascending id (so a run of the
    /// tier is a run of slots), their entries the window's block of the slot, and the row ends in
    /// the table's unmapped mark. More deep blocks than slots, a window below the tier's first id
    /// and a row past the table are refused.
    ///
    /// **Mutation.** Name a slot from the first deep id instead of the window's first block, shift
    /// a store id too, or leave the row's tail zero: each fails.
    #[test]
    fn a_staged_row_names_a_window_block_for_every_block_on_the_tier() {
        // card ids below 100, the store's [100, 140), the tier's from 140; the window from 160
        let blocks = [142, 141, 150, 120, 139, 7, 8];
        let (row, runs) = staged_table(&blocks, 140, (160, 4), 10).expect("a row");
        // slots in ascending id: 141 -> 0, 142 -> 1, 150 -> 2
        assert_eq!(
            row,
            [161, 160, 162, 120, 139, 7, 8, UNMAPPED, UNMAPPED, UNMAPPED]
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
        let (row, runs) = staged_table(&[5, 139], 140, (160, 4), 3).expect("a row");
        assert_eq!((row, runs), (vec![5, 139, UNMAPPED], Vec::new()));
        let refused = |blocks: &[u32], window: (u32, u32), entries: usize| {
            staged_table(blocks, 140, window, entries)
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
    /// order**: a dispatch that names an address inside a layer's key or value arena begins that
    /// layer's segment where it is the first to, and belongs to it until the next layer's; a
    /// plan that names a layer again after the next one began, skips a layer, names two layers
    /// in one dispatch or leaves a layer out is refused.
    ///
    /// **Mutation.** Cut at a layer's every dispatch, match an arena's first address alone, or
    /// allow a layer named again after the next began: each fails.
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
        assert_eq!(stage_cuts(&plan, &arenas).expect("cut"), [1, 4, 6]);
        let refused =
            |plan: &[Dispatch]| stage_cuts(plan, &arenas).expect_err("refused").to_string();
        let again = [
            dispatch(&[0x1000]),
            dispatch(&[0x3000]),
            dispatch(&[0x5000]),
            dispatch(&[0x1800]),
        ];
        assert!(refused(&again).contains("names layer 0's cache while layer 2 is read"));
        let skipped = [dispatch(&[0x1000]), dispatch(&[0x5000])];
        assert!(refused(&skipped).contains("names layer 2's cache while layer 0 is read"));
        let two = [dispatch(&[0x1000, 0x3000])];
        assert!(refused(&two).contains("names two layers' caches"));
        let short = [dispatch(&[0x1000]), dispatch(&[0x4000])];
        assert!(refused(&short).contains("names 2 of its 3 attention layers' caches"));
    }
}
