// =============================================================================
// File: stream_plan.rs
// Description: The one plan of a step whose seats hold key/value blocks below the device (ADR-0069 B2, moved from NVIDIA's engine/kv_ring.rs and the planning half of engine/kv_stream.rs begin_step): which blocks of a step's rows are streamed, the window slot each is staged into, the tables the kernels read through, the copies in and the write-back as runs, and the step cut into rounds whose windows fit at once, a seat past the window attended in parts of whole splits.
// Example: let plan = KvStreamPlan::of(&rows, geometry, |len| split_of(len))?; for round in &plan.rounds { stage(&round.stage_in); attend(round.rows, round.part); }
// =============================================================================

//! **The same bytes, read from another place.** A block id at or past [`StreamGeometry::store_first`]
//! lives below the device (a host store, the disk tier); before an attention layer reads it, it is
//! staged into a slot of a bounded window (NVIDIA's ring, a unified device's window buffer) and the
//! kernel reads it through a table whose entry names the slot. A row's logical order, and so its
//! bits, are the resident run's. A block several rows hold is staged once; a block a step writes is
//! copied back after the layer.
//!
//! **Rounds.** A step's rows are cut into rounds: runs of consecutive rows, each seat's rows in one,
//! whose seats' distinct streamed blocks fit the window at once. A device stages a round's blocks,
//! runs the round (one command buffer on a device that cannot wait a host copy inside one), then the
//! next. **Parts.** A seat whose span alone is past the window is a run of rounds of its own, each a
//! part of the span holding whole splits of the seat's rows ([`SpanPart`]): a row's splits are attended
//! part by part, its partials kept until the last part combines them in the one ascending order, so
//! the bits are the resident run's whatever the window's size.
//!
//! **A function of the rows and the device's figures alone**, so every attention layer of a step
//! (and every rank of a tensor group) stages the same runs at its own base. The device's facts are
//! the geometry and its split rule (`split_of`, the positions one split of a row of that length
//! holds: NVIDIA's `paged_flash_decode_effective_split`, AMD's `fp8_split_rule`).

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

/// The row of a step that reads no streamed block.
pub const NOT_STREAMED: u32 = u32::MAX;

/// **The windows a device that reads ahead alternates between** (NVIDIA's two rings, AMD's two
/// banks): a step's loads ([`KvStreamPlan::load_of`]) are staged in their order, load `k` into
/// window [`KvStreamPlan::window_of`]`(k)` while load `k - 1` is attended out of the other, so a
/// load's copies run behind the compute before it. A window takes its next load's copies only once
/// its last reader has ended and the write-back of what that reader wrote is queued ahead of them.
/// A device with one window stages, attends and writes back each load in turn; the bits are the
/// same, the plan being a function of the rows alone.
pub const STREAM_WINDOWS: usize = 2;

/// **How a layer's window is cut**: ids below `resident_blocks` are read where they are, the window's
/// `window_slots` slots follow them in the table's id space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowGeometry {
    pub resident_blocks: u32,
    pub window_slots: u32,
}

impl WindowGeometry {
    /// The table entry of window slot `slot`.
    #[must_use]
    pub const fn slot_block(&self, slot: u32) -> u32 {
        self.resident_blocks + slot
    }
}

/// One row of a round: its block table, how many of its blocks the round reads, and the blocks it
/// writes.
#[derive(Clone, Copy, Debug)]
pub struct WindowRow<'a> {
    pub table: &'a [u32],
    pub used_blocks: usize,
    pub written: &'a Range<usize>,
}

/// A run of blocks one copy moves: `count` consecutive streamed block ids from `store_first` and the
/// consecutive window slots from `slot_first`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagedRun {
    pub store_first: u32,
    pub slot_first: u32,
    pub count: u32,
}

/// What a round stages: the tables the kernels read, the copies into the window and the write-back
/// out of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvWindowPlan {
    pub tables: Vec<Vec<u32>>,
    pub stage_in: Vec<StagedRun>,
    pub write_back: Vec<StagedRun>,
    pub staged_blocks: u32,
}

/// Why a step cannot be staged as asked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamRefusal {
    /// The round reads more distinct streamed blocks than the window has slots.
    WindowTooSmall { needed: usize, slots: u32 },
    /// A row's table is shorter than the blocks it reads, or it writes outside them.
    RowOutsideItsTable { row: usize },
    /// More rows than the device's window table holds.
    RowsPastTheTable { rows: usize, most: usize },
    /// A seat's rows are not consecutive in the step.
    SeatRowsApart { slot: u32 },
    /// A streamed step before the device made its window.
    NoWindow,
    /// A seat's span is past the window and the device attends no parts (or a split holds no block).
    SpanPastTheWindow {
        slot: u32,
        blocks: usize,
        slots: u32,
        split: u32,
    },
    /// A seat's span reaches past the entries a row of the window table holds.
    SpanPastTheTable {
        slot: u32,
        reach: usize,
        entries: usize,
    },
}

impl std::fmt::Display for StreamRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WindowTooSmall { needed, slots } => write!(
                formatter,
                "the ring cannot hold a round: {needed} distinct blocks past its {slots} slots"
            ),
            Self::RowOutsideItsTable { row } => write!(
                formatter,
                "a table row shorter than the row's blocks (row {row})"
            ),
            Self::RowsPastTheTable { rows, most } => write!(
                formatter,
                "a streamed step of {rows} rows past the ring table's {most}"
            ),
            Self::SeatRowsApart { slot } => write!(
                formatter,
                "seat {slot}'s rows are not consecutive in the streamed step"
            ),
            Self::NoWindow => {
                write!(
                    formatter,
                    "a streamed step before the streaming rings were made"
                )
            }
            Self::SpanPastTheWindow {
                slot,
                blocks,
                slots,
                split,
            } => write!(
                formatter,
                "seat {slot}'s step reads {blocks} blocks past the start of its ring span, more \
                 than the ring's {slots} slots: a span past the ring is attended in parts holding \
                 whole splits of {split} positions"
            ),
            Self::SpanPastTheTable {
                slot,
                reach,
                entries,
            } => write!(
                formatter,
                "seat {slot}'s ring span reaches block {reach}, past the ring table's {entries} \
                 entries a row"
            ),
        }
    }
}

/// Runs of consecutive ids that sit in consecutive slots, from `(id, slot)` pairs in ascending id
/// order.
fn runs(pairs: impl Iterator<Item = (u32, u32)>) -> Vec<StagedRun> {
    let mut runs: Vec<StagedRun> = Vec::new();
    for (id, slot) in pairs {
        match runs.last_mut() {
            Some(run)
                if run.store_first + run.count == id && run.slot_first + run.count == slot =>
            {
                run.count += 1;
            }
            _ => runs.push(StagedRun {
                store_first: id,
                slot_first: slot,
                count: 1,
            }),
        }
    }
    runs
}

/// **The staging of `rows` over `geometry`**: every distinct streamed block the rows read takes a
/// slot (ascending id, so consecutive ids take consecutive slots and one copy moves a run), the
/// tables' entries for those blocks name the slots, and the streamed blocks a row writes are copied
/// back once.
///
/// # Errors
/// More distinct streamed blocks than window slots, or a row whose table does not hold the blocks
/// it names.
pub fn window_plan(
    geometry: WindowGeometry,
    rows: &[WindowRow<'_>],
) -> Result<KvWindowPlan, StreamRefusal> {
    let mut staged = BTreeSet::new();
    let mut written = BTreeSet::new();
    for (index, row) in rows.iter().enumerate() {
        let outside = StreamRefusal::RowOutsideItsTable { row: index };
        let read = row.table.get(..row.used_blocks).ok_or(outside.clone())?;
        if row.written.start > row.written.end || row.written.end > row.used_blocks {
            return Err(outside);
        }
        let wrote = row.table.get(row.written.clone()).ok_or(outside)?;
        let streamed = |id: &&u32| **id >= geometry.resident_blocks;
        staged.extend(read.iter().filter(streamed).copied());
        written.extend(wrote.iter().filter(streamed).copied());
    }
    if staged.len() > geometry.window_slots as usize {
        return Err(StreamRefusal::WindowTooSmall {
            needed: staged.len(),
            slots: geometry.window_slots,
        });
    }
    let slots: BTreeMap<u32, u32> = staged
        .iter()
        .enumerate()
        .map(|(slot, id)| (*id, slot as u32))
        .collect();
    let tables = rows
        .iter()
        .map(|row| {
            row.table
                .iter()
                .enumerate()
                .map(|(at, id)| match slots.get(id) {
                    Some(slot) if at < row.used_blocks => geometry.slot_block(*slot),
                    _ => *id,
                })
                .collect()
        })
        .collect();
    Ok(KvWindowPlan {
        tables,
        stage_in: runs(slots.iter().map(|(id, slot)| (*id, *slot))),
        write_back: runs(
            written
                .iter()
                .filter_map(|id| slots.get(id).map(|slot| (*id, *slot))),
        ),
        staged_blocks: slots.len() as u32,
    })
}

/// One row of a step, as the plan needs it: its seat, its position and its seat's table.
#[derive(Clone, Copy, Debug)]
pub struct StreamRow<'a> {
    pub slot: u32,
    pub position: u32,
    pub table: &'a [u32],
}

/// **The device's figures a step is planned over.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamGeometry {
    /// The first block id that lives below the device (the block table's store base).
    pub store_first: u32,
    /// The positions a block holds.
    pub block_positions: u32,
    /// The window's slots, zero before the device made one.
    pub window_slots: u32,
    /// The rows a seat past the window steps at once at most (its partials are kept for every
    /// part), zero for a device that attends no parts.
    pub part_rows: u32,
    /// The entries a row of the window table holds.
    pub table_blocks: usize,
    /// The rows the window table holds.
    pub max_rows: usize,
}

/// **A part of one seat's streamed span**, a round of its own: the positions `[first, end)` of the
/// span it holds (whole splits of every row of the seat), and whether it is the span's first part
/// (its rows' queries are written, the resident span attended) or its last (the rows' keys and
/// values are written, their attention combined).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpanPart {
    pub first: u32,
    pub end: u32,
    pub is_first: bool,
    pub is_last: bool,
}

/// **One round of a step**: its rows `[rows.0, rows.1)`, the part of a seat's span it holds (a seat
/// whose span is past the window), the copies into the window and the write-back out of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Round {
    pub rows: (u32, u32),
    pub part: Option<SpanPart>,
    /// The first round of a seat's row group after its first: it reads the blocks the group before
    /// it wrote, so the load before it is written back before it is staged.
    pub fresh_group: bool,
    pub stage_in: Vec<StagedRun>,
    pub write_back: Vec<StagedRun>,
}

/// **What a step stages, from its seats' own tables.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvStreamPlan {
    /// A row of the pass: the position its seat's streamed span starts at ([`NOT_STREAMED`] for a
    /// seat wholly resident), a multiple of every split of the seat's rows in the step.
    pub stream_from: Vec<u32>,
    /// A row of the pass: the position its seat's streamed span ends at ([`NOT_STREAMED`] for a
    /// seat wholly resident). The seat's reach in whole blocks under [`KvStreamPlan::of`]; under
    /// [`KvStreamPlan::of_tail_in_place`] the first split boundary at or past the seat's last
    /// block below the device, where one lies before the reach: every block from there on is
    /// resident and the device attends it where it is, after the span's last part.
    pub stream_until: Vec<u32>,
    /// A row of the pass: the first split of its streamed span in the one-row decode attention
    /// ([`NOT_STREAMED`] for a resident row).
    pub decode_first_split: Vec<u32>,
    /// A row of the pass: its split in the one-row decode attention (of its own length).
    pub row_split: Vec<u32>,
    /// A row of the pass: the position it writes.
    pub row_position: Vec<u32>,
    /// The step's rounds, in order.
    pub rounds: Vec<Round>,
    /// **The window table**: `table_blocks` entries a row of the pass, a streamed row's entries from
    /// its span on naming the window slots of its round (slot indices, from zero), every other
    /// entry zero.
    pub table: Vec<u32>,
}

/// A cut of a step's rows into a round: its rows, its seats, the part it holds and whether it opens
/// a row group after the seat's first.
type Cut = (u32, u32, Vec<u32>, Option<SpanPart>, bool);

impl KvStreamPlan {
    /// **The step's load of round `round` of its `layer`-th attention layer**: loads run in this
    /// order, every round of a layer before the next layer's first, which is the order a device
    /// stages them in.
    #[must_use]
    pub const fn load_of(&self, layer: usize, round: usize) -> usize {
        layer * self.rounds.len() + round
    }

    /// **The attention layer and the round of load `load`** ([`Self::load_of`]'s inverse), `None`
    /// for a plan of no round.
    #[must_use]
    pub const fn layer_and_round_of(&self, load: usize) -> Option<(usize, usize)> {
        match self.rounds.len() {
            0 => None,
            rounds => Some((load / rounds, load % rounds)),
        }
    }

    /// **The window load `load` is staged into**, of [`STREAM_WINDOWS`]: consecutive loads never
    /// share one.
    #[must_use]
    pub const fn window_of(load: usize) -> usize {
        load % STREAM_WINDOWS
    }

    /// **Plans the step of `rows`** (each seat's rows consecutive, a seat's table the same in every
    /// row of it); `None` for a step no seat of which reads a streamed block. A seat whose blocks
    /// the step reads are all resident stages nothing; the streamed span of any other seat starts
    /// at the last block, at or before both the end of its resident prefix and the first block the
    /// step writes, that every split of its rows in the step divides, and every block from there on
    /// is in the window: a streamed block copied from where it lives, a resident one (a chunk across
    /// the resident prefix, a prefix that is not a whole number of splits) from the layer's pool,
    /// each written back where it lives.
    ///
    /// # Errors
    /// [`StreamRefusal`].
    pub fn of(
        rows: &[StreamRow<'_>],
        geometry: StreamGeometry,
        split_of: impl Fn(u32) -> u32,
    ) -> Result<Option<Self>, StreamRefusal> {
        Self::planned(rows, geometry, split_of, false)
    }

    /// **[`Self::of`] for a device that attends a seat's resident tail where it is** (the Apple
    /// GPU's served disk cell, 2026-11-23: the room road spills a seat's oldest blocks, so its
    /// resident prefix is empty and every card block after the disk blocks was copied into the
    /// window for every token, 103 MB beside the tier's 130). The streamed span of a seat ends at
    /// the first split boundary at or past its last block below the device
    /// ([`KvStreamPlan::stream_until`]); the blocks from there on are resident, take no slot, are
    /// staged by no round and are named by no entry of the window table: the device attends them
    /// through its own table of the seat after the span's last part, in the same splits, and
    /// writes the blocks the step writes there in place. A seat whose last block below the device
    /// lies in its last split has no tail and is planned as [`Self::of`] plans it.
    ///
    /// # Errors
    /// [`StreamRefusal`].
    pub fn of_tail_in_place(
        rows: &[StreamRow<'_>],
        geometry: StreamGeometry,
        split_of: impl Fn(u32) -> u32,
    ) -> Result<Option<Self>, StreamRefusal> {
        Self::planned(rows, geometry, split_of, true)
    }

    #[allow(clippy::too_many_lines)]
    fn planned(
        rows: &[StreamRow<'_>],
        geometry: StreamGeometry,
        split_of: impl Fn(u32) -> u32,
        tail_in_place: bool,
    ) -> Result<Option<Self>, StreamRefusal> {
        let block = geometry.block_positions.max(1);
        if rows.len() > geometry.max_rows {
            return Err(StreamRefusal::RowsPastTheTable {
                rows: rows.len(),
                most: geometry.max_rows,
            });
        }
        // each seat's first and last position in the step, and its table
        let mut seats: BTreeMap<u32, (u32, u32, &[u32])> = BTreeMap::new();
        for row in rows {
            let seat = seats
                .entry(row.slot)
                .or_insert((row.position, row.position, row.table));
            seat.0 = seat.0.min(row.position);
            seat.1 = seat.1.max(row.position);
        }
        // a streamed seat: the block its span starts at, its span's blocks and the range of them it
        // writes
        let mut spans: BTreeMap<u32, (u32, &[u32], Range<usize>)> = BTreeMap::new();
        for (index, (&slot, &(first, last, table))) in seats.iter().enumerate() {
            let len = last + 1;
            let used = (len as usize).div_ceil(block as usize);
            let ids = table
                .get(..used)
                .ok_or(StreamRefusal::RowOutsideItsTable { row: index })?;
            let lead = ids
                .iter()
                .take_while(|id| **id < geometry.store_first)
                .count() as u32;
            if lead as usize == used {
                continue;
            }
            // the span starts at a split of every row of the seat, at or before the first block the
            // step writes
            let split = split_of(len).max(1);
            let written_first = first / block;
            let from = lead.min(written_first) * block / split * split / block;
            // the tail attended in place: from the first split boundary at or past the seat's last
            // block below the device, where that boundary is a block's and lies before the reach
            let reach = used as u32;
            let until = ids
                .iter()
                .rposition(|id| *id >= geometry.store_first)
                .filter(|_| tail_in_place)
                .and_then(|last| {
                    let end = (last as u64 + 1) * u64::from(block);
                    let boundary = end.div_ceil(u64::from(split)) * u64::from(split);
                    (boundary % u64::from(block) == 0)
                        .then(|| u32::try_from(boundary / u64::from(block)).ok())
                        .flatten()
                })
                .filter(|until| *until < reach)
                .unwrap_or(reach);
            let span = ids.get(from as usize..until as usize).unwrap_or_default();
            let written = (written_first.clamp(from, until) - from) as usize..span.len();
            spans.insert(slot, (from, span, written));
        }
        if spans.is_empty() {
            return Ok(None);
        }
        let window_slots = geometry.window_slots;
        let part_rows = geometry.part_rows as usize;
        if window_slots == 0 {
            return Err(StreamRefusal::NoWindow);
        }
        // the rounds: runs of consecutive rows, each seat's rows in one, whose seats' distinct
        // streamed blocks fit the window; a seat whose span alone is past the window is a run of
        // rounds of its own, one a part of its span
        let mut cuts: Vec<Cut> = Vec::new();
        let mut holds = BTreeSet::new();
        let mut seen = BTreeSet::new();
        let mut at = 0;
        while let Some(head) = rows.get(at) {
            let slot = head.slot;
            let count = rows
                .get(at..)
                .unwrap_or_default()
                .iter()
                .take_while(|row| row.slot == slot)
                .count();
            if !seen.insert(slot) {
                return Err(StreamRefusal::SeatRowsApart { slot });
            }
            let span = spans.get(&slot);
            let blocks: BTreeSet<u32> = span
                .map(|(_, ids, _)| ids.iter().copied().collect())
                .unwrap_or_default();
            if let Some((from, ids, _)) = span
                && blocks.len() > window_slots as usize
            {
                let len = seats.get(&slot).map_or(0, |seat| seat.1) + 1;
                let split_blocks = split_of(len).max(1) / block;
                let part_blocks = window_slots
                    .checked_div(split_blocks)
                    .map_or(0, |splits| splits * split_blocks);
                // every row's partials of every split are kept until the last part: the seat's rows
                // are attended in row groups of at most `part_rows` rows, each through every part of
                // the span in turn (a row's bits are the same whatever the width of its pass)
                if part_rows == 0 || part_blocks == 0 {
                    return Err(StreamRefusal::SpanPastTheWindow {
                        slot,
                        blocks: blocks.len(),
                        slots: window_slots,
                        split: split_of(len),
                    });
                }
                let (start, end) = (*from, from + ids.len() as u32);
                let mut group = at;
                while group < at + count {
                    let group_end = (group + part_rows).min(at + count);
                    let mut first = start;
                    while first < end {
                        let last = (first + part_blocks).min(end);
                        cuts.push((
                            group as u32,
                            group_end as u32,
                            vec![slot],
                            Some(SpanPart {
                                first: first * block,
                                end: last * block,
                                is_first: first == start,
                                is_last: last == end,
                            }),
                            first == start && group > at,
                        ));
                        first = last;
                    }
                    group = group_end;
                }
                holds.clear();
                at += count;
                continue;
            }
            let open = cuts.last().is_some_and(|cut| cut.3.is_none());
            if !open || holds.union(&blocks).count() > window_slots as usize {
                holds.clear();
                cuts.push((at as u32, at as u32, Vec::new(), None, false));
            }
            holds.extend(blocks);
            if let Some(cut) = cuts.last_mut() {
                cut.1 = (at + count) as u32;
                cut.2.push(slot);
            }
            at += count;
        }
        let table_blocks = geometry.table_blocks;
        let mut table = vec![0_u32; table_blocks * rows.len()];
        let mut rounds = Vec::with_capacity(cuts.len());
        for (first, end, seats_of, part, fresh_group) in cuts {
            // a part's blocks of its seat's span, and the blocks of them the step writes
            let pieces: Vec<(u32, usize, &[u32], Range<usize>)> = seats_of
                .iter()
                .filter_map(|slot| spans.get(slot).map(|span| (*slot, span)))
                .map(|(slot, (from, ids, written))| {
                    let (lo, hi) = part.map_or((0, ids.len()), |part| {
                        (
                            (part.first / block - from) as usize,
                            (part.end / block - from) as usize,
                        )
                    });
                    let written = written.start.clamp(lo, hi) - lo..written.end.clamp(lo, hi) - lo;
                    (
                        slot,
                        *from as usize + lo,
                        ids.get(lo..hi).unwrap_or_default(),
                        written,
                    )
                })
                .collect();
            let window_rows: Vec<WindowRow<'_>> = pieces
                .iter()
                .map(|(_, _, ids, written)| WindowRow {
                    table: ids,
                    used_blocks: ids.len(),
                    written,
                })
                .collect();
            let staged = window_plan(
                WindowGeometry {
                    resident_blocks: 0,
                    window_slots,
                },
                &window_rows,
            )?;
            let tables: BTreeMap<u32, (usize, &Vec<u32>)> = pieces
                .iter()
                .zip(&staged.tables)
                .map(|((slot, from, _, _), slots)| (*slot, (*from, slots)))
                .collect();
            for (index, row) in rows
                .iter()
                .enumerate()
                .take(end as usize)
                .skip(first as usize)
            {
                if let Some((from, slots)) = tables.get(&row.slot) {
                    let refused = StreamRefusal::SpanPastTheTable {
                        slot: row.slot,
                        reach: from + slots.len(),
                        entries: table_blocks,
                    };
                    if from + slots.len() > table_blocks {
                        return Err(refused);
                    }
                    let at = index * table_blocks + from;
                    table
                        .get_mut(at..at + slots.len())
                        .ok_or(refused)?
                        .copy_from_slice(slots);
                }
            }
            rounds.push(Round {
                rows: (first, end),
                part,
                fresh_group,
                stage_in: staged.stage_in,
                write_back: staged.write_back,
            });
        }
        let mut stream_from = Vec::with_capacity(rows.len());
        let mut stream_until = Vec::with_capacity(rows.len());
        let mut decode_first_split = Vec::with_capacity(rows.len());
        let row_split: Vec<u32> = rows.iter().map(|row| split_of(row.position + 1)).collect();
        let row_position: Vec<u32> = rows.iter().map(|row| row.position).collect();
        for row in rows {
            match spans.get(&row.slot) {
                Some((from, ids, _)) => {
                    stream_from.push(from * block);
                    stream_until.push((from + ids.len() as u32) * block);
                    decode_first_split.push(from * block / split_of(row.position + 1).max(1));
                }
                None => {
                    stream_from.push(NOT_STREAMED);
                    stream_until.push(NOT_STREAMED);
                    decode_first_split.push(NOT_STREAMED);
                }
            }
        }
        Ok(Some(Self {
            stream_from,
            stream_until,
            decode_first_split,
            row_split,
            row_position,
            rounds,
            table,
        }))
    }
}
