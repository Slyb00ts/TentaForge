// =============================================================================
// File: nano_attention.rs
// Description: Nano's sparse attention over the seats of one card, whose cache rows lie in blocks of a shared pool.
// Example: attention.stage(&[runs], order, blocks, uploads)?; attention.store(&planes, &cache)?; attention.run(places, index, &cache)?;
// =============================================================================

use crate::driver::{Arg, Card, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nemochonk::sparse::partial::units::{
    nano_row_attend, nano_row_attend_grid,
};
use crate::emitter::kernels::nemochonk::sparse::partial::whole::{
    TILE_PEAKS, TILE_SCORES, nano_row_grids, nano_row_scores, nano_row_sums,
};
use crate::emitter::kernels::nemochonk::sparse::tops::{first_top, scored, tiled};
use crate::emitter::kernels::nemochonk::sparse::units::{index_units, index_units_grid};
use crate::emitter::kernels::nemochonk::sparse::{
    cache_rows, cache_rows_grid, fold, fold_grid, index_pick, index_pick_grid, index_scan,
    index_scan_grid, long_index_pick,
};
use crate::emitter::kernels::nemochonk::{CACHE_BLOCK, nano_partial, nano_partial_grid};
use crate::emitter::{EmitError, PtxKernel};
use crate::engine::{EngineError, target_of};
use crate::kernel::Target;
use crate::row_staging::Uploads;
use std::ops::Range;
use std::sync::Arc;
use tenta_pool_runtime::head_drafts::{READ_ROWS, first_seen};

/// Bytes of a row's queries, sixteen heads of 256 FP32 values.
const QUERY: usize = 4096 * 4;
const HEADS: usize = QUERY / (256 * 4);
/// Positions that a row reads at the most. One that sees more picks them by its index.
pub(crate) const PICKS: usize = 2048;
/// Bytes of the longest list of a row.
const LIST: usize = 4 * PICKS;
/// Bytes of one row's index queries, and of their weights.
const INDEX_QUERY: usize = 512 * 4;
const INDEX_WEIGHT: usize = 4 * 4;
/// Bytes that a pass of one row leaves for a tile of 32 positions: the sums of its heads, their peaks and their masses.
const RECORDS: usize = HEADS * (256 + 2) * 4;
/// Bytes of a row in the uploads of a pass: its lane, its reach, its cache row and its fault word.
const LANE: usize = 16;
const REACH: usize = 16;
const PLACE: usize = 4;
const FAULT: usize = 4;
/// Bytes of the peak and the mass of every head of a row.
const SLICES: usize = HEADS * 8;
/// Most rows of a group whose tiles run side by side over the card and are folded behind it. Up to there that is faster than
/// a block for each row, which walks its tiles one after the other and takes as long for one row as for many.
const SIDE_BY_SIDE: usize = 8;
/// Positions of a block of the pool.
pub(crate) const POSITIONS: usize = CACHE_BLOCK as usize;
/// Bytes of a cache row in the planes of the keys, the values and the index.
const WIDTHS: [usize; 3] = [256, 256, 128];
/// Bytes that the three planes of one layer take of a block of the pool.
pub(crate) const LAYER_BLOCK: usize = (WIDTHS[0] + WIDTHS[1] + WIDTHS[2]) * POSITIONS;

fn invalid() -> EngineError {
    EngineError::from("invalid Nano sparse input")
}

fn error(e: impl std::fmt::Display) -> EngineError {
    EngineError(e.to_string())
}

fn words(x: &[u32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Normalize one row of the index in binary64: its mean and its variance are summed in the order of the row. It defines the bits
/// of the programs of `index_norm`.
#[cfg(test)]
pub(crate) fn normalize(x: &[f32], gain: &[f32], bias: &[f32]) -> Result<Vec<f32>, EngineError> {
    if x.is_empty() || x.len() != gain.len() || x.len() != bias.len() {
        return Err("invalid Nano sparse input".into());
    }
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / x.len() as f64;
    let var = x
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / x.len() as f64;
    let denom = (var + 1e-6).sqrt();
    Ok(x.iter()
        .zip(gain)
        .zip(bias)
        .map(|((&a, &g), &b)| ((f64::from(a) - mean) / denom * f64::from(g) + f64::from(b)) as f32)
        .collect())
}

/// Tiles of a row that sees `visible` positions.
fn tiles(visible: usize) -> usize {
    visible.min(PICKS).div_ceil(32)
}

/// The planes of one layer in the blocks of a pool: the keys, the values and the index.
pub(crate) struct CachePlanes<'a> {
    planes: [DeviceView<'a>; 3],
    /// Bytes from a block of the pool to the next.
    block: usize,
}

impl<'a> CachePlanes<'a> {
    /// The planes of the `layer`-th sparse layer of a pool whose blocks hold `layers` of them.
    pub(crate) fn of(
        pool: &'a DeviceBuffer,
        [layer, layers]: [usize; 2],
    ) -> Result<Self, EngineError> {
        let block = layers * LAYER_BLOCK;
        let mut at = layer * LAYER_BLOCK;
        if layer >= layers || pool.len() < block {
            return Err(invalid());
        }
        let mut plane = |width: usize| {
            let view = pool.view(at, pool.len() - at);
            at += width * POSITIONS;
            view
        };
        let planes = [plane(WIDTHS[0])?, plane(WIDTHS[1])?, plane(WIDTHS[2])?];
        Ok(Self { planes, block })
    }
}

/// Consecutive rows of one seat in a pass.
#[derive(Clone, Copy)]
pub(crate) struct SeatRun {
    pub(crate) seat: usize,
    /// The position of its first row.
    pub(crate) first: usize,
    pub(crate) rows: usize,
}

/// The index scores of the rows of one seat in a group.
struct Scan {
    /// The rows of the group.
    rows: Range<usize>,
    seat: usize,
    /// The positions that its last row sees.
    visible: usize,
    /// Its first score, behind the lists of the group.
    at: usize,
}

/// Rows of a pass that share their launches and the room of the answers.
struct Group {
    /// The rows of the pass.
    rows: Range<usize>,
    lanes: Vec<[u32; 4]>,
    /// Rows that pick, each with a list at the start of the answers.
    picks: usize,
    scans: Vec<Scan>,
}

/// How the rows of a pass attend. A row's bits are those of its order, whatever pass it is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RowOrder {
    /// As a decode row does, and a prompt row under the exact plan.
    Tiles,
    /// As a prompt row under the coded plan does, on the FP16 matrix units. It leaves no scores behind.
    Units,
}

impl RowOrder {
    /// The bytes that a tile of a row leaves in the room of the answers.
    const fn leaves(self) -> usize {
        match self {
            Self::Tiles => TILE_SCORES + TILE_PEAKS,
            Self::Units => 0,
        }
    }
}

/// How many of the rows that see `visible` positions share one group, whose lists and scores take at most `room` bytes. One
/// row always fits. The groups of a pass share its work evenly, and one of many rows is a multiple of the `blocks` that run
/// side by side. The last group keeps all of its rows, even if they are no such multiple. The cut never moves a row's bits.
fn gathered(visible: &[usize], room: usize, blocks: usize, order: RowOrder) -> usize {
    let list = |n: usize| if n > PICKS { LIST } else { 0 };
    let work = |n: usize| tiles(n) * order.leaves() + list(n);
    let rest: usize = visible.iter().copied().map(work).sum();
    let share = rest.div_ceil(rest.div_ceil(room).max(1));
    let [mut used, mut lists, mut closed, mut count] = [0; 4];
    // The rows of the last scan and what its last row sees.
    let mut scan = [0; 2];
    for &n in visible {
        // The index scores of the group lie behind its lists too, the rows of a scan as far apart as its last one sees. The
        // next position goes on with the scan before, also where it is another seat's, which only counts too much.
        let [rows, last] = scan;
        let picks = usize::from(n > PICKS);
        let (before, rows) = if rows > 0 && n == last + 1 {
            (closed, rows + 1)
        } else {
            (closed + rows * scored(last), picks)
        };
        let words = before + rows * scored(n);
        let needs = (used + work(n)).max(lists + picks * LIST + 4 * words);
        // A group stops at its share on a full launch, so that no rows of the share are cut off again.
        let shared = used > 0 && used >= share && (blocks == 0 || count % blocks == 0);
        if count > 0 && (shared || needs > room) {
            break;
        }
        used += work(n);
        lists += picks * LIST;
        (closed, scan) = (before, [rows, n]);
        count += 1;
    }
    if blocks > 0 && count > blocks && count < visible.len() {
        count -= count % blocks;
    }
    count
}

/// What the list, the index scores and the records of a row that sees `visible` positions take, where it is alone in its group.
fn alone(visible: usize) -> usize {
    let [list, scores] = if visible > PICKS {
        [LIST, 4 * scored(visible)]
    } else {
        [0; 2]
    };
    list + scores.max(tiles(visible) * RECORDS)
}

/// The room that the groups of a pass share. [`group_of`] cuts a pass so that no group of it asks for more, whatever its
/// rows are, as long as each of them has room alone. So the host knows before a pass has any effect that it runs.
#[derive(Clone, Copy)]
pub(crate) struct AnswerRoom {
    window: usize,
    ring: bool,
    bytes: usize,
}

impl AnswerRoom {
    /// No room for any row, on no card.
    #[cfg(test)]
    pub(crate) const NONE: Self = Self {
        window: 0,
        ring: false,
        bytes: 0,
    };

    /// Whether a row can see more positions than it attends to, so that some rows pick.
    pub(crate) const fn picks(&self) -> bool {
        self.window > PICKS
    }

    /// Whether consecutive rows of a seat from position `first` on have their room. The last one asks for the most.
    pub(crate) fn takes(&self, first: usize, rows: usize) -> bool {
        let end = first.checked_add(rows).filter(|_| rows > 0);
        let end = end.filter(|&end| self.ring || end <= self.window);
        end.is_some_and(|end| alone(end.min(self.window)) <= self.bytes)
    }
}

/// The scores of a group behind its lists.
struct Laid {
    scans: Vec<Scan>,
    /// Where the scores of each row begin, and where its tops do.
    starts: Vec<[usize; 2]>,
    /// What the group takes of the room.
    bytes: usize,
}

/// Lay out a group of rows, each a seat and the positions that it sees: the rows of a seat lie as far apart as the last of
/// them sees.
fn laid(group: &[(usize, usize)], order: RowOrder) -> Laid {
    let mut scans: Vec<Scan> = Vec::new();
    let [mut lists, mut used] = [0; 2];
    for (row, &(seat, visible)) in group.iter().enumerate() {
        used += tiles(visible) * order.leaves();
        if visible <= PICKS {
            continue;
        }
        lists += LIST;
        match scans.last_mut() {
            Some(scan) if scan.seat == seat && scan.rows.end == row => {
                scan.rows.end += 1;
                scan.visible = visible;
            }
            _ => scans.push(Scan {
                rows: row..row + 1,
                seat,
                visible,
                at: 0,
            }),
        }
    }
    let mut starts = vec![[0; 2]; group.len()];
    let mut words = 0;
    for scan in &mut scans {
        let stride = scored(scan.visible);
        scan.at = words;
        words += scan.rows.len() * stride;
        for (i, row) in scan.rows.clone().enumerate() {
            let start = scan.at + i * stride;
            let top = if tiled(scan.visible) {
                start + first_top(scan.visible)
            } else {
                0
            };
            starts[row] = [start, top];
        }
    }
    Laid {
        scans,
        starts,
        bytes: lists + used.max(4 * words),
    }
}

/// The first `count` of `rows` as one group, or fewer where they do not fit in `room` bytes. `None` where one row does not.
/// [`gathered`] counts so that all of them do, and a count that is wrong costs a pass some width and no request its answer.
fn group_of(
    rows: &[(usize, usize)],
    mut count: usize,
    room: usize,
    order: RowOrder,
) -> Option<(usize, Laid)> {
    loop {
        let laid = laid(&rows[..count], order);
        if laid.bytes <= room {
            return Some((count, laid));
        }
        if count <= 1 {
            return None;
        }
        count = count.div_ceil(2);
    }
}

/// What the seats of a card may ask of its attention.
#[derive(Clone, Copy)]
pub(crate) struct AttentionShape {
    pub(crate) seats: usize,
    /// The most positions of a seat.
    pub(crate) window: usize,
    /// The most rows of a slice of a pass, and the most slices.
    pub(crate) rows: usize,
    pub(crate) slices: usize,
    /// The rows of a widest prefix whose answers fit together.
    pub(crate) lanes: usize,
    /// The most bytes that answers have together, where those of one row take no more: rows that do not fit take turns.
    pub(crate) most: usize,
    /// Whether the rows of a seat begin again from its first position behind the last one, in a window of [`READ_ROWS`]. Then a
    /// row sees those before it from [`first_seen`] on, round the ring.
    pub(crate) ring: bool,
    /// Whether a pass may ask for [`RowOrder::Units`].
    pub(crate) units: bool,
    /// Keep a slice's chosen positions while the next group reuses the scores. Only the wide single-card pass pays for this.
    pub(crate) collect: bool,
}

impl AttentionShape {
    /// Bytes of the list of a seat's first positions. A ring's lies there twice in a row, so that the positions of a row which
    /// go round it lie behind each other too.
    const fn list(self) -> usize {
        if self.ring { 2 * LIST } else { LIST }
    }
}

/// Where each part of the work starts. A list names cache rows, and every list lies in the work: the first positions of
/// each seat, and the picks of a group at the start of the answers.
#[derive(Clone, Copy)]
struct Places {
    /// Bytes from what one slice sends to what the next one does.
    sent: usize,
    faults: usize,
    slices: usize,
    heads: usize,
    tables: usize,
    /// Bytes of a seat's table, a word for each block of its window.
    table: usize,
    answers: usize,
    room: usize,
    /// Rows whose tile records fit side by side even at the end of the window.
    parallel: usize,
    /// Bytes for one list per row when a single launch reads all the groups. Slices take turns in this space.
    saved: usize,
}

impl Places {
    fn of(shape: AttentionShape) -> Self {
        let AttentionShape {
            seats,
            window,
            rows,
            slices,
            lanes,
            most,
            ..
        } = shape;
        // What a slice sends lies packed at its place at the start: its lanes, then their reach, then the cache rows.
        let sent = ((LANE + REACH + PLACE) * rows).next_multiple_of(16);
        let faults = slices * sent;
        let slices = (faults + FAULT * rows * slices).next_multiple_of(16);
        let heads = slices + SLICES * SIDE_BY_SIDE;
        let tables = heads + seats * shape.list();
        let table = 4 * window.div_ceil(POSITIONS);
        let answers = (tables + seats * table).next_multiple_of(256);
        let one = LIST + (4 * scored(window)).max(tiles(window) * RECORDS);
        let room = (lanes * one).min(most.max(one));
        Self {
            sent,
            faults,
            slices,
            heads,
            tables,
            table,
            answers,
            room,
            parallel: SIDE_BY_SIDE.min(room / one),
            saved: if shape.collect && shape.units {
                rows * LIST
            } else {
                0
            },
        }
    }

    const fn bytes(&self) -> usize {
        self.answers + self.saved + self.room
    }

    fn collects(self, order: RowOrder) -> bool {
        self.saved != 0 && order == RowOrder::Units
    }

    /// A collected group starts at its first row. Gaps left by rows that need no picks keep the offset local to the group.
    fn lists(self, order: RowOrder, first: usize) -> usize {
        self.answers
            + if self.collects(order) {
                first * LIST
            } else {
                0
            }
    }

    /// A scan can overwrite the preceding scores, but never a list that a later launch will read.
    fn scores(self, order: RowOrder, picks: usize) -> usize {
        self.answers
            + if self.collects(order) {
                self.saved
            } else {
                picks * LIST
            }
    }
}

/// Card memory of the attention of `shape`.
pub(crate) fn work(shape: AttentionShape) -> usize {
    Places::of(shape).bytes()
}

/// The two parts of that memory: what the attention keeps from one launch to the next, and behind it the room of a launch's answers.
pub(crate) fn work_parts(shape: AttentionShape) -> [usize; 2] {
    let at = Places::of(shape);
    [at.answers, at.saved + at.room]
}

struct Programs {
    store: Arc<LoadedKernel>,
    scan: Arc<LoadedKernel>,
    /// The picks of rows that all see few positions, and of any rows, for the same bits.
    picks: [Arc<LoadedKernel>; 2],
    /// A few rows: the records of their tiles, and their folds.
    few: [Arc<LoadedKernel>; 2],
    /// More rows, for the same bits: their scores, and their sums.
    rows: [Arc<LoadedKernel>; 2],
    /// Any rows in the order of the units, and before that the index scores of those that pick.
    units: Option<[Arc<LoadedKernel>; 2]>,
    /// The target that they were built for.
    target: Target,
}

/// Rows of a staged pass that go through a layer together.
struct Slice {
    /// Its first row in the pass.
    first: usize,
    rows: usize,
    groups: Vec<Group>,
    /// All lanes in their original order, for one attention launch after the scans of the slice.
    whole: Option<Group>,
    /// The runs of its rows that pick.
    picking: Vec<Range<usize>>,
}

/// Where the scores of a real text's rows lie beside the test models.
#[cfg(test)]
pub(crate) const REAL_ROWS: &str = "nano-sparse-scores/mxfp4-30k-100k-200k.bin";

/// Every pick of a card test is compared with a walk of the host over all scores of its row, while the test asks for it.
#[cfg(test)]
pub(crate) mod checked {
    use super::{EngineError, Group, LIST, POSITIONS, SeatAttention, scored};
    use crate::driver::DeviceView;
    use std::sync::Mutex;
    use tenta_tensor_parallel::nemochonk::selected_positions;

    static COMPARED: Mutex<Option<usize>> = Mutex::new(None);
    /// Rows of scores that were compared, one of every eleven scans: how many positions each sees, then their scores.
    static REAL: Mutex<Vec<u8>> = Mutex::new(Vec::new());

    /// Leave the rows that were compared so far for the tests of the pick alone, unless the machine has some.
    pub(crate) fn keep_real_rows() {
        let path = tenta_test_models::path(super::REAL_ROWS);
        let rows = std::mem::take(&mut *REAL.lock().unwrap());
        if !std::path::Path::new(&path).exists() {
            std::fs::create_dir_all(std::path::Path::new(&path).parent().unwrap()).unwrap();
            std::fs::write(path, rows).unwrap();
        }
    }

    /// Compare the picks that are launched while `work` runs. The rows that were compared are the second answer.
    pub(crate) fn with<R>(work: impl FnOnce() -> R) -> (R, usize) {
        *COMPARED.lock().unwrap() = Some(0);
        let done = work();
        (done, COMPARED.lock().unwrap().take().unwrap())
    }

    fn words(view: &DeviceView<'_>) -> Result<Vec<u32>, EngineError> {
        let mut bytes = vec![0; view.len()];
        view.read(&mut bytes)?;
        let words = bytes.as_chunks::<4>().0.iter();
        Ok(words.map(|word| u32::from_le_bytes(*word)).collect())
    }

    /// The first, the middle and the last row of every seat in the group.
    pub(super) fn check(own: &SeatAttention, group: &Group) -> Result<(), EngineError> {
        let mut compared = COMPARED.lock().unwrap();
        let Some(compared) = compared.as_mut() else {
            return Ok(());
        };
        let mut lists = own.at.lists(own.order, group.rows.start);
        for scan in &group.scans {
            let rows = scan.rows.len();
            let mut some = vec![0, rows / 2, rows - 1];
            some.dedup();
            for row in some {
                let visible = scan.visible - (rows - 1 - row);
                let at = own.listed(group) + 4 * (scan.at + row * scored(scan.visible));
                let scores = words(&own.work.view(at, 4 * visible)?)?;
                if row == rows / 2 && (*compared / 3).is_multiple_of(11) {
                    let words = [visible as u32].into_iter().chain(scores.iter().copied());
                    let mut real = REAL.lock().unwrap();
                    real.extend(words.flat_map(u32::to_le_bytes));
                }
                let scores: Vec<_> = scores.into_iter().map(f32::from_bits).collect();
                let expected = selected_positions(&[&scores], visible);
                let expected = expected.map_err(super::error)?;
                let table = &own.tables[scan.seat];
                let slot =
                    |p: usize| table[p / POSITIONS] * POSITIONS as u32 + (p % POSITIONS) as u32;
                let found = words(&own.work.view(lists + row * LIST, LIST)?)?;
                if !expected.into_iter().map(slot).eq(found) {
                    return Err(format!("other picks, row {row} of {rows}, {visible} seen").into());
                }
                *compared += 1;
            }
            lists += rows * LIST;
        }
        Ok(())
    }
}

/// The attention of a card that holds every position of its seats. No row crosses to the host.
pub(crate) struct SeatAttention {
    programs: Programs,
    work: DeviceBuffer,
    shape: AttentionShape,
    at: Places,
    /// The blocks of each seat in the order of its positions, as the card has them.
    tables: Vec<Vec<u32>>,
    /// Blocks that the card runs side by side at the least, one on each of its processors.
    side_by_side: usize,
    /// The slices of the staged pass, the one whose rows the next launches take, and how they attend.
    staged: Vec<Slice>,
    on: usize,
    order: RowOrder,
}

impl SeatAttention {
    pub(crate) fn bind(card: &Arc<Card>, shape: AttentionShape) -> Result<Self, EngineError> {
        Self::bind_over(card.alloc(work(shape))?, shape)
    }

    /// The attention over memory of its owner, of [`work_parts`] at least. Others may use the second part while no launch runs.
    pub(crate) fn bind_over(
        work: DeviceBuffer,
        shape: AttentionShape,
    ) -> Result<Self, EngineError> {
        let card = &Arc::clone(work.card());
        if [
            shape.seats,
            shape.window,
            shape.rows,
            shape.slices,
            shape.lanes,
        ]
        .contains(&0)
            || shape.ring && (shape.window, READ_ROWS) != (READ_ROWS, PICKS)
        {
            return Err(invalid());
        }
        let modules = ModuleMap::new();
        let target = target_of(card)?;
        let load = |build: fn(Target) -> Result<PtxKernel, EmitError>| {
            let kernel = build(target).map_err(|e| EngineError(format!("{e:?}")))?;
            let loaded = modules.load(card, &kernel.descriptor, &kernel.image);
            loaded.map_err(error)
        };
        let at = Places::of(shape);
        if work.len() < at.bytes() {
            return Err(invalid());
        }
        work.view(0, at.answers)?.fill(0)?;
        Ok(Self {
            programs: Programs {
                store: load(cache_rows)?,
                scan: load(index_scan)?,
                picks: [load(index_pick)?, load(long_index_pick)?],
                few: [load(|target| nano_partial(target, false))?, load(fold)?],
                rows: [load(nano_row_scores)?, load(nano_row_sums)?],
                units: if shape.units {
                    Some([load(nano_row_attend)?, load(index_units)?])
                } else {
                    None
                },
                target,
            },
            work,
            shape,
            at,
            tables: vec![Vec::new(); shape.seats],
            side_by_side: card.info().multiprocessors as usize,
            staged: Vec::new(),
            on: 0,
            order: RowOrder::Tiles,
        })
    }

    /// Name the blocks of a seat, in the order of its positions. Only what changes goes to the card, behind the passes that
    /// were queued before.
    pub(crate) fn place_seat(
        &mut self,
        seat: usize,
        blocks: &[u32],
        uploads: &mut Uploads,
    ) -> Result<(), EngineError> {
        let known = self.tables.get(seat).ok_or_else(invalid)?;
        if 4 * blocks.len() > self.at.table {
            return Err(invalid());
        }
        let same = known.iter().zip(blocks).take_while(|(a, b)| a == b).count();
        let news = &blocks[same..];
        if !news.is_empty() {
            let table = self.at.tables + seat * self.at.table + 4 * same;
            uploads.put(&self.work.view(table, 4 * news.len())?, &words(news))?;
            let first = PICKS / POSITIONS;
            let listed = &blocks[same.min(first)..blocks.len().min(first)];
            let rows = listed
                .iter()
                .flat_map(|block| (0..CACHE_BLOCK).map(move |slot| block * CACHE_BLOCK + slot));
            let rows = words(&rows.collect::<Vec<_>>());
            if !rows.is_empty() {
                let list = self.shape.list();
                let at = self.at.heads + seat * list + 4 * same * POSITIONS;
                for lap in (0..list).step_by(LIST) {
                    uploads.put(&self.work.view(at + lap, rows.len())?, &rows)?;
                }
            }
        }
        let table = &mut self.tables[seat];
        table.truncate(same);
        table.extend(news);
        Ok(())
    }

    /// What the host asks before a pass has any effect.
    pub(crate) const fn room(&self) -> AnswerRoom {
        AnswerRoom {
            window: self.shape.window,
            ring: self.shape.ring,
            bytes: self.at.room,
        }
    }

    /// The positions of a seat that have their blocks.
    pub(crate) fn placed(&self, seat: usize) -> usize {
        self.tables
            .get(seat)
            .map_or(0, |table| table.len() * POSITIONS)
    }

    /// Lay out a pass over the seats' rows, those of one slice behind those of another, and send what every sparse layer of
    /// it reads. Every position up to the last row of a run has its block, one of the first `blocks` of the pool. Call it
    /// before the pass queues anything. Its launches begin with the first slice.
    pub(crate) fn stage(
        &mut self,
        slices: &[Vec<SeatRun>],
        order: RowOrder,
        blocks: usize,
        uploads: &mut Uploads,
    ) -> Result<(), EngineError> {
        let ready = order == RowOrder::Tiles || self.programs.units.is_some();
        if !ready || !(1..=self.shape.slices).contains(&slices.len()) {
            return Err(invalid());
        }
        let mut staged: Vec<Slice> = Vec::with_capacity(slices.len());
        for (own, runs) in slices.iter().enumerate() {
            let first = staged.last().map_or(0, |slice| slice.first + slice.rows);
            staged.push(self.lay_out((own, first), (runs, order), blocks, uploads)?);
        }
        (self.staged, self.on, self.order) = (staged, 0, order);
        Ok(())
    }

    /// Let the next launches take the rows of another slice of the staged pass, and answer which rows of the pass they are.
    pub(crate) fn on_slice(&mut self, slice: usize) -> Result<Range<usize>, EngineError> {
        let own = self.staged.get(slice).ok_or_else(invalid)?;
        self.on = slice;
        Ok(own.first..own.first + own.rows)
    }

    /// The slice whose rows the launches take.
    fn own(&self) -> Result<&Slice, EngineError> {
        self.staged.get(self.on).ok_or_else(invalid)
    }

    /// Where what the slice sent begins.
    const fn sent(&self) -> usize {
        self.on * self.at.sent
    }

    /// Lay out the `slice`-th slice of a pass, whose first row is the pass's `first`.
    fn lay_out(
        &self,
        (slice, first): (usize, usize),
        (runs, order): (&[SeatRun], RowOrder),
        blocks: usize,
        uploads: &mut Uploads,
    ) -> Result<Slice, EngineError> {
        let mut rows = Vec::new();
        let mut from = Vec::new();
        let mut cached = Vec::new();
        for run in runs {
            let AttentionShape { window, ring, .. } = self.shape;
            let end = run.first.checked_add(run.rows).filter(|_| run.rows > 0);
            let end = end.filter(|&end| ring || end <= window);
            let end = end.ok_or_else(invalid)?;
            let table = self.tables.get(run.seat).ok_or_else(invalid)?;
            let held = table.get(..end.min(window).div_ceil(POSITIONS));
            let held = held.ok_or_else(invalid)?;
            if held.iter().any(|&block| block as usize >= blocks) {
                return Err(invalid());
            }
            for position in run.first..end {
                let first = if ring { first_seen(position) } else { 0 };
                rows.push((run.seat, position + 1 - first));
                from.push(first % window);
                let position = position % window;
                let slot = (position % POSITIONS) as u32;
                cached.push(held[position / POSITIONS] * CACHE_BLOCK + slot);
            }
        }
        if rows.is_empty() || rows.len() > self.shape.rows {
            return Err(invalid());
        }
        let seen: Vec<_> = rows.iter().map(|(_, visible)| *visible).collect();
        let cap = u32::try_from(blocks * POSITIONS).map_err(error)?;
        let mut groups = Vec::new();
        let mut reach = Vec::with_capacity(rows.len());
        let collect = self.at.collects(order);
        // The record offset is relative to the attention launch, which may span several scan groups.
        let mut earlier = 0;
        let mut done = 0;
        while done < rows.len() {
            let count = gathered(&seen[done..], self.at.room, self.side_by_side, order);
            let group = group_of(&rows[done..], count, self.at.room, order);
            let (count, laid) = group.ok_or_else(invalid)?;
            let mut lanes = Vec::with_capacity(count);
            let (mut records, mut picks) = (earlier, 0);
            let lists = self.at.lists(order, done);
            let own = rows[done..done + count].iter().zip(&from[done..]);
            for ((&(seat, visible), first), [start, top]) in own.zip(laid.starts) {
                let selected = visible.min(PICKS);
                let list = if visible > PICKS {
                    picks += 1;
                    lists + (picks - 1) * LIST
                } else {
                    self.at.heads + seat * self.shape.list() + 4 * first
                };
                lanes.push([selected, cap as usize, list / 4, records].map(|n| n as u32));
                records += HEADS * selected.div_ceil(32);
                let table = (self.at.tables + seat * self.at.table) / 4;
                reach.push([visible, table, start, top].map(|n| n as u32));
            }
            if collect {
                earlier = records;
            }
            groups.push(Group {
                rows: done..done + count,
                lanes,
                picks,
                scans: laid.scans,
            });
            done += count;
        }
        let lanes: Vec<_> = groups
            .iter()
            .flat_map(|group| &group.lanes)
            .copied()
            .collect();
        let sent = words(&[lanes.as_flattened(), reach.as_flattened(), &cached].concat());
        let place = self.work.view(slice * self.at.sent, sent.len())?;
        uploads.put(&place, &sent)?;
        let mut picking: Vec<Range<usize>> = Vec::new();
        for (row, _) in seen.iter().enumerate().filter(|(_, n)| **n > PICKS) {
            match picking.last_mut() {
                Some(range) if range.end == row => range.end += 1,
                _ => picking.push(row..row + 1),
            }
        }
        Ok(Slice {
            first,
            rows: rows.len(),
            groups,
            whole: collect.then_some(Group {
                rows: 0..rows.len(),
                lanes,
                picks: 0,
                scans: Vec::new(),
            }),
            picking,
        })
    }

    /// The rows of the slice.
    pub(crate) fn rows(&self) -> usize {
        self.own().map_or(0, |own| own.rows)
    }

    /// The runs of rows whose index picks their positions.
    pub(crate) fn picking(&self) -> &[Range<usize>] {
        self.own().map_or(&[], |own| &own.picking)
    }

    /// Where the words of some rows of a pass lie.
    fn words_of(&self, rows: Range<usize>) -> Result<[usize; 2], EngineError> {
        if rows.end > self.shape.rows * self.shape.slices {
            return Err(invalid());
        }
        Ok([self.at.faults + FAULT * rows.start, FAULT * rows.len()])
    }

    /// A word for each of some rows of the slice, raised by a value of the row that no definition admits.
    pub(crate) fn faults(&self, rows: Range<usize>) -> Result<DeviceView<'_>, EngineError> {
        let first = self.own().map_or(0, |own| own.first);
        let [at, bytes] = self.words_of(first + rows.start..first + rows.end)?;
        Ok(self.work.view(at, bytes)?)
    }

    /// The words of some rows of the whole pass, for an owner of their own. The attention outlives it.
    pub(crate) fn fault_words(&self, rows: Range<usize>) -> Result<DeviceBuffer, EngineError> {
        let [at, bytes] = self.words_of(rows)?;
        Ok(self.work.alias(at, bytes)?)
    }

    /// Queue the cache rows of the staged pass, from the FP32 planes `[rows,256]`, `[rows,256]` and `[rows,128]`.
    pub(crate) fn store(
        &self,
        planes: &DeviceView<'_>,
        cache: &CachePlanes<'_>,
    ) -> Result<(), EngineError> {
        let own = self.own()?.rows;
        let grid = cache_rows_grid(own as u32).ok_or_else(invalid)?;
        if planes.len() != own * 4 * WIDTHS.iter().sum::<usize>() {
            return Err(invalid());
        }
        let places = self.sent() + (LANE + REACH) * own;
        let places = self.work.view(places, PLACE * own)?;
        let faults = self.faults(0..own)?;
        let [k, v, index] = &cache.planes;
        let [planes, k, v, index, places, faults] =
            [planes, k, v, index, &places, &faults].map(Arg::View);
        let [rows, block] = [own, cache.block].map(|n| Arg::U32(n as u32));
        let args = [planes, k, v, index, places, faults, rows, block];
        self.programs
            .store
            .launch(&grid, &args, None)
            .map_err(error)
    }

    /// Attend with the rows of the staged pass. Their queries lie in the first of `places`, `[rows,4096]`, and the finished
    /// rows go to the second. `index` holds the index queries and weights of the pass where a row picks. Nothing is read
    /// back: the words of [`Self::faults`] close the pass. The rows share launches, never a sum, so each has the bits of a pass of its
    /// own.
    pub(crate) fn run(
        &self,
        places: [&DeviceView<'_>; 2],
        index: Option<[&DeviceView<'_>; 2]>,
        cache: &CachePlanes<'_>,
    ) -> Result<(), EngineError> {
        let own = self.own()?;
        if places.map(DeviceView::len) != [own.rows * QUERY; 2] {
            return Err(invalid());
        }
        if let Some(all) = &own.whole {
            for group in &own.groups {
                if group.picks > 0 {
                    self.pick(group, index.ok_or_else(invalid)?, cache)?;
                }
            }
            return self.attend(all, places, cache);
        }
        own.groups.iter().try_for_each(|group| {
            if group.picks > 0 {
                self.pick(group, index.ok_or_else(invalid)?, cache)?;
            }
            if self.order == RowOrder::Units {
                return self.attend(group, places, cache);
            }
            // A cap on bytes can leave fewer rows of records than the shape has lanes.
            if group.lanes.len() > self.at.parallel {
                self.finish(group, places, cache)
            } else {
                self.finish_few(group, places, cache)
            }
        })
    }

    /// Bytes of the work before the scores of a group: every list lies there.
    fn listed(&self, group: &Group) -> usize {
        self.at.scores(self.order, group.picks)
    }

    /// The lanes of a group.
    fn lanes(&self, group: &Group) -> Result<DeviceView<'_>, EngineError> {
        let at = self.sent() + LANE * group.rows.start;
        Ok(self.work.view(at, LANE * group.rows.len())?)
    }

    /// Queue the lists of the rows of a group that see more than [`PICKS`] positions.
    fn pick(
        &self,
        group: &Group,
        [queries, weights]: [&DeviceView<'_>; 2],
        cache: &CachePlanes<'_>,
    ) -> Result<(), EngineError> {
        let behind = self.listed(group);
        for scan in &group.scans {
            let first = group.rows.start + scan.rows.start;
            let rows = scan.rows.len();
            let queries = queries.part(first * INDEX_QUERY, rows * INDEX_QUERY)?;
            let weights = weights.part(first * INDEX_WEIGHT, rows * INDEX_WEIGHT)?;
            let stride = scored(scan.visible);
            let scores = 4 * rows * stride;
            let scores = self.work.view(behind + 4 * scan.at, scores)?;
            let table = self.at.tables + scan.seat * self.at.table;
            let table = self.work.view(table, self.at.table)?.address();
            let [rows, visible, stride] = [rows, scan.visible, stride].map(|n| n as u32);
            let (program, grid) = match (self.order, &self.programs.units) {
                (RowOrder::Tiles, _) => (&self.programs.scan, index_scan_grid(rows, visible)),
                (RowOrder::Units, Some([_, scores])) => {
                    let target = self.programs.target;
                    (scores, index_units_grid(target, rows, visible))
                }
                (RowOrder::Units, None) => return Err(invalid()),
            };
            let grid = grid.ok_or_else(invalid)?;
            let args = [
                Arg::View(&cache.planes[2]),
                Arg::View(&queries),
                Arg::View(&weights),
                Arg::View(&scores),
                Arg::U32(rows),
                Arg::U32(visible),
                Arg::U32(stride),
                Arg::U32(cache.block as u32),
                Arg::U64(table),
            ];
            program.launch(&grid, &args, None).map_err(error)?;
        }
        let rows = group.rows.len();
        let scores = self.work.view(behind, self.work.len() - behind)?;
        let lists = self.work.view(0, behind)?;
        let reach = self.sent() + LANE * self.own()?.rows + REACH * group.rows.start;
        let reach = self.work.view(reach, REACH * rows)?;
        let (lanes, faults) = (self.lanes(group)?, self.faults(group.rows.clone())?);
        let args = [&scores, &lanes, &lists, &reach, &faults].map(Arg::View);
        let long = group.scans.iter().any(|scan| tiled(scan.visible));
        let grid = index_pick_grid(rows as u32, long).ok_or_else(invalid)?;
        let picked = self.programs.picks[usize::from(long)].launch(&grid, &args, None);
        picked.map_err(error)?;
        #[cfg(test)]
        checked::check(self, group)?;
        Ok(())
    }

    /// Queue the rows of a group in the order of the units.
    fn attend(
        &self,
        group: &Group,
        [queries, out]: [&DeviceView<'_>; 2],
        cache: &CachePlanes<'_>,
    ) -> Result<(), EngineError> {
        let [program, _] = self.programs.units.as_ref().ok_or_else(invalid)?;
        let lists = self.work.view(0, self.listed(group))?;
        let lanes = self.lanes(group)?;
        let faults = self.faults(group.rows.clone())?;
        let [k, v, _] = &cache.planes;
        let views = [k, v, queries, &lists, &lanes, out];
        let [first, block] = [group.rows.start, cache.block].map(|n| n as u32);
        let grid = nano_row_attend_grid(&group.lanes, [first, block], views.map(DeviceView::len));
        let grid = grid.ok_or_else(invalid)?;
        let views = views.map(Arg::View).into_iter().chain([Arg::View(&faults)]);
        let args: Vec<_> = views.chain([first, block].map(Arg::U32)).collect();
        program.launch(&grid, &args, None).map_err(error)
    }

    /// Queue the scores and then the sums of a group. The scores lie where the index scores were, which the lists have read.
    fn finish(
        &self,
        group: &Group,
        [queries, out]: [&DeviceView<'_>; 2],
        cache: &CachePlanes<'_>,
    ) -> Result<(), EngineError> {
        let behind = self.listed(group);
        let lists = self.work.view(0, behind)?;
        let lanes = self.lanes(group)?;
        let count = group.lanes.iter().map(|lane| lane[0].div_ceil(32) as usize);
        let count = count.sum::<usize>();
        let scores = self.work.view(behind, count * TILE_SCORES)?;
        let peaks = self.work.view(behind + scores.len(), count * TILE_PEAKS)?;
        let [k, v, _] = &cache.planes;
        let views = [k, v, queries, &lists, &lanes, &scores, &peaks, out];
        let [first, block] = [group.rows.start, cache.block].map(|n| n as u32);
        let grids = nano_row_grids(&group.lanes, [first, block], views.map(DeviceView::len));
        let [scored, summed] = grids.ok_or_else(invalid)?;
        let faults = self.faults(group.rows.clone())?;
        let [k, v, queries, lists, lanes, scores, peaks, out] = views.map(Arg::View);
        let [first, block] = [first, block].map(Arg::U32);
        let args = [k, queries, lists, lanes, scores, peaks, first, block];
        let [score, sum] = &self.programs.rows;
        score.launch(&scored, &args, None).map_err(error)?;
        let faults = Arg::View(&faults);
        let args = [v, lists, lanes, scores, peaks, out, faults, first, block];
        sum.launch(&summed, &args, None).map_err(error)
    }

    /// Queue the records of a few rows, and their folds.
    fn finish_few(
        &self,
        group: &Group,
        [queries, out]: [&DeviceView<'_>; 2],
        cache: &CachePlanes<'_>,
    ) -> Result<(), EngineError> {
        let behind = self.listed(group);
        let lists = self.work.view(0, behind)?;
        let lanes = self.lanes(group)?;
        let tiles = group.lanes.iter().map(|lane| lane[0].div_ceil(32) as usize);
        let records = HEADS * tiles.sum::<usize>();
        let sums = self.work.view(behind, records * 1024)?;
        let marks = self.work.view(behind + sums.len(), records * 8)?;
        let slices = self.work.view(self.at.slices, SLICES * group.lanes.len())?;
        let faults = self.faults(group.rows.clone())?;
        let [k, v, _] = &cache.planes;
        let views = [k, v, queries, &lists, &lanes, &sums, &marks];
        let [first, block] = [group.rows.start, cache.block].map(|n| n as u32);
        let grid = nano_partial_grid(
            &group.lanes,
            [first, block],
            false,
            views.map(DeviceView::len),
        );
        let [attend, fold] = &self.programs.few;
        let [k, v, queries, lists, lane, y, peaks] = views.map(Arg::View);
        let args = [k, v, queries, lists, lane, y, peaks];
        let args = [&args[..], &[first, block].map(Arg::U32)].concat();
        let grid = grid.ok_or_else(invalid)?;
        attend.launch(&grid, &args, None).map_err(error)?;
        let views = [&sums, &marks, &lanes, out, &slices];
        let grid = fold_grid(&group.lanes, first, views.map(DeviceView::len));
        let grid = grid.ok_or_else(invalid)?;
        let [y, marks, lanes, out, slices] = views.map(Arg::View);
        let whole = Arg::U32(1);
        let args = [
            y,
            marks,
            lanes,
            out,
            slices,
            Arg::View(&faults),
            Arg::U32(first),
            whole,
        ];
        fold.launch(&grid, &args, None).map_err(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::LOG2_E;
    use tenta_tensor_parallel::nemochonk::{NanoPartialOrder, merge_selected};

    /// Words that all sixteen heads leave for one tile of 32 positions: their sums, then a peak and a mass each.
    const PARTIAL: usize = HEADS * 258;

    const fn shape(seats: usize, window: usize, rows: usize) -> AttentionShape {
        AttentionShape {
            seats,
            window,
            rows,
            slices: 1,
            lanes: 16,
            most: usize::MAX,
            ring: false,
            units: true,
            collect: false,
        }
    }

    /// Consecutive rows of a seat from position `first` on, each with the positions that it sees.
    fn run(seat: usize, first: usize, rows: usize) -> Vec<(usize, usize)> {
        (first + 1..=first + rows).map(|n| (seat, n)).collect()
    }

    /// The groups of a pass hold every row once, and their lists and scores fit in the room of the answers as the cut counts
    /// them: none of them has to be shortened.
    #[test]
    fn a_pass_is_a_few_groups_that_fit() {
        let ordered = |rows: &[(usize, usize)], window: usize, blocks, order| {
            let room = Places::of(shape(1, window, rows.len())).room;
            let seen: Vec<_> = rows.iter().map(|(_, visible)| *visible).collect();
            let mut done = 0;
            let mut groups = Vec::new();
            while done < rows.len() {
                let count = gathered(&seen[done..], room, blocks, order);
                assert!(count > 0);
                let fits = laid(&rows[done..done + count], order).bytes <= room;
                assert!(fits, "{count} rows from {}", seen[done]);
                groups.push(count);
                done += count;
            }
            groups
        };
        let cut = |rows: &[(usize, usize)], window: usize, blocks| {
            let _ = ordered(rows, window, blocks, RowOrder::Units);
            ordered(rows, window, blocks, RowOrder::Tiles)
        };
        let run = |first, rows| run(0, first, rows);
        assert_eq!(cut(&run(0, 1024), 8192, 1).len(), 3);
        // The order of the units needs room for the lists and the index scores alone.
        let room = Places::of(shape(1, 8192, 2048)).room;
        let units = |first: usize| {
            let seen: Vec<_> = (first + 1..=first + 2048).collect();
            gathered(&seen, room, 48, RowOrder::Units)
        };
        assert_eq!([units(0), units(6144)], [2048, 480]);
        assert_eq!(
            cut(&run(7168, 1024), 8192, 48),
            [vec![96; 10], vec![64]].concat()
        );
        // Seats at every depth in one pass of decode rows.
        // A second chunk whose rows fit one by one, but not as far apart as the last of them needs.
        assert!(ordered(&run(2048, 953), 16384, 48, RowOrder::Units).len() > 1);
        let mixed: Vec<_> = (0..32).map(|seat| (seat, 1 + seat * 1000)).collect();
        assert_eq!(cut(&mixed, 1 << 15, 48), [32]);
        let deep: Vec<_> = (0..32).map(|seat| (seat, 1 << 20)).collect();
        assert_eq!(cut(&deep, 1 << 20, 48).iter().sum::<usize>(), 32);
        // Every pass of a prompt that fills its window, from the window's start or from behind a cached beginning, by the
        // most rows of a pass.
        let walks = [
            (0, 1),
            (0, 48),
            (0, 256),
            (0, 448),
            (0, 1024),
            (0, 2048),
            (0, 8192),
            (777, 48),
            (777, 1024),
            (777, 2048),
        ];
        for window in [32_768, 100_000, 262_144, 1 << 20] {
            for (start, rows) in walks {
                for first in (start..window).step_by(rows) {
                    cut(&run(first, rows.min(window - first)), window, 48);
                }
            }
            for first in (0..window).step_by(2048) {
                cut(&run(first, 2048.min(window - first)), window, 82);
            }
        }
        // Two long prompts in one pass.
        for (one, other) in [(47_104, 90_112), (172_032, 3000), (1 << 19, 1 << 19)] {
            let rows = [run(one, 1024), super::tests::run(1, other, 1024)].concat();
            cut(&rows, 1 << 20, 48);
        }
        for window in [16, 64, 1280, 2048, 2064, 8192, 300_000, 1 << 20] {
            for first in [0, 1, 40, 960, 1984, 2047, 2048, 8128, 262_000] {
                for rows in [2, 64, 2048] {
                    for blocks in [1, 48, 82] {
                        if first + rows <= window {
                            cut(&run(first, rows), window, blocks);
                        }
                    }
                }
            }
        }
    }

    /// A count that takes too many rows is cut until they fit, at the start of a prompt, in its middle and at the end of its
    /// window, and a row that has no room alone is refused before its pass: the host's question answers as the cut does.
    #[test]
    fn a_wrong_count_costs_a_pass_width_and_no_row_its_room() {
        let window = 100_000;
        let at = Places::of(shape(2, window, 2048));
        let room = |bytes| AnswerRoom {
            window,
            ring: false,
            bytes,
        };
        for first in [0, 2048, 51_200, window - 2048] {
            let rows = [run(0, first, 2047), run(1, first, 1)].concat();
            // The room of a card, and one that the widest row fills alone.
            for bytes in [at.room, alone(first + 2048)] {
                assert!(room(bytes).takes(first, 2048));
                for order in [RowOrder::Tiles, RowOrder::Units] {
                    let mut rest = &rows[..];
                    while !rest.is_empty() {
                        let (count, group) = group_of(rest, rest.len(), bytes, order).unwrap();
                        assert!((1..=rest.len()).contains(&count) && group.bytes <= bytes);
                        rest = &rest[count..];
                    }
                }
            }
            let short = 4 * (first + 2048).max(PICKS);
            assert!(
                !room(short).takes(first, 2048)
                    && group_of(&rows[..1], 1, 4, RowOrder::Tiles).is_none()
            );
        }
        assert!(!room(at.room).takes(window - 1, 2) && !room(at.room).takes(0, 0));
        assert!(!room(at.room).takes(usize::MAX, 1));
        let round = AnswerRoom {
            ring: true,
            ..room(at.room)
        };
        assert!(round.takes(window - 1, 2));
    }

    /// Hardware run. A row of a ring attends to itself and to the rows before it from [`first_seen`] on, in their order: its bits are
    /// those of a seat that holds just these from its first position on, on both sides of a full ring. What stands in the places
    /// behind it, where a refused draft was written, does not move it.
    #[test]
    #[ignore = "opens card 0"]
    fn a_row_of_a_ring_sees_no_row_of_a_refused_draft() {
        use tenta_pool_runtime::head_drafts::AHEAD_ROWS;
        const SEEN: usize = READ_ROWS - AHEAD_ROWS;
        /// Rows that a draft may leave behind the seat's own.
        const REFUSED: usize = 8;
        const BLOCKS: usize = PICKS / POSITIONS;
        let card = crate::driver::Driver::load().unwrap().open(0).unwrap();
        let mut seed = 31_u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        let mut codes = |count: usize| -> Vec<u8> {
            let code = |v: u32| (v % 0x40) as u8 | ((v >> 8) as u8 & 0x80);
            (0..count).map(|_| code(noise())).collect()
        };
        let row_bytes = WIDTHS.iter().sum::<usize>();
        let mut written: Vec<Vec<u8>> = Vec::new();
        // a cache row's bytes in the planes of its block
        let lay = |pool: &mut [u8], place: usize, own: &[u8]| {
            let (block, slot) = (place / POSITIONS * LAYER_BLOCK, place % POSITIONS);
            let (mut plane, mut own) = (block, own);
            for width in WIDTHS {
                let (part, rest) = own.split_at(width);
                pool[plane + slot * width..][..width].copy_from_slice(part);
                (plane, own) = (plane + width * POSITIONS, rest);
            }
        };
        let query: Vec<u8> = codes(QUERY / 4)
            .iter()
            .flat_map(|&v| (f32::from(v as i8) / 128.).to_le_bytes())
            .collect();
        let [queries, out] = [(); 2].map(|()| card.alloc(QUERY).unwrap());
        queries.write(&query).unwrap();
        let memory = card.alloc(BLOCKS * LAYER_BLOCK).unwrap();
        let cache = CachePlanes::of(&memory, [0, 1]).unwrap();
        let mut uploads = Uploads::new(&card, 1 << 16).unwrap();
        let mut attend = |ring: bool, position: usize, pool: &[u8]| {
            memory.write(pool).unwrap();
            let own = AttentionShape {
                ring,
                units: false,
                ..shape(1, PICKS, 1)
            };
            let mut attention = SeatAttention::bind(&card, own).unwrap();
            uploads.begin().unwrap();
            let blocks = (0..BLOCKS as u32).collect::<Vec<_>>();
            attention.place_seat(0, &blocks, &mut uploads).unwrap();
            let runs = vec![SeatRun {
                seat: 0,
                first: position,
                rows: 1,
            }];
            let tiles = RowOrder::Tiles;
            attention
                .stage(&[runs], tiles, BLOCKS, &mut uploads)
                .unwrap();
            let views = [&queries, &out].map(|own| own.view(0, QUERY).unwrap());
            attention.run(views.each_ref(), None, &cache).unwrap();
            let mut bytes = vec![0; QUERY];
            out.read(&mut bytes).unwrap();
            bytes
        };
        let last = 3 * PICKS + 5;
        written.extend((0..=last + REFUSED).map(|_| codes(row_bytes)));
        for position in [3, SEEN - 1, SEEN, PICKS - 1, PICKS, PICKS + 77, last] {
            let mut pool = vec![0; BLOCKS * LAYER_BLOCK];
            for (at, own) in written[..=position].iter().enumerate() {
                lay(&mut pool, at % PICKS, own);
            }
            let kept = attend(true, position, &pool);
            for ahead in 1..=REFUSED {
                let at = position + ahead;
                lay(&mut pool, at % PICKS, &written[at]);
            }
            assert!(
                attend(true, position, &pool) == kept,
                "a draft moves row {position}"
            );
            let first = (position + 1).saturating_sub(SEEN);
            let mut straight = vec![0; BLOCKS * LAYER_BLOCK];
            for (at, own) in written[first..=position].iter().enumerate() {
                lay(&mut straight, at, own);
            }
            let alone = attend(false, position - first, &straight);
            assert!(
                alone.iter().any(|&v| v != 0) && alone == kept,
                "row {position}"
            );
        }
    }

    /// The parts of the work follow each other, and what a seat costs is its table and its first positions.
    #[test]
    fn a_limit_on_score_bytes_also_limits_parallel_tile_records() {
        let own = shape(3, 4160, 256);
        let one = alone(own.window);
        for most in [0, one, 2 * one - 1, 2 * one, 10 * one, usize::MAX] {
            for collect in [false, true] {
                let at = Places::of(AttentionShape {
                    most,
                    collect,
                    ..own
                });
                assert_eq!(at.parallel, (most / one).clamp(1, SIDE_BY_SIDE));
                assert!(at.parallel * one <= at.room);
            }
        }
    }

    #[test]
    fn every_saved_list_precedes_the_next_groups_scores() {
        let single = AttentionShape {
            slices: 8,
            collect: true,
            lanes: 128,
            ..shape(3, 262_144, 2048)
        };
        let group = AttentionShape {
            collect: false,
            ..single
        };
        let plain = Places::of(group);
        let kept = Places::of(single);
        assert_eq!(kept.saved, single.rows * LIST);
        assert_eq!(kept.bytes(), plain.bytes() + kept.saved);
        for plan in [group, single] {
            assert_eq!(work_parts(plan).into_iter().sum::<usize>(), work(plan));
        }
        let mut last = kept.answers;
        let mut start = 0;
        for (rows, picks) in [(31, 5), (128, 128), (2, 0), (1887, 1887)] {
            let at = kept.lists(RowOrder::Units, start);
            assert!(at >= last);
            last = at + picks * LIST;
            assert!(last <= kept.scores(RowOrder::Units, picks));
            for (room, order) in [(kept, RowOrder::Tiles), (plain, RowOrder::Units)] {
                assert_eq!(room.lists(order, start), room.answers);
                assert_eq!(room.scores(order, picks), room.answers + picks * LIST);
            }
            start += rows;
        }
        assert_eq!(start, single.rows);
        assert_eq!(last + kept.room, kept.bytes());
    }

    #[test]
    fn a_seat_costs_its_table_and_its_first_positions() {
        let at = Places::of(shape(32, 1 << 20, 2048));
        let starts = [at.faults, at.slices, at.heads, at.tables, at.answers];
        assert!(starts.is_sorted() && starts.iter().all(|at| at.is_multiple_of(16)));
        let [one, two] = [1, 2].map(|seats| work(shape(seats, 1 << 20, 32)));
        assert!((two - one).abs_diff(LIST + (4 << 20) / POSITIONS) < 256);
    }

    #[test]
    fn a_layers_planes_lie_side_by_side_in_a_block() {
        assert_eq!([LAYER_BLOCK, POSITIONS], [10_240, 16]);
    }

    /// The fold of one head's tiles, from their peaks and masses: the start and the scale that `nano_fold` finds for the
    /// head. Appends the weight of every tile. These are the words of `merge_selected`. A single tile is its own sum, so
    /// the sums start at the zero that changes no sign.
    fn fold_words(marks: &[[f32; 2]], weights: &mut Vec<f32>) -> [f32; 2] {
        let peaks = marks.iter().map(|mark| mark[0]);
        let largest = peaks.fold(f32::NEG_INFINITY, f32::max).max(-f32::MAX);
        let mut total = 0_f32;
        for &[peak, mass] in marks {
            let weight = ((peak - largest) * LOG2_E).exp2();
            total = weight.mul_add(mass, total);
            weights.push(weight);
        }
        let start = if marks.len() == 1 { -0. } else { 0. };
        [start, total.recip()]
    }

    /// The fold on the card against the definition, bit for bit: one tile and many, zeros of both signs, and peaks so far
    /// apart that a weight or a product vanishes.
    #[test]
    fn a_fold_on_the_card_has_the_bits_of_the_definition() {
        let mut seed = 342_u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        for visible in [1, 16, 17, 32, 33, 64, 65, 200] {
            for spread in [0., 1., 40., 90., 300.] {
                let picks: Vec<_> = (0..visible).collect();
                let tiles = tiles(visible);
                let mut words = Vec::new();
                for record in 0..HEADS * tiles {
                    let rows = (visible - 32 * (record % tiles)).min(32);
                    words.extend((0..256).map(|_| match noise() % 8 {
                        0 => 0.,
                        1 => -0.,
                        2 => -f32::from_bits(noise() % 64),
                        _ => noise() as f32 / (1 << 21) as f32 - 4.,
                    }));
                    let unit = |bits: u32| bits as f32 / (1 << 24) as f32;
                    words.push(spread * (unit(noise()) - 0.5));
                    words.push(1. + (rows - 1) as f32 * unit(noise()));
                }
                assert_eq!(words.len(), tiles * PARTIAL);
                let order = NanoPartialOrder::HeadTiles;
                let expected = merge_selected(&picks, visible, order, &[&words]).unwrap();
                let heads = words.chunks(258 * tiles).flat_map(|head| {
                    let own: Vec<_> = head.chunks(258).map(|r| [r[256], r[257]]).collect();
                    let mut weights = Vec::new();
                    let [start, scale] = fold_words(&own, &mut weights);
                    (0..256).map(move |i| {
                        let tiles = weights.iter().zip(head.chunks(258));
                        scale * (tiles.fold(start, |sum, (w, r)| w.mul_add(r[i], sum)) + 0.)
                    })
                });
                let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                assert_eq!(bits(heads.collect()), bits(expected), "{visible} {spread}");
            }
        }
    }

    /// Hardware run. Rows of three seats, whose blocks lie scattered in one pool, against passes of one row each, on both
    /// sides of the selection. Each pass of one row has the bits of the host's definition too, and a value that no
    /// definition admits is the fault of its own row alone.
    #[test]
    #[ignore = "opens card 0"]
    fn rows_of_several_seats_have_the_bits_of_a_pass_of_their_own() {
        compare_rows(false);
    }

    #[test]
    #[ignore = "opens card 0"]
    fn saved_lists_keep_the_bits_of_each_row_across_scan_groups() {
        compare_rows(true);
    }

    fn compare_rows(collect: bool) {
        const WINDOW: usize = 4160;
        const SEATS: usize = 3;
        const ROWS: usize = 256;
        const BLOCKS: usize = SEATS * WINDOW / POSITIONS;
        const LAYERS: usize = 2;
        let card = crate::driver::Driver::load().unwrap().open(0).unwrap();
        let mut seed = 207_u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        // Magnitudes below two, with both signs. The other layer of a block is the code of no number.
        let mut pool = vec![0x7f; BLOCKS * LAYERS * LAYER_BLOCK];
        for block in pool.chunks_mut(LAYERS * LAYER_BLOCK) {
            block[LAYER_BLOCK..].fill_with(|| {
                let v = noise();
                (v % 0x40) as u8 | ((v >> 8) as u8 & 0x80)
            });
        }
        let memory = card.alloc(pool.len()).unwrap();
        memory.write(&pool).unwrap();
        let cache = CachePlanes::of(&memory, [1, LAYERS]).unwrap();
        let mut row = |count: usize| -> Vec<f32> {
            let mut value = || noise() as f32 / (1 << 23) as f32 - 1.;
            (0..count).map(|_| value()).collect()
        };
        let bytes = |x: &[f32]| x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let floats = |view: &DeviceView<'_>| {
            let mut raw = vec![0; view.len()];
            view.read(&mut raw).unwrap();
            let words = raw.as_chunks::<4>().0.iter();
            words.map(|b| f32::from_le_bytes(*b)).collect::<Vec<_>>()
        };
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let inputs = [QUERY, INDEX_QUERY, INDEX_WEIGHT].map(|width| {
            let buffer = card.alloc(ROWS * width).unwrap();
            buffer.write(&bytes(&row(ROWS * width / 4))).unwrap();
            buffer
        });
        let out = card.alloc(ROWS * QUERY).unwrap();
        let mut layout = shape(SEATS, WINDOW, ROWS);
        if collect {
            layout.collect = true;
            layout.slices = 2;
            layout.most = alone(WINDOW);
        }
        let mut attention = SeatAttention::bind(&card, layout).unwrap();
        let mut uploads = Uploads::new(&card, 1 << 16).unwrap();
        uploads.begin().unwrap();
        let tables: [Vec<u32>; SEATS] = std::array::from_fn(|seat| {
            let place = |i: usize| ((i * SEATS + seat) * 271 % BLOCKS) as u32;
            (0..WINDOW / POSITIONS).map(place).collect()
        });
        for (seat, table) in tables.iter().enumerate() {
            // A seat grows a part of its window at a time.
            for held in [1, 100, 129, table.len()] {
                attention
                    .place_seat(seat, &table[..held], &mut uploads)
                    .unwrap();
            }
        }
        // The finished rows and the fault words of a pass over some of the inputs.
        let mut answer = |order: RowOrder, runs: &[SeatRun], from: usize| {
            uploads.begin().unwrap();
            attention
                .stage(&[runs.to_vec()], order, BLOCKS, &mut uploads)
                .unwrap();
            let rows = attention.rows();
            if collect && rows == 200 && order == RowOrder::Units {
                let staged = &attention.staged[0];
                assert!(staged.groups.len() > 1);
                assert_eq!(staged.whole.as_ref().unwrap().lanes.len(), rows);
            }
            let place = |buffer: &'_ DeviceBuffer, width: usize| {
                buffer.alias(from * width, rows * width).unwrap()
            };
            let [queries, index, weights] = [
                place(&inputs[0], QUERY),
                place(&inputs[1], INDEX_QUERY),
                place(&inputs[2], INDEX_WEIGHT),
            ];
            let out = place(&out, QUERY);
            let whole = |b: &'_ DeviceBuffer| b.len();
            let views = [
                queries.view(0, whole(&queries)).unwrap(),
                out.view(0, whole(&out)).unwrap(),
                index.view(0, whole(&index)).unwrap(),
                weights.view(0, whole(&weights)).unwrap(),
            ];
            let [queries, out, index, weights] = views.each_ref();
            let picks = !attention.picking().is_empty();
            let index = picks.then_some([index, weights]);
            attention.run([queries, out], index, &cache).unwrap();
            let faults = attention.faults(0..rows).unwrap();
            let raised = bits(&floats(&faults));
            faults.fill(0).unwrap();
            let found = floats(out);
            // What the definition makes of the records of a row alone, at the positions that it read.
            let defined = (rows == 1 && order == RowOrder::Tiles).then(|| {
                let group = &attention.staged[0].groups[0];
                let [selected, _, list, _] = group.lanes[0].map(|n| n as usize);
                let read =
                    |at: usize, bytes: usize| floats(&attention.work.view(at, bytes).unwrap());
                let mut picked: Vec<usize> = bits(&read(4 * list, 4 * selected))
                    .into_iter()
                    .map(|row| {
                        let (block, slot) = (row / CACHE_BLOCK, row % CACHE_BLOCK);
                        let table = &tables[runs[0].seat];
                        let at = table.iter().position(|&held| held == block).unwrap();
                        at * POSITIONS + slot as usize
                    })
                    .collect();
                assert!(picked.is_sorted());
                picked.dedup();
                assert_eq!(picked.len(), selected);
                let (behind, records) = (attention.listed(group), HEADS * tiles(selected));
                let sums = read(behind, records * 1024);
                let marks = read(behind + records * 1024, records * 8);
                let rows = sums.chunks(256).zip(marks.chunks(2));
                let words: Vec<f32> = rows.flat_map(|(s, m)| [s, m].concat()).collect();
                let order = NanoPartialOrder::HeadTiles;
                merge_selected(&picked, runs[0].first + 1, order, &[&words]).unwrap()
            });
            (found, raised, defined)
        };
        let run = |seat, first, rows| SeatRun { seat, first, rows };
        let passes = [
            vec![run(0, 0, 64)],
            vec![run(1, 5, 27), run(0, 1000, 24), run(2, 2030, 40)],
            vec![run(2, 1984, 64), run(1, 2048, 64)],
            vec![run(0, 2050, 2), run(1, 4000, 160), run(2, 3000, 1)],
            vec![run(1, 2100, 200)],
            // the few rows whose tiles run side by side, up to the most of them and one more
            vec![run(2, 31, 1), run(0, 2045, 5), run(1, 500, 2)],
            vec![run(0, 4000, 1), run(1, 0, 1), run(2, 2047, 1)],
            vec![run(1, 2046, SIDE_BY_SIDE + 1)],
        ];
        for runs in &passes {
            let (block, raised, _) = answer(RowOrder::Tiles, runs, 0);
            assert!(raised.iter().all(|word| *word == 0));
            // In the order of the units a row has bits of its own, near those of the other order.
            let (units, raised, _) = answer(RowOrder::Units, runs, 0);
            assert!(raised.iter().all(|word| *word == 0));
            let off = |square: fn(f32, f32) -> f64| {
                let pairs = units.iter().zip(&block);
                pairs.map(|(a, b)| square(*a, *b)).sum::<f64>()
            };
            let far = off(|a, b| f64::from(a - b).powi(2)) / off(|_, b| f64::from(b).powi(2));
            // The index scores in FP16 too, so of positions that score nearly alike at the cut it may read another one.
            // These keys are noise and all their positions weigh much alike, which makes one position a visible part.
            let picks = runs.iter().any(|run| run.first + run.rows > 2048);
            let bound = if picks { 3e-2 } else { 2e-3 };
            assert!(far.sqrt() < bound, "the orders differ by {}", far.sqrt());
            let rows = runs
                .iter()
                .flat_map(|r| (0..r.rows).map(|i| run(r.seat, r.first + i, 1)));
            for (i, own) in rows.enumerate() {
                let (alone, raised, _) = answer(RowOrder::Units, &[own], i);
                assert_eq!(raised, [0]);
                let found = &units[i * QUERY / 4..][..QUERY / 4];
                assert!(bits(found) == bits(&alone), "unit row {i}");
                let (alone, raised, defined) = answer(RowOrder::Tiles, &[own], i);
                assert_eq!(raised, [0]);
                let found = &block[i * QUERY / 4..][..QUERY / 4];
                assert!(alone.iter().any(|v| *v != 0.));
                let case = format!("seat {}, position {}", own.seat, own.first);
                assert!(bits(found) == bits(&alone), "{case}");
                assert!(bits(&alone) == bits(&defined.unwrap()), "{case}, defined");
            }
        }
        // A query of the index that is no number, which only the rows that pick read.
        let runs = [run(0, 2046, 4), run(1, 2060, 3)];
        for (order, bad) in [RowOrder::Tiles, RowOrder::Units]
            .into_iter()
            .flat_map(|order| [1, 3, 5].map(|bad| (order, bad)))
        {
            let (healthy, ..) = answer(order, &runs, 0);
            let place = inputs[1].view(bad * INDEX_QUERY + 77 * 4, 4).unwrap();
            let before = floats(&place);
            place.write(&f32::NAN.to_le_bytes()).unwrap();
            let (found, raised, _) = answer(order, &runs, 0);
            place.write(&bytes(&before)).unwrap();
            let read = |row: usize| bad == row && row >= 2;
            for (row, word) in raised.iter().enumerate() {
                assert_eq!(*word != 0, read(row), "row {row} beside {bad}");
                let own = row * QUERY / 4..(row + 1) * QUERY / 4;
                let same = bits(&found[own.clone()]) == bits(&healthy[own]);
                assert!(same || read(row), "row {row} beside {bad}");
            }
        }
    }
}
