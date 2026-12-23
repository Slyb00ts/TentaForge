// =============================================================================
// File: nano_prediction.rs
// Description: Native Nano MTP half-plane attention with global sparse selection.
// Example: let output = layer.attend(&query, &index_query, &weights)?;
// =============================================================================

use super::NanoMtpCache;
use crate::driver::DeviceView;
use crate::driver::{Arg, DeviceBuffer, LoadedKernel, ModuleMap};
use crate::driver::{CLASS_GRANULE, Card};
use crate::emitter::kernels::nemochonk::sparse::partial::whole::{
    TILE_PEAKS, TILE_SCORES, nano_row_grids, nano_row_scores, nano_row_sums,
};
use crate::emitter::kernels::nemochonk::sparse::partial::{
    nano_partial_rows, nano_partial_rows_grid,
};
use crate::emitter::kernels::nemochonk::sparse::{
    cache_rows, cache_rows_grid, fold, fold_grid, index_pick, index_pick_grid, index_scan,
    index_scan_grid,
};
use crate::emitter::kernels::nemochonk::{nano_partial, nano_partial_grid};
use crate::emitter::{EmitError, PtxKernel};
use crate::engine::EngineError;
use crate::engine::target_of;
use crate::kernel::Target;
use std::f32::consts::LOG2_E;
use std::slice::from_ref;
use std::sync::Arc;
use tenta_device::plugin::repr::PrecisionRoleRepr;
use tenta_tensor_parallel::nemochonk::{selected_positions, selected_rows};
use tenta_tensor_parallel::partition::{SliceRecord, combine_slice_records, slice_positions};

const QUERY: usize = 4096 * 4;
/// Each sparse query head occupies 256 FP32 words.
const HEADS: usize = QUERY / (256 * 4);
const PICKS: usize = 2048;
/// Bytes of one row's index queries, and of their weights.
const INDEX_QUERY: usize = 512 * 4;
const INDEX_WEIGHT: usize = 4 * 4;
/// Words that all sixteen heads leave for one tile of 32 positions: their sums, then a peak and a mass each.
const PARTIAL: usize = HEADS * 258;
/// Bytes of one row's lane in a launch.
const LANE: usize = 16;
/// Bytes of the peak and the mass of every head of a row.
const SLICES: usize = HEADS * 8;
/// Bytes of one row before its answers: its queries, its slices, its lane and its longest list.
const BASE: usize = QUERY + SLICES + LANE + PICKS * 4;
const _: () = assert!(INDEX_QUERY + INDEX_WEIGHT <= BASE && BASE.is_multiple_of(16));
/// Bytes of the word that a refused value raises, behind everything else.
const RAISED: usize = 16;
/// Bytes of the longest list of a row.
const LIST: usize = 4 * PICKS;
// What a card alone keeps before the answers, in this order: the list that a pass of one row picked, its slices, the list
// of a row that sees no more than it may pick, and the lanes of a whole pass.
const WHOLE_LIST_AT: usize = LIST + SLICES;
const LANES_AT: usize = WHOLE_LIST_AT + LIST;
const _: () = assert!(WHOLE_LIST_AT.is_multiple_of(16));

/// Rows of a prompt block that share the work of one group.
pub(crate) const SPARSE_QUERY_LANES: usize = 16;
/// Host threads that one group's selections or merges are spread over, and the scores and partial words that
/// are worth one of them.
const THREADS: usize = 8;
const STACK: usize = 2 << 20;

/// Transient sparse host reservation for one serialized target pass. Called only
/// after context and grid validation. Each rank may retain its own largest
/// readback across groups. Across ranks the last tile of each list can be short.
/// Keep room for simultaneous unpacking, selection and folding on every worker.
/// The caller thread already exists. Only additional stacks are charged here.
/// The tiles are folded on their cards, which read back eight bytes a record and
/// one folded row a rank, so this stays an upper bound.
pub(crate) fn host_scratch(capacity: usize, ranks: usize, lanes: usize, rows: usize) -> u64 {
    let workers = THREADS.min(lanes);
    let picks = capacity.min(PICKS);
    let scores = if capacity > PICKS { capacity } else { 0 };
    let tiles = picks.min(picks.div_ceil(32) + ranks - 1);
    let partials = tiles * PARTIAL;
    // Separate groups may place all picks on different ranks. Bound retained
    // partials both by the sum of all groups and by each rank's own prefix.
    let rank_tiles = (0..ranks)
        .map(|rank| {
            let visible = tenta_tensor_parallel::partition::slice_positions(capacity, rank, ranks);
            visible.min(picks).div_ceil(32)
        })
        .sum::<usize>();
    let retained = rank_tiles.min(rows.div_ceil(lanes) * tiles);
    // When a run grows, the previous allocation can coexist with its successor.
    let growing = if scores > 0 || rows > lanes {
        scores.max(picks.div_ceil(32) * PARTIAL)
    } else {
        0
    };
    let readbacks = lanes * (scores + retained * PARTIAL + growing) * 4;
    let unpacked = workers * scores.max(partials) * 4;
    // Two 4096-entry candidate sets, one head of fold records and
    // rank-local list descriptors, accumulators and row indices.
    let per_worker = (512 << 10) + 2048 * (ranks + tiles);
    // Retain every output plus per-lane query, picks, split lists, launch
    // descriptors and transfer vectors, including their growth allowance.
    let groups = rows * QUERY + lanes * (8 * BASE + ranks * 1024);
    (readbacks + unpacked + workers * per_worker + (workers - 1) * STACK + groups) as u64
}
const SCORES_A_THREAD: usize = 1 << 12;
const WORDS_A_THREAD: usize = 1 << 16;

struct Rank {
    scan: Arc<LoadedKernel>,
    attend: Arc<LoadedKernel>,
    /// What several rows of a launch run in the place of `attend`, for the same bits.
    attend_rows: Option<Arc<LoadedKernel>>,
    fold: Arc<LoadedKernel>,
    work: DeviceBuffer,
}

/// What a card that holds every position runs besides. No row of it crosses to the host.
struct Alone {
    store: Arc<LoadedKernel>,
    pick: Arc<LoadedKernel>,
    /// The scores and the sums of a pass of several rows, for the bits of the records and folds of a pass of one.
    rows: Option<[Arc<LoadedKernel>; 2]>,
}

/// The rows of a pass over a card alone, whose lanes lie on it for every sparse layer.
pub(crate) struct AttendedRows {
    first: usize,
    rows: usize,
    /// The lanes of each group, in row order.
    groups: Vec<Vec<[u32; 4]>>,
}

impl AttendedRows {
    /// Whether these are the rows of the pass at `first`.
    pub(crate) fn covers(&self, first: usize, rows: usize) -> bool {
        (self.first, self.rows) == (first, rows)
    }
}

/// The visible key, value and index rows of one rank.
type Planes<'a> = [DeviceView<'a>; 3];

/// One row of a pass. The index queries and weights choose its positions once more than [`PICKS`] are visible.
pub(crate) struct SparseQuery<'a> {
    pub(crate) visible: usize,
    pub(crate) index: &'a [f32; 512],
    pub(crate) weights: &'a [f32; 4],
}

fn valid_prefixes(rows: &[SparseQuery<'_>], capacity: usize) -> bool {
    !rows.is_empty() && rows.iter().all(|row| (1..=capacity).contains(&row.visible))
}

/// The local rows that one row of a group reads on every rank. A prefix without a selection has no lists.
type Lists = Option<Vec<Vec<u32>>>;

/// Where a group's folds go: from row `first` of the view on. Rows that one card holds whole are finished there, and the
/// others keep the slice of their rank.
struct Folded<'a, 'v> {
    out: &'a DeviceView<'v>,
    first: usize,
    whole: bool,
}

/// The peak and the mass of each head on one rank, `[rows, 16]`. A row without positions there has a zero mass.
type Marks = Vec<[f32; 2]>;

fn error(e: impl std::fmt::Display) -> EngineError {
    EngineError(e.to_string())
}
fn invalid() -> EngineError {
    EngineError::from("invalid Nano sparse input")
}
fn pack(x: &[f32]) -> impl Iterator<Item = u8> {
    x.iter().flat_map(|v| v.to_le_bytes())
}
/// The little-endian bytes of a slice of words.
fn bytes<T: Copy>(x: &[T], word: impl Fn(T) -> [u8; 4]) -> Vec<u8> {
    let mut bytes = vec![0; 4 * x.len()];
    for (place, &value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(x) {
        *place = word(value);
    }
    bytes
}
fn unpack(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect()
}

/// Work bytes of one rank for groups of `lanes` rows: their uploads, then their answers.
pub(crate) fn scratch(capacity: usize, rank: usize, count: usize, lanes: usize) -> usize {
    let visible = slice_positions(capacity, rank, count);
    lanes * (BASE + 4 * visible.max(most_tiles(visible) * PARTIAL)) + RAISED
}

/// Tiles of a row that reads at most [`PICKS`] of `visible` local positions.
fn most_tiles(visible: usize) -> usize {
    visible.min(PICKS).div_ceil(32)
}

/// How many of the next rows, at most `most`, share one launch over `ranks` cards with the work of `lanes` rows:
/// those whose uploads and records fit on every rank. One row always does. The cut bounds memory and waits, and
/// never a row's bits.
fn together(
    visible: impl Iterator<Item = usize>,
    [ranks, capacity, lanes, most]: [usize; 4],
) -> usize {
    let tiles = |positions, rank| most_tiles(slice_positions(positions, rank, ranks));
    let mut used = vec![0; ranks];
    let mut chosen = 0;
    let mut count = 0;
    for positions in visible.take(most) {
        chosen += usize::from(positions > PICKS);
        for (rank, used) in used.iter_mut().enumerate() {
            *used += tiles(positions, rank);
        }
        let fits = |(rank, &used): (usize, &usize)| used <= lanes * tiles(capacity, rank);
        // A row that selects needs room for a list and the scores of its prefix.
        let picks = chosen > 0 && count >= lanes;
        if count > 0 && (picks || !used.iter().enumerate().all(fits)) {
            break;
        }
        count += 1;
    }
    count
}

/// How many of the rows that see `visible` positions a card alone answers in one group, whose lists and scores take at
/// most `room` bytes. One row always fits. The groups of a pass share its work evenly, and one of many rows is a multiple
/// of the `blocks` that run side by side. The last group keeps all of its rows, even if they are no such multiple. The cut
/// never moves a row's bits.
fn gathered(visible: std::ops::Range<usize>, room: usize, blocks: usize) -> usize {
    let list = |n: usize| if n > PICKS { LIST } else { 0 };
    let work = |n| most_tiles(n) * (TILE_SCORES + TILE_PEAKS) + list(n);
    let rest = visible.clone().map(work).sum::<usize>();
    let share = rest.div_ceil(rest.div_ceil(room).max(1));
    let left = visible.len();
    let [mut used, mut lists, mut count] = [0; 3];
    for n in visible {
        // The index scores of the group lie behind its lists too.
        let scored = if n > PICKS { 4 * n * (count + 1) } else { 0 };
        let needs = (used + work(n)).max(lists + list(n) + scored);
        // A group stops at its share on a full launch, so that no rows of the share are cut off again.
        let shared = used >= share && (blocks == 0 || count.is_multiple_of(blocks));
        if count > 0 && (shared || needs > room) {
            break;
        }
        used += work(n);
        lists += list(n);
        count += 1;
    }
    if blocks > 0 && count > blocks && count < left {
        count -= count % blocks;
    }
    count
}

/// The host threads that a pass may take.
pub(crate) fn host_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(THREADS))
}

/// Answer `count` rows in row order, over at most `threads` host threads. `answer` sees one row, so no bit of
/// it depends on the threads. The first refused row is the one reported.
pub(crate) fn spread<T: Send>(
    count: usize,
    threads: usize,
    answer: impl Fn(usize) -> Result<T, EngineError> + Sync,
) -> Result<Vec<T>, EngineError> {
    let share = count.div_ceil(threads.max(1)).max(1);
    let run = |first: usize| {
        (first..count.min(first + share))
            .map(&answer)
            .collect::<Result<Vec<T>, EngineError>>()
    };
    if share >= count {
        return run(0);
    }
    let run = &run;
    std::thread::scope(|scope| {
        let others: Vec<_> = (share..count)
            .step_by(share)
            .map(|first| {
                std::thread::Builder::new()
                    .stack_size(STACK)
                    .spawn_scoped(scope, move || run(first))
            })
            .collect();
        // Always join every worker, including after an earlier row failed.
        // An unjoined panic would otherwise escape the scope during a refusal.
        let mut rows = run(0);
        for worker in others {
            let group = match worker {
                Ok(thread) => thread
                    .join()
                    .unwrap_or_else(|_| Err(EngineError::from("a Nano host thread panicked"))),
                Err(_) => Err(EngineError::from("could not start a Nano host thread")),
            };
            rows = rows.and_then(|mut done| {
                done.extend(group?);
                Ok(done)
            });
        }
        rows
    })
}

/// The scores that every rank answered for one lane of a group. A rank's `counts` are the scores of each lane, which lie
/// as far apart as its longest lane is.
fn lane_scores(raw: &[Vec<u8>], counts: &[Vec<usize>], lane: usize) -> Vec<Vec<f32>> {
    raw.iter()
        .zip(counts)
        .map(|(raw, counts)| {
            let stride = counts.iter().copied().max().unwrap_or(0);
            unpack(&raw[4 * lane * stride..][..4 * counts[lane]])
        })
        .collect()
}

pub(crate) struct SparseWork<const HALF: bool> {
    join: Option<Arc<LoadedKernel>>,
    alone: Option<Alone>,
    ranks: Vec<Rank>,
    capacity: usize,
    lanes: usize,
    threads: usize,
    /// Blocks that the first card runs side by side at the least, one on each of its processors.
    card_blocks: usize,
}
impl<const HALF: bool> SparseWork<HALF> {
    /// `lanes` rows of a pass share their uploads and waits. They cost [`scratch`] bytes on each card.
    pub(crate) fn bind(
        cards: &[Arc<Card>],
        capacity: usize,
        lanes: usize,
    ) -> Result<Self, EngineError> {
        if lanes == 0 {
            return Err(invalid());
        }
        let modules = ModuleMap::new();
        let mut ranks = Vec::new();
        for (i, card) in cards.iter().enumerate() {
            let bytes = scratch(capacity, i, cards.len(), lanes);
            let target = target_of(card)?;
            let load = |kernel| load(&modules, card, kernel);
            let work = card.alloc(bytes)?;
            work.view(bytes - RAISED, RAISED)?.fill(0)?;
            ranks.push(Rank {
                scan: load(index_scan(target))?,
                attend: load(nano_partial(target, HALF))?,
                attend_rows: (!HALF && lanes > 1 && cards.len() > 1)
                    .then(|| load(nano_partial_rows(target)))
                    .transpose()?,
                fold: load(fold(target))?,
                work,
            });
        }
        let alone = match cards {
            [card] => {
                let load = |build: fn(Target) -> Result<PtxKernel, EmitError>| {
                    load(&modules, card, build(target_of(card)?))
                };
                let rows = (lanes > 1)
                    .then(|| Ok::<_, EngineError>([load(nano_row_scores)?, load(nano_row_sums)?]))
                    .transpose()?;
                Some(Alone {
                    store: load(cache_rows)?,
                    pick: load(index_pick)?,
                    rows,
                })
            }
            _ => None,
        };

        let join = if !HALF && cards.len() > 1 && lanes > 1 {
            let card = &cards[0];
            let kernel =
                crate::emitter::kernels::nemochonk::rank_merge(target_of(card)?, cards.len());
            Some(load(&modules, card, kernel)?)
        } else {
            None
        };
        Ok(Self {
            join,
            alone,
            ranks,
            capacity,
            lanes,
            threads: host_threads(),
            card_blocks: cards.first().ok_or_else(invalid)?.info().multiprocessors as usize,
        })
    }

    /// The chosen local rows of each row of a group, in chronological order. A prefix that needs no selection
    /// reaches no card.
    fn select<'a>(
        &self,
        rows: &[SparseQuery<'_>],
        visible: &impl Fn(usize, usize) -> Result<Option<Planes<'a>>, EngineError>,
        raw: &mut [Vec<u8>],
    ) -> Result<Vec<Lists>, EngineError> {
        let asked: Vec<_> = rows.iter().filter(|row| row.visible > PICKS).collect();
        let Some(longest) = asked.iter().map(|row| row.visible).max() else {
            return Ok(rows.iter().map(|_| None).collect());
        };
        let queries = asked.iter().flat_map(|row| pack(row.index));
        let weights = asked.iter().flat_map(|row| pack(row.weights));
        let upload: Vec<u8> = queries.chain(weights).collect();
        let ranks = self.ranks.len();
        let own = |rank| move |row: &&SparseQuery<'_>| slice_positions(row.visible, rank, ranks);
        let counts: Vec<Vec<_>> = (0..ranks)
            .map(|rank| asked.iter().map(own(rank)).collect())
            .collect();
        for (i, r) in self.ranks.iter().enumerate() {
            let Some([_, _, key]) = visible(i, longest)? else {
                continue;
            };
            let queries = r.work.view(0, asked.len() * INDEX_QUERY)?;
            let weights = r.work.view(queries.len(), asked.len() * INDEX_WEIGHT)?;
            r.work.view(0, upload.len())?.write(&upload)?;
            let at = self.lanes * BASE;
            self.scan(i, asked.len(), &key, [&queries, &weights], at)?;
        }
        self.collect(&counts, raw)?;
        let raw = &*raw;
        let scores = counts.iter().flatten().sum::<usize>();
        let threads = self.threads.min(scores / SCORES_A_THREAD);
        let mut chosen = spread(asked.len(), threads, |lane| {
            let local = lane_scores(raw, &counts, lane);
            let local = local.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let visible = asked[lane].visible;
            let picks = selected_positions(&local, visible).map_err(error)?;
            selected_rows(&picks, visible, ranks).map_err(error)
        })?
        .into_iter();
        rows.iter()
            .map(|row| {
                let chosen = (row.visible > PICKS).then(|| chosen.next().ok_or_else(invalid));
                chosen.transpose()
            })
            .collect()
    }

    /// Queue the scores of `rows` rows over the index rows `key` of one rank, `[rows, positions]` at `at` of the work.
    fn scan(
        &self,
        rank: usize,
        rows: usize,
        key: &DeviceView<'_>,
        [queries, weights]: [&DeviceView<'_>; 2],
        at: usize,
    ) -> Result<(), EngineError> {
        let r = &self.ranks[rank];
        let visible = key.len() / 128;
        let scores = r.work.view(at, 4 * rows * visible)?;
        let sizes = [queries.len(), weights.len()];
        if sizes != [INDEX_QUERY, INDEX_WEIGHT].map(|bytes| rows * bytes) {
            return Err(invalid());
        }
        let [rows, visible] = [rows, visible].map(|n| n as u32);
        let grid = index_scan_grid(rows, visible).ok_or_else(invalid)?;
        let args = [key, queries, weights, &scores].map(Arg::View);
        let [key, queries, weights, scores] = args;
        let args = [
            key,
            queries,
            weights,
            scores,
            Arg::U32(rows),
            Arg::U32(visible),
        ];
        r.scan.launch(&grid, &args, None).map_err(error)
    }

    /// Wait for the scores of a group.
    fn collect(&self, counts: &[Vec<usize>], raw: &mut [Vec<u8>]) -> Result<(), EngineError> {
        for ((r, counts), raw) in self.ranks.iter().zip(counts).zip(raw) {
            let bytes = 4 * counts.len() * counts.iter().copied().max().unwrap_or(0);
            if bytes == 0 {
                continue;
            }
            if raw.len() < bytes {
                raw.try_reserve_exact(bytes - raw.len())
                    .map_err(|_| EngineError::from("Nano readback reservation failed"))?;
                raw.resize(bytes, 0);
            }
            r.work
                .view(self.lanes * BASE, bytes)?
                .read(&mut raw[..bytes])?;
        }
        Ok(())
    }

    /// The rows that the next launch answers, at most `most`.
    fn next<'q, 'r>(&self, rows: &'q [SparseQuery<'r>], most: usize) -> &'q [SparseQuery<'r>] {
        let limits = [self.ranks.len(), self.capacity, self.lanes, most];
        &rows[..together(rows.iter().map(|row| row.visible), limits)]
    }

    /// Queue the records and the folds of a group on one rank, whose query rows come from the host and whose slices take
    /// their place. A rank without a position of any row has none. A row reads only its own prefix, whatever the others
    /// see.
    fn partials<'a>(
        &self,
        rank: usize,
        rows: &[SparseQuery<'_>],
        lists: &[Lists],
        queries: &[u8],
        visible: &impl Fn(usize, usize) -> Result<Option<Planes<'a>>, EngineError>,
    ) -> Result<bool, EngineError> {
        let own = |row: &SparseQuery<'_>| slice_positions(row.visible, rank, self.ranks.len());
        let whole = rows.iter().zip(lists).filter(|(_, lists)| lists.is_none());
        let shared = whole.map(|(row, _)| own(row)).max().unwrap_or(0);
        let mut listed: Vec<u32> = (0..shared as u32).collect();
        let mut lanes = Vec::with_capacity(rows.len());
        let mut records = 0;
        for (row, lists) in rows.iter().zip(lists) {
            let (selected, start) = match lists {
                None => (own(row), 0),
                Some(lists) => {
                    listed.extend(&lists[rank]);
                    (lists[rank].len(), listed.len() - lists[rank].len())
                }
            };
            lanes.push([selected, own(row), start, records].map(|n| n as u32));
            records += HEADS * selected.div_ceil(32);
        }
        if records == 0 {
            return Ok(false);
        }
        let longest = rows.iter().map(|row| row.visible).max().unwrap_or(0);
        let [k, v, _] = visible(rank, longest)?.ok_or_else(invalid)?;
        let work = &self.ranks[rank].work;
        let x = work.view(0, queries.len())?;
        x.write(queries)?;
        let upload = [lanes.as_flattened(), &listed].concat();
        let upload = bytes(&upload, u32::to_le_bytes);
        // The slices lie before the lanes, where the host finds them for any list.
        let start = self.slices(rank, rows.len())?;
        let lane = work.view(start.len() + x.len(), lanes.len() * LANE)?;
        let list = x.len() + start.len() + lane.len();
        let list = work.view(list, upload.len() - lane.len())?;
        work.view(x.len() + start.len(), upload.len())?
            .write(&upload)?;
        self.records(rank, &lanes, [&k, &v, &x, &list, &lane], 0)?;
        let folded = Folded {
            out: &x,
            first: 0,
            whole: false,
        };
        self.folds(rank, &lanes, &lane, &folded, &start)?;
        Ok(true)
    }

    /// The slices of a group whose query rows came from the host, behind those rows.
    fn slices(&self, rank: usize, rows: usize) -> Result<DeviceView<'_>, EngineError> {
        Ok(self.ranks[rank].work.view(rows * QUERY, rows * SLICES)?)
    }

    /// Queue the records of a group, whose query rows start at row `first` of the third view.
    fn records(
        &self,
        rank: usize,
        lanes: &[[u32; 4]],
        [k, v, x, list, lane]: [&DeviceView<'_>; 5],
        first: usize,
    ) -> Result<(), EngineError> {
        let [y, marks] = self.answers(rank, records(lanes))?;
        let views = [k, v, x, list, lane, &y, &marks];
        let first = first as u32;
        let sizes = views.map(DeviceView::len);
        let r = &self.ranks[rank];
        let (attend, grid) = match &r.attend_rows {
            Some(rows) if lanes.len() > 1 => (rows, nano_partial_rows_grid(lanes, first, sizes)),
            _ => (&r.attend, nano_partial_grid(lanes, first, HALF, sizes)),
        };
        let grid = grid.ok_or_else(invalid)?;
        let [k, v, x, list, lane, y, marks] = views.map(Arg::View);
        let args = [k, v, x, list, lane, y, marks, Arg::U32(first)];
        attend.launch(&grid, &args, None).map_err(error)
    }

    /// The sums of a group's records on one rank, and the peaks and masses behind them.
    fn answers(&self, rank: usize, records: usize) -> Result<[DeviceView<'_>; 2], EngineError> {
        let work = &self.ranks[rank].work;
        let start = self.lanes * BASE;
        Ok([
            work.view(start, records * 1024)?,
            work.view(start + records * 1024, records * 8)?,
        ])
    }

    /// Queue the folds of a group's records. Every record holds a maximum of weight one, and no weight is larger. The
    /// cache holds finite values alone, so sums under an admitted peak and mass are finite.
    fn folds(
        &self,
        rank: usize,
        lanes: &[[u32; 4]],
        lane: &DeviceView<'_>,
        to: &Folded<'_, '_>,
        slices: &DeviceView<'_>,
    ) -> Result<(), EngineError> {
        let [y, marks] = self.answers(rank, records(lanes))?;
        let views = [&y, &marks, lane, to.out, slices];
        let first = to.first as u32;
        let grid = fold_grid(lanes, first, views.map(DeviceView::len)).ok_or_else(invalid)?;
        let raised = self.raised(rank)?;
        let [y, marks, lane, out, slices] = views.map(Arg::View);
        let args = [
            y,
            marks,
            lane,
            out,
            slices,
            Arg::View(&raised),
            Arg::U32(first),
            Arg::U32(to.whole.into()),
        ];
        let fold = &self.ranks[rank].fold;
        fold.launch(&grid, &args, None).map_err(error)
    }

    /// The word that a value raises which no definition admits. It is never lowered, because the pass that raised it fails
    /// and takes its seat along.
    pub(crate) fn raised(&self, rank: usize) -> Result<DeviceView<'_>, EngineError> {
        let work = &self.ranks[rank].work;
        Ok(work.view(work.len() - RAISED, 4)?)
    }

    /// Wait for the queued work and refuse a pass that met such a value.
    pub(crate) fn check(&self) -> Result<(), EngineError> {
        for rank in 0..self.ranks.len() {
            let mut word = [0; 4];
            self.raised(rank)?.read(&mut word)?;
            if word != [0; 4] {
                return Err("nonfinite Nano sparse attention".into());
            }
        }
        Ok(())
    }

    /// Attend with one group. Every rank with a position of it leaves its folds in the place of the queries, and the host
    /// has their peaks and masses.
    fn attend<'a>(
        &self,
        rows: &[SparseQuery<'_>],
        queries: &[u8],
        visible: &impl Fn(usize, usize) -> Result<Option<Planes<'a>>, EngineError>,
        raw: &mut [Vec<u8>],
    ) -> Result<Vec<Option<Marks>>, EngineError> {
        let lists = self.select(rows, visible, raw)?;
        let held = (0..self.ranks.len())
            .map(|rank| self.partials(rank, rows, &lists, queries, visible))
            .collect::<Result<Vec<_>, _>>()?;
        let marks = held.into_iter().enumerate().map(|(rank, held)| {
            let read = || {
                let slices = self.slices(rank, rows.len())?;
                let mut raw = vec![0; slices.len()];
                slices.read(&mut raw)?;
                Ok(unpack(&raw).as_chunks::<2>().0.to_vec())
            };
            held.then(read).transpose()
        });
        let marks = marks.collect::<Result<_, EngineError>>()?;
        self.check()?;
        Ok(marks)
    }

    /// Lay out the pass of `rows` rows at `first` on a card alone and send its lanes, which every sparse layer reads.
    /// Call it before the pass queues anything, because the upload waits for the card.
    pub(crate) fn stage(&self, first: usize, rows: usize) -> Result<AttendedRows, EngineError> {
        let end = first.checked_add(rows).filter(|&end| end <= self.capacity);
        let ([rank], Some(end)) = (self.ranks.as_slice(), end) else {
            return Err(invalid());
        };
        // The lists of several rows lie before their scores. A row alone keeps the work of a decode row.
        let several = rows > 1;
        let answers = self.lanes * BASE;
        let room = rank.work.len() - RAISED - answers;
        let mut groups = Vec::new();
        let mut done = first;
        while done < end {
            let count = if several {
                gathered(done + 1..end + 1, room, self.card_blocks)
            } else {
                1
            };
            let [mut records, mut picks] = [0; 2];
            let group = (0..count).map(|row| {
                let visible = done + row + 1;
                let selected = visible.min(PICKS);
                let list = if visible <= PICKS {
                    WHOLE_LIST_AT
                } else {
                    picks += 1;
                    usize::from(several) * answers + (picks - 1) * LIST
                };
                let lane = [selected, visible, list / 4, records].map(|n| n as u32);
                records += HEADS * selected.div_ceil(32);
                lane
            });
            groups.push(group.collect::<Vec<_>>());
            done += count;
        }
        let list: Vec<u32> = (0..PICKS as u32).collect();
        let lanes = groups.concat();
        let upload = bytes(&[&list, lanes.as_flattened()].concat(), u32::to_le_bytes);
        if WHOLE_LIST_AT + upload.len() > answers {
            return Err(invalid());
        }
        let at = WHOLE_LIST_AT;
        rank.work.view(at, upload.len())?.write(&upload)?;
        Ok(AttendedRows {
            first,
            rows,
            groups,
        })
    }

    /// Queue the cache rows of a staged pass, from its FP32 planes `[rows,256]`, `[rows,256]` and `[rows,128]`, into the
    /// places of these rows in the cache.
    pub(crate) fn store(
        &self,
        staged: &AttendedRows,
        planes: &DeviceView<'_>,
        places: &Planes<'_>,
    ) -> Result<(), EngineError> {
        let sizes = [planes, &places[0], &places[1], &places[2]].map(DeviceView::len);
        let alone = self.alone.as_ref().ok_or_else(invalid)?;
        if sizes != [2560, 256, 256, 128].map(|width| staged.rows * width) {
            return Err(invalid());
        }
        let rows = staged.rows as u32;
        let grid = cache_rows_grid(rows).ok_or_else(invalid)?;
        let raised = self.raised(0)?;
        let [k, v, index] = places;
        let [planes, k, v, index, raised] = [planes, k, v, index, &raised].map(Arg::View);
        let args = [planes, k, v, index, raised, Arg::U32(rows)];
        alone.store.launch(&grid, &args, None).map_err(error)
    }

    /// Attend with the rows of a staged pass on a card alone. Their queries lie in the first of `places`, `[rows,4096]`,
    /// and the finished rows go to the second. `index` holds the index queries and weights of every row where the pass
    /// selects, and `planes` the longest prefix. Nothing is read back: [`Self::check`] closes the pass. The rows share
    /// launches, never a sum, so each has the bits of a pass of its own.
    pub(crate) fn run(
        &self,
        staged: &AttendedRows,
        places: [&DeviceView<'_>; 2],
        index: Option<[&DeviceView<'_>; 2]>,
        planes: &Planes<'_>,
    ) -> Result<(), EngineError> {
        let alone = self.alone.as_ref().ok_or_else(invalid)?;
        let longest = staged.first + staged.rows;
        let [k, v, key] = planes;
        let sizes = [places[0], places[1], k, v, key].map(DeviceView::len);
        let rows = staged.rows * QUERY;
        if sizes != [rows, rows, longest * 256, longest * 256, longest * 128] {
            return Err(invalid());
        }
        let several = staged.rows > 1;
        let work = &self.ranks[0].work;
        let raised = self.raised(0)?;
        let mut at = LANES_AT;
        let mut first = 0;
        for lanes in &staged.groups {
            let lane = work.view(at, lanes.len() * LANE)?;
            at += lane.len();
            let picks = lanes.iter().filter(|lane| lane[1] as usize > PICKS).count();
            let behind = self.lanes * BASE + usize::from(several) * picks * LIST;
            // Every list, wherever it lies.
            let list = work.view(0, behind)?;
            if picks > 0 {
                let visible = lanes.last().ok_or_else(invalid)?[1] as usize;
                let [queries, weights] = index.ok_or_else(invalid)?;
                let index = [
                    queries.part(first * INDEX_QUERY, lanes.len() * INDEX_QUERY)?,
                    weights.part(first * INDEX_WEIGHT, lanes.len() * INDEX_WEIGHT)?,
                ];
                let key = key.part(0, visible * 128)?;
                self.scan(0, lanes.len(), &key, index.each_ref(), behind)?;
                let count = lanes.len() as u32;
                let scores = work.view(behind, 4 * lanes.len() * visible)?;
                let grid = index_pick_grid(count).ok_or_else(invalid)?;
                let [scores, lane, list, raised] = [&scores, &lane, &list, &raised].map(Arg::View);
                let args = [scores, lane, list, raised, Arg::U32(visible as u32)];
                alone.pick.launch(&grid, &args, None).map_err(error)?;
            }
            if several {
                let rows = alone.rows.as_ref().ok_or_else(invalid)?;
                self.finish(
                    rows,
                    lanes,
                    [k, v, places[0], &list, &lane, places[1]],
                    first,
                )?;
            } else {
                self.records(0, lanes, [k, v, places[0], &list, &lane], first)?;
                let folded = Folded {
                    out: places[1],
                    first,
                    whole: true,
                };
                let slices = work.view(LIST, SLICES)?;
                self.folds(0, lanes, &lane, &folded, &slices)?;
            }
            first += lanes.len();
        }
        Ok(())
    }

    /// Queue the scores and then the sums of a group on a card alone, whose query and output rows start at row `first` of
    /// the third and the last view. The scores lie where the index scores were, which the lists have read.
    fn finish(
        &self,
        [scores, sums]: &[Arc<LoadedKernel>; 2],
        lanes: &[[u32; 4]],
        [k, v, x, list, lane, out]: [&DeviceView<'_>; 6],
        first: usize,
    ) -> Result<(), EngineError> {
        let work = &self.ranks[0].work;
        let tiles = records(lanes) / HEADS;
        let score = work.view(list.len(), tiles * TILE_SCORES)?;
        let peak = work.view(list.len() + score.len(), tiles * TILE_PEAKS)?;
        let views = [k, v, x, list, lane, &score, &peak, out];
        let first = first as u32;
        let grids = nano_row_grids(lanes, first, views.map(DeviceView::len));
        let [scored, summed] = grids.ok_or_else(invalid)?;
        let raised = self.raised(0)?;
        let [k, v, x, list, lane, score, peak, out] = views.map(Arg::View);
        let args = [k, x, list, lane, score, peak, Arg::U32(first)];
        scores.launch(&scored, &args, None).map_err(error)?;
        let raised = Arg::View(&raised);
        let args = [v, list, lane, score, peak, out, raised, Arg::U32(first)];
        sums.launch(&summed, &args, None).map_err(error)
    }

    /// Answer the query rows of a pass, `[rows, 4096]` FP32 bytes on the host. Every rank folds its own tiles, and
    /// the ranks' slices of a row meet here in rank order.
    fn merge<'a>(
        &self,
        rows: &[SparseQuery<'_>],
        queries: &[u8],
        visible: impl Fn(usize, usize) -> Result<Option<Planes<'a>>, EngineError>,
    ) -> Result<Vec<f32>, EngineError> {
        if !valid_prefixes(rows, self.capacity) || queries.len() != rows.len() * QUERY {
            return Err(invalid());
        }
        let mut raw = vec![Vec::new(); self.ranks.len()];
        let mut outputs = Vec::with_capacity(rows.len() * QUERY / 4);
        let mut done = 0;
        while done < rows.len() {
            let group = self.next(&rows[done..], self.lanes);
            let count = group.len();
            let sent = &queries[done * QUERY..(done + count) * QUERY];
            let marks = self.attend(group, sent, &visible, &mut raw)?;
            let size = count * QUERY;
            let mut slices = Vec::with_capacity(self.ranks.len());
            for ((r, marks), raw) in self.ranks.iter().zip(marks).zip(&mut raw) {
                let Some(marks) = marks else { continue };
                raw.resize(raw.len().max(size), 0);
                r.work.view(0, size)?.read(&mut raw[..size])?;
                slices.push((&*raw, marks));
            }
            let threads = self.threads.min(slices.len() * size / 4 / WORDS_A_THREAD);
            let merged = spread(count, threads, |row| {
                let parts: Vec<_> = slices
                    .iter()
                    .map(|(raw, marks)| {
                        (unpack(&raw[row * QUERY..][..QUERY]), &marks[row * HEADS..])
                    })
                    .collect();
                combine(&parts)
            })?;
            outputs.extend(merged.into_iter().flatten());
            done += count;
        }
        Ok(outputs)
    }

    /// Reuse the consumed tile records. The first fold is already at
    /// offset zero. Place each peer at its physical rank offset, followed
    /// by the coefficients. An empty rank has no copy and no read.
    fn merge_on_card<'a>(
        &self,
        rows: &[SparseQuery<'_>],
        queries: &[u8],
        visible: impl Fn(usize, usize) -> Result<Option<Planes<'a>>, EngineError>,
        output: &DeviceView<'_>,
        join: &LoadedKernel,
        batch: usize,
    ) -> Result<(), EngineError> {
        let n = self.ranks.len();
        let root = &self.ranks[0];
        let mut raw = vec![Vec::new(); n];

        let mut done = 0;
        while done < rows.len() {
            let group = self.next(&rows[done..], batch);
            let size = group.len() * QUERY;
            let sent = &queries[done * QUERY..done * QUERY + size];
            let marks = self.attend(group, sent, &visible, &mut raw)?;
            let params = rank_coefficients(&marks, group.len())?;
            let data = root.work.view(0, n * size)?;
            for (rank, m) in marks.iter().enumerate().skip(1) {
                if m.is_some() {
                    data.write_peer(rank * size, &self.ranks[rank].work.alias(0, size)?)?;
                }
            }
            let coeff = root.work.view(n * size, params.len() * 4)?;
            coeff.write(&bytes(&params, f32::to_le_bytes))?;
            let grid = crate::kernel::LaunchConfig {
                grid: [HEADS as u32, group.len() as u32, 1],
                block: [256, 1, 1],
                dynamic_shared_bytes: 0,
            };
            let args = [
                Arg::View(&data),
                Arg::View(&coeff),
                Arg::View(output),
                Arg::U32(size as u32),
                Arg::U32(done as u32),
            ];
            join.launch(&grid, &args, None).map_err(error)?;
            done += group.len();
        }

        Ok(())
    }

    /// Attend with the query rows of a pass over several cards, `[rows, 4096]` on the first of them, and leave the merged
    /// rows in the second view there, queued and unread. `visible` names a rank and a prefix length, and every row reads
    /// only its own prefix. The caller has stored the prefixes of all rows. The rows of a pass share launches, uploads
    /// and waits, never a sum, so each has the bits of a pass of its own. A nonfinite query is refused here, since
    /// no peak or mass survives one. After an error the caller must wait for every card before it writes the cache
    /// or drops this value.
    pub(crate) fn execute<'a>(
        &self,
        rows: &[SparseQuery<'_>],
        places: [&DeviceView<'_>; 2],
        visible: impl Fn(usize, usize) -> Result<Option<Planes<'a>>, EngineError>,
    ) -> Result<(), EngineError> {
        let size = rows.len() * QUERY;
        if !valid_prefixes(rows, self.capacity) || places.map(DeviceView::len) != [size; 2] {
            return Err(invalid());
        }
        let mut queries = vec![0; size];
        places[0].read(&mut queries)?;
        if let Some(join) = self.join.as_ref().filter(|_| rows.len() > 1) {
            let ranks = self.ranks.len();
            let line = QUERY * ranks + HEADS * (ranks + 1) * 4;
            let room = self.ranks[0].work.len() - RAISED;
            let batch = self.lanes.min(room / line);
            if batch != 0 {
                return self.merge_on_card(rows, &queries, visible, places[1], join, batch);
            }
        }
        let merged = self.merge(rows, &queries, visible)?;
        places[1].write(&bytes(&merged, f32::to_le_bytes))?;
        Ok(())
    }
}

/// The records of a group.
fn records(lanes: &[[u32; 4]]) -> usize {
    let tiles = lanes.iter().map(|lane| lane[0].div_ceil(32) as usize);
    HEADS * tiles.sum::<usize>()
}

fn load(
    modules: &ModuleMap,
    card: &Arc<Card>,
    kernel: Result<PtxKernel, EmitError>,
) -> Result<Arc<LoadedKernel>, EngineError> {
    let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
    modules
        .load(card, &kernel.descriptor, &kernel.image)
        .map_err(error)
}

/// Preserve physical order and the exact binary32 weights of
/// combine_slice_records. A zero weight from underflow is still a
/// participating rank, distinct from a missing slice.
fn rank_coefficients(marks: &[Option<Marks>], rows: usize) -> Result<Vec<f32>, EngineError> {
    let n = marks.len();
    let mut params = Vec::with_capacity(rows * HEADS * (n + 1));

    for h in 0..rows * HEADS {
        let active = marks
            .iter()
            .map(|rank| rank.as_ref().map(|m| m[h]).filter(|m| m[1] > 0.));
        let peak = active
            .clone()
            .flatten()
            .map(|m| m[0])
            .fold(-f32::MAX, f32::max);
        let mut total = 0f32;
        for m in active {
            if let Some([max, mass]) = m {
                let w = ((max - peak) * LOG2_E).exp2();
                total = w.mul_add(mass, total);
                params.push(w);
            } else {
                params.push(-1.);
            }
        }
        if !(total >= 1. && total.is_finite()) {
            return Err(invalid());
        }
        params.push(total.recip());
    }

    Ok(params)
}

/// One merged row from the slices of the ranks that hold a position of it, in rank order: their folded sums, and
/// their peaks and masses from this row's first head on.
fn combine(parts: &[(Vec<f32>, &[[f32; 2]])]) -> Result<Vec<f32>, EngineError> {
    let mut row = Vec::with_capacity(QUERY / 4);
    for head in 0..HEADS {
        let held = parts.iter().filter(|(_, marks)| marks[head][1] > 0.);
        let slices: Vec<_> = held
            .map(|(sums, marks)| SliceRecord {
                accumulator: sums[256 * head..][..256].to_vec(),
                maximum: marks[head][0],
                total: marks[head][1],
            })
            .collect();
        row.extend(combine_slice_records(&slices, LOG2_E).map_err(error)?);
    }
    if !row.iter().all(|v| v.is_finite()) {
        return Err("overflow in Nano attention merge".into());
    }
    Ok(row)
}

pub struct NanoPrediction {
    cache: NanoMtpCache,
    work: SparseWork<true>,
}

impl NanoPrediction {
    pub fn allocate(
        cards: &[Arc<Card>],
        free: &[u64],
        capacity: usize,
        target: (&[PrecisionRoleRepr], &[PrecisionRoleRepr]),
        draft: (&[PrecisionRoleRepr], &[PrecisionRoleRepr]),
    ) -> Result<(Self, Vec<u64>), EngineError> {
        if cards.len() != free.len()
            || !(1..=1 << 20).contains(&capacity)
            || tenta_tensor_parallel::nemochonk::seat_state(capacity, cards.len()).is_err()
        {
            return Err(invalid());
        }
        let mut left = Vec::new();
        for (i, (card, &budget)) in cards.iter().zip(free).enumerate() {
            target_of(card)?;
            let bytes = scratch(capacity, i, cards.len(), 1) as u64;
            left.push(
                budget
                    .checked_sub(bytes.next_multiple_of(CLASS_GRANULE))
                    .ok_or_else(invalid)?,
            );
        }
        let (cache, remaining) = NanoMtpCache::allocate(cards, &left, capacity, target, draft)?;

        let work = SparseWork::bind(cards, capacity, 1)?;
        Ok((Self { cache, work }, remaining))
    }
    pub fn truncate(&mut self, keep: usize) -> Result<(), EngineError> {
        self.cache.truncate(keep)
    }
    pub fn append(&mut self, position: usize, row: &[f32; 640]) -> Result<(), EngineError> {
        self.cache.append(position, row)
    }
    pub fn attend(
        &mut self,
        q: &[f32; 4096],
        index_query: &[f32; 512],
        weights: &[f32; 4],
    ) -> Result<Vec<f32>, EngineError> {
        if self.cache.lost
            || self.cache.length == 0
            || q.iter()
                .chain(index_query)
                .chain(weights)
                .any(|x| !x.is_finite())
        {
            return Err(invalid());
        }
        let row = SparseQuery {
            visible: self.cache.length,
            index: index_query,
            weights,
        };
        let queries = bytes(q, f32::to_le_bytes);
        let result = self
            .work
            .merge(from_ref(&row), &queries, |rank, _| self.cache.visible(rank));
        if result.is_err() {
            self.cache.lost = true;
            for r in &self.work.ranks {
                let _ = r.work.card().synchronize();
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn an_absent_rank_is_different_from_a_weight_that_underflows() {
        let rank = |peak, mass| Some(vec![[peak, mass]; HEADS * 2]);
        let absent = rank(0., 0.);
        let params =
            rank_coefficients(&[rank(-500., 1.), None, absent.clone(), rank(2., 2.)], 2).unwrap();
        assert_eq!(params.len(), 2 * HEADS * 5);
        for &words in params.as_chunks::<5>().0 {
            assert_eq!(words, [0., -1., -1., 1., 0.5]);
        }
        assert!(rank_coefficients(&[None, absent], 2).is_err());
    }

    #[test]
    fn every_query_needs_a_backed_prefix() {
        let row = |visible| SparseQuery {
            visible,
            index: &[0.; 512],
            weights: &[0.; 4],
        };
        assert!(!valid_prefixes(&[], 64));
        assert!(valid_prefixes(&[row(1), row(64)], 64));
        for n in [0, 65, usize::MAX] {
            assert!(!valid_prefixes(&[row(1), row(n)], 64));
        }
    }

    #[test]
    fn host_scratch_includes_grouped_scores_and_worker_stacks() {
        let bytes = super::host_scratch(1 << 20, 4, 16, 64);
        assert!(bytes > (16 + 8) * (4 << 20) + 7 * (2 << 20));
        assert!(bytes > super::host_scratch(2048, 4, 16, 64));
        assert!(super::host_scratch(1 << 20, 1, 1, 16) > 8 << 20);
    }

    #[test]
    fn changing_rank_concentration_retains_four_full_readbacks() {
        let bytes = super::host_scratch(8448, 4, 16, 64);
        let one = 16 * 64 * super::PARTIAL * 4;
        // The four groups can select disjoint ranks, one full rank per group.
        assert!(bytes >= (4 * one) as u64 + 7 * (2 << 20));
    }

    use super::super::NanoSparse;
    use super::*;
    use tenta_tensor_parallel::nemochonk::{NanoPartialOrder, merge_selected};

    #[test]
    fn spread_drains_a_panicking_worker_after_the_first_refusal() {
        let result = spread(3, 3, |row| match row {
            0 => Err(EngineError::from("first row refused")),
            1 => panic!("worker fault"),
            _ => Ok(row),
        });
        assert_eq!(result.unwrap_err().0, "first row refused");
    }

    /// The rows come back in order for any count of threads, and the first refused one is reported.
    #[test]
    fn spread_rows_keep_their_order() {
        for count in 0..=17 {
            for threads in 0..=9 {
                let rows = spread(count, threads, |row| Ok(row * row)).unwrap();
                assert!(rows.into_iter().eq((0..count).map(|row| row * row)));
                for bad in 0..count {
                    let answer = spread(count, threads, |row| {
                        if row >= bad {
                            return Err(EngineError(format!("row {row}")));
                        }
                        Ok(row)
                    });
                    assert_eq!(answer.unwrap_err().0, format!("row {bad}"));
                }
            }
        }
    }

    #[test]
    fn a_lane_takes_its_own_scores_of_every_rank() {
        let words = |range: std::ops::Range<u32>| {
            let words = range.map(|v| v as f32).collect::<Vec<_>>();
            pack(&words).collect::<Vec<u8>>()
        };
        // The second rank has no score for lane 0, and its buffer kept a longer group's tail.
        let raw = [words(0..9), words(10..24)];
        let counts = [vec![1, 2, 3], vec![0, 4, 1]];
        let lanes: Vec<_> = (0..3)
            .map(|lane| lane_scores(&raw, &counts, lane))
            .collect();
        assert_eq!(lanes[0], [vec![0.], vec![]]);
        assert_eq!(lanes[1], [vec![3., 4.], vec![14., 15., 16., 17.]]);
        assert_eq!(lanes[2], [vec![6., 7., 8.], vec![18.]]);
    }

    /// One lane keeps the price of a one-row pass. The uploads of a full group end before its answers, and
    /// those end inside the work, even where one rank holds every selected position.
    #[test]
    fn a_group_fits_its_work() {
        assert_eq!(scratch(512, 0, 1, 1), 288_928);
        assert_eq!(scratch(512, 0, 1, SPARSE_QUERY_LANES), 4_622_608);
        assert_eq!(scratch(512, 3, 4, SPARSE_QUERY_LANES), 1_452_304);
        assert_eq!(scratch(8192, 0, 1, SPARSE_QUERY_LANES), 17_303_824);
        assert_eq!(QUERY + SLICES + LANE + 4 * PICKS, BASE);
        // The lanes of the widest prompt block follow the list on a card alone, as the lane of a decode row does.
        const { assert!(LANES_AT + LANE <= BASE) };
        const { assert!(LANES_AT + 2048 * LANE <= SPARSE_QUERY_LANES * BASE) };
        for ranks in 1..=4 {
            for capacity in [1, 17, 512, 2048, 2049, 8192, 300_000] {
                for rank in 0..ranks {
                    let room = scratch(capacity, rank, ranks, SPARSE_QUERY_LANES)
                        - SPARSE_QUERY_LANES * BASE
                        - RAISED;
                    let held = slice_positions(capacity, rank, ranks);
                    let tiles = held.min(PICKS).div_ceil(32);
                    assert!(SPARSE_QUERY_LANES * 4 * tiles * PARTIAL <= room);
                    assert!(SPARSE_QUERY_LANES * 4 * held <= room);
                }
            }
        }
    }

    /// Every group of a pass keeps its uploads and records inside the work of each rank, whatever the rows see,
    /// and no row is left out.
    #[test]
    fn rows_share_a_launch_while_their_work_fits() {
        for ranks in 1..=4 {
            for lanes in [1, SPARSE_QUERY_LANES] {
                for capacity in [1, 17, 64, 1280, 2048, 2049, 8192] {
                    for most in [lanes, 64] {
                        for first in [0, 1, 40, 960, 1984, 2047, 2048, 8128] {
                            let seen: Vec<_> = (first + 1..=capacity.min(first + 64)).collect();
                            let mut done = 0;
                            while done < seen.len() {
                                let rest = seen[done..].iter().copied();
                                let count = together(rest, [ranks, capacity, lanes, most]);
                                assert!((1..=most).contains(&count));
                                let group = &seen[done..done + count];
                                let chosen = group.iter().filter(|&&n| n > PICKS).count();
                                for rank in 0..ranks {
                                    let own = |n| slice_positions(n, rank, ranks);
                                    let work = scratch(capacity, rank, ranks, lanes);
                                    let tiles = group.iter().map(|&n| most_tiles(own(n)));
                                    let tiles = tiles.sum::<usize>();
                                    let room = work - lanes * BASE - RAISED;
                                    assert!(4 * tiles * PARTIAL <= room);
                                    // A list of a chosen row holds at most every pick.
                                    let lists = chosen + usize::from(chosen < count);
                                    let sent = count * (QUERY + SLICES + LANE);
                                    let sent = sent + 4 * PICKS * lists;
                                    assert!(most > lanes || sent <= lanes * BASE);
                                    assert!(chosen == 0 || count <= lanes);
                                }
                                done += count;
                            }
                        }
                    }
                }
            }
        }
    }

    /// The groups of a pass on a card alone hold every row once, their lists and scores fit behind the uploads, and no
    /// price of the work moved for them.
    #[test]
    fn a_pass_on_a_card_alone_is_a_few_even_groups() {
        let room = |capacity| {
            scratch(capacity, 0, 1, SPARSE_QUERY_LANES) - SPARSE_QUERY_LANES * BASE - RAISED
        };
        let cut = |first: usize, rows: usize, capacity: usize, blocks| {
            let mut done = first;
            let mut groups = Vec::new();
            while done < first + rows {
                let seen = done + 1..first + rows + 1;
                let count = gathered(seen, room(capacity), blocks);
                assert!(count > 0);
                let last = done + count;
                let picks = (done + 1..=last).filter(|&n| n > PICKS).count();
                let tiles: usize = (done + 1..=last).map(most_tiles).sum();
                let lists = picks * LIST;
                assert!(lists + tiles * (TILE_SCORES + TILE_PEAKS) <= room(capacity));
                assert!(picks == 0 || lists + 4 * count * last <= room(capacity));
                groups.push(count);
                done = last;
            }
            assert_eq!(done, first + rows);
            groups
        };
        // The later a row, the more tiles it has: these three hold 5,643, 5,643 and 5,610 of the 16,896.
        assert_eq!(cut(0, 1024, 8192, 1), [585, 249, 190]);
        assert_eq!(cut(7168, 1024, 8192, 48), [vec![96; 10], vec![64]].concat());
        for capacity in [2, 17, 64, 1280, 2048, 2049, 8192, 300_000, 1 << 20] {
            for first in [0, 1, 40, 960, 1984, 2047, 2048, 8128, 262_000] {
                for rows in [2, 64, 2048] {
                    let end = capacity.min(first + rows);
                    for blocks in [1, 48, 82] {
                        if first < end {
                            cut(first, end - first, capacity, blocks);
                        }
                    }
                }
            }
        }
    }

    /// The rows without a selection of their own share the start of one list on each rank.
    #[test]
    fn a_whole_prefix_is_the_start_of_every_rank() {
        for ranks in 1..=4 {
            for visible in [1, 16, 17, 33, 640, 2047, 2048] {
                let picks: Vec<_> = (0..visible).collect();
                let lists = selected_rows(&picks, visible, ranks).unwrap();
                for (rank, list) in lists.iter().enumerate() {
                    let own = slice_positions(visible, rank, ranks) as u32;
                    assert!(list.iter().copied().eq(0..own));
                }
            }
        }
    }

    /// The fold of one head's tiles on one rank, from their peaks and masses: the four words that `nano_fold` finds for
    /// the head, its peak and its mass. Appends the weight of every tile. With `whole` the rank holds every position
    /// of the row and leaves the finished row, else the slice that [`combine_slice_records`] takes.
    ///
    /// These are the words of `tenta_tensor_parallel::nemochonk::merge_selected`. A single tile is a slice as it is,
    /// so the sums start at the zero that changes no sign. A finished row adds the positive zero of the last fold,
    /// whose only weight is one.
    fn fold_words(marks: &[[f32; 2]], whole: bool, weights: &mut Vec<f32>) -> ([f32; 4], [f32; 2]) {
        let peaks = marks.iter().map(|mark| mark[0]);
        let largest = peaks.fold(f32::NEG_INFINITY, f32::max).max(-f32::MAX);
        let mut total = 0_f32;
        for &[peak, mass] in marks {
            let weight = ((peak - largest) * LOG2_E).exp2();
            total = weight.mul_add(mass, total);
            weights.push(weight);
        }
        let start = if marks.len() == 1 { -0. } else { 0. };
        let [end, scale] = if whole {
            [0., total.recip()]
        } else {
            [-0., 1.]
        };
        ([start, end, scale, 0.], [largest, total])
    }

    /// What `nano_fold` computes for one value of a head.
    fn folded([start, end, scale, _]: [f32; 4], weights: &[f32], values: &[f32]) -> f32 {
        let tiles = weights.iter().zip(values);
        scale * (tiles.fold(start, |sum, (w, v)| w.mul_add(*v, sum)) + end)
    }

    /// The fold on the card and the merge of its slices against the definition, bit for bit: one tile and many,
    /// one rank and several, zeros of both signs, and peaks so far apart that a weight or a product vanishes.
    #[test]
    fn a_fold_on_the_card_has_the_bits_of_the_definition() {
        let mut seed = 342_u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        for ranks in 1..=4 {
            for visible in [1, 16, 17, 32, 33, 64, 65, 200] {
                for spread in [0., 1., 40., 90., 300.] {
                    let picks: Vec<_> = (0..visible).collect();
                    let lists = selected_rows(&picks, visible, ranks).unwrap();
                    // The records of every rank as the definition reads them.
                    let parts: Vec<Vec<f32>> = lists
                        .iter()
                        .map(|list| {
                            let tiles = list.len().div_ceil(32);
                            let mut words = Vec::new();
                            for record in 0..HEADS * tiles {
                                let rows = (list.len() - 32 * (record % tiles)).min(32);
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
                            words
                        })
                        .collect();
                    let views: Vec<_> = parts.iter().map(Vec::as_slice).collect();
                    let order = NanoPartialOrder::HeadTiles;
                    let expected = merge_selected(&picks, visible, order, &views).unwrap();
                    let slices: Vec<_> = parts
                        .iter()
                        .filter(|words| !words.is_empty())
                        .map(|words| {
                            let tiles = words.len() / PARTIAL;
                            let mut sums = Vec::new();
                            let mut marks = Vec::new();
                            for head in words.chunks(258 * tiles) {
                                let own: Vec<_> =
                                    head.chunks(258).map(|r| [r[256], r[257]]).collect();
                                let mut weights = Vec::new();
                                let (fold, mark) = fold_words(&own, ranks == 1, &mut weights);
                                marks.push(mark);
                                sums.extend((0..256).map(|i| {
                                    let values: Vec<_> = head.chunks(258).map(|r| r[i]).collect();
                                    folded(fold, &weights, &values)
                                }));
                            }
                            (sums, marks)
                        })
                        .collect();
                    let found = if ranks == 1 {
                        slices[0].0.clone()
                    } else {
                        let parts: Vec<_> = slices
                            .iter()
                            .map(|(sums, marks)| (sums.clone(), marks.as_slice()))
                            .collect();
                        combine(&parts).unwrap()
                    };
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&found), bits(&expected), "{ranks} {visible} {spread}");
                }
            }
        }
    }

    /// The row that the host's definition makes of the records a one-row pass left on its only card.
    fn defined<'a>(
        work: &SparseWork<false>,
        row: &SparseQuery<'_>,
        visible: &impl Fn(usize, usize) -> Result<Option<Planes<'a>>, EngineError>,
    ) -> Vec<f32> {
        let records = HEADS * most_tiles(row.visible);
        let [sums, marks] = work.answers(0, records).unwrap().map(|view| {
            let mut raw = vec![0; view.len()];
            view.read(&mut raw).unwrap();
            unpack(&raw)
        });
        let rows = sums.chunks(256).zip(marks.chunks(2));
        let words: Vec<f32> = rows.flat_map(|(s, m)| [s, m].concat()).collect();
        // One rank holds every position under its own number. The scores overwrite the records read above.
        let lists = work.select(from_ref(row), visible, &mut [Vec::new()]);
        let list: Vec<_> = match lists.unwrap().remove(0) {
            Some(lists) => lists[0].iter().map(|&p| p as usize).collect(),
            None => (0..row.visible).collect(),
        };
        merge_selected(&list, row.visible, NanoPartialOrder::HeadTiles, &[&words]).unwrap()
    }

    /// Hardware run. A block of rows against passes of one row each, over one rank and over four on one card,
    /// on both sides of the selection. On one rank each pass also has the bits of the host's definition.
    #[test]
    #[ignore = "opens card 0"]
    fn a_group_answers_the_bits_of_one_row_passes_on_a_card() {
        use tenta_core_types::encoding_code::PLAN_FP8_E4M3;
        use tenta_device::plugin::repr::precision_role::{KV_CACHE_KEY, KV_CACHE_VALUE};
        const CAPACITY: usize = 4160;
        // Behind the selection a card alone cuts these rows in more than one group.
        const ROWS: usize = 200;
        let card = crate::driver::Driver::load().unwrap().open(0).unwrap();
        let plan = [KV_CACHE_KEY, KV_CACHE_VALUE].map(|role| {
            PrecisionRoleRepr::request(role, PrecisionRoleRepr::REQUIRED, PLAN_FP8_E4M3, [0; 4])
        });
        let mut seed = 207_u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        // Magnitudes below two, with both signs.
        let rows: Vec<[u8; 640]> = (0..CAPACITY)
            .map(|_| {
                std::array::from_fn(|_| {
                    let v = noise();
                    (v % 0x40) as u8 | ((v >> 8) as u8 & 0x80)
                })
            })
            .collect();
        let mut row = |count: usize| -> Vec<f32> {
            (0..count)
                .map(|_| noise() as f32 / (1 << 23) as f32 - 1.)
                .collect()
        };
        let inputs: Vec<([f32; 512], [f32; 4])> = (0..ROWS)
            .map(|_| (row(512).try_into().unwrap(), row(4).try_into().unwrap()))
            .collect();
        let planes = card.alloc(3 * ROWS * QUERY).unwrap();
        let place = |plane: usize, first: usize, count: usize| {
            let start = (ROWS * plane + first) * QUERY;
            planes.view(start, count * QUERY).unwrap()
        };
        let asked = bytes(&row(ROWS * 4096), f32::to_le_bytes);
        place(0, 0, ROWS).write(&asked).unwrap();
        let read = |view: DeviceView<'_>| {
            let mut raw = vec![0; view.len()];
            view.read(&mut raw).unwrap();
            unpack(&raw)
        };
        let index_rows = (
            card.alloc(ROWS * INDEX_QUERY).unwrap(),
            card.alloc(ROWS * INDEX_WEIGHT).unwrap(),
        );
        for ranks in [1, 4] {
            let cards = vec![Arc::clone(&card); ranks];
            let seats: Vec<_> = (0..ranks)
                .map(|rank| {
                    let free = 1 << 30;
                    let (seat, _) = NanoSparse::allocate(
                        &card,
                        [rank, ranks],
                        &(0..40),
                        CAPACITY,
                        (&plan, &plan),
                        free,
                    )
                    .unwrap();
                    for (block, rows) in rows.chunks(64).enumerate() {
                        seat.store_rows(12, 64 * block, rows).unwrap();
                    }
                    seat
                })
                .collect();
            let visible = |rank: usize, n: usize| seats[rank].visible(12, n);
            let one = SparseWork::<false>::bind(&cards, CAPACITY, 1).unwrap();
            let group = SparseWork::<false>::bind(&cards, CAPACITY, SPARSE_QUERY_LANES).unwrap();
            let answer = |work: &SparseWork<false>,
                          rows: &[SparseQuery<'_>],
                          places: [&DeviceView<'_>; 2]| {
                if ranks > 1 {
                    return work.execute(rows, places, visible);
                }
                let first = rows[0].visible - 1;
                let staged = work.stage(first, rows.len())?;
                assert!(staged.covers(first, rows.len()) && !staged.covers(first + 1, rows.len()));
                let index = [&index_rows.0, &index_rows.1];
                index[0].write(&rows.iter().flat_map(|r| pack(r.index)).collect::<Vec<_>>())?;
                index[1].write(
                    &rows
                        .iter()
                        .flat_map(|r| pack(r.weights))
                        .collect::<Vec<_>>(),
                )?;
                let index = [
                    index[0].view(0, rows.len() * INDEX_QUERY)?,
                    index[1].view(0, rows.len() * INDEX_WEIGHT)?,
                ];
                let prefix = visible(0, first + rows.len())?.unwrap();
                work.run(&staged, places, Some(index.each_ref()), &prefix)?;
                work.check()
            };
            for (first, count) in [
                (0, 64),
                (5, 27),
                (1000, 24),
                (1984, 64),
                (2030, 40),
                (2048, 64),
                (2050, 2),
                (2100, ROWS),
                (4096, 64),
            ] {
                let queries: Vec<_> = inputs[..count]
                    .iter()
                    .enumerate()
                    .map(|(i, (index, weights))| SparseQuery {
                        visible: first + i + 1,
                        index,
                        weights,
                    })
                    .collect();
                let places = [&place(0, 0, count), &place(1, 0, count)];
                answer(&group, &queries, places).unwrap();
                let block = read(place(1, 0, count));
                for (i, (query, found)) in queries.iter().zip(block.chunks(4096)).enumerate() {
                    let places = [&place(0, i, 1), &place(2, i, 1)];
                    answer(&one, from_ref(query), places).unwrap();
                    let alone = read(place(2, i, 1));
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert!(alone.iter().any(|v| *v != 0.));
                    assert_eq!(
                        bits(found),
                        bits(&alone),
                        "{ranks} ranks, row {}",
                        first + i
                    );
                    if ranks == 1 {
                        let row = defined(&one, query, &visible);
                        assert_eq!(bits(&alone), bits(&row), "row {}", first + i);
                    }
                }
            }
            // A row that no definition admits fails its pass, and every later one of its seat.
            if ranks == 1 {
                let mut index = inputs[0].0;
                index[511] = f32::NAN;
                let query = |visible, index| SparseQuery {
                    visible,
                    index,
                    weights: &inputs[0].1,
                };
                let places = [&place(0, 0, 1), &place(1, 0, 1)];
                answer(&one, &[query(PICKS, &index)], places).unwrap();
                assert!(answer(&one, &[query(PICKS + 1, &index)], places).is_err());
                assert!(answer(&one, &[query(PICKS + 1, &inputs[0].0)], places).is_err());
            }
        }
    }
}
