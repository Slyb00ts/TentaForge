// =============================================================================
// File: nano_prediction.rs
// Description: Native Nano MTP half-plane attention with global sparse selection.
// Example: let output = layer.attend(&query, &index_query, &weights)?;
// =============================================================================

use super::NanoMtpCache;
use crate::driver::DeviceView;
use crate::driver::{Arg, DeviceBuffer, LoadedKernel, ModuleMap};
use crate::driver::{CLASS_GRANULE, Card};
use crate::emitter::kernels::nemochonk::{
    nano_fold, nano_fold_grid, nano_index_f32, nano_index_grid, nano_partial, nano_partial_grid,
};
use crate::engine::EngineError;
use crate::engine::target_of;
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
/// Bytes of one row's index queries and weights.
const INDEX: usize = (512 + 4) * 4;
/// Words that all sixteen heads leave for one tile of 32 positions: their sums, then a peak and a mass each.
const PARTIAL: usize = HEADS * 258;
/// Bytes of one row's lane in a launch.
const LANE: usize = 16;
/// Upload bytes of one row: its queries, its lane and its longest row list.
const BASE: usize = QUERY + LANE + PICKS * 4;
const _: () = assert!(INDEX <= BASE && INDEX.is_multiple_of(16) && BASE.is_multiple_of(16));
/// Bytes with which one row's heads start and end their folds, and the weights of its most tiles.
const FOLDS: usize = HEADS * 16;
const WEIGHTS: usize = PICKS.div_ceil(32) * HEADS * 4;
/// Most rows of one launch. Their queries stay on the card, so the uploads of one lane hold the lanes and the
/// folds of them all, beside a list of its own and one that the rows without a selection share.
const GROUP: usize = 64;
const _: () = assert!(
    GROUP * LANE + 2 * PICKS * 4 <= BASE
        && GROUP * (LANE + FOLDS) + WEIGHTS <= BASE
        && QUERY + LANE + FOLDS + WEIGHTS <= BASE
);

/// Rows of a prompt block that share their uploads and waits.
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
    fold: Arc<LoadedKernel>,
    work: DeviceBuffer,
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

/// Where the query rows of a group lie, `[rows, 4096]`, and where its folds leave their rows.
enum Rows<'a, 'v> {
    /// Both planes of a pass on the only card, and the group's first row in them.
    Card([&'a DeviceView<'v>; 2], usize),
    /// The group's bytes on the host. Every rank takes them and leaves its own slice in their place.
    Host(&'a [u8]),
}

/// The local rows that one row of a group reads on every rank. A prefix without a selection has no lists.
type Lists = Option<Vec<Vec<u32>>>;

/// The records that one group left on a rank, whose folds are not queued yet.
struct Run {
    lanes: Vec<[u32; 4]>,
    /// The first upload byte behind the queries.
    base: usize,
    records: usize,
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
    lanes * (BASE + 4 * visible.max(most_tiles(visible) * PARTIAL))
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
        if count > 0 && (chosen > lanes || !used.iter().enumerate().all(fits)) {
            break;
        }
        count += 1;
    }
    count
}

/// The fold of one head's tiles on one rank, from their peaks and masses: the four words [`nano_fold`] reads for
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

/// Answer `count` rows in row order, over at most `threads` host threads. `answer` sees one row, so no bit of
/// it depends on the threads. The first refused row is the one reported.
fn spread<T: Send>(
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

/// The words that every rank answered for one lane of a group. `counts` holds each rank's words a lane.
fn lane_words(raw: &[Vec<u8>], counts: &[Vec<usize>], lane: usize) -> Vec<Vec<f32>> {
    raw.iter()
        .zip(counts)
        .map(|(raw, counts)| {
            let start = 4 * counts[..lane].iter().sum::<usize>();
            unpack(&raw[start..start + 4 * counts[lane]])
        })
        .collect()
}

pub(crate) struct SparseWork<const HALF: bool> {
    join: Option<Arc<LoadedKernel>>,
    ranks: Vec<Rank>,
    capacity: usize,
    lanes: usize,
    threads: usize,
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
            let index = nano_index_f32(target).map_err(|e| EngineError(format!("{e:?}")))?;
            let partial = nano_partial(target, HALF).map_err(|e| EngineError(format!("{e:?}")))?;
            let fold = nano_fold(target).map_err(|e| EngineError(format!("{e:?}")))?;
            ranks.push(Rank {
                scan: modules
                    .load(card, &index.descriptor, &index.image)
                    .map_err(error)?,
                attend: modules
                    .load(card, &partial.descriptor, &partial.image)
                    .map_err(error)?,
                fold: modules
                    .load(card, &fold.descriptor, &fold.image)
                    .map_err(error)?,
                work: card.alloc(bytes)?,
            });
        }

        let join = if !HALF && cards.len() > 1 && lanes > 1 {
            let card = &cards[0];
            let kernel =
                crate::emitter::kernels::nemochonk::rank_merge(target_of(card)?, cards.len())
                    .map_err(|e| EngineError(format!("{e:?}")))?;
            Some(
                modules
                    .load(card, &kernel.descriptor, &kernel.image)
                    .map_err(error)?,
            )
        } else {
            None
        };
        Ok(Self {
            join,
            ranks,
            capacity,
            lanes,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get().min(THREADS)),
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
        if asked.is_empty() {
            return Ok(rows.iter().map(|_| None).collect());
        }
        let mut upload = Vec::with_capacity(asked.len() * INDEX);
        for row in &asked {
            upload.extend(pack(row.index).chain(pack(row.weights)));
        }
        let mut counts = vec![vec![0; asked.len()]; self.ranks.len()];
        for (i, (r, counts)) in self.ranks.iter().zip(&mut counts).enumerate() {
            let mut jobs = Vec::with_capacity(asked.len());
            let mut end = self.lanes * BASE;
            for (lane, (row, count)) in asked.iter().zip(counts).enumerate() {
                let Some([_, _, key]) = visible(i, row.visible)? else {
                    continue;
                };
                *count = key.len() / 128;
                let grid = nano_index_grid(*count as u32).ok_or_else(invalid)?;
                let query = r.work.view(lane * INDEX, 2048)?;
                let weights = r.work.view(lane * INDEX + 2048, 16)?;
                let scores = r.work.view(end, 4 * *count)?;
                end += scores.len();
                jobs.push((grid, [key, query, weights, scores]));
            }
            if jobs.is_empty() {
                continue;
            }
            r.work.view(0, upload.len())?.write(&upload)?;
            for (grid, [key, query, weights, scores]) in &jobs {
                r.scan
                    .launch(
                        grid,
                        &[
                            Arg::View(key),
                            Arg::View(query),
                            Arg::View(weights),
                            Arg::View(scores),
                        ],
                        None,
                    )
                    .map_err(error)?;
            }
        }
        self.collect(&counts, raw)?;
        let raw = &*raw;
        let scores = counts.iter().flatten().sum::<usize>();
        let threads = self.threads.min(scores / SCORES_A_THREAD);
        let ranks = self.ranks.len();
        let mut chosen = spread(asked.len(), threads, |lane| {
            let local = lane_words(raw, &counts, lane);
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

    /// Wait for the scores of a group. They follow each other in lane order behind the uploads.
    fn collect(&self, counts: &[Vec<usize>], raw: &mut [Vec<u8>]) -> Result<(), EngineError> {
        for ((r, counts), raw) in self.ranks.iter().zip(counts).zip(raw) {
            let bytes = 4 * counts.iter().sum::<usize>();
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

    /// Queue the records of a group on one rank, unless it holds no position of any row. A row reads only its own
    /// prefix, whatever the others see.
    fn partials<'a>(
        &self,
        rank: usize,
        rows: &[SparseQuery<'_>],
        lists: &[Lists],
        place: &Rows<'_, '_>,
        visible: &impl Fn(usize, usize) -> Result<Option<Planes<'a>>, EngineError>,
    ) -> Result<Option<Run>, EngineError> {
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
            return Ok(None);
        }
        let longest = rows.iter().map(|row| row.visible).max().unwrap_or(0);
        let [k, v, _] = visible(rank, longest)?.ok_or_else(invalid)?;
        let r = &self.ranks[rank];
        let (base, first) = match place {
            Rows::Card(_, first) => (0, *first as u32),
            Rows::Host(bytes) => (bytes.len(), 0),
        };
        let sent = r.work.view(0, base)?;
        let x = match place {
            Rows::Card([queries, _], _) => *queries,
            Rows::Host(bytes) => {
                sent.write(bytes)?;
                &sent
            }
        };
        let upload = [lanes.as_flattened(), &listed].concat();
        let upload = bytes(&upload, u32::to_le_bytes);
        let heads = lanes.len() * LANE;
        let lane = r.work.view(base, heads)?;
        let list = r.work.view(base + heads, upload.len() - heads)?;
        let [y, marks] = self.answers(rank, records)?;
        let views = [&k, &v, x, &list, &lane, &y, &marks];
        let grid = nano_partial_grid(&lanes, first, HALF, views.map(DeviceView::len));
        let grid = grid.ok_or_else(invalid)?;
        r.work.view(base, upload.len())?.write(&upload)?;
        let [k, v, x, list, lane, y, marks] = views.map(Arg::View);
        let args = [k, v, x, list, lane, y, marks, Arg::U32(first)];
        r.attend.launch(&grid, &args, None).map_err(error)?;
        Ok(Some(Run {
            lanes,
            base,
            records,
        }))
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

    /// Wait for the peaks and masses of a group's records on one rank and queue their folds. Every record holds a
    /// maximum of weight one, and no weight is larger. The cache holds finite values alone, so sums under an
    /// admitted peak and mass are finite.
    fn folds(&self, rank: usize, run: &Run, place: &Rows<'_, '_>) -> Result<Marks, EngineError> {
        let r = &self.ranks[rank];
        let [y, marks] = self.answers(rank, run.records)?;
        let mut raw = vec![0; marks.len()];
        marks.read(&mut raw)?;
        let marks = unpack(&raw);
        let marks = marks.as_chunks::<2>().0;
        let whole = matches!(place, Rows::Card(..));
        let mut heads = Vec::with_capacity(run.lanes.len() * HEADS);
        let mut slices = Vec::with_capacity(run.lanes.len() * HEADS);
        let mut weights = Vec::with_capacity(run.records);
        for &[selected, .., record] in &run.lanes {
            let tiles = selected.div_ceil(32) as usize;
            for head in 0..HEADS {
                let first = record as usize + head * tiles;
                let marks = &marks[first..first + tiles];
                for (tile, [peak, mass]) in marks.iter().enumerate() {
                    let rows = (selected - 32 * tile as u32).min(32);
                    if !(1.0..=rows as f32).contains(mass) || !peak.is_finite() {
                        return Err("invalid Nano attention partials".into());
                    }
                }
                let (words, slice) = if tiles == 0 {
                    ([0.; 4], [0.; 2])
                } else {
                    fold_words(marks, whole, &mut weights)
                };
                heads.push(words);
                slices.push(slice);
            }
        }
        // The records are read, so the folds take the place of the lists behind the lanes.
        let upload = [heads.as_flattened(), &weights].concat();
        let upload = bytes(&upload, f32::to_le_bytes);
        let start = run.base + run.lanes.len() * LANE;
        let lane = r.work.view(run.base, run.lanes.len() * LANE)?;
        let head = r.work.view(start, run.lanes.len() * FOLDS)?;
        let weight = r.work.view(start + head.len(), upload.len() - head.len())?;
        let sent = r.work.view(0, run.base)?;
        let (out, first) = match place {
            Rows::Card([_, merged], first) => (*merged, *first as u32),
            Rows::Host(_) => (&sent, 0),
        };
        let views = [&y, &lane, &head, &weight, out];
        let grid = nano_fold_grid(&run.lanes, first, views.map(DeviceView::len));
        let grid = grid.ok_or_else(invalid)?;
        r.work.view(start, upload.len())?.write(&upload)?;
        let [y, lane, head, weight, out] = views.map(Arg::View);
        let args = [y, lane, head, weight, out, Arg::U32(first)];
        r.fold.launch(&grid, &args, None).map_err(error)?;
        Ok(slices)
    }

    /// Attend with one group. Every rank with a position of it leaves its folds queued.
    fn attend<'a>(
        &self,
        rows: &[SparseQuery<'_>],
        place: &Rows<'_, '_>,
        visible: &impl Fn(usize, usize) -> Result<Option<Planes<'a>>, EngineError>,
        raw: &mut [Vec<u8>],
    ) -> Result<Vec<Option<Marks>>, EngineError> {
        let lists = self.select(rows, visible, raw)?;
        let runs = (0..self.ranks.len())
            .map(|rank| self.partials(rank, rows, &lists, place, visible))
            .collect::<Result<Vec<_>, _>>()?;
        runs.iter()
            .enumerate()
            .map(|(rank, run)| {
                let folds = run.as_ref().map(|run| self.folds(rank, run, place));
                folds.transpose()
            })
            .collect()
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
            let place = Rows::Host(&queries[done * QUERY..(done + count) * QUERY]);
            let marks = self.attend(group, &place, &visible, &mut raw)?;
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
            let place = Rows::Host(&queries[done * QUERY..done * QUERY + size]);
            let marks = self.attend(group, &place, &visible, &mut raw)?;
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

    /// Attend with the query rows of a pass, `[rows, 4096]` on the first card, and leave the merged rows in the
    /// second view there, queued and unread. `visible` names a rank and a prefix length, and every row reads only
    /// its own prefix. The caller has stored the prefixes of all rows. The rows of a pass share launches, uploads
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
        if self.ranks.len() > 1 {
            let mut queries = vec![0; size];
            places[0].read(&mut queries)?;

            if let Some(join) = self.join.as_ref().filter(|_| rows.len() > 1) {
                let ranks = self.ranks.len();
                let line = QUERY * ranks + HEADS * (ranks + 1) * 4;
                let batch = self.lanes.min(self.ranks[0].work.len() / line);
                if batch != 0 {
                    return self.merge_on_card(rows, &queries, visible, places[1], join, batch);
                }
            }
            let merged = self.merge(rows, &queries, visible)?;
            places[1].write(&bytes(&merged, f32::to_le_bytes))?;
            return Ok(());
        }
        let mut raw = [Vec::new()];
        let mut done = 0;
        while done < rows.len() {
            let group = self.next(&rows[done..], GROUP);
            self.attend(group, &Rows::Card(places, done), &visible, &mut raw)?;
            done += group.len();
        }
        Ok(())
    }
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
    fn a_lane_takes_its_own_words_of_every_rank() {
        let words = |range: std::ops::Range<u32>| {
            let words = range.map(|v| v as f32).collect::<Vec<_>>();
            pack(&words).collect::<Vec<u8>>()
        };
        // The second rank has no words for lane 0, and its buffer kept a longer group's tail.
        let raw = [words(0..6), words(10..19)];
        let counts = [vec![1, 2, 3], vec![0, 4, 1]];
        let lanes: Vec<_> = (0..3).map(|lane| lane_words(&raw, &counts, lane)).collect();
        assert_eq!(lanes[0], [vec![0.], vec![]]);
        assert_eq!(lanes[1], [vec![1., 2.], vec![10., 11., 12., 13.]]);
        assert_eq!(lanes[2], [vec![3., 4., 5.], vec![14.]]);
    }

    /// One lane keeps the price of a one-row pass. The uploads of a full group end before its answers, and
    /// those end inside the work, even where one rank holds every selected position.
    #[test]
    fn a_group_fits_its_work() {
        assert_eq!(scratch(512, 0, 1, 1), 288_784);
        assert_eq!(scratch(512, 0, 1, SPARSE_QUERY_LANES), 4_620_544);
        assert_eq!(scratch(512, 3, 4, SPARSE_QUERY_LANES), 1_450_240);
        assert_eq!(scratch(8192, 0, 1, SPARSE_QUERY_LANES), 17_301_760);
        assert_eq!(QUERY + LANE + 4 * PICKS, BASE);
        for ranks in 1..=4 {
            for capacity in [1, 17, 512, 2048, 2049, 8192, 300_000] {
                for rank in 0..ranks {
                    let room = scratch(capacity, rank, ranks, SPARSE_QUERY_LANES)
                        - SPARSE_QUERY_LANES * BASE;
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
        let whole = |first: usize, capacity: usize| {
            together(
                first + 1..first + 65,
                [1, capacity, SPARSE_QUERY_LANES, GROUP],
            )
        };
        // A prompt of 1,024 tokens needs one launch a block below 512 positions and two behind them.
        assert_eq!([0, 256, 448].map(|first| whole(first, 8192)), [64; 3]);
        assert_eq!(
            [512, 960, 1984].map(|first| whole(first, 8192)),
            [58, 33, 16]
        );
        assert_eq!(whole(2048, 8192), SPARSE_QUERY_LANES);
        assert_eq!(whole(0, 64), 32);
        for ranks in 1..=4 {
            for lanes in [1, SPARSE_QUERY_LANES] {
                for capacity in [1, 17, 64, 1280, 2048, 2049, 8192] {
                    for most in [lanes, GROUP] {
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
                                    let room = work - lanes * BASE;
                                    assert!(4 * tiles * PARTIAL <= room);
                                    // A list of a chosen row holds at most every pick.
                                    let sent = if most == lanes { count * QUERY } else { 0 };
                                    let lists = chosen + usize::from(chosen < count);
                                    let lists = 4 * PICKS * lists;
                                    let folds = count * FOLDS + 4 * HEADS * tiles;
                                    let sent = sent + count * LANE + lists.max(folds);
                                    assert!(sent <= lanes * BASE);
                                }
                                done += count;
                            }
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
        let inputs: Vec<([f32; 512], [f32; 4])> = (0..64)
            .map(|_| (row(512).try_into().unwrap(), row(4).try_into().unwrap()))
            .collect();
        let planes = card.alloc(3 * 64 * QUERY).unwrap();
        let place = |plane: usize, first: usize, count: usize| {
            let start = (64 * plane + first) * QUERY;
            planes.view(start, count * QUERY).unwrap()
        };
        let asked = bytes(&row(64 * 4096), f32::to_le_bytes);
        place(0, 0, 64).write(&asked).unwrap();
        let read = |view: DeviceView<'_>| {
            let mut raw = vec![0; view.len()];
            view.read(&mut raw).unwrap();
            unpack(&raw)
        };
        for ranks in [1, 4] {
            let cards = vec![Arc::clone(&card); ranks];
            let seats: Vec<_> = (0..ranks)
                .map(|rank| {
                    let free = 1 << 30;
                    let (seat, _) =
                        NanoSparse::allocate(&card, rank, ranks, CAPACITY, (&plan, &plan), free)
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
            for (first, count) in [
                (0, 64),
                (5, 27),
                (1000, 24),
                (1984, 64),
                (2030, 40),
                (2048, 64),
                (2050, 2),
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
                group.execute(&queries, places, visible).unwrap();
                let block = read(place(1, 0, count));
                for (i, (query, found)) in queries.iter().zip(block.chunks(4096)).enumerate() {
                    let places = [&place(0, i, 1), &place(2, i, 1)];
                    one.execute(from_ref(query), places, visible).unwrap();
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
        }
    }
}
