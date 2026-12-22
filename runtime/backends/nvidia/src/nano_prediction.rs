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
    nano_index_f32, nano_index_grid, nano_partial, nano_partial_grid,
};
use crate::engine::EngineError;
use crate::engine::target_of;
use std::slice::from_ref;
use std::sync::Arc;
use tenta_device::plugin::repr::PrecisionRoleRepr;
use tenta_tensor_parallel::nemochonk::{
    NanoPartialOrder, merge_selected, selected_positions, selected_rows,
};

const QUERY: usize = 4096 * 4;
const PICKS: usize = 2048;
/// Bytes of one row's index queries and weights.
const INDEX: usize = (512 + 4) * 4;
/// Words that all sixteen heads leave for one tile of 32 positions.
const PARTIAL: usize = 16 * 258;
/// Upload bytes of one row: its queries and its longest row list.
const BASE: usize = QUERY + PICKS * 4;
const _: () = assert!(INDEX <= BASE && INDEX.is_multiple_of(16) && BASE.is_multiple_of(16));

/// Rows that share their uploads and waits in a prompt block of a whole target.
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
    work: DeviceBuffer,
}

/// The visible key, value and index rows of one rank.
type Planes<'a> = [DeviceView<'a>; 3];

/// One row of a pass. The index queries and weights choose its positions once more than [`PICKS`] are visible.
pub(crate) struct SparseQuery<'a> {
    pub(crate) visible: usize,
    pub(crate) query: &'a [f32; 4096],
    pub(crate) index: &'a [f32; 512],
    pub(crate) weights: &'a [f32; 4],
}

fn error(e: impl std::fmt::Display) -> EngineError {
    EngineError(e.to_string())
}
fn invalid() -> EngineError {
    EngineError::from("invalid Nano sparse input")
}
fn pack(x: &[f32]) -> impl Iterator<Item = u8> {
    x.iter().flat_map(|v| v.to_le_bytes())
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
    let visible = tenta_tensor_parallel::partition::slice_positions(capacity, rank, count);
    let tiles = visible.min(PICKS).div_ceil(32);
    lanes * (BASE + 4 * visible.max(tiles * PARTIAL))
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
    ranks: Vec<Rank>,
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
            ranks.push(Rank {
                scan: modules
                    .load(card, &index.descriptor, &index.image)
                    .map_err(error)?,
                attend: modules
                    .load(card, &partial.descriptor, &partial.image)
                    .map_err(error)?,
                work: card.alloc(bytes)?,
            });
        }

        Ok(Self {
            ranks,
            lanes,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get().min(THREADS)),
        })
    }

    /// The chosen positions of each row of a group, in chronological order. A prefix that needs no selection
    /// reaches no card.
    fn select<'a>(
        &self,
        rows: &[SparseQuery<'_>],
        visible: &impl Fn(usize, usize) -> Result<Option<Planes<'a>>, EngineError>,
        raw: &mut [Vec<u8>],
    ) -> Result<Vec<Vec<usize>>, EngineError> {
        let asked: Vec<_> = rows.iter().filter(|row| row.visible > PICKS).collect();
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
        let mut chosen = spread(asked.len(), threads, |lane| {
            let local = lane_words(raw, &counts, lane);
            let local = local.iter().map(Vec::as_slice).collect::<Vec<_>>();
            selected_positions(&local, asked[lane].visible).map_err(error)
        })?
        .into_iter();
        rows.iter()
            .map(|row| {
                if row.visible > PICKS {
                    chosen.next().ok_or_else(invalid)
                } else {
                    Ok((0..row.visible).collect())
                }
            })
            .collect()
    }

    /// Wait for the answers of a group. They follow each other in lane order behind the uploads.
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

    /// One attention pass over the rows of a group. Each row has its own launch on every rank that holds one
    /// of its positions, and its own merge.
    fn attend<'a>(
        &self,
        rows: &[SparseQuery<'_>],
        selected: &[Vec<usize>],
        visible: &impl Fn(usize, usize) -> Result<Option<Planes<'a>>, EngineError>,
        raw: &mut [Vec<u8>],
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let ranks = self.ranks.len();
        let lists = rows
            .iter()
            .zip(selected)
            .map(|(row, picks)| selected_rows(picks, row.visible, ranks).map_err(error))
            .collect::<Result<Vec<_>, _>>()?;
        let mut counts = vec![vec![0; rows.len()]; ranks];
        for (i, (r, counts)) in self.ranks.iter().zip(&mut counts).enumerate() {
            let mut upload = Vec::new();
            let mut jobs = Vec::with_capacity(rows.len());
            let mut end = self.lanes * BASE;
            for ((row, lists), count) in rows.iter().zip(&lists).zip(counts) {
                let list = &lists[i];
                if list.is_empty() {
                    continue;
                }
                let [k, v, _] = visible(i, row.visible)?.ok_or_else(invalid)?;
                let width = (k.len() / if HALF { 512 } else { 256 }) as u32;
                *count = list.len().div_ceil(32) * PARTIAL;
                let x = r.work.view(upload.len(), QUERY)?;
                let sel = r.work.view(upload.len() + QUERY, 4 * list.len())?;
                let y = r.work.view(end, 4 * *count)?;
                end += y.len();
                let grid = nano_partial_grid(
                    list.len() as u32,
                    width,
                    HALF,
                    [k.len(), v.len(), x.len(), sel.len(), y.len()],
                )
                .ok_or_else(invalid)?;
                upload.extend(pack(row.query));
                upload.extend(list.iter().flat_map(|p| p.to_le_bytes()));
                upload.resize(upload.len().next_multiple_of(16), 0);
                jobs.push((grid, [k, v, x, sel, y], [list.len() as u32, width]));
            }
            if jobs.is_empty() {
                continue;
            }
            r.work.view(0, upload.len())?.write(&upload)?;
            for (grid, [k, v, x, sel, y], [count, width]) in &jobs {
                r.attend
                    .launch(
                        grid,
                        &[
                            Arg::View(k),
                            Arg::View(v),
                            Arg::View(x),
                            Arg::View(sel),
                            Arg::View(y),
                            Arg::U32(*count),
                            Arg::U32(*width),
                        ],
                        None,
                    )
                    .map_err(error)?;
            }
        }
        self.collect(&counts, raw)?;
        let raw = &*raw;
        let words = counts.iter().flatten().sum::<usize>();
        let threads = self.threads.min(words / WORDS_A_THREAD);
        spread(rows.len(), threads, |lane| {
            let parts = lane_words(raw, &counts, lane);
            merge_selected(
                &selected[lane],
                rows[lane].visible,
                NanoPartialOrder::HeadTiles,
                &parts.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            )
            .map_err(error)
        })
    }

    /// The attention output of every row, in row order. `visible` names a rank and a prefix length, and every
    /// row reads only its own prefix. The caller has stored the prefixes of all rows. The rows of a pass share
    /// uploads and waits, never a sum, so each has the bits of a pass of its own. After an error the caller
    /// must wait for every card before it writes the cache or drops this value.
    pub(crate) fn execute<'a>(
        &self,
        rows: &[SparseQuery<'_>],
        visible: impl Fn(usize, usize) -> Result<Option<Planes<'a>>, EngineError>,
    ) -> Result<Vec<f32>, EngineError> {
        let mut raw = vec![Vec::new(); self.ranks.len()];
        let mut outputs = Vec::with_capacity(rows.len() * QUERY / 4);
        for group in rows.chunks(self.lanes) {
            let selected = self.select(group, &visible, &mut raw)?;
            for row in self.attend(group, &selected, &visible, &mut raw)? {
                outputs.extend(row);
            }
        }
        Ok(outputs)
    }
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
            query: q,
            index: index_query,
            weights,
        };
        let result = self
            .work
            .execute(from_ref(&row), |rank, _| self.cache.visible(rank));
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
    use tenta_tensor_parallel::partition::slice_positions;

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
        assert_eq!(scratch(512, 0, 1, 1), 288_768);
        assert_eq!(scratch(512, 0, 1, SPARSE_QUERY_LANES), 4_620_288);
        assert_eq!(scratch(512, 3, 4, SPARSE_QUERY_LANES), 1_449_984);
        assert_eq!(scratch(8192, 0, 1, SPARSE_QUERY_LANES), 17_301_504);
        assert_eq!(QUERY + 4 * PICKS, BASE);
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

    /// Hardware run. A block of rows against passes of one row each, over one rank and over four on one card,
    /// on both sides of the selection.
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
        let inputs: Vec<([f32; 4096], [f32; 512], [f32; 4])> = (0..64)
            .map(|_| {
                (
                    row(4096).try_into().unwrap(),
                    row(512).try_into().unwrap(),
                    row(4).try_into().unwrap(),
                )
            })
            .collect();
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
                (2048, 64),
                (2050, 2),
                (4096, 64),
            ] {
                let queries: Vec<_> = inputs[..count]
                    .iter()
                    .enumerate()
                    .map(|(i, (query, index, weights))| SparseQuery {
                        visible: first + i + 1,
                        query,
                        index,
                        weights,
                    })
                    .collect();
                let block = group.execute(&queries, visible).unwrap();
                assert_eq!(block.len(), 4096 * count);
                for (i, (query, found)) in queries.iter().zip(block.chunks(4096)).enumerate() {
                    let alone = one.execute(from_ref(query), visible).unwrap();
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert!(alone.iter().any(|v| *v != 0.));
                    assert_eq!(
                        bits(found),
                        bits(&alone),
                        "{ranks} ranks, row {}",
                        first + i
                    );
                }
            }
        }
    }
}
