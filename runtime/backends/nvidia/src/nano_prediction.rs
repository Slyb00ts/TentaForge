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
use std::sync::Arc;
use tenta_device::plugin::repr::PrecisionRoleRepr;
use tenta_tensor_parallel::nemochonk::{
    NanoPartialOrder, merge_selected, selected_positions, selected_rows,
};

const QUERY: usize = 4096 * 4;
const PICKS: usize = 2048;
const BASE: usize = QUERY + PICKS * 4;
struct Rank {
    scan: Arc<LoadedKernel>,
    attend: Arc<LoadedKernel>,
    work: DeviceBuffer,
}

fn error(e: impl std::fmt::Display) -> EngineError {
    EngineError(e.to_string())
}
fn invalid() -> EngineError {
    EngineError::from("invalid Nano sparse input")
}
fn pack(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn unpack(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect()
}

pub(crate) fn scratch(capacity: usize, rank: usize, count: usize) -> usize {
    let visible = tenta_tensor_parallel::partition::slice_positions(capacity, rank, count);
    let tiles = visible.min(PICKS).div_ceil(32);
    BASE + 4 * visible.max(tiles * 16 * 258)
}

pub(crate) struct SparseWork<const HALF: bool> {
    ranks: Vec<Rank>,
}
impl<const HALF: bool> SparseWork<HALF> {
    pub(crate) fn bind(cards: &[Arc<Card>], capacity: usize) -> Result<Self, EngineError> {
        let modules = ModuleMap::new();
        let mut ranks = Vec::new();
        for (i, card) in cards.iter().enumerate() {
            let bytes = scratch(capacity, i, cards.len());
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

        Ok(Self { ranks })
    }
    fn select<'a>(
        &self,
        visible: impl Fn(usize) -> Result<Option<[DeviceView<'a>; 3]>, EngineError>,
        n: usize,
        q: &[f32; 512],
        w: &[f32; 4],
    ) -> Result<Vec<usize>, EngineError> {
        if n <= PICKS {
            return Ok((0..n).collect());
        }
        let bytes = pack(&[q.as_slice(), w.as_slice()].concat());
        let mut counts = vec![0; self.ranks.len()];
        for (i, r) in self.ranks.iter().enumerate() {
            let Some([_, _, key]) = visible(i)? else {
                continue;
            };
            let count = key.len() / 128;
            let grid = nano_index_grid(count as u32).ok_or_else(invalid)?;
            r.work.view(0, bytes.len())?.write(&bytes)?;
            let query = r.work.view(0, 2048)?;
            let weights = r.work.view(2048, 16)?;
            let scores = r.work.view(BASE, count * 4)?;
            r.scan
                .launch(
                    &grid,
                    &[
                        Arg::View(&key),
                        Arg::View(&query),
                        Arg::View(&weights),
                        Arg::View(&scores),
                    ],
                    None,
                )
                .map_err(error)?;
            counts[i] = count;
        }
        let local = self.collect(&counts)?;
        selected_positions(&local.iter().map(Vec::as_slice).collect::<Vec<_>>(), n).map_err(error)
    }

    fn collect(&self, counts: &[usize]) -> Result<Vec<Vec<f32>>, EngineError> {
        self.ranks
            .iter()
            .zip(counts)
            .map(|(r, &count)| {
                if count == 0 {
                    return Ok(Vec::new());
                }
                let mut raw = vec![0; 4 * count];
                r.work.view(BASE, raw.len())?.read(&mut raw)?;
                Ok(unpack(&raw))
            })
            .collect()
    }

    pub(crate) fn execute<'a>(
        &self,
        n: usize,
        visible: impl Fn(usize) -> Result<Option<[DeviceView<'a>; 3]>, EngineError>,
        q: &[f32; 4096],
        index_query: &[f32; 512],
        weights: &[f32; 4],
    ) -> Result<Vec<f32>, EngineError> {
        let count = self.ranks.len();
        let selected = self.select(&visible, n, index_query, weights)?;
        let ids = selected_rows(&selected, n, count).map_err(error)?;
        let mut sizes = vec![0; count];
        let query = pack(q);
        for (i, (r, rows)) in self.ranks.iter().zip(ids).enumerate() {
            if rows.is_empty() {
                continue;
            }
            let [k, v, _] = visible(i)?.ok_or_else(invalid)?;
            let width = (k.len() / if HALF { 512 } else { 256 }) as u32;
            let x = r.work.view(0, QUERY)?;
            let sel = r.work.view(QUERY, rows.len() * 4)?;
            sizes[i] = rows.len().div_ceil(32) * 16 * 258;
            let y = r.work.view(BASE, sizes[i] * 4)?;
            let grid = nano_partial_grid(
                rows.len() as u32,
                width,
                HALF,
                [k.len(), v.len(), x.len(), sel.len(), y.len()],
            )
            .ok_or_else(invalid)?;
            x.write(&query)?;
            sel.write(
                &rows
                    .iter()
                    .flat_map(|p| p.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
            r.attend
                .launch(
                    &grid,
                    &[
                        Arg::View(&k),
                        Arg::View(&v),
                        Arg::View(&x),
                        Arg::View(&sel),
                        Arg::View(&y),
                        Arg::U32(rows.len() as u32),
                        Arg::U32(width),
                    ],
                    None,
                )
                .map_err(error)?;
        }
        let parts = self.collect(&sizes)?;
        let output = merge_selected(
            &selected,
            n,
            NanoPartialOrder::HeadTiles,
            &parts.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        )
        .map_err(error)?;

        Ok(output)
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
            let bytes = scratch(capacity, i, cards.len()) as u64;
            left.push(
                budget
                    .checked_sub(bytes.next_multiple_of(CLASS_GRANULE))
                    .ok_or_else(invalid)?,
            );
        }
        let (cache, remaining) = NanoMtpCache::allocate(cards, &left, capacity, target, draft)?;

        let work = SparseWork::bind(cards, capacity)?;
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
        let result = self.work.execute(
            self.cache.length,
            |i| self.cache.visible(i),
            q,
            index_query,
            weights,
        );
        if result.is_err() {
            self.cache.lost = true;
            for r in &self.work.ranks {
                let _ = r.work.card().synchronize();
            }
        }
        result
    }
}
