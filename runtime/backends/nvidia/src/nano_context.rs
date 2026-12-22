// =============================================================================
// File: nano_context.rs
// Description: Selected FP8 rows and chronological attention on a Nano CUDA grid.
// Example: let output = context.attend(&mut operators, layer, position, &row)?;
// =============================================================================

use super::super::{Projection, error};
use super::{NanoOperators, debit};
use crate::driver::{Arg, DeviceBuffer, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nemochonk::{
    nano_index_f32, nano_index_grid, nano_partial, nano_partial_grid,
};
use crate::engine::{EngineError, target_of};
use crate::nano_sparse::NanoSparse;
use std::sync::Arc;
use tenta_device::plugin::repr::PrecisionRoleRepr;
use tenta_numerics::nano_cache::target_row;
use tenta_tensor_parallel::nemochonk::{
    NanoPartialOrder, merge_selected, selected_positions, selected_rows, target_sparse_row,
};

const QUERY: usize = 4096 * 4;
const PICKS: usize = 2048;
const BASE: usize = QUERY + PICKS * 4;
struct Rank {
    cache: NanoSparse,
    scan: Arc<LoadedKernel>,
    attend: Arc<LoadedKernel>,
    work: DeviceBuffer,
}

pub(super) struct SparseContext {
    capacity: usize,
    ranks: Vec<Rank>,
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

fn normalize(x: &[f32], gain: &[f32], bias: &[f32]) -> Result<Vec<f32>, EngineError> {
    if x.is_empty() || x.len() != gain.len() || x.len() != bias.len() {
        return Err(invalid());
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

pub(super) fn scratch(capacity: usize, rank: usize, count: usize) -> usize {
    let visible = tenta_tensor_parallel::partition::slice_positions(capacity, rank, count);
    let tiles = visible.min(PICKS).div_ceil(32);
    BASE + 4 * visible.max(tiles * 16 * 258)
}

impl SparseContext {
    pub(super) fn bind(
        ops: &NanoOperators,
        capacity: usize,
        precision: (&[PrecisionRoleRepr], &[PrecisionRoleRepr]),
        free: &mut [u64],
    ) -> Result<Self, EngineError> {
        let mut ranks = Vec::new();
        let modules = ModuleMap::new();
        let count = ops.weights.buffers.len();
        if free.len() != count {
            return Err(invalid());
        }
        for (i, (arena, left)) in ops.weights.buffers.iter().zip(free).enumerate() {
            let card = arena.card();
            let target = target_of(card)?;
            let (cache, remainder) =
                NanoSparse::allocate(card, i, count, capacity, precision, *left)?;
            *left = remainder;
            let bytes = scratch(capacity, i, count);
            debit(left, bytes)?;
            let index = nano_index_f32(target).map_err(|e| EngineError(format!("{e:?}")))?;
            let partial = nano_partial(target, false).map_err(|e| EngineError(format!("{e:?}")))?;
            ranks.push(Rank {
                cache,
                scan: modules
                    .load(card, &index.descriptor, &index.image)
                    .map_err(error)?,
                attend: modules
                    .load(card, &partial.descriptor, &partial.image)
                    .map_err(error)?,
                work: card.alloc(bytes)?,
            });
        }
        Ok(Self { capacity, ranks })
    }

    fn select(
        &self,
        ops: &mut NanoOperators,
        id: usize,
        n: usize,
        x: &[f32],
    ) -> Result<Vec<usize>, EngineError> {
        if n <= PICKS {
            return Ok((0..n).collect());
        }
        let input = normalize(
            x,
            ops.vector(Some(id), "indexer.q_norm.weight")?,
            ops.vector(Some(id), "indexer.q_norm.bias")?,
        )?;
        let q = ops
            .products
            .project(id, Projection::IndexQuery, &input)?
            .pop()
            .ok_or_else(invalid)?;
        let w = ops
            .products
            .project(id, Projection::IndexWeights, x)?
            .pop()
            .ok_or_else(invalid)?;
        if q.len() != 512 || w.len() != 4 {
            return Err(invalid());
        }
        let bytes = pack(&[q, w].concat());
        let mut counts = vec![0; self.ranks.len()];
        for (i, r) in self.ranks.iter().enumerate() {
            let Some([_, _, key]) = r.cache.visible(id, n)? else {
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

    pub(super) fn attend(
        &self,
        ops: &mut NanoOperators,
        id: usize,
        pos: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, EngineError> {
        let count = self.ranks.len();
        let (owner, _) = target_sparse_row(id, pos, self.capacity, count).map_err(error)?;
        let [q, k, v, index]: [Vec<f32>; 4] = ops
            .products
            .project(id, Projection::Attention, x)?
            .try_into()
            .map_err(|_| invalid())?;
        if [q.len(), k.len(), v.len(), index.len()] != [4096, 256, 256, 128] {
            return Err(invalid());
        }
        let index = normalize(
            &index,
            ops.vector(Some(id), "indexer.k_norm.weight")?,
            ops.vector(Some(id), "indexer.k_norm.bias")?,
        )?;
        let row = target_row(&[k, v, index].concat().try_into().map_err(|_| invalid())?)
            .ok_or_else(invalid)?;
        self.ranks[owner].cache.store(id, pos, &row)?;
        let n = pos + 1;
        let selected = self.select(ops, id, n, x)?;
        let ids = selected_rows(&selected, n, count).map_err(error)?;
        let mut sizes = vec![0; count];
        let query = pack(&q);
        for (i, (r, rows)) in self.ranks.iter().zip(ids).enumerate() {
            if rows.is_empty() {
                continue;
            }
            let [k, v, _] = r.cache.visible(id, n)?.ok_or_else(invalid)?;
            let width = (k.len() / 256) as u32;
            let x = r.work.view(0, QUERY)?;
            let sel = r.work.view(QUERY, rows.len() * 4)?;
            sizes[i] = rows.len().div_ceil(32) * 16 * 258;
            let y = r.work.view(BASE, sizes[i] * 4)?;
            let grid = nano_partial_grid(
                rows.len() as u32,
                width,
                false,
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
        ops.products
            .project(id, Projection::Output, &output)?
            .pop()
            .ok_or_else(invalid)
    }
}
