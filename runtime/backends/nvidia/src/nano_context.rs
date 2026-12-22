// =============================================================================
// File: nano_context.rs
// Description: Selected FP8 rows and chronological attention on a Nano CUDA grid.
// Example: let output = context.attend(&mut operators, layer, position, &row)?;
// =============================================================================

use super::super::{Projection, error};
use super::{MODEL, NanoOperators, debit};

use crate::engine::EngineError;
pub(super) use crate::nano_sparse::prediction::scratch;
use crate::nano_sparse::{NanoSparse, prediction::SparseWork};
use tenta_device::plugin::repr::PrecisionRoleRepr;
use tenta_numerics::nano_cache::target_row;
use tenta_tensor_parallel::nemochonk::target_sparse_row;
const PICKS: usize = 2048;

/// An index projection may fail even when the ordinary attention inputs are
/// finite. Never evaluate it for a row that needs no selection.
pub(super) fn split_selection(
    cut: std::ops::Range<usize>,
) -> impl Iterator<Item = std::ops::Range<usize>> {
    let edge = PICKS.clamp(cut.start, cut.end);
    [cut.start..edge, edge..cut.end]
        .into_iter()
        .filter(|part| !part.is_empty())
}

pub(super) struct SparseContext {
    capacity: usize,
    ranks: Vec<NanoSparse>,
    work: SparseWork<false>,
}
fn invalid() -> EngineError {
    EngineError::from("invalid Nano sparse input")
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

type IndexInput = ([f32; 512], [f32; 4]);

impl SparseContext {
    pub(super) fn bind(
        ops: &NanoOperators,
        capacity: usize,
        precision: (&[PrecisionRoleRepr], &[PrecisionRoleRepr]),
        free: &mut [u64],
    ) -> Result<Self, EngineError> {
        let mut ranks = Vec::new();

        let count = ops.weights.buffers.len();
        if free.len() != count {
            return Err(invalid());
        }
        for (i, (arena, left)) in ops.weights.buffers.iter().zip(free).enumerate() {
            let card = arena.card();

            let (cache, remainder) =
                NanoSparse::allocate(card, i, count, capacity, precision, *left)?;
            *left = remainder;
            let bytes = scratch(capacity, i, count);
            debit(left, bytes)?;

            ranks.push(cache);
        }
        let cards = ops
            .weights
            .buffers
            .iter()
            .map(|b| b.card().clone())
            .collect::<Vec<_>>();
        let work = SparseWork::bind(&cards, capacity)?;
        Ok(Self {
            capacity,
            ranks,
            work,
        })
    }
    pub(super) fn index_inputs(
        &self,
        ops: &mut NanoOperators,
        id: usize,
        n: usize,
        x: &[f32],
    ) -> Result<([f32; 512], [f32; 4]), EngineError> {
        if n <= PICKS {
            return Ok(([0.; 512], [0.; 4]));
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

        Ok((
            q.try_into().map_err(|_| invalid())?,
            w.try_into().map_err(|_| invalid())?,
        ))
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
        self.ranks[owner].store(id, pos, &row)?;
        let n = pos + 1;

        let (index, weights) = self.index_inputs(ops, id, n, x)?;
        let output = self.work.execute(
            n,
            |i| self.ranks[i].visible(id, n),
            q.as_slice().try_into().map_err(|_| invalid())?,
            &index,
            &weights,
        )?;
        ops.products
            .project(id, Projection::Output, &output)?
            .pop()
            .ok_or_else(invalid)
    }

    /// `index_inputs` for the block at `first`. A row whose prefix needs no selection keeps zeros.
    pub(super) fn index_rows(
        &self,
        ops: &mut NanoOperators,
        id: usize,
        first: usize,
        x: &[f32],
    ) -> Result<Vec<IndexInput>, EngineError> {
        let mut rows = vec![([0.; 512], [0.; 4]); x.len() / MODEL.hidden];
        let end = first.checked_add(rows.len()).ok_or_else(invalid)?;
        if end <= PICKS {
            return Ok(rows);
        }
        let mut input = Vec::with_capacity(x.len());
        for row in x.as_chunks::<{ MODEL.hidden }>().0 {
            input.extend(normalize(
                row,
                ops.vector(Some(id), "indexer.q_norm.weight")?,
                ops.vector(Some(id), "indexer.q_norm.bias")?,
            )?);
        }
        let mut one = |role, input: &[f32]| {
            ops.products
                .project_rows(id, role, input)?
                .pop()
                .ok_or_else(invalid)
        };
        let q = one(Projection::IndexQuery, &input)?;
        let w = one(Projection::IndexWeights, x)?;
        let (q, w) = (q.as_chunks::<512>().0, w.as_chunks::<4>().0);
        if [q.len(), w.len()] != [rows.len(); 2] {
            return Err(invalid());
        }
        for (i, (row, (q, w))) in rows.iter_mut().zip(q.iter().zip(w)).enumerate() {
            if first + i >= PICKS {
                *row = (*q, *w);
            }
        }
        Ok(rows)
    }

    /// `attend` for the block at `first`. The projections run once for all rows. The rows then store their
    /// keys and read their own prefix one after the other, as one-row calls would.
    pub(super) fn attend_rows(
        &self,
        ops: &mut NanoOperators,
        id: usize,
        first: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, EngineError> {
        let count = self.ranks.len();
        let tokens = x.len() / MODEL.hidden;
        let [q, k, v, index]: [Vec<f32>; 4] = ops
            .products
            .project_rows(id, Projection::Attention, x)?
            .try_into()
            .map_err(|_| invalid())?;
        if [q.len(), k.len(), v.len(), index.len()] != [4096, 256, 256, 128].map(|n| n * tokens) {
            return Err(invalid());
        }
        let picks = self.index_rows(ops, id, first, x)?;
        let keys = k
            .as_chunks::<256>()
            .0
            .iter()
            .zip(v.as_chunks::<256>().0.iter())
            .zip(index.as_chunks::<128>().0.iter());
        let mut outputs = Vec::with_capacity(q.len());
        for (i, ((q, ((k, v), index)), (query, weights))) in q
            .as_chunks::<4096>()
            .0
            .iter()
            .zip(keys)
            .zip(&picks)
            .enumerate()
        {
            let pos = first + i;
            let (owner, _) = target_sparse_row(id, pos, self.capacity, count).map_err(error)?;
            let index = normalize(
                index,
                ops.vector(Some(id), "indexer.k_norm.weight")?,
                ops.vector(Some(id), "indexer.k_norm.bias")?,
            )?;
            let row = target_row(
                &[k.as_slice(), v.as_slice(), &index]
                    .concat()
                    .try_into()
                    .map_err(|_| invalid())?,
            )
            .ok_or_else(invalid)?;
            self.ranks[owner].store(id, pos, &row)?;
            let n = pos + 1;
            outputs.extend(self.work.execute(
                n,
                |i| self.ranks[i].visible(id, n),
                q,
                query,
                weights,
            )?);
        }
        ops.products
            .project_rows(id, Projection::Output, &outputs)?
            .pop()
            .ok_or_else(invalid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn three_row_cache_cuts_stop_before_selection() {
        let chunks = tenta_schedule::nemochonk::prompt_cuts(2045..2052, 3)
            .unwrap()
            .flat_map(split_selection)
            .collect::<Vec<_>>();
        assert_eq!(chunks, [2045..2046, 2046..2048, 2048..2049, 2049..2052]);
        for width in 1..=16 {
            let cuts = tenta_schedule::nemochonk::prompt_cuts(2021..2084, width)
                .unwrap()
                .flat_map(split_selection)
                .collect::<Vec<_>>();
            assert!(
                cuts.iter()
                    .all(|c| c.len() <= width && (c.end <= PICKS || c.start >= PICKS))
            );
            assert!(cuts.into_iter().flatten().eq(2021..2084));
        }
    }
}
