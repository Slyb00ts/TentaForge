// =============================================================================
// File: nano_context.rs
// Description: Selected FP8 rows and chronological attention on a Nano CUDA grid.
// Example: let output = context.attend(&mut operators, layer, position, &row)?;
// =============================================================================

use super::super::{Projection, error};
use super::{NanoOperators, debit};

use crate::engine::EngineError;
pub(super) use crate::nano_sparse::prediction::scratch;
use crate::nano_sparse::{NanoSparse, prediction::SparseWork};
use tenta_device::plugin::repr::PrecisionRoleRepr;
use tenta_numerics::nano_cache::target_row;
use tenta_tensor_parallel::nemochonk::target_sparse_row;
const PICKS: usize = 2048;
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
    fn index_inputs(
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
}
