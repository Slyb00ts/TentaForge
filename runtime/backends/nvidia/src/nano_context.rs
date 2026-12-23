// =============================================================================
// File: nano_context.rs
// Description: Selected FP8 rows and chronological attention on a Nano CUDA grid.
// Example: context.attend(&mut operators, layer, position)?;
// =============================================================================

use super::super::{Projection, error, products::NanoTurn};
use super::{MODEL, NanoOperators, Update, debit, vector};

use crate::engine::EngineError;
pub(super) use crate::nano_sparse::prediction::scratch;
use crate::nano_sparse::{
    NanoSparse, normalize,
    prediction::{AttendedRows, SparseQuery, SparseWork},
};
use std::slice::from_ref;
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
    /// The rows of the pass in progress, where one card holds every position.
    staged: Option<AttendedRows>,
}
fn invalid() -> EngineError {
    EngineError::from("invalid Nano sparse input")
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
        let lanes = ops.weights.prompt().lanes;
        let layers = ops.weights.layers();
        for (i, (arena, left)) in ops.weights.buffers.iter().zip(free).enumerate() {
            let card = arena.card();

            let (cache, remainder) =
                NanoSparse::allocate(card, [i, count], &layers, capacity, precision, *left)?;
            *left = remainder;
            let bytes = scratch(capacity, i, count, lanes);
            debit(left, bytes)?;

            ranks.push(cache);
        }
        let cards = ops
            .weights
            .buffers
            .iter()
            .map(|b| b.card().clone())
            .collect::<Vec<_>>();
        let work = SparseWork::bind(&cards, capacity, lanes)?;
        Ok(Self {
            capacity,
            ranks,
            work,
            staged: None,
        })
    }

    /// Prepare the pass of `rows` rows at `first`, before it queues anything.
    pub(super) fn open(&mut self, first: usize, rows: usize) -> Result<(), EngineError> {
        self.staged = match self.ranks.as_slice() {
            [_] => Some(self.work.stage(first, rows)?),
            _ => None,
        };
        Ok(())
    }

    /// Wait for the pass and refuse one that met a value which is not finite.
    pub(super) fn close(&self) -> Result<(), EngineError> {
        self.work.check()
    }

    /// Queue the products of a decode row's sparse layer that no position moves, where one card holds every position.
    /// [`Self::attend`] goes on from them.
    pub(super) fn project(&self, ops: &mut NanoOperators, id: usize) -> Result<(), EngineError> {
        if self.ranks.len() != 1 {
            return Ok(());
        }
        let raised = self.work.raised(0)?;
        ops.products.queue_sparse(id, NanoTurn::Row, false, &raised)
    }

    /// Attend with the rows of a pass on a card that holds every position. The rows, their cache planes and their
    /// selections stay there, and nothing waits for them. Every row is stored before the first read, and each then reads
    /// only its own prefix.
    fn attend_alone(
        &self,
        ops: &mut NanoOperators,
        id: usize,
        first: usize,
        pass: NanoTurn,
    ) -> Result<(), EngineError> {
        let rows = pass.tokens();
        let staged = self.staged.as_ref().filter(|s| s.covers(first, rows));
        let staged = staged.ok_or_else(invalid)?;
        let end = first + rows;
        // A pass is cut where the selection starts, so its rows select or none does.
        let selects = end > PICKS;
        let raised = self.work.raised(0)?;
        match pass {
            NanoTurn::Row if selects => ops.products.queue_index_weights(id)?,
            NanoTurn::Row => {}
            NanoTurn::Block(_) => ops.products.queue_sparse(id, pass, selects, &raised)?,
        }
        let prefix = self.ranks[0].visible(id, end)?.ok_or_else(invalid)?;
        let [k, v, index] = &prefix;
        let places = [
            k.part(first * 256, rows * 256)?,
            v.part(first * 256, rows * 256)?,
            index.part(first * 128, rows * 128)?,
        ];
        self.work
            .store(staged, &ops.products.cache_planes(pass)?, &places)?;
        if selects {
            let gains = ["weight", "bias"].map(|part| format!("indexer.q_norm.{part}"));
            let [gain, bias] = &gains;
            let gains = [vector(&ops.gains, id, gain)?, vector(&ops.gains, id, bias)?];
            ops.products.queue_index_queries(id, pass, gains, &raised)?;
        }
        let [queries, merged] = ops.products.sparse_places(pass)?;
        let index = selects
            .then(|| ops.products.index_places(pass))
            .transpose()?;
        let index = index.as_ref().map(|places| places.each_ref());
        self.work.run(staged, [&queries, &merged], index, &prefix)
    }

    /// The four index queries of one row. The coordinator's scratch start is
    /// overwritten with their input.
    fn index_query(
        &self,
        ops: &mut NanoOperators,
        id: usize,
        x: &[f32],
    ) -> Result<[f32; 512], EngineError> {
        let input = normalize(
            x,
            ops.vector(Some(id), "indexer.q_norm.weight")?,
            ops.vector(Some(id), "indexer.q_norm.bias")?,
        )?;
        ops.products
            .project(id, Projection::IndexQuery, &input)?
            .pop()
            .and_then(|q| q.try_into().ok())
            .ok_or_else(invalid)
    }

    /// Answer the query rows that the last sparse call left on the coordinator
    /// and leave the merged rows there, unread.
    fn merge(
        &self,
        ops: &NanoOperators,
        id: usize,
        pass: NanoTurn,
        rows: &[SparseQuery<'_>],
    ) -> Result<(), EngineError> {
        let [queries, merged] = ops.products.sparse_places(pass)?;
        self.work.execute(rows, [&queries, &merged], |rank, n| {
            self.ranks[rank].visible(id, n)
        })
    }

    /// Attend from the row at the scratch start, behind [`Self::project`], and
    /// leave the merged row on the coordinator for its output projection. The
    /// cache row is stored before any rank reads it.
    pub(super) fn attend(
        &self,
        ops: &mut NanoOperators,
        id: usize,
        pos: usize,
    ) -> Result<(), EngineError> {
        let count = self.ranks.len();
        if count == 1 {
            return self.attend_alone(ops, id, pos, NanoTurn::Row);
        }
        let (owner, _) = target_sparse_row(id, pos, self.capacity, count).map_err(error)?;
        let n = pos + 1;
        let row = ops.products.sparse(id, n > PICKS)?;
        let index = normalize(
            &row.index,
            ops.vector(Some(id), "indexer.k_norm.weight")?,
            ops.vector(Some(id), "indexer.k_norm.bias")?,
        )?;
        let cached = [row.key, row.value, index].concat();
        let cached = target_row(&cached.try_into().map_err(|_| invalid())?).ok_or_else(invalid)?;
        self.ranks[owner].store(id, pos, &cached)?;

        let (index, weights) = if let Some((input, weights)) = &row.select {
            (self.index_query(ops, id, input)?, *weights)
        } else {
            ([0.; 512], [0.; 4])
        };
        let query = SparseQuery {
            visible: n,
            index: &index,
            weights: &weights,
        };
        self.merge(ops, id, NanoTurn::Row, from_ref(&query))
    }

    /// The index queries and weights of the `tokens` rows at `first`, from the rows themselves and their index
    /// weights where the index selects. A row whose prefix needs no selection keeps zeros. The start of the block
    /// scratch is overwritten with the queries' input.
    fn index_rows(
        &self,
        ops: &mut NanoOperators,
        id: usize,
        [first, tokens]: [usize; 2],
        select: Option<[Vec<f32>; 2]>,
    ) -> Result<Vec<IndexInput>, EngineError> {
        let mut rows = vec![([0.; 512], [0.; 4]); tokens];
        let Some([x, w]) = select else {
            return Ok(rows);
        };
        let mut input = Vec::with_capacity(x.len());
        for row in x.as_chunks::<{ MODEL.hidden }>().0 {
            input.extend(normalize(
                row,
                ops.vector(Some(id), "indexer.q_norm.weight")?,
                ops.vector(Some(id), "indexer.q_norm.bias")?,
            )?);
        }
        let q = ops
            .products
            .project_rows(id, Projection::IndexQuery, &input)?
            .pop()
            .ok_or_else(invalid)?;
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

    /// `attend` for the block of `tokens` rows at `first`, from the rows at the start of the block scratch. The
    /// projections run once for all rows. Every row is stored before the first read, and each then reads only its
    /// own prefix, so it sees what a one-row call would. A failure in between leaves rows behind that no position
    /// names, and the caller fences the seat.
    pub(super) fn attend_rows(
        &self,
        ops: &mut NanoOperators,
        id: usize,
        first: usize,
        tokens: usize,
    ) -> Result<Update, EngineError> {
        let end = first.checked_add(tokens).ok_or_else(invalid)?;
        if self.ranks.len() == 1 {
            self.attend_alone(ops, id, first, NanoTurn::Block(tokens))?;
            let at = ops.products.output_rows(id, tokens)?;
            return Ok(Update { at, extra: None });
        }
        let block = ops.products.sparse_rows(id, tokens, end > PICKS)?;
        let [k, v, index]: [Vec<f32>; 3] = block.planes.try_into().map_err(|_| invalid())?;
        if [k.len(), v.len(), index.len()] != [256, 256, 128].map(|n| n * tokens) {
            return Err(invalid());
        }
        let picks = self.index_rows(ops, id, [first, tokens], block.select)?;
        let gain = ops.vector(Some(id), "indexer.k_norm.weight")?;
        let bias = ops.vector(Some(id), "indexer.k_norm.bias")?;
        let keys = k.as_chunks::<256>().0.iter();
        let keys = keys.zip(v.as_chunks::<256>().0);
        let mut cached = Vec::with_capacity(tokens);
        for ((k, v), index) in keys.zip(index.as_chunks::<128>().0) {
            let index = normalize(index, gain, bias)?;
            let row = [k.as_slice(), v.as_slice(), &index].concat();
            let row = target_row(&row.try_into().map_err(|_| invalid())?);
            cached.push(row.ok_or_else(invalid)?);
        }
        for rank in &self.ranks {
            rank.store_rows(id, first, &cached)?;
        }
        let queries: Vec<_> = (first + 1..)
            .zip(&picks)
            .map(|(visible, (index, weights))| SparseQuery {
                visible,
                index,
                weights,
            })
            .collect();
        self.merge(ops, id, NanoTurn::Block(tokens), &queries)?;
        let at = ops.products.output_rows(id, tokens)?;
        Ok(Update { at, extra: None })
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
        for width in 1..=64 {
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
