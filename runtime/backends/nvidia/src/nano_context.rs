// =============================================================================
// File: nano_context.rs
// Description: The sparse layers of a Nano pass over the rows of any seats of a stage.
// Example: context.open(&runs, blocks, &mut uploads)?; context.attend(&mut ops, layer, &cache, pass)?;
// =============================================================================

use super::super::products::NanoTurn;
use super::{NanoOperators, debit};
use crate::driver::DeviceBuffer;
use crate::engine::EngineError;
use crate::nano_attention::{
    AnswerRoom, AttentionShape, CachePlanes, PICKS, RowOrder, SeatAttention, SeatRun, work,
};
use crate::row_staging::Uploads;
use std::ops::Range;

/// An index projection may fail even when the ordinary attention inputs are
/// finite. Never evaluate it for a row that needs no selection.
pub(super) fn split_selection(cut: Range<usize>) -> impl Iterator<Item = Range<usize>> {
    let edge = PICKS.clamp(cut.start, cut.end);
    [cut.start..edge, edge..cut.end]
        .into_iter()
        .filter(|part| !part.is_empty())
}

fn invalid() -> EngineError {
    EngineError::from("invalid Nano sparse input")
}

/// The attention of a stage. A stage without a sparse layer has none.
pub(super) struct SparseContext {
    attention: SeatAttention,
}

impl SparseContext {
    /// Take the attention's work from what is `left` of the card.
    pub(super) fn bind(
        ops: &NanoOperators,
        shape: AttentionShape,
        left: &mut u64,
    ) -> Result<Self, EngineError> {
        debit(left, work(shape))?;
        let attention = SeatAttention::bind(ops.weights.buffers[0].card(), shape)?;
        Ok(Self { attention })
    }

    /// Name the blocks of a seat, in the order of its positions.
    pub(super) fn place_seat(
        &mut self,
        seat: usize,
        blocks: &[u32],
        uploads: &mut Uploads,
    ) -> Result<(), EngineError> {
        self.attention.place_seat(seat, blocks, uploads)
    }

    /// Lay out the next pass, slice by slice, whose seats have their blocks among the first `blocks` of the pool.
    pub(super) fn open(
        &mut self,
        slices: &[Vec<SeatRun>],
        order: RowOrder,
        blocks: usize,
        uploads: &mut Uploads,
    ) -> Result<(), EngineError> {
        self.attention.stage(slices, order, blocks, uploads)
    }

    /// Go on with the rows of another slice of the pass, and answer which of the pass they are.
    pub(super) fn on_slice(&mut self, slice: usize) -> Result<Range<usize>, EngineError> {
        self.attention.on_slice(slice)
    }

    /// The room that the rows of a pass share.
    pub(super) const fn room(&self) -> AnswerRoom {
        self.attention.room()
    }

    /// The blocks of a seat, in the order of its positions.
    pub(super) fn blocks(&self, seat: usize) -> &[u32] {
        self.attention.blocks(seat)
    }

    /// The positions of a seat that have their blocks.
    pub(super) fn placed(&self, seat: usize) -> usize {
        self.attention.placed(seat)
    }

    /// The words of the first rows of a pass, each raised by a value that is no number.
    pub(super) fn faults(&self, rows: usize) -> Result<DeviceBuffer, EngineError> {
        self.faults_of(0..rows)
    }

    /// The words of some rows of a pass.
    pub(super) fn faults_of(&self, rows: Range<usize>) -> Result<DeviceBuffer, EngineError> {
        self.attention.fault_words(rows)
    }

    /// Queue the products of a sparse layer over decode rows that no position moves. [`Self::attend`] goes on from them.
    pub(super) fn project(
        &self,
        ops: &mut NanoOperators,
        id: usize,
        pass: NanoTurn,
    ) -> Result<(), EngineError> {
        let raised = self.attention.faults(0..pass.tokens())?;
        // nothing reads the index of a window whose rows see all of it
        let picks = self.attention.room().picks();
        if picks {
            ops.products.fork_index_means(id, pass)?;
        }
        ops.products.queue_sparse(id, pass, false, &raised)?;
        if picks {
            ops.products.join_index_means()?;
        }
        Ok(())
    }

    /// Attend with the rows of the pass. The rows, their cache planes and their selections stay on the card, and nothing
    /// waits for them. Every row is stored before the first read, and each then reads only the prefix of its own seat.
    pub(super) fn attend(
        &self,
        ops: &mut NanoOperators,
        id: usize,
        cache: &CachePlanes<'_>,
        pass: NanoTurn,
    ) -> Result<(), EngineError> {
        let attention = &self.attention;
        if attention.rows() != pass.tokens() {
            return Err(invalid());
        }
        let picking = attention.picking();
        match pass {
            NanoTurn::Block(_) => {
                let raised = attention.faults(0..pass.tokens())?;
                ops.products
                    .queue_sparse(id, pass, !picking.is_empty(), &raised)?;
            }
            _ if picking.is_empty() => {}
            _ => ops.products.queue_index_weights(id, pass)?,
        }
        attention.store(&ops.products.cache_planes(pass)?, cache)?;
        for own in picking {
            let raised = attention.faults(own.clone())?;
            ops.products
                .queue_index_queries(id, (pass, own.clone()), &raised)?;
        }
        let index = ops.products.index_places(pass)?;
        let index = (!picking.is_empty()).then(|| index.each_ref());
        let [queries, merged] = ops.products.sparse_places(pass)?;
        attention.run([&queries, &merged], index, cache)
    }

    /// Store the rows of the pass in the cache of their seats, and answer nothing of them. [`Self::project`] has queued the
    /// products of decode rows.
    pub(super) fn store(
        &self,
        ops: &mut NanoOperators,
        id: usize,
        cache: &CachePlanes<'_>,
        pass: NanoTurn,
    ) -> Result<(), EngineError> {
        if self.attention.rows() != pass.tokens() {
            return Err(invalid());
        }
        if matches!(pass, NanoTurn::Block(_)) {
            let raised = self.attention.faults(0..pass.tokens())?;
            ops.products.queue_sparse(id, pass, false, &raised)?;
        }
        self.attention
            .store(&ops.products.cache_planes(pass)?, cache)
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
