// =============================================================================
// File: draws.rs
// Description: The drawn tokens of a Nano tensor group: the parts of a row's scores meet on one card, and every card draws for its share of the rows.
// Example: let records = group.sampled(&[(row, params)])?;
// =============================================================================

//! A pick needs its whole row, so the parts of a row meet on one card. Row `r` of a pass goes to card `r` modulo the number of
//! cards: they draw at the same time, and no link carries the rows of a whole pass.

use super::places::VOCABULARY;
use super::{NanoGroup, Rank, error};
use crate::driver::{Arg, Card, DeviceBuffer, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nano_chain::{
    ANSWER, MOST_ROWS, nano_chain_scores, nano_chain_scores_grid,
};
use crate::emitter::kernels::sampled_pick::{PARAMS_BYTES, SAMPLED_RECORD_BYTES};
use crate::engine::{EngineError, target_of};
use crate::sampled_picker::SampledPicker;
use std::sync::Arc;
use tenta_device::plugin::repr::SamplingParamsRepr;

/// The bytes of a row's scores.
const SCORES: usize = 4 * VOCABULARY;

/// The card that draws for a row of a pass, and the row's place there.
pub(super) const fn drawn_at(row: usize, ranks: usize) -> [usize; 2] {
    [row % ranks, row / ranks]
}

/// The rows of a pass that one of so many cards draws for at most.
pub(super) const fn drawn_rows(ranks: usize) -> usize {
    MOST_ROWS.div_ceil(ranks)
}

/// What a card draws with.
pub(super) struct Draws {
    pub(super) picker: SampledPicker,
    scale: Arc<LoadedKernel>,
    /// The scores of the card's rows, and what makes them of the sums where the host has it.
    scores: DeviceBuffer,
    factors: DeviceBuffer,
    /// The records of a pass's drawn rows.
    pub(super) picked: DeviceBuffer,
}

impl Draws {
    /// The buffers that the draws take of a card of so many.
    pub fn price(ranks: usize) -> Vec<u64> {
        // the picker's two buffers go behind the group's own
        let rows = [
            SCORES,
            ANSWER,
            SAMPLED_RECORD_BYTES,
            PARAMS_BYTES,
            SAMPLED_RECORD_BYTES,
        ];
        rows.map(|bytes| (drawn_rows(ranks) * bytes) as u64)
            .to_vec()
    }

    pub fn new(card: &Arc<Card>, modules: &ModuleMap, ranks: usize) -> Result<Self, EngineError> {
        let target = target_of(card)?;
        let kernel = nano_chain_scores(target).map_err(|e| EngineError(format!("{e:?}")))?;
        let rows = drawn_rows(ranks);
        Ok(Self {
            picker: SampledPicker::new(card, target, rows)?,
            scale: modules
                .load(card, &kernel.descriptor, &kernel.image)
                .map_err(error)?,
            scores: card.alloc(rows * SCORES)?,
            factors: card.alloc(rows * ANSWER)?,
            picked: card.alloc(rows * SAMPLED_RECORD_BYTES)?,
        })
    }

    pub fn scores(&self) -> (&DeviceBuffer, u32) {
        (&self.scores, VOCABULARY as u32)
    }

    /// Queue what makes scores of the sums of the card's first `rows` rows, by factors `step` bytes apart.
    pub fn scale(
        &self,
        rank: &Rank,
        rows: usize,
        (factors, step): (u64, usize),
    ) -> Result<(), EngineError> {
        let grid = nano_chain_scores_grid(rows, VOCABULARY).ok_or("no Nano scores")?;
        let args = [
            Arg::Ptr(&self.scores),
            Arg::U64(factors),
            Arg::U32(step as u32),
            Arg::U32(VOCABULARY as u32),
        ];
        self.scale
            .launch(&grid, &args, Some(&rank.stream))
            .map_err(error)
    }
}

impl NanoGroup {
    /// Queue the copies of the sums of `rows`, each with its place in the cards' work, to the cards that draw for them. Every card
    /// begins with another peer, so that all links carry at once.
    pub(super) fn gather(&self, rows: &[(usize, usize)]) -> Result<(), EngineError> {
        let ranks = self.ranks.len();
        let part = SCORES / ranks;
        for (n, rank) in self.ranks.iter().enumerate() {
            for card in (0..ranks).map(|k| (n + k) % ranks) {
                for &(row, sums) in rows {
                    let [to, own] = drawn_at(row, ranks);
                    if to != card {
                        continue;
                    }
                    let to = self.draws[card]
                        .scores
                        .alias(own * SCORES + n * part, part)?;
                    let from = rank.work.alias(sums, part)?;
                    to.copy_from_async(&from, part, &rank.stream)?;
                }
            }
        }
        Ok(())
    }

    /// The draws from kept rows, as the words of `SampledPickRepr`.
    ///
    /// # Errors
    /// A row that was not kept, or a card's refusal.
    pub(crate) fn sampled(
        &mut self,
        picks: &[(u32, SamplingParamsRepr)],
    ) -> Result<Vec<[u32; 4]>, EngineError> {
        let ranks = self.ranks.len();
        let mut records = Vec::with_capacity(picks.len());
        for picks in picks.chunks(MOST_ROWS) {
            let mut factors = vec![Vec::new(); ranks];
            let mut own = vec![Vec::new(); ranks];
            let mut rows = Vec::with_capacity(picks.len());
            for (index, (row, params)) in picks.iter().enumerate() {
                let kept = self.kept.get(*row as usize);
                let kept = kept.ok_or("a draw from a row that no pass kept")?;
                let [card, at] = drawn_at(index, ranks);
                let mut answer = [0; ANSWER];
                answer[..4].copy_from_slice(&kept.factor.to_le_bytes());
                factors[card].extend(answer);
                own[card].push((at as u32, *params));
                rows.push((index, kept.at));
            }
            self.gather(&rows)?;
            for rank in &self.ranks {
                rank.stream.synchronize()?;
            }
            let cards = self.ranks.iter().zip(&self.draws).zip(&own);
            for (((rank, draws), own), factors) in cards.zip(&factors) {
                if own.is_empty() {
                    continue;
                }
                draws.factors.view(0, factors.len())?.write(factors)?;
                draws.scale(rank, own.len(), (draws.factors.address(), ANSWER))?;
            }
            let mut drawn = Vec::with_capacity(ranks);
            for ((rank, draws), own) in self.ranks.iter().zip(&self.draws).zip(&own) {
                let (scores, width) = draws.scores();
                drawn.push(draws.picker.pick(&rank.stream, scores, width, own)?);
            }
            records.extend((0..picks.len()).map(|index| {
                let [card, at] = drawn_at(index, ranks);
                drawn[card][at]
            }));
        }
        Ok(records)
    }
}
