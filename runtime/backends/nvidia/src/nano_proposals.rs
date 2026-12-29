// =============================================================================
// File: nano_proposals.rs
// Description: The tokens that a pass of Nano's prediction head proposes, out of the candidates that a coarse copy of the target's
//              output matrix names.
// Example: proposals.queue(&readouts, rows)?; let words = proposals.picks(rows)?; let record = record_of(word);
// =============================================================================

//! The head is one layer, so the whole output matrix would be most of a pass. The copy has a bit for each weight and one scale a
//! row (`tenta_quant::coarse_rows`), and only the rows that it names are multiplied. The target checks every proposal: a token
//! that the copy misses costs a draft and no text.

use super::super::super::{EngineError, MODEL, error};
use crate::driver::{Arg, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nemochonk::int8::{
    COARSE_HUSHED, COARSE_SCAN_GROUPS, Int8Weights, coarse_bands, coarse_bands_grid, coarse_picks,
    coarse_picks_grid, coarse_planes, coarse_planes_bytes, coarse_planes_grid, coarse_scan_group,
    coarse_scan_group_grid, coarse_takes,
};
use crate::engine::target_of;
use std::sync::Arc;
use tenta_quant::coarse_rows::{self, POOL};

/// The most readouts that take their tokens so. The whole matrix answers more of them in one reading.
pub(super) const MOST: usize = 8;
const SHAPE: [u32; 2] = [MODEL.vocabulary as u32, MODEL.hidden as u32];
const BANDS: usize = coarse_rows::bytes(MODEL.vocabulary, MODEL.hidden);
/// The candidates of a readout, each with a score.
pub(super) const CANDIDATES: usize = coarse_rows::count(MODEL.vocabulary);
/// Where each part of the scratch starts: the readouts' planes, their candidates, the picks, the tokens that none is and the
/// candidates' scores.
const LISTS_AT: usize = (MOST * coarse_planes_bytes(SHAPE[1])).next_multiple_of(256);
const PICKS_AT: usize = LISTS_AT + MOST * CANDIDATES * 4;
const HUSHED_AT: usize = PICKS_AT + (MOST * PICK).next_multiple_of(256);
const SCORES_AT: usize = HUSHED_AT + (4 * COARSE_HUSHED).next_multiple_of(256);
const SCRATCH: usize = SCORES_AT + MOST * CANDIDATES * 4;
/// Bytes of a pick: [`record_of`].
pub(super) const PICK: usize = 8;
/// The allocations of the proposals.
pub(super) const WORK: [usize; 2] = [BANDS, SCRATCH];

pub(super) struct Proposals {
    /// The target's output matrix, whose owner outlives the head.
    matrix: DeviceBuffer,
    weights: Int8Weights,
    bands: DeviceBuffer,
    scratch: DeviceBuffer,
    planes: Arc<LoadedKernel>,
    /// Coarse scans batched over `[1, 2, 4, 8]` readouts per block.
    scans: [Arc<LoadedKernel>; 4],
    picks: Arc<LoadedKernel>,
    units: u32,
}

impl Proposals {
    /// `None` for a matrix that these programs do not read. `matrix` is an alias of the target's, in the encoding `code`.
    pub(super) fn bind(
        (matrix, code): (DeviceBuffer, u32),
        suppressed: &[u32],
    ) -> Result<Option<Self>, EngineError> {
        let weights = Int8Weights::of(code).filter(|own| coarse_takes(*own, SHAPE));
        let Some(weights) = weights else {
            return Ok(None);
        };
        let card = Arc::clone(matrix.card());
        let target = target_of(&card)?;
        let modules = ModuleMap::new();
        let load = |kernel: Result<crate::emitter::PtxKernel, crate::emitter::EmitError>| {
            let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
            let loaded = modules.load(&card, &kernel.descriptor, &kernel.image);
            loaded.map_err(error)
        };
        let own = Self {
            weights,
            bands: card.alloc(BANDS)?,
            scratch: card.alloc(SCRATCH)?,
            planes: load(coarse_planes(target, SHAPE[1]))?,
            scans: [
                load(coarse_scan_group(target, SHAPE[1], COARSE_SCAN_GROUPS[0]))?,
                load(coarse_scan_group(target, SHAPE[1], COARSE_SCAN_GROUPS[1]))?,
                load(coarse_scan_group(target, SHAPE[1], COARSE_SCAN_GROUPS[2]))?,
                load(coarse_scan_group(target, SHAPE[1], COARSE_SCAN_GROUPS[3]))?,
            ],
            picks: load(coarse_picks(target, weights, SHAPE[1]))?,
            units: card.info().multiprocessors,
            matrix,
        };
        own.hush(suppressed)?;
        let lay = load(coarse_bands(target, weights, SHAPE[1]))?;
        let grid = coarse_bands_grid(weights, SHAPE).ok_or("invalid Nano output matrix")?;
        let args = [Arg::Ptr(&own.matrix), Arg::Ptr(&own.bands)];
        lay.launch(&grid, &args, None).map_err(error)?;
        // the program goes with this call
        card.synchronize()?;
        Ok(Some(own))
    }

    /// The tokens that no later pass proposes.
    pub(super) fn hush(&self, tokens: &[u32]) -> Result<(), EngineError> {
        let mut words = [u32::MAX; COARSE_HUSHED];
        let own = words.get_mut(..tokens.len());
        own.ok_or("too many suppressed tokens")?
            .copy_from_slice(tokens);
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        Ok(self.scratch.view(HUSHED_AT, bytes.len())?.write(&bytes)?)
    }

    /// Queue the tokens that so many `readouts`, one behind another, propose.
    pub(super) fn queue(&self, readouts: &DeviceView<'_>, count: usize) -> Result<(), EngineError> {
        if !(1..=MOST).contains(&count) || readouts.len() != count * 4 * MODEL.hidden {
            return Err("invalid Nano readouts".into());
        }
        let own = count as u32;
        let planes = self
            .scratch
            .view(0, count * coarse_planes_bytes(SHAPE[1]))?;
        let lists = self.scratch.view(LISTS_AT, count * CANDIDATES * 4)?;
        let hushed = self.scratch.view(HUSHED_AT, 4 * COARSE_HUSHED)?;
        let picks = self.picks(count)?;
        let scores = self.scores(count)?;
        let grid = coarse_planes_grid(SHAPE[1], own);
        let args = [readouts, &planes, &picks].map(Arg::View);
        self.planes.launch(&grid, &args, None).map_err(error)?;
        let (idx, group) = match count {
            1 => (0, 1),
            2 => (1, 2),
            3..=4 => (2, 4),
            _ => (3, 8),
        };
        let (grid, turns) = coarse_scan_group_grid([SHAPE[0], own], self.units, group);
        let args = [
            Arg::Ptr(&self.bands),
            Arg::View(&planes),
            Arg::View(&lists),
            Arg::U32(SHAPE[0] / POOL as u32),
            Arg::U32(turns),
            Arg::U32(own),
        ];
        let len = if group == 1 { 5 } else { 6 };
        self.scans[idx]
            .launch(&grid, &args[..len], None)
            .map_err(error)?;
        let launch = coarse_picks_grid(self.weights, SHAPE, own, self.units);
        let (grid, turns) = launch.ok_or("invalid Nano output matrix")?;
        let args = [
            Arg::Ptr(&self.matrix),
            Arg::View(readouts),
            Arg::View(&lists),
            Arg::View(&hushed),
            Arg::View(&picks),
            Arg::View(&scores),
            Arg::U32(CANDIDATES as u32),
            Arg::U32(turns),
        ];
        self.picks.launch(&grid, &args, None).map_err(error)
    }

    /// Where the queued picks leave the scores of so many readouts' candidates, [`CANDIDATES`] floats each.
    pub(super) fn scores(&self, count: usize) -> Result<DeviceView<'_>, EngineError> {
        Ok(self.scratch.view(SCORES_AT, count * CANDIDATES * 4)?)
    }

    /// Where the queued picks lie, a [`PICK`] each.
    pub(super) fn picks(&self, count: usize) -> Result<DeviceView<'_>, EngineError> {
        Ok(self.scratch.view(PICKS_AT, count * PICK)?)
    }
}

/// A pick as the words of `GreedyPickRepr`, with no candidate where no token had a number.
pub(super) fn record_of(pick: u64) -> [u32; 4] {
    if pick == 0 {
        return [u32::MAX, 0, 0, 0];
    }
    let place = (pick >> 32) as u32;
    let value = if place >> 31 == 1 {
        place & !(1 << 31)
    } else {
        !place
    };
    [!(pick as u32), 1, value, 0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_device::plugin::repr::GreedyPickRepr;

    #[test]
    fn a_pick_names_its_token_and_its_score() {
        assert_eq!(GreedyPickRepr::of_words(record_of(0)).chosen(), None);
        for (token, score) in [(7, 1.5_f32), (262_143, -2.25), (0, 0.)] {
            let bits = score.to_bits();
            let place = if bits >> 31 == 1 {
                !bits
            } else {
                bits | 1 << 31
            };
            let record = record_of(u64::from(place) << 32 | u64::from(!token));
            assert_eq!(GreedyPickRepr::of_words(record).chosen(), Some(token));
            assert_eq!(record[2], bits);
        }
    }

    #[test]
    fn the_copy_is_an_eighth_of_a_byte_a_weight_and_a_scale_a_row() {
        assert_eq!(BANDS, 262_144 * (3072 / 8 + 4));
        assert_eq!(CANDIDATES, 8192);
    }
}
