// =============================================================================
// File: nemochonk.rs
// Description: Nano Preview whole-expert source cuts and block-cyclic index selection.
// Example: let cuts = expert_ranges(4096, 408, 855638016, 3)?;
// =============================================================================

//! Each routed up/down tensor stores 512 consecutive whole matrices. The
//! single sparse KV head and its index are striped by the same 16-row grid.
//! No transfer or device reservation is implied by these host calculations.

use crate::partition::{
    GRID_BLOCK_POSITIONS, MAX_TENSOR_RANKS, floor_partition, grid_shares, slice_positions,
};
use crate::{TensorParallelError, TensorParallelResult};
use std::ops::Range;

const NANO_ROUTED_EXPERTS: usize = 512;
const TOP: usize = 2048;
const WINDOW: usize = 1 << 20;

fn refuse(reason: &str) -> TensorParallelError {
    TensorParallelError::Residency {
        reason: reason.into(),
    }
}

/// One rank's logical target state for one seat. The seven convolution
/// ranges index the full Q, K0..K2, V0..V2 projection in that order.
/// Counts exclude scale planes, rollback images, draft state and scratch.
/// They must never be treated as an allocation bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NanoSeatState {
    pub heads: Range<usize>,
    pub channels: [Range<usize>; 7],
    pub matrix_elements: usize,
    pub history_elements: usize,
    pub positions: usize,
    pub key_elements: usize,
    pub value_elements: usize,
    pub index_elements: usize,
}

/// Partition GDP by whole output contraction steps and sparse KV and index
/// rows by the same striped position. The result is indexed by physical rank.
/// Empty sparse slices retain their GDP heads. A truncated final row block
/// contributes only the logical positions, before any allocator rounding.
pub fn seat_state(positions: usize, ranks: usize) -> TensorParallelResult<Vec<NanoSeatState>> {
    let shape = tenta_core_types::ModelShape::nemochonk_nano();
    if !(1..=shape.context).contains(&positions) {
        return Err(refuse("invalid Nano seat length"));
    }
    let recurrence = shape
        .recurrence
        .ok_or_else(|| refuse("missing Nano recurrence"))?;
    let [_, value, _, _] = recurrence
        .gdp
        .ok_or_else(|| refuse("missing Nano GDP"))?
        .words();
    let value = value as usize;
    let sparse = recurrence.attention_layers(shape.layers);
    let recurrent = shape.layers - sparse;
    let grid = grid_shares(shape.query_heads, shape.kv_heads, ranks)?;
    let shares = crate::partition::recurrence_shares(
        recurrence.value_heads,
        recurrence.key_heads,
        value,
        ranks,
    )?;
    Ok(shares
        .into_iter()
        .zip(grid)
        .map(|(share, place)| {
            let heads = share.heads;
            let mut start = 0;
            let channels = std::array::from_fn(|i| {
                let width = if i < 4 { recurrence.state } else { value };
                let range = start + heads.start * width..start + heads.end * width;
                start += width * recurrence.value_heads;
                range
            });
            let lanes: usize = channels.iter().map(Range::len).sum();
            let positions = slice_positions(positions, place.slice, place.slices);
            NanoSeatState {
                matrix_elements: recurrent * heads.len() * value * recurrence.state,
                history_elements: recurrent * (recurrence.conv_kernel - 1) * lanes,
                positions,
                key_elements: sparse * positions * shape.head_dim,
                value_elements: sparse * positions * shape.kv_elements,
                index_elements: sparse * positions * 128,
                heads,
                channels,
            }
        })
        .collect())
}

/// Relative byte ranges within one authenticated expert tensor. The caller
/// supplies the validated row stride of this tensor, including block scales.
/// Unequal shares never split a row or one expert between ranks.
pub fn expert_ranges(
    rows: u64,
    stride: u64,
    bytes: u64,
    ranks: usize,
) -> TensorParallelResult<Vec<Range<u64>>> {
    let matrix = rows
        .checked_mul(stride)
        .ok_or_else(|| refuse("expert matrix overflow"))?;
    if !matches!(rows, 768 | 4096)
        || bytes == 0
        || matrix.checked_mul(NANO_ROUTED_EXPERTS as u64) != Some(bytes)
    {
        return Err(refuse("invalid Nano expert storage"));
    }
    Ok(floor_partition(NANO_ROUTED_EXPERTS, ranks)?
        .into_iter()
        .map(|r| r.start as u64 * matrix..r.end as u64 * matrix)
        .collect())
}

/// Check the sum of routed matrices and previously priced rank-local costs.
/// Each pair holds the authenticated up and down (stride, tensor bytes)
/// in model order. Source layout and encoding are checked by the reader.
/// The fixed cost must include all non-expert allocations and exchange slots.
/// No capacity on one device can pay for a shortfall on another device.
pub fn remaining_bytes(
    available: &[u64],
    fixed: &[u64],
    layers: &[[(u64, u64); 2]],
) -> TensorParallelResult<Vec<u64>> {
    let ranks = available.len();
    if !(1..=MAX_TENSOR_RANKS).contains(&ranks) || fixed.len() != ranks || layers.len() != 28 {
        return Err(refuse("incomplete Nano placement"));
    }
    let mut left = available
        .iter()
        .zip(fixed)
        .map(|(free, cost)| {
            free.checked_sub(*cost)
                .ok_or_else(|| refuse("fixed costs exceed device capacity"))
        })
        .collect::<TensorParallelResult<Vec<_>>>()?;
    for layer in layers {
        for (rows, &(stride, bytes)) in [4096, 768].into_iter().zip(layer) {
            for (budget, cut) in left
                .iter_mut()
                .zip(expert_ranges(rows, stride, bytes, ranks)?)
            {
                *budget = budget
                    .checked_sub(cut.end - cut.start)
                    .ok_or_else(|| refuse("routed weights exceed device capacity"))?;
            }
        }
    }
    Ok(left)
}

// Scores are finite. Equal scores, including opposite signed zeros, always
// prefer the earlier global position, even across rank and block boundaries.
fn retain(candidates: &mut Vec<(usize, f32)>) {
    if candidates.len() > TOP {
        candidates.select_nth_unstable_by(
            TOP,
            |(i, a), (j, b)| {
                if a == b { i.cmp(j) } else { b.total_cmp(a) }
            },
        );
        candidates.truncate(TOP);
    }
}

/// Merge local candidates from compacted caches, returning chronological
/// global positions. Future rows need not have been written yet. Each rank
/// contributes at most TOP candidates, including when its visible set is empty.
pub fn selected_positions(scores: &[&[f32]], visible: usize) -> TensorParallelResult<Vec<usize>> {
    if visible > WINDOW {
        return Err(refuse("Nano context exceeded"));
    }
    let mut merged = Vec::new();
    let mut local = Vec::new();
    for (place, values) in grid_shares(16, 1, scores.len())?.into_iter().zip(scores) {
        let n = slice_positions(visible, place.slice, place.slices);
        let prefix = values
            .get(..n)
            .ok_or_else(|| refuse("missing visible index rows"))?;
        for (i, &score) in prefix.iter().enumerate() {
            if !score.is_finite() {
                return Err(refuse("nonfinite visible index score"));
            }
            let block = i / GRID_BLOCK_POSITIONS * place.slices + place.slice;
            let position = block * GRID_BLOCK_POSITIONS + i % GRID_BLOCK_POSITIONS;
            local.push((position, score));
            if local.len() == 2 * TOP {
                retain(&mut local);
            }
        }
        retain(&mut local);
        merged.append(&mut local);
        retain(&mut merged);
    }
    let mut positions = merged.into_iter().map(|(i, _)| i).collect::<Vec<_>>();
    positions.sort_unstable();
    Ok(positions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::{block_slice, slice_compact_row};

    #[test]
    fn gdp_contractions_and_striped_cache_cover_one_whole_seat() {
        for ranks in 1..=6 {
            for n in [1, 15, 16, 17, 47, 48, 49, 2047, 2048, 2049, 131072, WINDOW] {
                let plan = seat_state(n, ranks).unwrap();
                assert_eq!(plan.len(), ranks);
                let mut next = 0;
                let mut seen = [false; 16896];
                for (rank, part) in plan.iter().enumerate() {
                    assert_eq!(part.heads.start, next);
                    assert!(part.heads.len().is_multiple_of(4));
                    next = part.heads.end;
                    let first = rank * 16;
                    let full = n / (16 * ranks);
                    let tail = (n % (16 * ranks)).saturating_sub(first).min(16);
                    assert_eq!(part.positions, full * 16 + tail);
                    assert_eq!(part.key_elements, part.positions * 8 * 256);
                    assert_eq!(part.value_elements, part.key_elements);
                    assert_eq!(part.index_elements, part.positions * 8 * 128);
                    for (i, lanes) in part.channels.iter().enumerate() {
                        let offset = [0, 3072, 6144, 9216, 12288, 13824, 15360][i];
                        let width = [128, 128, 128, 128, 64, 64, 64][i];
                        assert_eq!(lanes.start, offset + part.heads.start * width);
                        assert_eq!(lanes.end, offset + part.heads.end * width);
                        for lane in &mut seen[lanes.clone()] {
                            assert!(!*lane);
                            *lane = true;
                        }
                    }
                }
                assert!(seen.iter().all(|&x| x));
                assert_eq!(next, 24);
                assert_eq!(
                    plan.iter().map(|p| p.matrix_elements).sum::<usize>(),
                    32 * 24 * 64 * 128
                );
                assert_eq!(
                    plan.iter().map(|p| p.history_elements).sum::<usize>(),
                    32 * 3 * 16896
                );
                assert_eq!(plan.iter().map(|p| p.positions).sum::<usize>(), n);
            }
        }
        for (n, ranks) in [(0, 1), (WINDOW + 1, 1), (1, 0), (1, 7), (1, usize::MAX)] {
            assert!(seat_state(n, ranks).is_err());
        }
    }

    #[test]
    fn every_expert_has_one_owner_and_all_devices_must_fit() {
        for ranks in 1..=MAX_TENSOR_RANKS {
            let cuts = expert_ranges(4096, 408, 855638016, ranks).unwrap();
            assert_eq!(cuts[0].start, 0);
            assert_eq!(cuts.last().unwrap().end, 855638016);
            assert!(cuts.windows(2).all(|p| p[0].end == p[1].start));
            assert!(cuts.iter().all(|c| c.start % (4096 * 408) == 0));
        }
        let one = 4096 * 408;
        let mut available = [170 * one * 56 + 7, 171 * one * 56 + 8, 171 * one * 56 + 9];
        let fixed = [7, 8, 9];
        let layers = [[(408, 855638016), (2176, 855638016)]; 28];
        assert_eq!(
            remaining_bytes(&available, &fixed, &layers).unwrap(),
            [0; 3]
        );
        available[0] += 1000;
        available[2] -= 1;
        assert!(remaining_bytes(&available, &fixed, &layers).is_err());
        assert!(expert_ranges(4096, u64::MAX, 1, 1).is_err());
        assert!(expert_ranges(4096, 408, 855638015, 2).is_err());
        assert!(expert_ranges(768, 2176, 855638016, 0).is_err());
    }

    #[test]
    fn compact_grid_matches_full_sort_at_boundaries() {
        for ranks in [1, 2, 3, 4, 7, 8, MAX_TENSOR_RANKS] {
            for visible in [0, 1, 15, 16, 17, 2047, 2048, 2049, 8195, 32821] {
                let mut slices = vec![vec![]; ranks];
                let score = |i: usize| ((i * 13) % 29) as f32 - 14.;
                for i in 0..visible {
                    let owner = block_slice(i / GRID_BLOCK_POSITIONS, ranks);
                    assert_eq!(slices[owner].len(), slice_compact_row(i, ranks));
                    slices[owner].push(score(i));
                }
                for slice in &mut slices {
                    slice.push(f32::NAN);
                }
                let refs = slices.iter().map(Vec::as_slice).collect::<Vec<_>>();
                let mut expected = (0..visible).collect::<Vec<_>>();
                expected.sort_by(|&i, &j| score(j).total_cmp(&score(i)));
                expected.truncate(TOP);
                expected.sort_unstable();
                assert_eq!(selected_positions(&refs, visible).unwrap(), expected);
            }
        }
        let mut zeros = vec![0.; TOP + 1];
        zeros[0] = -0.;
        assert_eq!(
            selected_positions(&[&zeros], TOP + 1).unwrap(),
            (0..TOP).collect::<Vec<_>>()
        );
        assert!(selected_positions(&[&[0.; 16], &[]], 17).is_err());
        assert!(selected_positions(&[&[f32::NAN]], 1).is_err());
        assert!(selected_positions(&[], 0).is_err());
        assert!(selected_positions(&[&[]], WINDOW + 1).is_err());
    }
}
