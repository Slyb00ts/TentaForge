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
use tenta_device::plugin::repr::PrecisionRoleRepr;

mod rank_layout;
mod turned;
mod upload;
pub use rank_layout::NanoRankLayout;
pub use turned::nano_turns;
pub use upload::NanoUpload;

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

/// A single FP32 GDP image on one rank. Matrix and convolution history
/// are separate contiguous allocations. A checkpoint needs its own image.
/// An expert-only split can use a single GDP rank independently of the
/// number of devices storing experts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NanoGdpLayout {
    /// The GDP layers of the model before the first of these.
    before: usize,
    layers: usize,
    matrix_stride: usize,
    history_stride: usize,
}

impl NanoGdpLayout {
    /// Return the layouts in physical rank order, using the target head cuts.
    pub fn for_ranks(ranks: usize) -> TensorParallelResult<Vec<Self>> {
        let shape = tenta_core_types::ModelShape::nemochonk_nano();
        let layers = shape.layers - shape.attention_layers();
        // Position count affects only sparse state.
        seat_state(1, ranks)?
            .into_iter()
            .map(|rank| {
                let stride = |elements: usize| {
                    elements
                        .checked_mul(size_of::<f32>())
                        .filter(|n| *n != 0 && n.is_multiple_of(layers))
                        .map(|n| n / layers)
                        .ok_or_else(|| refuse("invalid Nano GDP allocation size"))
                };
                Ok(Self {
                    before: 0,
                    layers,
                    matrix_stride: stride(rank.matrix_elements)?,
                    history_stride: stride(rank.history_elements)?,
                })
            })
            .collect()
    }

    /// The image of one stage of a span by layers: the GDP layers among `layers` of the model.
    ///
    /// # Errors
    /// Layers outside the model or without a GDP layer among them.
    pub fn stage(&self, layers: &Range<usize>) -> TensorParallelResult<Self> {
        let recurrent = |end: usize| Ok::<_, TensorParallelError>(end - sparse_before(end)?);
        let before = recurrent(layers.start)?;
        let count = recurrent(layers.end)?.saturating_sub(before);
        if count == 0 {
            return Err(refuse("a Nano stage without a recurrent layer"));
        }
        Ok(Self {
            before,
            layers: count,
            ..self.clone()
        })
    }

    /// Matrix and history allocation lengths in bytes before driver rounding.
    #[must_use]
    pub fn lengths(&self) -> [usize; 2] {
        [
            self.layers * self.matrix_stride,
            self.layers * self.history_stride,
        ]
    }

    /// Byte ranges in the two allocations for an original (uncompacted) layer.
    pub fn ranges(&self, layer: usize) -> TensorParallelResult<[Range<usize>; 2]> {
        let shape = tenta_core_types::ModelShape::nemochonk_nano();
        let schedule = shape
            .recurrence
            .ok_or_else(|| refuse("missing Nano recurrence"))?;
        if layer >= shape.layers || schedule.attends(layer) {
            return Err(refuse("no GDP state for this Nano layer"));
        }
        let index = (layer - schedule.attention_layers(layer))
            .checked_sub(self.before)
            .filter(|&index| index < self.layers)
            .ok_or_else(|| refuse("this rank holds no GDP state for the Nano layer"))?;
        Ok([self.matrix_stride, self.history_stride]
            .map(|stride| index * stride..(index + 1) * stride))
    }

    /// Debit live seats and separately backed checkpoint images. No scratch,
    /// cache, transfer staging or module space is included in this debit.
    pub fn debit(
        &self,
        free: u64,
        granule: u64,
        seats: u64,
        checkpoints_per_seat: u64,
    ) -> TensorParallelResult<u64> {
        if seats == 0 || !granule.is_power_of_two() {
            return Err(refuse("invalid Nano GDP placement"));
        }
        self.lengths().into_iter().try_fold(free, |left, bytes| {
            (bytes as u64)
                .checked_next_multiple_of(granule)
                .and_then(|n| n.checked_mul(seats))
                .and_then(|n| n.checked_mul(checkpoints_per_seat.checked_add(1)?))
                .and_then(|n| left.checked_sub(n))
                .ok_or_else(|| refuse("Nano GDP images exceed device capacity"))
        })
    }
}

/// Rounded bytes in separately allocated key, value and index planes for
/// one rank. Each plane packs all local positions of all its sparse layers.
/// GDP and allocator overhead outside these planes are priced separately.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparsePlanes {
    pub keys: u64,
    pub values: u64,
    pub index: u64,
}

impl SparsePlanes {
    fn new(rows: usize, half: bool, granule: u64) -> TensorParallelResult<Self> {
        let plane = |stride: u64| {
            (rows as u64)
                .checked_mul(stride)
                .and_then(|bytes| bytes.checked_next_multiple_of(granule))
                .ok_or_else(|| refuse("Nano sparse allocation overflow"))
        };
        let keys = plane(if half { 512 } else { 256 })?;
        Ok(Self {
            keys,
            values: keys,
            index: plane(128)?,
        })
    }

    /// Charge all three planes to this card, including a partial final block.
    pub fn debit(self, free: u64) -> TensorParallelResult<u64> {
        free.checked_sub(self.keys)
            .and_then(|n| n.checked_sub(self.values))
            .and_then(|n| n.checked_sub(self.index))
            .ok_or_else(|| refuse("Nano sparse planes exceed device capacity"))
    }
}

/// Check the explicit cache request and the corresponding sealed answer.
/// Other roles remain the responsibility of general plan negotiation.
fn cache_roles(
    request: &[PrecisionRoleRepr],
    effective: &[PrecisionRoleRepr],
    encoding: u32,
) -> TensorParallelResult<()> {
    use tenta_device::plugin::{
        groups::GroupFunction,
        repr::{admit_effective_plan, admit_precision_plan, precision_role},
    };
    admit_precision_plan(request, GroupFunction::SetPrecisionPlan)
        .map_err(|_| refuse("invalid Nano precision request"))?;
    admit_effective_plan(effective, GroupFunction::GetPrecisionPlan)
        .map_err(|_| refuse("invalid Nano effective precision"))?;
    for role in [precision_role::KV_CACHE_KEY, precision_role::KV_CACHE_VALUE] {
        let required =
            PrecisionRoleRepr::request(role, PrecisionRoleRepr::REQUIRED, encoding, [0; 4]);
        for plan in [request, effective] {
            let Some(entry) = plan.iter().find(|r| r.role == role) else {
                return Err(refuse("missing Nano cache precision"));
            };
            if entry.requirement != required.requirement
                || entry.encoding != required.encoding
                || entry.parameters != required.parameters
                || entry.reason != PrecisionRoleRepr::REASON_HONOURED
            {
                return Err(refuse("Nano cache precision conflicts with the profile"));
            }
        }
    }
    Ok(())
}

/// The sparse layers of the target before layer `end`.
///
/// # Errors
/// A layer past the model.
pub fn sparse_before(end: usize) -> TensorParallelResult<usize> {
    let shape = tenta_core_types::ModelShape::nemochonk_nano();
    let schedule = shape
        .recurrence
        .ok_or_else(|| refuse("missing Nano recurrence"))?;
    if end > shape.layers {
        return Err(refuse("a layer past the Nano model"));
    }
    Ok(schedule.attention_layers(end))
}

/// The planes of [`sparse_backing`] that one rank holds of the sparse layers among `layers`, a stage of a span. The
/// rank holds every position, and its first plane row is the first position of the first of those layers.
///
/// # Errors
/// Layers without a sparse one among them, or as [`sparse_backing`].
pub fn stage_backing(
    window: usize,
    layers: &Range<usize>,
    granule: u64,
    target: (&[PrecisionRoleRepr], &[PrecisionRoleRepr]),
) -> TensorParallelResult<SparsePlanes> {
    let count = sparse_before(layers.end)?.saturating_sub(sparse_before(layers.start)?);
    if count == 0 {
        return Err(refuse("a Nano stage without a sparse layer"));
    }
    cache_roles(
        target.0,
        target.1,
        tenta_core_types::encoding_code::PLAN_FP8_E4M3,
    )?;
    if window == 0 || window > WINDOW || !granule.is_power_of_two() {
        return Err(refuse("invalid Nano sparse geometry"));
    }
    let rows = window.next_multiple_of(GRID_BLOCK_POSITIONS) * count;
    SparsePlanes::new(rows, false, granule)
}

/// Price one seat including the caller's reserved speculative positions.
/// A stripe belongs to exactly one physical rank. Empty stripes allocate
/// nothing. Each block contains 16 positions even when its tail is unused.
/// The target and native MTP have independent plans and backing. A DFlash
/// plan must never be supplied as MTP.
pub fn sparse_backing(
    window: usize,
    spare: usize,
    granules: &[u64],
    target: (&[PrecisionRoleRepr], &[PrecisionRoleRepr]),
    mtp: Option<(&[PrecisionRoleRepr], &[PrecisionRoleRepr])>,
) -> TensorParallelResult<Vec<(SparsePlanes, SparsePlanes)>> {
    use tenta_core_types::encoding_code::{PLAN_FP8_E4M3, PLAN_FP16};
    cache_roles(target.0, target.1, PLAN_FP8_E4M3)?;
    if let Some((request, answer)) = mtp {
        cache_roles(request, answer, PLAN_FP16)?;
    }
    if window == 0 || granules.iter().any(|g| !g.is_power_of_two()) {
        return Err(refuse("invalid Nano sparse geometry"));
    }
    let capacity = window
        .checked_add(spare)
        .filter(|n| *n <= WINDOW)
        .ok_or_else(|| refuse("Nano sparse capacity exceeds the model window"))?;
    let schedule = tenta_core_types::ModelShape::nemochonk_nano();
    let layers = schedule
        .recurrence
        .ok_or_else(|| refuse("missing Nano recurrence"))?
        .attention_layers(schedule.layers);
    seat_state(
        capacity.next_multiple_of(GRID_BLOCK_POSITIONS),
        granules.len(),
    )?
    .into_iter()
    .zip(granules)
    .map(|(part, &granule)| {
        let main = SparsePlanes::new(part.positions * layers, false, granule)?;
        let draft = if mtp.is_some() {
            SparsePlanes::new(part.positions, true, granule)?
        } else {
            SparsePlanes::default()
        };
        Ok((main, draft))
    })
    .collect()
}

/// Locate a target sparse row in the same rank-local planes priced by
/// sparse_backing. The returned pair is (physical rank, row within each
/// plane). Capacity includes speculative spares and excludes alignment
/// padding. Layer is the original model layer, not a dense ordinal.
pub fn target_sparse_row(
    layer: usize,
    position: usize,
    capacity: usize,
    ranks: usize,
) -> TensorParallelResult<(usize, usize)> {
    let shape = tenta_core_types::ModelShape::nemochonk_nano();
    let schedule = shape
        .recurrence
        .ok_or_else(|| refuse("missing Nano recurrence"))?;
    if layer >= shape.layers || !schedule.attends(layer) {
        return Err(refuse("no sparse rows for this Nano layer"));
    }
    sparse_row(schedule.attention_layers(layer), position, capacity, ranks)
}

/// Locate the one MTP layer's row. The rank and compact position are
/// shared with the target. MTP has its own independent three planes.
pub fn mtp_sparse_row(
    position: usize,
    capacity: usize,
    ranks: usize,
) -> TensorParallelResult<(usize, usize)> {
    sparse_row(0, position, capacity, ranks)
}

fn sparse_row(
    ordinal: usize,
    position: usize,
    capacity: usize,
    ranks: usize,
) -> TensorParallelResult<(usize, usize)> {
    use crate::partition::{block_slice, slice_compact_row};
    if position >= capacity || capacity > WINDOW || !(1..=MAX_TENSOR_RANKS).contains(&ranks) {
        return Err(refuse("invalid Nano sparse address"));
    }
    // The GDP value projection must retain at least one whole
    // contraction step per rank, just as in recurrence_shares.
    let recurrence = tenta_core_types::ModelShape::nemochonk_nano()
        .recurrence
        .ok_or_else(|| refuse("missing Nano recurrence"))?;
    let width = recurrence
        .gdp
        .ok_or_else(|| refuse("missing Nano GDP"))?
        .words()[1] as usize;
    if ranks > recurrence.value_heads / crate::partition::output_unit_heads(width) {
        return Err(refuse("too few Nano GDP units for the sparse grid"));
    }
    let rank = block_slice(position / GRID_BLOCK_POSITIONS, ranks);
    let stride = slice_positions(capacity.next_multiple_of(GRID_BLOCK_POSITIONS), rank, ranks);
    Ok((rank, ordinal * stride + slice_compact_row(position, ranks)))
}

/// The experts of every rank, the first ones on the first rank. A rank sums the experts it holds before the ranks meet, so
/// the shares are part of a model's bits: they are a constant of the model and the target, never of a start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertShares(Vec<Range<usize>>);

impl ExpertShares {
    /// The same number on every rank, or one expert more on the later ones where the ranks do not divide them.
    ///
    /// # Errors
    /// No rank, or more than experts.
    pub fn equal(ranks: usize) -> TensorParallelResult<Self> {
        Ok(Self(floor_partition(NANO_ROUTED_EXPERTS, ranks)?))
    }

    /// `counts` experts on the ranks.
    ///
    /// # Errors
    /// A rank without an expert, or counts that are not all of them.
    pub fn of(counts: &[usize]) -> TensorParallelResult<Self> {
        let mut end = 0;
        let ranges = counts.iter().map(|&count| {
            let start = end;
            end += count;
            start..end
        });
        let ranges = ranges.collect::<Vec<_>>();
        if end != NANO_ROUTED_EXPERTS || counts.contains(&0) || counts.len() > MAX_TENSOR_RANKS {
            return Err(refuse("invalid Nano expert shares"));
        }
        Ok(Self(ranges))
    }

    #[must_use]
    pub fn ranks(&self) -> usize {
        self.0.len()
    }

    /// Relative byte ranges within one authenticated expert tensor, as [`expert_ranges`] has them for equal shares.
    ///
    /// # Errors
    /// A tensor that is no bank of experts.
    pub fn bytes(
        &self,
        rows: u64,
        stride: u64,
        bytes: u64,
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
        let ranges = self.0.iter();
        Ok(ranges
            .map(|r| r.start as u64 * matrix..r.end as u64 * matrix)
            .collect())
    }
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
    ExpertShares::equal(ranks)?.bytes(rows, stride, bytes)
}

/// A selected matrix and its result position in the original routing order.
/// The destination also identifies the input row by division by ten.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertJob {
    pub local_expert: usize,
    pub destination: usize,
}

/// Schedule one up/down pair per selection on the owner of the whole expert.
/// Entries within a rank follow the input rows and their gate order. Scatter
/// the outputs to their destinations before accumulating in gate order. A
/// rank with no selections must not contribute an extra zero to that sum.
pub fn expert_dispatch(
    routes: &[[usize; 10]],
    ranks: usize,
) -> TensorParallelResult<Vec<Vec<ExpertJob>>> {
    let cuts = floor_partition(NANO_ROUTED_EXPERTS, ranks)?;
    let mut jobs = vec![Vec::new(); ranks];
    for (row, selected) in routes.iter().enumerate() {
        for (slot, &expert) in selected.iter().enumerate() {
            if expert >= NANO_ROUTED_EXPERTS
                || selected.iter().take(slot).any(|&prior| prior == expert)
            {
                return Err(refuse("invalid Nano expert selection"));
            }
            let rank = cuts.partition_point(|cut| cut.end <= expert);
            let (cut, queue) = cuts
                .get(rank)
                .zip(jobs.get_mut(rank))
                .ok_or_else(|| refuse("missing Nano expert owner"))?;
            queue.push(ExpertJob {
                local_expert: expert - cut.start,
                destination: row * selected.len() + slot,
            });
        }
    }
    Ok(jobs)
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

/// Split a complete chronological top-k result into compact device row IDs.
/// Bind each plane at its layer base. An empty vector means no local launch.
/// The visible prefix excludes future rows and padding, even on the last rank.
pub fn selected_rows(
    positions: &[usize],
    visible: usize,
    ranks: usize,
) -> TensorParallelResult<Vec<Vec<u32>>> {
    use crate::partition::{block_slice, slice_compact_row};
    if visible == 0
        || positions.len() != visible.min(TOP)
        || positions.last().is_none_or(|&p| p >= visible)
        || !positions.is_sorted_by(|a, b| a < b)
    {
        return Err(refuse("invalid Nano attention selection"));
    }
    // Validate the same grid and bound as a cache write before allocating.
    sparse_row(0, visible - 1, visible, ranks)?;
    let mut lists = vec![Vec::new(); ranks];
    for &p in positions {
        let rank = block_slice(p / GRID_BLOCK_POSITIONS, ranks);
        lists
            .get_mut(rank)
            .ok_or_else(|| refuse("invalid Nano attention owner"))?
            .push(slice_compact_row(p, ranks) as u32);
    }
    Ok(lists)
}

/// Order of the 258-word records returned by each attention producer.
/// Records contain 256 unnormalized values, a natural maximum and a mass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NanoPartialOrder {
    /// Each head's consecutive 32-position tiles (CUDA).
    HeadTiles,
    /// All sixteen heads per 32-position tile (AMD).
    TileHeads,
    /// One record per head for the complete selection (Metal).
    WholeHeads,
}

/// Fold local tiles first, then physical ranks in order. Never normalize a
/// partial before the last merge. Empty ranks supply no bytes. The caller
/// keeps the same rank order as the compact row lists passed to the kernels.
pub fn merge_selected(
    positions: &[usize],
    visible: usize,
    order: NanoPartialOrder,
    partials: &[&[f32]],
) -> TensorParallelResult<Vec<f32>> {
    use crate::partition::{SliceRecord, combine_slice_records, fold_borrowed};
    use std::f32::consts::LOG2_E;
    const HEADS: usize = 16;
    const WIDTH: usize = 256;
    const WORDS: usize = WIDTH + 2;
    let lists = selected_rows(positions, visible, partials.len())?;
    let tile_rows = match order {
        NanoPartialOrder::WholeHeads => TOP,
        _ => 32,
    };
    for (list, data) in lists.iter().zip(partials) {
        let tiles = list.len().div_ceil(tile_rows);
        if data.len() != tiles * HEADS * WORDS {
            return Err(refuse("invalid Nano attention partial size"));
        }
        // A nonempty tile includes a maximum with weight one, and no
        // weight can exceed one. The final tile may have just one row.
        for (i, record) in data.as_chunks::<WORDS>().0.iter().enumerate() {
            let tile = match order {
                NanoPartialOrder::TileHeads => i / HEADS,
                _ => i % tiles,
            };
            let rows = (list.len() - tile * tile_rows).min(tile_rows);
            if !(1.0..=rows as f32).contains(&record[WIDTH + 1])
                || !record.iter().all(|v| v.is_finite())
            {
                return Err(refuse("invalid Nano attention partials"));
            }
        }
    }
    let mut result = Vec::with_capacity(WIDTH * HEADS);
    for head in 0..HEADS {
        let mut slices = Vec::with_capacity(partials.len());
        for (list, data) in lists.iter().zip(partials) {
            let count = list.len().div_ceil(tile_rows);
            if count == 0 {
                continue;
            }
            // The shape check above proves each nonempty rank holds exactly
            // count records per head, regardless of the producer's stride.
            let (start, stride) = match order {
                NanoPartialOrder::TileHeads => (head, HEADS),
                _ => (head * count, 1),
            };
            let mut records = data
                .as_chunks::<WORDS>()
                .0
                .iter()
                .skip(start)
                .step_by(stride)
                .take(count)
                .map(|record| {
                    let (values, _) = record.split_at(WIDTH);
                    (values, record[WIDTH], record[WIDTH + 1])
                });
            let slice = if count == 1 {
                let (values, maximum, total) = records
                    .next()
                    .ok_or_else(|| refuse("missing Nano attention record"))?;
                SliceRecord {
                    accumulator: values.to_vec(),
                    maximum,
                    total,
                }
            } else {
                fold_borrowed(records, LOG2_E)?
            };
            if !slice.total.is_finite() || !slice.accumulator.iter().all(|v| v.is_finite()) {
                return Err(refuse("overflow in Nano attention tiles"));
            }
            slices.push(slice);
        }
        let row = combine_slice_records(&slices, LOG2_E)?;
        if !row.iter().all(|v| v.is_finite()) {
            return Err(refuse("overflow in Nano attention merge"));
        }
        result.extend(row);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::{block_slice, slice_compact_row};

    #[test]
    fn gdp_images_skip_attention_and_charge_each_backing_independently() {
        for ranks in 1..=6 {
            let layouts = NanoGdpLayout::for_ranks(ranks).unwrap();
            assert_eq!(layouts.len(), ranks);
            let mut heads = 0;
            for layout in layouts {
                let [matrix, history] = layout.lengths();
                let local = matrix / (32 * 64 * 128 * 4);
                heads += local;
                let mut next = [0; 2];
                for layer in 0..40 {
                    if matches!(layer, 3 | 7 | 12 | 17 | 22 | 27 | 32 | 36) {
                        assert!(layout.ranges(layer).is_err());
                        continue;
                    }
                    let [m, h] = layout.ranges(layer).unwrap();
                    assert_eq!([m.start, h.start], next);
                    assert_eq!(m.len(), local * 64 * 128 * 4);
                    assert_eq!(h.len(), local * 704 * 3 * 4);
                    next = [m.end, h.end];
                }
                assert_eq!(next, [matrix, history]);
                for layer in [40, usize::MAX] {
                    assert!(layout.ranges(layer).is_err());
                }
                for g in [1, 16384, 2097152] {
                    let cost = 6 * (matrix.div_ceil(g) + history.div_ceil(g)) * g;
                    assert_eq!(layout.debit(cost as u64, g as u64, 3, 1).unwrap(), 0);
                    assert!(layout.debit(cost as u64 - 1, g as u64, 3, 1).is_err());
                }
                for (g, n, copies) in [
                    (0, 1, 0),
                    (3, 1, 0),
                    (1, 0, 1),
                    (1, 1, u64::MAX),
                    (1, u64::MAX, 0),
                    (1 << 63, 1, 0),
                ] {
                    assert!(layout.debit(u64::MAX, g, n, copies).is_err());
                }
            }
            assert_eq!(heads, 24);
        }
        for ranks in [0, 7, usize::MAX] {
            assert!(NanoGdpLayout::for_ranks(ranks).is_err());
        }
    }

    /// The images and the planes of a span's stages are the whole seat's, cut between its layers.
    #[test]
    fn stages_divide_the_state_of_one_seat() {
        let whole = NanoGdpLayout::for_ranks(1).unwrap().remove(0);
        assert_eq!(whole.stage(&(0..40)).unwrap(), whole);
        let request = cache_request(tenta_core_types::encoding_code::PLAN_FP8_E4M3);
        let plan = (&request[..], &request[..]);
        let planes = |layers: Range<usize>| stage_backing(100, &layers, 1, plan);
        let all = sparse_backing(100, 0, &[1], plan, None).unwrap()[0].0;
        assert_eq!(planes(0..40).unwrap(), all);
        for ends in [[9, 20, 31, 40], [4, 8, 24, 40]] {
            let mut start = 0;
            let (mut lengths, mut keys) = ([0; 2], 0);
            for end in ends {
                let stage = whole.stage(&(start..end)).unwrap();
                let mut at = [0; 2];
                for layer in 0..40 {
                    let sparse = sparse_before(layer + 1).unwrap() > sparse_before(layer).unwrap();
                    let ranges = stage.ranges(layer);
                    if sparse || !(start..end).contains(&layer) {
                        assert!(ranges.is_err(), "layer {layer} of {start}..{end}");
                        continue;
                    }
                    let ranges = ranges.unwrap();
                    assert_eq!([ranges[0].start, ranges[1].start], at);
                    at = [ranges[0].end, ranges[1].end];
                }
                assert_eq!(at, stage.lengths());
                for (sum, bytes) in lengths.iter_mut().zip(at) {
                    *sum += bytes;
                }
                keys += planes(start..end).unwrap().keys;
                start = end;
            }
            assert_eq!((lengths, keys), (whole.lengths(), all.keys));
        }
        for layers in [3..4, 5..5, 38..41] {
            assert!(whole.stage(&layers).is_err(), "{layers:?}");
        }
        for layers in [4..7, 8..12, 38..41] {
            assert!(planes(layers.clone()).is_err(), "{layers:?}");
        }
        assert!(planes(0..4).is_ok());
    }

    fn cache_request(code: u32) -> [PrecisionRoleRepr; 2] {
        use tenta_device::plugin::repr::precision_role::{KV_CACHE_KEY, KV_CACHE_VALUE};
        [KV_CACHE_KEY, KV_CACHE_VALUE]
            .map(|role| PrecisionRoleRepr::request(role, PrecisionRoleRepr::REQUIRED, code, [0; 4]))
    }

    #[test]
    fn original_layers_use_the_same_striped_rows_as_the_separate_cache_prices() {
        use tenta_core_types::encoding_code::{PLAN_FP8_E4M3, PLAN_FP16};
        let target = cache_request(PLAN_FP8_E4M3);
        let draft = cache_request(PLAN_FP16);
        let ids = [3, 7, 12, 17, 22, 27, 32, 36];
        for ranks in 1..=MAX_TENSOR_RANKS {
            if ranks > 6 {
                assert!(seat_state(1, ranks).is_err());
                assert!(target_sparse_row(3, 0, 1, ranks).is_err());
                assert!(mtp_sparse_row(0, 1, ranks).is_err());
                continue;
            }
            for capacity in [1, 15, 16, 17, 33, 127, 128, 129, 2047, 2048, 2049, WINDOW] {
                let plan = sparse_backing(
                    capacity,
                    0,
                    &vec![1; ranks],
                    (&target, &target),
                    Some((&draft, &draft)),
                )
                .unwrap();
                let mut positions = (0..capacity.min(2049)).collect::<Vec<_>>();
                if capacity > 2049 {
                    positions.extend(capacity - 16 * ranks..capacity);
                }
                for pos in positions {
                    let owner = (pos / 16) % ranks;
                    let local = pos / (ranks * 16) * 16 + pos % 16;
                    let (main, mtp) = plan[owner];
                    assert_eq!(
                        mtp_sparse_row(pos, capacity, ranks).unwrap(),
                        (owner, local)
                    );
                    assert!((local as u64 + 1) * 128 <= mtp.index);
                    assert!((local as u64 + 1) * 512 <= mtp.keys);
                    for (ord, layer) in ids.into_iter().enumerate() {
                        let (rank, row) = target_sparse_row(layer, pos, capacity, ranks).unwrap();
                        let stride = mtp.index as usize / 128;
                        assert_eq!((rank, row), (owner, ord * stride + local));
                        assert!((row as u64 + 1) * 128 <= main.index);
                        assert!((row as u64 + 1) * 256 <= main.keys);
                    }
                }
                assert!(target_sparse_row(3, capacity, capacity, ranks).is_err());
                assert!(mtp_sparse_row(capacity, capacity, ranks).is_err());
            }
        }
        for layer in 0..=40 {
            assert_eq!(
                target_sparse_row(layer, 0, 1, 1).is_ok(),
                ids.contains(&layer)
            );
        }
        for (pos, cap, ranks) in [
            (0, 0, 1),
            (0, 1, 0),
            (0, 1, MAX_TENSOR_RANKS + 1),
            (0, WINDOW + 1, 1),
            (usize::MAX, 1, 1),
        ] {
            assert!(target_sparse_row(36, pos, cap, ranks).is_err());
            assert!(mtp_sparse_row(pos, cap, ranks).is_err());
        }
    }

    #[test]
    fn charge_owned_sparse_blocks_once_with_independent_mtp_rounding() {
        use tenta_core_types::encoding_code::{PLAN_FP8_E4M3, PLAN_FP16};
        let target = cache_request(PLAN_FP8_E4M3);
        let draft = cache_request(PLAN_FP16);
        let plan = |n, extra, g: &[u64]| {
            sparse_backing(n, extra, g, (&target, &target), Some((&draft, &draft)))
        };
        let p = plan(16, 1, &[1, 8192, 4096]).unwrap();
        // The spare enters rank one. Its padded index holds 64 rows
        // but the layer stride is still exactly one block of 16.
        assert_eq!(mtp_sparse_row(16, 17, 3).unwrap(), (1, 0));
        assert_eq!(target_sparse_row(36, 16, 17, 3).unwrap(), (1, 7 * 16));
        assert!(target_sparse_row(36, 17, 17, 3).is_err());
        assert_eq!(
            p[0].0,
            SparsePlanes {
                keys: 32768,
                values: 32768,
                index: 16384
            }
        );
        assert_eq!(
            p[0].1,
            SparsePlanes {
                keys: 8192,
                values: 8192,
                index: 2048
            }
        );
        assert_eq!(
            p[1].1,
            SparsePlanes {
                keys: 8192,
                values: 8192,
                index: 8192
            }
        );
        assert_eq!(p[2], Default::default());
        assert_eq!(p[0].1.debit(18432).unwrap(), 0);
        assert!(p[0].1.debit(18431).is_err());
        for ranks in 1..=6 {
            for n in [1, 16, 17, 2048, 2049, WINDOW] {
                let p = plan(n, 0, &vec![1; ranks]).unwrap();
                let total = |a: SparsePlanes| a.keys + a.values + a.index;
                let rows = n.next_multiple_of(16) as u64;
                assert_eq!(
                    p.iter().map(|(a, _)| total(*a)).sum::<u64>(),
                    rows * 8 * 640
                );
                assert_eq!(p.iter().map(|(_, b)| total(*b)).sum::<u64>(), rows * 1152);
            }
        }
        assert!(plan(0, 1, &[1]).is_err());
        assert!(plan(WINDOW, 1, &[1]).is_err());
        assert!(plan(1, usize::MAX, &[1]).is_err());
        for g in [0, 3] {
            assert!(plan(16, 0, &[g]).is_err());
        }
        assert!(plan(16, 0, &[]).is_err());
        assert!(
            plan(16, 0, &[1 << 63]).unwrap()[0]
                .0
                .debit(u64::MAX)
                .is_err()
        );
    }

    #[test]
    fn both_cache_roles_must_be_explicit_and_survive_sealing() {
        use tenta_core_types::encoding_code::{PLAN_FP8_E4M3, PLAN_FP16};
        let target = cache_request(PLAN_FP8_E4M3);
        let draft = cache_request(PLAN_FP16);
        let plan = |q: &[PrecisionRoleRepr], a: &[PrecisionRoleRepr]| {
            sparse_backing(32, 0, &[4096], (q, a), None)
        };
        assert_eq!(
            plan(&target, &target).unwrap()[0].1,
            SparsePlanes::default()
        );
        assert!(
            sparse_backing(32, 0, &[4096], (&target, &target), Some((&target, &target))).is_err()
        );
        assert!(plan(&draft, &draft).is_err());
        assert!(plan(&target[..1], &target).is_err());
        assert!(plan(&target, &target[1..]).is_err());
        for i in 0..2 {
            for change in 0..6 {
                let mut bad = target;
                match change {
                    0 => bad[i].requirement = PrecisionRoleRepr::PREFERRED,
                    1 => bad[i].role = bad[1 - i].role,
                    2 => bad[i].encoding = PLAN_FP16,
                    3 => bad[i].reason = PrecisionRoleRepr::REASON_NOT_COMPUTED,
                    4 => bad[i].struct_size = 0,
                    _ => bad[i].parameters[0] = 1,
                }
                assert!(plan(&bad, &target).is_err());
                assert!(plan(&target, &bad).is_err());
            }
        }
    }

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

    /// Equal shares lie where a floor partition puts them, byte for byte, and written ones cover the same bank.
    #[test]
    fn uneven_shares_cover_a_bank_and_equal_ones_lie_as_before() {
        const MATRIX: u64 = 4096 * 408;
        for ranks in 1..=MAX_TENSOR_RANKS {
            let cut = |rank: usize| (rank * 512 / ranks) as u64 * MATRIX;
            let before = (0..ranks).map(|rank| cut(rank)..cut(rank + 1));
            let shares = ExpertShares::equal(ranks).unwrap();
            assert_eq!(shares.ranks(), ranks);
            let equal = shares.bytes(4096, 408, 855638016).unwrap();
            assert_eq!(equal, before.collect::<Vec<_>>());
            assert_eq!(equal, expert_ranges(4096, 408, 855638016, ranks).unwrap());
        }
        let shares = ExpertShares::of(&[263, 249]).unwrap();
        assert_eq!(
            shares.bytes(4096, 408, 855638016).unwrap(),
            [0..263 * MATRIX, 263 * MATRIX..855638016]
        );
        assert_eq!(
            ExpertShares::of(&[256, 256]).unwrap(),
            ExpertShares::equal(2).unwrap()
        );
        for counts in [&[][..], &[512, 0], &[256, 255], &[256, 257], &[74; 7]] {
            assert!(ExpertShares::of(counts).is_err(), "{counts:?}");
        }
    }

    #[test]
    fn routed_jobs_restore_gate_order_across_uneven_and_idle_ranks() {
        let routes: Vec<[usize; 10]> = (0..52)
            .map(|r| std::array::from_fn(|i| (10 * r + 9 - i) % 512))
            .collect();
        for ranks in 1..=MAX_TENSOR_RANKS {
            let cuts = expert_ranges(768, 2176, 855638016, ranks).unwrap();
            let mut restored = vec![None; routes.len() * 10];
            let jobs = expert_dispatch(&routes, ranks).unwrap();
            assert_eq!(jobs.len(), ranks);
            for (cut, jobs) in cuts.iter().zip(jobs) {
                assert!(jobs.windows(2).all(|p| p[0].destination < p[1].destination));
                for job in jobs {
                    let offset = cut.start + job.local_expert as u64 * 768 * 2176;
                    assert!(cut.contains(&offset));
                    let expert = offset / (768 * 2176);
                    assert!(restored[job.destination].replace(expert as usize).is_none());
                }
            }
            assert!(
                restored
                    .iter()
                    .map(|x| x.unwrap())
                    .eq(routes.iter().flatten().copied())
            );
        }
        let idle = expert_dispatch(&routes[..1], 4).unwrap();
        assert_eq!(idle[0].len(), 10);
        assert!(idle[1..].iter().all(Vec::is_empty));
        let mut bad = routes[0];
        bad[9] = bad[0];
        assert!(expert_dispatch(&[routes[0], bad], 2).is_err());
        bad[9] = usize::MAX;
        assert!(expert_dispatch(&[bad], 2).is_err());
        for ranks in [0, MAX_TENSOR_RANKS + 1, usize::MAX] {
            assert!(expert_dispatch(&[], ranks).is_err());
        }
    }

    #[test]
    fn selected_rows_reject_incomplete_future_and_duplicate_ids() {
        for positions in [&[0, 0][..], &[0, 2], &[1, 0], &[0], &[], &[0, 1, 2]] {
            assert!(selected_rows(positions, 2, 1).is_err());
        }
        assert!(selected_rows(&[], 0, 1).is_err());
        assert!(selected_rows(&[0], 1, usize::MAX).is_err());
        assert!(selected_rows(&[0], 1, 0).is_err());
        let mut last = (0..TOP - 1).collect::<Vec<_>>();
        last.push(WINDOW - 1);
        assert!(selected_rows(&last, WINDOW + 1, 1).is_err());
        for ranks in 1..=6 {
            let ids = selected_rows(&last, WINDOW, ranks).unwrap();
            let (rank, row) = mtp_sparse_row(WINDOW - 1, WINDOW, ranks).unwrap();
            assert_eq!(ids[rank].last(), Some(&(row as u32)));
        }
    }

    #[test]
    fn compact_grid_matches_full_sort_at_boundaries() {
        for ranks in [1, 2, 3, 4, 5, 6, 7, 8, MAX_TENSOR_RANKS] {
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
                if visible > 0 && ranks <= 6 {
                    let rows = selected_rows(&expected, visible, ranks).unwrap();
                    assert_eq!(rows.len(), ranks);
                    let mut global = Vec::new();
                    for (rank, local) in rows.iter().enumerate() {
                        assert!(local.windows(2).all(|p| p[0] < p[1]));
                        for &id in local {
                            let p = id as usize;
                            global.push((p / 16 * ranks + rank) * 16 + p % 16);
                        }
                    }
                    global.sort_unstable();
                    assert_eq!(global, expected);
                }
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

    #[test]
    fn both_tile_orders_keep_unequal_peaks_and_signed_words_in_physical_order() {
        use crate::partition::{SliceRecord, combine_slice_records, fold_slice_records};
        use std::f32::consts::LOG2_E;

        let positions = (0..145).collect::<Vec<_>>();
        let lists = selected_rows(&positions, positions.len(), 2).unwrap();
        let mut tiles = [Vec::new(), Vec::new()];
        let mut heads = [Vec::new(), Vec::new()];
        let mut expected = Vec::new();
        for head in 0..16 {
            let mut ranks = Vec::new();
            for (rank, list) in lists.iter().enumerate() {
                let mut records = Vec::new();
                for tile in 0..list.len().div_ceil(32) {
                    let step = (rank * 73 + tile * 29 + head * 13) as f32;
                    let record = SliceRecord {
                        accumulator: (0..256).map(|i| (step - i as f32) / 17.0).collect(),
                        maximum: step / 31.0,
                        total: 1.0,
                    };
                    heads[rank].extend_from_slice(&record.accumulator);
                    heads[rank].extend([record.maximum, record.total]);
                    records.push(record);
                }
                ranks.push(fold_slice_records(&records, LOG2_E).unwrap());
            }
            expected.extend(combine_slice_records(&ranks, LOG2_E).unwrap());
        }
        for (src, dst) in heads.iter().zip(&mut tiles) {
            let stride = src.len() / 16;
            for tile in (0..stride).step_by(258) {
                for head in src.chunks_exact(stride) {
                    dst.extend_from_slice(&head[tile..tile + 258]);
                }
            }
        }
        for (order, data) in [
            (NanoPartialOrder::HeadTiles, heads),
            (NanoPartialOrder::TileHeads, tiles),
        ] {
            let got =
                merge_selected(&positions, positions.len(), order, &[&data[0], &data[1]]).unwrap();
            assert_eq!(got.len(), expected.len());
            assert!(
                got.iter()
                    .zip(&expected)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        }
    }

    #[test]
    fn tile_orders_preserve_head_identity_mass_and_empty_ranks() {
        for visible in [1, 16, 17, 32, 63, 64, 65, 129, 2048, 2049] {
            let positions = (visible - visible.min(TOP)..visible).collect::<Vec<_>>();
            for ranks in 1..=6 {
                let lists = selected_rows(&positions, visible, ranks).unwrap();
                // Every selected position has score zero and contributes its
                // physical rank plus one. The final average weights all rows.
                let base = lists
                    .iter()
                    .enumerate()
                    .map(|(r, l)| (r + 1) * l.len())
                    .sum::<usize>();
                let expected = (0..16)
                    .flat_map(|h| {
                        std::iter::repeat_n(
                            (base + h * positions.len()) as f32 * (positions.len() as f32).recip(),
                            256,
                        )
                    })
                    .collect::<Vec<_>>();
                for order in [
                    NanoPartialOrder::WholeHeads,
                    NanoPartialOrder::HeadTiles,
                    NanoPartialOrder::TileHeads,
                ] {
                    let records = lists
                        .iter()
                        .enumerate()
                        .map(|(r, list)| {
                            let size = if order == NanoPartialOrder::WholeHeads {
                                TOP
                            } else {
                                32
                            };
                            let count = list.len().div_ceil(size);
                            let mut data = Vec::new();
                            for i in 0..16 * count {
                                let (head, tile) = if order == NanoPartialOrder::TileHeads {
                                    (i % 16, i / 16)
                                } else {
                                    (i / count, i % count)
                                };
                                let rows = (list.len() - tile * size).min(size);
                                data.extend(std::iter::repeat_n(
                                    ((r + 1 + head) * rows) as f32,
                                    256,
                                ));
                                data.extend([0., rows as f32]);
                            }
                            data
                        })
                        .collect::<Vec<_>>();
                    let inputs = records.iter().map(Vec::as_slice).collect::<Vec<_>>();
                    assert_eq!(
                        merge_selected(&positions, visible, order, &inputs).unwrap(),
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn unequal_peaks_are_reweighted_once_and_invalid_tiles_refused() {
        let positions = (0..65).collect::<Vec<_>>();
        let order = NanoPartialOrder::HeadTiles;
        let record = |x: f32, m: f32, t: f32| {
            let mut data = vec![x; 256];
            data.extend([m, t]);
            data
        };
        let a = [record(32., -1000., 32.), record(4., 0., 1.)]
            .concat()
            .repeat(16);
        let b = record(32., 0., 32.).repeat(16);
        let merge = |a: &[f32], b: &[f32]| merge_selected(&positions, 65, order, &[a, b]);
        // A finite tile can overflow within one rank or only at the final merge.
        let huge = record(f32::MAX, 0., 1.);
        let zero = record(-0., 0., 1.);
        assert!(merge(&huge.repeat(32), &zero.repeat(16)).is_err());
        let local = [huge.clone(), zero.clone()].concat().repeat(16);
        assert!(merge(&local, &huge.repeat(16)).is_err());
        let zeros = merge(&zero.repeat(32), &zero.repeat(16)).unwrap();
        assert!(zeros.iter().all(|word| word.to_bits() == 0));
        let row = merge(&a, &b).unwrap();
        assert_eq!(row, vec![36. * 33f32.recip(); 4096]);
        let half = -std::f32::consts::LN_2;
        let x = [record(32., 2. * half, 32.), record(4., half, 1.)]
            .concat()
            .repeat(16);
        let y = record(64., 0., 32.).repeat(16);
        // Relative weights are 1/4, 1/2 and 1 across two tiles and two ranks.
        let expected = 74.0 * 40.5f32.recip();
        assert_eq!(merge(&x, &y).unwrap(), vec![expected; 4096]);
        for invalid in [0.999, 2.] {
            let bad = record(1., 0., invalid).repeat(16);
            for order in [
                NanoPartialOrder::WholeHeads,
                NanoPartialOrder::TileHeads,
                NanoPartialOrder::HeadTiles,
            ] {
                assert!(merge_selected(&[0], 1, order, &[&bad]).is_err());
            }
        }
        let mut tail = a.clone();
        tail[258 + 257] = 2.;
        assert!(merge(&tail, &b).is_err());
        let mut transposed = [
            record(32., 0., 32.).repeat(16),
            record(1., 0., 1.).repeat(16),
        ]
        .concat();
        assert!(
            merge_selected(
                &positions,
                65,
                NanoPartialOrder::TileHeads,
                &[&transposed, &b]
            )
            .is_ok()
        );
        transposed[16 * 258 + 257] = 2.;
        assert!(
            merge_selected(
                &positions,
                65,
                NanoPartialOrder::TileHeads,
                &[&transposed, &b]
            )
            .is_err()
        );
        assert!(merge(&a[1..], &b).is_err());
        assert!(merge(&a, &[]).is_err());
        assert!(merge(&b, &a).is_err());
        assert!(merge_selected(&[0], 1, order, &[&b, &b]).is_err());
        for (i, bad) in [
            (0, f32::NAN),
            (256, f32::NEG_INFINITY),
            (257, 0.),
            (257, -1.),
            (257, f32::INFINITY),
            (257, f32::MAX),
        ] {
            let mut corrupt = b.clone();
            corrupt[i] = bad;
            assert!(merge(&a, &corrupt).is_err());
        }
    }
}
