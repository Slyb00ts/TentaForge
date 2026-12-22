// =============================================================================
// File: rows.rs
// Description: Layer-major Nano target over consecutive prompt rows, with the bits of one-row steps.
// Example: let hidden = advance_rows(&crew, &mut space, &embeddings, 0..0, vector, &mut operators, invalid)?;
// =============================================================================

//! A block runs one layer for all of its rows before the next layer starts.
//! The operators then see [rows, width] inputs, so a product can read each
//! weight once for many rows and an expert can take every row that chose it.
//! No sum here crosses rows. A row's bits are the ones `target_hidden` gives
//! it, whatever the cut and whichever thread takes it.
//!
//! Between two operators a row is visited once. Its streams take the update of
//! the operator behind, and the rows the next operator needs are read from them
//! at once, while they lie in the cache.

use super::crew::{Alone, Crew, hand_out};
use super::{
    EXPERTS, Hidden, LATENT, PICKS, STREAM_WIDTH, expert_route, mix_streams, normalize_rows,
    normalized_latent, write_row,
};
use crate::routed::{RoutedOrder, routed_order};
use std::ops::Range;
use tenta_execution_artifact::nemochonk_branches;

/// Rows normalized side by side, and the rows of one task. Any width gives the same bits.
const ABREAST: usize = 8;
const LAYERS: usize = tenta_core_types::ModelShape::nemochonk_nano().layers;

/// Cut the unseen positions into blocks of at most `most` rows that end at
/// absolute multiples of `most`. A resumed prompt therefore meets the same
/// boundaries as a cold one. The cut bounds memory and never a row's bits.
pub fn prompt_cuts(
    unseen: Range<usize>,
    most: usize,
) -> Option<impl Iterator<Item = Range<usize>>> {
    if most == 0 || unseen.is_empty() {
        return None;
    }
    let mut next = unseen.start;
    Some(std::iter::from_fn(move || {
        if next >= unseen.end {
            return None;
        }
        let end = (next - next % most)
            .checked_add(most)
            .map_or(unseen.end, |end| end.min(unseen.end));
        Some(std::mem::replace(&mut next, end)..end)
    }))
}

/// Mix coefficients and gain of one read.
type Lens<'a> = [&'a [f32]; 2];

/// What a visit reads: the next operator's rows, and before a routed layer
/// also its experts' shortcut, which the attention's update must not reach.
type Reads<'a> = (Lens<'a>, Option<Lens<'a>>);

/// What a visit does to a row's streams before it reads them.
#[derive(Clone, Copy, Debug)]
enum Change<'a> {
    /// All three start as the visited row.
    Start,
    /// They mix, and each adds the visited row by its own gain.
    Update { mix: &'a [f32], gain: &'a [f32] },
}

/// The host memory of a block. A caller that keeps it between blocks keeps its
/// pages. Nothing in it outlives a block.
#[derive(Debug, Default)]
pub struct RowSpace {
    /// [rows, 3, 3072]: a row's three streams lie next to each other.
    streams: Vec<f32>,
    /// [rows, 3072] each.
    read: Vec<f32>,
    shortcut: Vec<f32>,
}

impl RowSpace {
    fn prepare(&mut self, words: usize) -> Option<()> {
        for (buffer, needed) in [
            (&mut self.streams, words.checked_mul(3)?),
            (&mut self.read, words),
            (&mut self.shortcut, words),
        ] {
            buffer
                .try_reserve_exact(needed.saturating_sub(buffer.len()))
                .ok()?;
            buffer.resize(needed, 0.);
        }
        Some(())
    }

    /// Change the streams of every row by its row of `rows`, then read them.
    fn visit(
        &mut self,
        crew: &impl Crew,
        change: Change<'_>,
        rows: &[f32],
        reads: Reads<'_>,
    ) -> Option<()> {
        let Self {
            streams,
            read,
            shortcut,
        } = self;
        if rows.len() != read.len()
            || rows.len() != shortcut.len()
            || streams.len() != 3 * rows.len()
        {
            return None;
        }
        let (next, late) = reads;
        let width = ABREAST * STREAM_WIDTH;
        let mut shortcuts = late.map(|_| shortcut.chunks_mut(width));
        let parts = streams
            .chunks_mut(3 * width)
            .zip(rows.chunks(width))
            .zip(read.chunks_mut(width))
            .map(|((streams, rows), read)| {
                let shortcut = shortcuts.as_mut().and_then(Iterator::next);
                (streams, rows, read, shortcut)
            });
        hand_out(crew, parts, |_, (streams, rows, read, shortcut)| {
            let streams = streams.as_chunks_mut::<STREAM_WIDTH>().0;
            let streams = streams.as_chunks_mut::<3>().0;
            for (streams, row) in streams.iter_mut().zip(rows.as_chunks::<STREAM_WIDTH>().0) {
                match change {
                    Change::Start => {
                        for stream in streams.iter_mut() {
                            stream.copy_from_slice(row);
                        }
                    }
                    Change::Update { mix, gain } => write_row(streams.each_mut(), mix, gain, row)?,
                }
            }
            read_rows(streams, next, read)?;
            if let (Some(lens), Some(shortcut)) = (late, shortcut) {
                read_rows(streams, lens, shortcut)?;
            }
            Some(())
        })
    }
}

fn read_rows(streams: &[[Hidden; 3]], lens: Lens<'_>, out: &mut [f32]) -> Option<()> {
    let [coefficients, gain] = lens;
    let rows = out.as_chunks_mut::<STREAM_WIDTH>().0;
    for (row, streams) in rows.iter_mut().zip(streams) {
        let streams = streams.each_ref().map(|stream| stream.as_slice());
        mix_streams(streams, coefficients, row)?;
    }
    if let Ok(rows) = <&mut [Hidden; ABREAST]>::try_from(&mut *rows) {
        return normalize_rows(rows, gain);
    }
    rows.iter_mut()
        .try_for_each(|row| normalize_rows(std::array::from_mut(row), gain))
}

/// A backend's operators over the rows of a block. The answer lies where the
/// backend left it, usually the memory its launch landed in.
pub trait RowOperators<E> {
    /// Every row of a layer's attention over `x`, [rows, 3072] in position
    /// order. The second argument tells a sparse layer from a recurrent one.
    ///
    /// It must leave the layer's state, and answer each row, as that many
    /// one-row calls in position order would. GDP rows advance in order and
    /// take their convolution lags from the block before the saved history. A
    /// sparse row sees the positions up to its own, although the whole block
    /// may already be stored.
    fn attention(&mut self, layer: usize, sparse: bool, x: &[f32]) -> Result<&[f32], E>;
    /// Every row of a layer's feed-forward over `y`. The rows are independent.
    /// A routed layer also gets its experts' shortcut rows.
    fn feed_forward(
        &mut self,
        layer: usize,
        y: &[f32],
        shortcut: Option<&[f32]>,
    ) -> Result<&[f32], E>;
}

/// Advance consecutive tokens through the target one layer at a time.
/// `embeddings` is [rows, 3072] in position order. The result holds the
/// hidden rows named by `readout`, relative to the block. What `space` held
/// before does not matter.
///
/// Keep validation of every row even in headless blocks. Readout selects
/// the normalized rows returned to the caller after every update succeeds.
///
/// On an error the layers hold different prefixes. The caller must fence the
/// seat and publish no position of this block.
pub fn advance_rows<'a, E>(
    crew: &impl Crew,
    space: &mut RowSpace,
    embeddings: &[f32],
    readout: Range<usize>,
    vector: impl Fn(Option<usize>, &'static str) -> Result<&'a [f32], E>,
    operators: &mut impl RowOperators<E>,
    invalid: impl Fn() -> E,
) -> Result<Vec<f32>, E> {
    let rows = embeddings.len() / STREAM_WIDTH;
    if rows == 0
        || !embeddings.len().is_multiple_of(STREAM_WIDTH)
        || readout.start > readout.end
        || readout.end > rows
    {
        return Err(invalid());
    }
    // What a layer reads before its attention. Behind the last layer it is the head's row.
    let entry = |id: usize| -> Result<Reads<'a>, E> {
        if id == LAYERS {
            let head = [
                vector(None, "hc_head_read.weight")?,
                vector(None, "output_norm.weight")?,
            ];
            return Ok((head, None));
        }
        let (_, ff) = nemochonk_branches(id).ok_or_else(&invalid)?;
        let get = |key| vector(Some(id), key);
        let x = [get("hc_attn_read.weight")?, get("attn_norm.weight")?];
        let shortcut = if ff == 2 {
            Some([get("hc_moe_read.weight")?, get("ffn_pre_exp_norm.weight")?])
        } else {
            None
        };
        Ok((x, shortcut))
    };
    space.prepare(embeddings.len()).ok_or_else(&invalid)?;
    space
        .visit(crew, Change::Start, embeddings, entry(0)?)
        .ok_or_else(&invalid)?;
    for id in 0..LAYERS {
        let (sparse, ff) = nemochonk_branches(id).ok_or_else(&invalid)?;
        let get = |key| vector(Some(id), key);
        let updates = operators.attention(id, sparse, &space.read)?;
        let change = Change::Update {
            mix: get("hc_attn_mix.weight")?,
            gain: get("hc_attn_write.weight")?,
        };
        let reads = if ff == 0 {
            entry(id + 1)?
        } else {
            let y = [get("hc_ffn_read.weight")?, get("ffn_norm.weight")?];
            (y, None)
        };
        space
            .visit(crew, change, updates, reads)
            .ok_or_else(&invalid)?;
        if ff != 0 {
            let shortcut = (ff == 2).then_some(space.shortcut.as_slice());
            let updates = operators.feed_forward(id, &space.read, shortcut)?;
            let change = Change::Update {
                mix: get("hc_ffn_mix.weight")?,
                gain: get("hc_ffn_write.weight")?,
            };
            space
                .visit(crew, change, updates, entry(id + 1)?)
                .ok_or_else(&invalid)?;
        }
    }
    Ok(space
        .read
        .get(readout.start * STREAM_WIDTH..readout.end * STREAM_WIDTH)
        .ok_or_else(invalid)?
        .to_vec())
}

/// Operators that answer in vectors of their own.
struct Owned<A, F> {
    attention: A,
    feed_forward: F,
    answer: Vec<f32>,
}

impl<E, A, F> RowOperators<E> for Owned<A, F>
where
    A: FnMut(usize, bool, &[f32], Range<usize>) -> Result<Vec<f32>, E>,
    F: FnMut(usize, &[f32], Option<&[f32]>) -> Result<Vec<f32>, E>,
{
    fn attention(&mut self, layer: usize, sparse: bool, x: &[f32]) -> Result<&[f32], E> {
        self.answer = (self.attention)(layer, sparse, x, 0..x.len() / STREAM_WIDTH)?;
        Ok(&self.answer)
    }
    fn feed_forward(
        &mut self,
        layer: usize,
        y: &[f32],
        shortcut: Option<&[f32]>,
    ) -> Result<&[f32], E> {
        self.answer = (self.feed_forward)(layer, y, shortcut)?;
        Ok(&self.answer)
    }
}

/// [`advance_rows`] on the caller's thread, for operators that return vectors.
/// Attention also receives the range of rows whose updates are read, which is
/// all of them.
pub fn target_rows<'a, E>(
    embeddings: &[f32],
    readout: Range<usize>,
    vector: impl Fn(Option<usize>, &'static str) -> Result<&'a [f32], E>,
    attention: impl FnMut(usize, bool, &[f32], Range<usize>) -> Result<Vec<f32>, E>,
    feed_forward: impl FnMut(usize, &[f32], Option<&[f32]>) -> Result<Vec<f32>, E>,
    invalid: impl Fn() -> E,
) -> Result<Vec<f32>, E> {
    let mut operators = Owned {
        attention,
        feed_forward,
        answer: Vec::new(),
    };
    let mut space = RowSpace::default();
    advance_rows(
        &Alone,
        &mut space,
        embeddings,
        readout,
        vector,
        &mut operators,
        invalid,
    )
}

/// Route [rows, 512] scores and gather the block's picks by expert, in groups
/// of at most `tokens` rows. A slot is `row * 10 + gate`, the destination of
/// `expert_dispatch`, so `order` names the row and gate of each sorted
/// position and `slot_of` finds a gate's output. Experts ascend. A rank that
/// owns the experts [a, b) runs the positions `offsets[a]..offsets[b]`.
#[must_use]
pub fn route_rows(
    scores: &[f32],
    bias: &[f32],
    tokens: usize,
) -> Option<(Vec<[f32; PICKS]>, RoutedOrder)> {
    if tokens == 0
        || u32::try_from(tokens).is_err()
        || scores.is_empty()
        || !scores.len().is_multiple_of(EXPERTS)
    {
        return None;
    }
    let mut weights = Vec::with_capacity(scores.len() / EXPERTS);
    let mut ids = Vec::with_capacity(scores.len() / EXPERTS * PICKS);
    let mut gates = Vec::with_capacity(ids.capacity());
    for row in scores.as_chunks::<EXPERTS>().0 {
        let (experts, weight) = expert_route(row, bias)?;
        weights.push(weight);
        // The shared order takes a row's experts ascending. Remember the
        // gate each one came from, because the sum runs in gate order.
        let first = gates.len();
        let mut ranked = experts.iter().zip(first..).collect::<Vec<_>>();
        ranked.sort_unstable();
        for (&expert, gate) in ranked {
            ids.push(u32::try_from(expert).ok()?);
            gates.push(u32::try_from(gate).ok()?);
        }
    }
    let mut plan = routed_order(&ids, PICKS, EXPERTS, tokens).ok()?;
    for (position, slot) in plan.order.iter_mut().enumerate() {
        *slot = *gates.get(*slot as usize)?;
        *plan.slot_of.get_mut(*slot as usize)? = u32::try_from(position).ok()?;
    }
    Some((weights, plan))
}

/// Reduce a block's down projections, each row over its own picks in gate
/// order. `outputs` is [slots, 768] by sorted position and `shared` is
/// [rows, 3072]. All rows expand in one product before the shared branch is
/// added, as `routed_output` does for one row.
pub fn routed_rows<E>(
    weights: &[[f32; PICKS]],
    plan: &RoutedOrder,
    outputs: &[f32],
    gain: &[f32],
    mut shared: Vec<f32>,
    project: impl FnOnce(&[f32]) -> Result<Vec<f32>, E>,
    invalid: impl Fn() -> E,
) -> Result<Vec<f32>, E> {
    let slots = weights.len() * PICKS;
    if slots == 0
        || plan.slot_of.len() != slots
        || plan.order.len() != slots
        || plan.slot_of.iter().enumerate().any(|(slot, &position)| {
            plan.order.get(position as usize).map(|&s| s as usize) != Some(slot)
        })
        || outputs.len() != slots * LATENT
        || shared.len() != weights.len() * STREAM_WIDTH
        || !shared.iter().all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    let mut latents = Vec::with_capacity(weights.len() * LATENT);
    for (weights, positions) in weights.iter().zip(plan.slot_of.as_chunks::<PICKS>().0) {
        let mut ordered: [&[f32]; PICKS] = [&[]; PICKS];
        for (row, &position) in ordered.iter_mut().zip(positions) {
            let start = position as usize * LATENT;
            *row = outputs.get(start..start + LATENT).ok_or_else(&invalid)?;
        }
        latents.extend(normalized_latent(weights, &ordered, gain).ok_or_else(&invalid)?);
    }
    let expanded = project(&latents)?;
    if expanded.len() != shared.len() {
        return Err(invalid());
    }
    for (dst, y) in shared.iter_mut().zip(expanded) {
        *dst += y;
        if !dst.is_finite() {
            return Err(invalid());
        }
    }
    Ok(shared)
}

#[cfg(test)]
#[path = "rows_tests.rs"]
mod tests;
