// =============================================================================
// File: rows.rs
// Description: Layer-major Nano target over consecutive prompt rows, with the bits of one-row steps.
// Example: let hidden = target_rows(&embeddings, 0..0, vector, attention, feed_forward, invalid)?;
// =============================================================================

//! A block runs one layer for all of its rows before the next layer starts.
//! The operators then see [rows, width] inputs, so a product can read each
//! weight once for many rows and an expert can take every row that chose it.
//! No sum here crosses rows. A row's bits are the ones `target_hidden` gives
//! it, whatever the cut.

use super::{
    EXPERTS, Hidden, LATENT, PICKS, STREAM_WIDTH, expert_route, mix_streams, normalize_rows,
    normalized_latent, write_row,
};
use crate::routed::{RoutedOrder, routed_order};
use std::ops::Range;
use tenta_execution_artifact::nemochonk_branches;

/// Rows normalized side by side. Any width gives the same bits.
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

fn read_rows(streams: &[Vec<f32>; 3], coefficients: &[f32], gain: &[f32]) -> Option<Vec<f32>> {
    let [a, b, c] = streams
        .each_ref()
        .map(|s| s.as_chunks::<STREAM_WIDTH>().0.chunks(ABREAST));
    let mut result = vec![0.; streams.first()?.len()];
    let out = result.as_chunks_mut::<STREAM_WIDTH>().0;
    for (((out, a), b), c) in out.chunks_mut(ABREAST).zip(a).zip(b).zip(c) {
        for (((row, a), b), c) in out.iter_mut().zip(a).zip(b).zip(c) {
            mix_streams([a, b, c], coefficients, row)?;
        }
        if let Ok(rows) = <&mut [Hidden; ABREAST]>::try_from(&mut *out) {
            normalize_rows(rows, gain)?;
        } else {
            for row in out {
                normalize_rows(std::array::from_mut(row), gain)?;
            }
        }
    }
    Some(result)
}

fn write_rows(
    streams: &mut [Vec<f32>; 3],
    mix: &[f32],
    gain: &[f32],
    updates: &[f32],
) -> Option<()> {
    if streams.iter().any(|s| s.len() != updates.len()) {
        return None;
    }
    let [a, b, c] = streams
        .each_mut()
        .map(|s| s.as_chunks_mut::<STREAM_WIDTH>().0);
    let updates = updates.as_chunks::<STREAM_WIDTH>().0;
    for (((a, b), c), update) in a.iter_mut().zip(b).zip(c).zip(updates) {
        write_row([a, b, c], mix, gain, update)?;
    }
    Some(())
}

/// Advance consecutive tokens through the target one layer at a time.
/// `embeddings` is [rows, 3072] in position order. The result holds the
/// hidden rows named by `readout`, relative to the block.
///
/// Attention receives every row of its layer and the range of rows whose
/// updates are read, and returns exactly those. It must leave the layer's
/// state, and answer each row, as that many one-row calls in position order
/// would. GDP rows advance in order and take their convolution lags from the
/// block before the saved history. A sparse row sees the positions up to its
/// own, although the whole block may already be stored. Feed-forward rows
/// are independent.
///
/// Keep validation of every row even in headless blocks. Readout selects
/// the normalized rows returned to the caller after every update succeeds.
///
/// On an error the layers hold different prefixes. The caller must fence the
/// seat and publish no position of this block.
pub fn target_rows<'a, E>(
    embeddings: &[f32],
    readout: Range<usize>,
    vector: impl Fn(Option<usize>, &'static str) -> Result<&'a [f32], E>,
    mut attention: impl FnMut(usize, bool, &[f32], Range<usize>) -> Result<Vec<f32>, E>,
    mut feed_forward: impl FnMut(usize, &[f32], Option<&[f32]>) -> Result<Vec<f32>, E>,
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
    let mut streams: [Vec<f32>; 3] = std::array::from_fn(|_| embeddings.to_vec());
    for id in 0..LAYERS {
        let (sparse, ff) = nemochonk_branches(id).ok_or_else(&invalid)?;
        let get = |key| vector(Some(id), key);
        let x = read_rows(
            &streams,
            get("hc_attn_read.weight")?,
            get("attn_norm.weight")?,
        )
        .ok_or_else(&invalid)?;
        let wanted = 0..rows;
        let shortcut = if ff == 2 {
            Some(
                read_rows(
                    &streams,
                    get("hc_moe_read.weight")?,
                    get("ffn_pre_exp_norm.weight")?,
                )
                .ok_or_else(&invalid)?,
            )
        } else {
            None
        };
        let updates = attention(id, sparse, &x, wanted.clone())?;
        if updates.len() != wanted.len() * STREAM_WIDTH {
            return Err(invalid());
        }
        write_rows(
            &mut streams,
            get("hc_attn_mix.weight")?,
            get("hc_attn_write.weight")?,
            &updates,
        )
        .ok_or_else(&invalid)?;
        if ff != 0 {
            let y = read_rows(
                &streams,
                get("hc_ffn_read.weight")?,
                get("ffn_norm.weight")?,
            )
            .ok_or_else(&invalid)?;
            let updates = feed_forward(id, &y, shortcut.as_deref())?;
            write_rows(
                &mut streams,
                get("hc_ffn_mix.weight")?,
                get("hc_ffn_write.weight")?,
                &updates,
            )
            .ok_or_else(&invalid)?;
        }
    }
    let hidden = read_rows(
        &streams,
        vector(None, "hc_head_read.weight")?,
        vector(None, "output_norm.weight")?,
    )
    .ok_or_else(&invalid)?;
    Ok(hidden
        .get(readout.start * STREAM_WIDTH..readout.end * STREAM_WIDTH)
        .ok_or_else(invalid)?
        .to_vec())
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
