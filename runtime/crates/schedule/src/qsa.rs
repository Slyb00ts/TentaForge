// =============================================================================
// File: qsa.rs
// Description: The selection rule of Qwen Sparse Attention (ADR-0068 §9, the qwen4exp family's indexer) every backend
//              computes: which positions a query row attends past the dense length, as a bit mask of pooled blocks, the
//              rotary's frequencies as turns split in two words, and a host reference of the indexer's query, block
//              key and block score that a backend's card tests hold their programs to.
// Example: let words = tenta_schedule::qsa::select_words(&scores, position);
// =============================================================================

//! **The rule** (`tenta_reference::qwen4_exp`, `SparseAttention::select` and `chosen_blocks`): four index heads of 128
//! and one raw key of 128 a token; blocks of four positions; a budget of 512 blocks. For a row at position `p`:
//!
//! - `q_h = rotate(norm_q(iq_h), p)`: the zero-centred norm with the file's stored gain `1 + w`, the rotate-half rotary
//!   of the first 64 elements (pairs `i, i + 32`) at the model's base.
//! - Block `b` (positions `4b .. 4b + 3`) closes at `p = 4b + 3`: its key is `rotate(norm_k(mean of the four raw
//!   keys), 4b)`, stored in half precision.
//! - `nb = (p + 1) / 4` blocks are complete. Block `j`'s score is `Σ_h max(q_h · k_j, 0)`, each dot a fused
//!   multiply-add chain over the 128 elements ascending from `+0`, the key's half widened exactly, the heads added in
//!   ascending order from `+0`. The oracle divides by `sqrt(128)` and vLLM does not: a positive scale moves no rank but
//!   by rounding, and every architecture keeps its own bits, so the score is left unscaled.
//! - The row attends the top `min(512, nb)` blocks by [`ordered`] score (descending, equal scores to the lower block,
//!   NaN below every number) and the open block `nb` where `p` is in it (`(p + 1) % 4 != 0`). With `nb <= 512` that is
//!   every position up to `p`: the dense attention's, so a row at or before [`DENSE_LAST_POSITION`] selects nothing.
//!
//! **The mask**: bit `j % 32` of word `j / 32` is block `j`, for the [`attended_blocks`] of a row; the words past them
//! are zero.

/// The indexer's query heads.
pub const INDEX_HEADS: usize = 4;
/// The width of an index head and of the raw key.
pub const INDEX_WIDTH: usize = 128;
/// Pairs of an index head the rotary turns (the first 64 elements, `i` with `i + 32`).
pub const INDEX_ROTARY_HALF: usize = 32;
/// Positions one block key pools.
pub const BLOCK_POSITIONS: usize = 4;
/// Complete blocks a row selects at most (a budget of 2,048 positions).
pub const BUDGET_BLOCKS: usize = 512;
/// The last position whose row sees no more complete blocks than the budget: every row up to it attends densely.
pub const DENSE_LAST_POSITION: usize = (BUDGET_BLOCKS + 1) * BLOCK_POSITIONS - 2;

const _: () = assert!(DENSE_LAST_POSITION == 2_050);

/// Complete blocks visible to the row at `position`.
#[must_use]
pub const fn visible_blocks(position: usize) -> usize {
    (position + 1) / BLOCK_POSITIONS
}

/// Blocks a row at `position` may attend: the complete ones and the open one it stands in.
#[must_use]
pub const fn attended_blocks(position: usize) -> usize {
    position / BLOCK_POSITIONS + 1
}

/// Whether the row at `position` selects among its blocks (sees more complete blocks than the budget).
#[must_use]
pub const fn selects(position: usize) -> bool {
    visible_blocks(position) > BUDGET_BLOCKS
}

/// Mask words a row of at most `blocks` blocks takes.
#[must_use]
pub const fn mask_words(blocks: usize) -> usize {
    blocks.div_ceil(32)
}

/// **The selection order of a score**, a larger key first: `bits | 2^31` for a clear sign bit, `!bits` for a set one,
/// and zero for every NaN (below `-inf`).
#[must_use]
pub const fn ordered(score: f32) -> u32 {
    if score.is_nan() {
        return 0;
    }
    let bits = score.to_bits();
    if bits & 0x8000_0000 == 0 {
        bits | 0x8000_0000
    } else {
        !bits
    }
}

/// **The mask of the row at `position`** over `scores`, its complete blocks' scores (`visible_blocks(position)` of
/// them), in [`mask_words`]`(attended_blocks(position))` words.
#[must_use]
pub fn select_words(scores: &[f32], position: usize) -> Vec<u32> {
    let complete = visible_blocks(position).min(scores.len());
    let attended = attended_blocks(position);
    let mut words = vec![0_u32; mask_words(attended)];
    let mut set = |block: usize| {
        if let Some(word) = words.get_mut(block / 32) {
            *word |= 1 << (block % 32);
        }
    };
    let mut ranked: Vec<(u32, usize)> = scores
        .iter()
        .take(complete)
        .enumerate()
        .map(|(block, score)| (ordered(*score), block))
        .collect();
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    for (_, block) in ranked.iter().take(BUDGET_BLOCKS) {
        set(*block);
    }
    for block in complete..attended {
        set(block);
    }
    words
}

/// **The rotary's frequency of pair `i` in turns**, `theta^(-2i / 64) / 2π` computed in `f64` and split into a high
/// and a low `f32` (`hi + lo` within an ulp of the low word): a program forms `position · hi` and its rounding error
/// by fused multiply-adds, adds `position · lo`, and keeps the fraction of a turn.
#[must_use]
pub fn turn_table(theta: f32) -> [(f32, f32); INDEX_ROTARY_HALF] {
    let mut table = [(0.0, 0.0); INDEX_ROTARY_HALF];
    for (index, pair) in table.iter_mut().enumerate() {
        let frequency = f64::from(theta).powf(-2.0 * index as f64 / (2 * INDEX_ROTARY_HALF) as f64)
            / std::f64::consts::TAU;
        let high = frequency as f32;
        *pair = (high, (frequency - f64::from(high)) as f32);
    }
    table
}

/// **The host reference of a zero-centred norm** over one head: `x · (1 / sqrt(Σx² / n + eps)) · gain`, the squares
/// summed in order from `+0`, `gain` the stored `1 + w`.
#[must_use]
pub fn norm(values: &[f32], gain: &[f32], epsilon: f32) -> Vec<f32> {
    let squares = values
        .iter()
        .fold(0.0_f32, |sum, value| sum + value * value);
    let inverse = 1.0 / (squares / values.len() as f32 + epsilon).sqrt();
    values
        .iter()
        .zip(gain)
        .map(|(value, gain)| value * inverse * gain)
        .collect()
}

/// **The host reference of the indexer's rotary**: pairs `i < 32` with `i + 32` turned by `position · theta^(-2i/64)`
/// in `f64`, its sine and cosine rounded to `f32` once.
pub fn rotate(head: &mut [f32], position: usize, theta: f32) {
    for index in 0..INDEX_ROTARY_HALF {
        let frequency = f64::from(theta).powf(-2.0 * index as f64 / (2 * INDEX_ROTARY_HALF) as f64);
        let (sin, cos) = (position as f64 * frequency).sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        if let (Some(&low), Some(&high)) = (head.get(index), head.get(index + INDEX_ROTARY_HALF)) {
            if let Some(slot) = head.get_mut(index) {
                *slot = low * cos - high * sin;
            }
            if let Some(slot) = head.get_mut(index + INDEX_ROTARY_HALF) {
                *slot = high * cos + low * sin;
            }
        }
    }
}

/// **The host reference of one block key**: the four raw keys (`INDEX_WIDTH` each, position order) summed from `+0`,
/// times a quarter, normed with `gain` and turned to the block's first position.
#[must_use]
pub fn block_key(
    raw: [&[f32]; BLOCK_POSITIONS],
    gain: &[f32],
    epsilon: f32,
    block: usize,
    theta: f32,
) -> Vec<f32> {
    let pooled: Vec<f32> = (0..INDEX_WIDTH)
        .map(|element| {
            raw.iter().fold(0.0_f32, |sum, key| {
                sum + key.get(element).copied().unwrap_or(0.0)
            }) * 0.25
        })
        .collect();
    let mut key = norm(&pooled, gain, epsilon);
    rotate(&mut key, block * BLOCK_POSITIONS, theta);
    key
}

/// **The score of one block** for a row's turned queries (`INDEX_HEADS · INDEX_WIDTH`) against its key: each head's
/// fused multiply-add chain ascending from `+0`, then `max(d, 0)` added over the heads in ascending order from `+0`.
/// The bits every backend's score program answers.
#[must_use]
pub fn score(queries: &[f32], key: &[f32]) -> f32 {
    queries
        .chunks(INDEX_WIDTH)
        .map(|head| {
            head.iter()
                .zip(key)
                .fold(0.0_f32, |sum, (query, key)| query.mul_add(*key, sum))
        })
        .fold(0.0_f32, |sum, dot| sum + dot.max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A row up to the dense length attends every position, past it the top 512 and its open block.**
    #[test]
    fn the_mask_is_dense_to_its_length_and_the_budget_past_it() {
        let scores: Vec<f32> = (0..600).map(|block| (block % 7) as f32).collect();
        let dense = select_words(&scores, DENSE_LAST_POSITION);
        assert_eq!(dense.len(), mask_words(513));
        let set: u32 = dense.iter().map(|word| word.count_ones()).sum();
        assert_eq!(set, 513);
        assert!(!selects(DENSE_LAST_POSITION) && selects(DENSE_LAST_POSITION + 1));
        // 599 complete blocks at position 2,399 (`(p + 1) % 4 == 0`): no open block
        let sparse = select_words(&scores, 2_399);
        let set: u32 = sparse.iter().map(|word| word.count_ones()).sum();
        assert_eq!(set, 512);
        // the six-score blocks first, then fives, the lower blocks winning the last ties
        let bit = |words: &[u32], block: usize| words[block / 32] >> (block % 32) & 1 == 1;
        assert!(bit(&sparse, 6) && bit(&sparse, 5) && !bit(&sparse, 0));
        // one position on the open block joins
        let open = select_words(&scores, 2_400);
        assert!(bit(&open, 600));
        assert_eq!(open.iter().map(|word| word.count_ones()).sum::<u32>(), 513);
    }

    /// **NaN ranks below every number, `-0` and `+0` apart, and a tie goes to the lower block.**
    #[test]
    fn the_order_keeps_nan_last_and_ties_low() {
        assert!(ordered(f32::NAN) < ordered(f32::NEG_INFINITY));
        assert!(ordered(-0.0) < ordered(0.0));
        assert!(ordered(1.0) > ordered(0.5) && ordered(-1.0) < ordered(-0.5));
        let mut scores = vec![1.0_f32; 1_000];
        scores[999] = f32::NAN;
        let words = select_words(&scores, 3_999);
        assert_eq!(words[0], u32::MAX);
        assert_eq!(words[15], u32::MAX);
        assert_eq!(words[16], 0);
    }

    /// **The split turn is within an ulp of the `f64` frequency.**
    #[test]
    fn the_turn_table_splits_the_frequency() {
        let table = turn_table(1.0e7);
        assert!((f64::from(table[0].0) - 1.0 / std::f64::consts::TAU).abs() < 1e-8);
        for (index, (high, low)) in table.iter().enumerate() {
            let exact = 1.0e7_f64.powf(-2.0 * index as f64 / 64.0) / std::f64::consts::TAU;
            assert!((f64::from(*high) + f64::from(*low) - exact).abs() <= exact * 1e-14);
        }
    }
}
