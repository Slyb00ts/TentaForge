// =============================================================================
// File: nano/sparse.rs
// Description: NemoChonk Nano's sparse attention on the host in binary64, over the E4M3 codes a seat stores, and the
//              index that picks the positions it reads past 2048.
// Example: codes.attend::<PAIRS, 2>(&past, &query, &codes.positions(&past, seen, None, &Alone)?, &mut row)?;
// =============================================================================

//! The definition: every sum runs over its channels or positions one after another in binary64, a head's score is its
//! dot product over 16, its shares a softmax, and a value channel gains `value * share / sum` a position. Two facts let
//! the code below reach those bits with less work. No head reads another's numbers, so a lone row's heads are worked
//! apart, a pair a host thread, with the same bits.
//!
//! 1. A query is a binary32 value and a stored key has at most four significant bits, so their product is exact and a
//!    fused step rounds once, as the definition's two operations do.
//! 2. A stored value is `±m * 2^e`, with `m` one of eight significands from 1 to 1.875 and `e` from -9 to 8, or a signed
//!    zero. Rounding commutes with a sign and with a power of two inside the normal range, so `value * share / sum` is
//!    `(m * share / sum) * ±2^e` to the bit, and the last product is exact. A share is at most one and a sum of at most
//!    2048 shares lies from 1 to 2048, so from a share of 2^-1000 on every quotient is normal. A share of zero gives
//!    signed zeros on both roads. A row with a share between them takes the definition's own quotients.

use std::arch::aarch64::{float64x2_t, vdupq_n_f64, vfmaq_f64, vld1q_f64, vst1q_f64};

use tenta_schedule::nemochonk::{Crew, hand_out};

use crate::device::MetalBuffer;
use crate::nano_price::{INDEX, INDEX_SIDES, LIMIT, RECORD, SIDE_WIDTH, SIDES, index_at, plane_at};

use super::plan::NormPair;

/// Significands an E4M3 value may have.
const SIGNIFICANDS: usize = 8;
/// Positions whose quotients are held at once: 16 KiB of them.
const HELD_POSITIONS: usize = 16;
/// 2^-1000, the least share above zero whose quotients are reused.
const LEAST: f64 = f64::from_bits((1023 - 1000) << 52);

/// One number of each of `2 * H` heads, in pairs.
type Wide<const H: usize> = [[f64; 2]; H];
/// The query heads of a sparse block, and those of its index, in pairs.
pub(super) const PAIRS: usize = SIDES / 2;
const ASKED: usize = INDEX_SIDES / 2;
/// Extents whose index scores are held at once: at most half a megabyte of them.
const WAVE_EXTENTS: usize = 32;

/// What the sum of nothing is, which every sum of the definition starts from.
fn nothing() -> f64 {
    std::iter::empty::<f64>().sum()
}

/// **What each stored code is**: its value, and its value as the step of its significand and a signed power of two.
pub(super) struct Codes {
    values: [f64; 256],
    parts: [(usize, f64); 256],
}

/// A seat's stored positions of one sparse block, as every host thread reads them.
pub(super) struct Past<'a> {
    extents: Vec<&'a [u8]>,
    block: usize,
}

impl<'a> Past<'a> {
    pub(super) fn new(extents: &'a [MetalBuffer], block: usize) -> Self {
        Self {
            extents: extents.iter().map(MetalBuffer::as_bytes).collect(),
            block,
        }
    }

    /// The key codes of `position`, then its value codes.
    fn sides(&self, position: usize) -> (&'a [u8; SIDE_WIDTH], &'a [u8; SIDE_WIDTH]) {
        let from = plane_at(self.block) + position % LIMIT * RECORD;
        let record = &self.extents[position / LIMIT][from..from + RECORD];
        let sides = record.as_chunks::<SIDE_WIDTH>().0;
        (&sides[0], &sides[1])
    }

    fn index(&self, position: usize) -> &'a [u8; INDEX] {
        let from = index_at(self.block) + position % LIMIT * INDEX;
        let row = &self.extents[position / LIMIT][from..from + INDEX];
        &row.as_chunks::<INDEX>().0[0]
    }
}

/// A layer norm over one row in binary64, narrowed once.
pub(super) fn normed(row: &[f32], [gain, bias]: &NormPair) -> Vec<f32> {
    let row = row.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
    let width = row.len() as f64;
    let mean = row.iter().sum::<f64>() / width;
    let spread = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / width;
    row.iter()
        .zip(gain)
        .zip(bias)
        .map(|((v, gain), bias)| ((v - mean) / (spread + 1e-6).sqrt() * gain + bias) as f32)
        .collect()
}

/// One position as the cache holds it: 256 key codes, 256 value codes and the 128 codes of its normalized index.
fn encode([key, value, raw]: [&[f32]; 3], norm: &NormPair) -> Option<[u8; RECORD + INDEX]> {
    let mut row = [0f32; RECORD + INDEX];
    row[..SIDE_WIDTH].copy_from_slice(key);
    row[SIDE_WIDTH..RECORD].copy_from_slice(value);
    row[RECORD..].copy_from_slice(&normed(raw, norm));
    tenta_numerics::nano_cache::target_row(&row)
}

/// **Stores the rows of a prompt pass** behind `base` positions of `block`: `sides` are its keys, values and unrounded
/// index rows. `None`, with nothing stored, where one is not finite.
pub(super) fn store(
    extents: &mut [MetalBuffer],
    block: usize,
    base: usize,
    [keys, values, raw]: [&[f32]; 3],
    norm: &NormPair,
    crew: &impl Crew,
) -> Option<()> {
    let mut rows = vec![[0u8; RECORD + INDEX]; keys.len() / SIDE_WIDTH];
    hand_out(crew, rows.iter_mut(), |at, row| {
        let sides = [
            &keys[at * SIDE_WIDTH..][..SIDE_WIDTH],
            &values[at * SIDE_WIDTH..][..SIDE_WIDTH],
            &raw[at * INDEX..][..INDEX],
        ];
        *row = encode(sides, norm)?;
        Some(())
    })?;
    for (at, row) in rows.iter().enumerate() {
        let position = base + at;
        let extent = extents.get_mut(position / LIMIT)?.as_bytes_mut();
        let (sides, index) = row.split_at(RECORD);
        extent[plane_at(block) + position % LIMIT * RECORD..][..RECORD].copy_from_slice(sides);
        extent[index_at(block) + position % LIMIT * INDEX..][..INDEX].copy_from_slice(index);
    }
    Some(())
}

/// `row`'s channels, each with its number of every head.
fn across<const H: usize, const C: usize>(row: &[f32]) -> [Wide<H>; C] {
    let mut across = [[[0f64; 2]; H]; C];
    for (at, &v) in row.iter().enumerate() {
        let (head, channel) = (at / C, at % C);
        across[channel][head / 2][head % 2] = f64::from(v);
    }
    across
}

impl Codes {
    pub(super) fn new() -> Self {
        let value = |code: usize| tenta_numerics::nvfp4::e4m3_value(code as u8);
        Self {
            values: std::array::from_fn(|code| f64::from(value(code))),
            parts: std::array::from_fn(|code| {
                // three bits of a significand below a leading one: the rest is a sign and a power of two
                let value = value(code);
                if !value.is_finite() {
                    return (0, f64::NAN);
                }
                let bits = value.to_bits();
                let power = f32::from_bits(bits & 0xff80_0000);
                (((bits >> 20) & 7) as usize, f64::from(power))
            }),
        }
    }

    /// The dot products of every head with `P` stored rows, each sum in channel order.
    #[allow(unsafe_code)]
    fn dots<const H: usize, const C: usize, const P: usize>(
        &self,
        across: &[Wide<H>; C],
        stored: [&[u8; C]; P],
    ) -> [Wide<H>; P] {
        // SAFETY: NEON is part of every aarch64 target, and each load and store touches the two doubles of the array
        // it is given.
        unsafe {
            let mut sums = [[vdupq_n_f64(nothing()); H]; P];
            for (channel, heads) in across.iter().enumerate() {
                let heads = heads.map(|pair| vld1q_f64(pair.as_ptr()));
                for (sums, codes) in sums.iter_mut().zip(stored) {
                    let key = vdupq_n_f64(self.values[usize::from(codes[channel])]);
                    for (sum, pair) in sums.iter_mut().zip(heads) {
                        *sum = vfmaq_f64(*sum, pair, key);
                    }
                }
            }
            sums.map(|sums| sums.map(pair_of))
        }
    }

    /// The dot products of every head with each row of `stored`, `P` rows beside one another.
    fn dots_of<const H: usize, const C: usize, const P: usize>(
        &self,
        across: &[Wide<H>; C],
        stored: &[&[u8; C]],
    ) -> Vec<Wide<H>> {
        let mut answers = Vec::with_capacity(stored.len());
        let (groups, rest) = stored.as_chunks::<P>();
        for &group in groups {
            answers.extend(self.dots(across, group));
        }
        for &row in rest {
            answers.extend(self.dots(across, [row]));
        }
        answers
    }

    /// **The positions a row reads** of the `seen` it may see, itself among them, in order: all of them up to
    /// [`LIMIT`], beyond it the index's best, the earlier position first among equals. `asked` is the row's index query
    /// and the weights of its heads. `None` where they are missing, or not finite.
    pub(super) fn positions(
        &self,
        past: &Past<'_>,
        seen: usize,
        asked: Option<(&[f32], &[f32])>,
        crew: &impl Crew,
    ) -> Option<Vec<usize>> {
        if seen <= LIMIT {
            return Some((0..seen).collect());
        }
        let (query, weights) = asked?;
        if !query.iter().chain(weights).all(|v| v.is_finite()) {
            return None;
        }
        let query = across::<ASKED, INDEX>(query);
        let score = |dots: &Wide<ASKED>| {
            let heads = dots.as_flattened().iter().zip(weights);
            heads.fold(0., |score, (dot, &weight)| {
                if !dot.is_finite() {
                    return f64::NAN;
                }
                score + dot.max(0.) * (f64::from(weight) / 512f64.sqrt())
            })
        };
        // an extent a task, and a wave of them live at once, even at the largest window
        let waves = (0..seen).step_by(WAVE_EXTENTS * LIMIT).flat_map(|start| {
            let mut scores = vec![f64::NAN; (seen - start).min(WAVE_EXTENTS * LIMIT)];
            // no task refuses: a score that is no number is one the choice below refuses
            let _ = hand_out(crew, scores.chunks_mut(LIMIT), |at, scores| {
                let from = start + at * LIMIT;
                let rows = (from..from + scores.len()).map(|at| past.index(at));
                let dots = self.dots_of::<ASKED, INDEX, 8>(&query, &rows.collect::<Vec<_>>());
                for (own, dots) in scores.iter_mut().zip(&dots) {
                    *own = score(dots);
                }
                Some(())
            });
            scores
        });
        best(waves)
    }

    /// **`2 * H` neighbouring heads of one row** over `positions` of its past, a head's 256 channels behind one another
    /// in `query` and in `out`. `N` stored rows, then `N` channels, are worked beside one another, so that `H * N` sums
    /// fill the registers; neither number changes a bit. `None` for a query or an answer that is not finite.
    pub(super) fn attend<const H: usize, const N: usize>(
        &self,
        past: &Past<'_>,
        query: &[f32],
        positions: &[usize],
        out: &mut [f32],
    ) -> Option<()> {
        const { assert!(SIDE_WIDTH.is_multiple_of(N)) };
        debug_assert!(query.len() == 2 * H * SIDE_WIDTH && out.len() == query.len());
        if !query.iter().all(|v| v.is_finite()) {
            return None;
        }
        let keys = positions.iter().map(|&at| past.sides(at).0);
        let keys = keys.collect::<Vec<_>>();
        let mut shares = self.dots_of::<H, SIDE_WIDTH, N>(&across(query), &keys);
        for row in &mut shares {
            if !row.as_flattened().iter().all(|dot| dot.is_finite()) {
                return None;
            }
            *row = row.map(|pair| pair.map(|dot| dot / 16.));
        }
        let (sums, reused) = share_out(&mut shares);
        let mut answer = [[[nothing(); 2]; H]; SIDE_WIDTH];
        if reused {
            let mut tables = [[[[0f64; 2]; H]; SIGNIFICANDS]; HELD_POSITIONS];
            for (positions, shares) in positions
                .chunks(HELD_POSITIONS)
                .zip(shares.chunks(HELD_POSITIONS))
            {
                for (table, shares) in tables.iter_mut().zip(shares) {
                    divide(table, shares, &sums);
                }
                let values: [&[u8; SIDE_WIDTH]; HELD_POSITIONS] =
                    std::array::from_fn(|at| past.sides(positions[at.min(positions.len() - 1)]).1);
                let (values, tables) = (&values[..positions.len()], &tables[..positions.len()]);
                for (at, answer) in answer.as_chunks_mut::<N>().0.iter_mut().enumerate() {
                    self.gather(answer, tables, values, N * at);
                }
            }
        } else {
            for (&at, shares) in positions.iter().zip(&shares) {
                let values = past.sides(at).1;
                for (answer, &code) in answer.iter_mut().zip(values) {
                    let value = self.values[usize::from(code)];
                    let heads = answer.as_flattened_mut().iter_mut();
                    let shares = shares.as_flattened().iter().zip(sums.as_flattened());
                    for (sum, (share, mass)) in heads.zip(shares) {
                        *sum += value * share / mass;
                    }
                }
            }
        }
        for (channel, heads) in answer.iter().enumerate() {
            for (head, &v) in heads.as_flattened().iter().enumerate() {
                if !v.is_finite() {
                    return None;
                }
                out[head * SIDE_WIDTH + channel] = v as f32;
            }
        }
        Some(())
    }

    /// Adds a block of positions to the answers of `N` neighbouring channels from `first` on, in position order. Their
    /// sums stay in registers meanwhile.
    #[allow(unsafe_code)]
    fn gather<const H: usize, const N: usize>(
        &self,
        answer: &mut [Wide<H>; N],
        tables: &[[Wide<H>; SIGNIFICANDS]],
        values: &[&[u8; SIDE_WIDTH]],
        first: usize,
    ) {
        // SAFETY: as in `dots`.
        unsafe {
            let mut sums = answer.map(|row| row.map(|pair| vld1q_f64(pair.as_ptr())));
            for (table, codes) in tables.iter().zip(values) {
                for (sums, &code) in sums.iter_mut().zip(&codes[first..first + N]) {
                    let (step, power) = self.parts[usize::from(code)];
                    let power = vdupq_n_f64(power);
                    for (sum, pair) in sums.iter_mut().zip(&table[step]) {
                        *sum = vfmaq_f64(*sum, vld1q_f64(pair.as_ptr()), power);
                    }
                }
            }
            *answer = sums.map(|sums| sums.map(pair_of));
        }
    }
}

#[inline(always)]
#[allow(unsafe_code)]
fn pair_of(sum: float64x2_t) -> [f64; 2] {
    let mut pair = [0.; 2];
    // SAFETY: as in `Codes::dots`.
    unsafe { vst1q_f64(pair.as_mut_ptr(), sum) };
    pair
}

/// The best [`LIMIT`] scores' positions, in order.
fn best(scores: impl Iterator<Item = f64>) -> Option<Vec<usize>> {
    // At most LIMIT survivors and one further extent. Earlier positions win
    // ties, so a discarded position cannot re-enter on a later merge.
    let mut rows = Vec::with_capacity(2 * LIMIT);
    // LIMIT earlier positions score at least the answer, so a later one enters above it alone
    let trim = |rows: &mut Vec<(usize, f64)>| {
        if rows.len() < LIMIT {
            return f64::NEG_INFINITY;
        }
        let (_, last, _) = rows.select_nth_unstable_by(LIMIT - 1, |(i, a), (j, b)| {
            b.partial_cmp(a).expect("finite scores").then(i.cmp(j))
        });
        let least = last.1;
        rows.truncate(LIMIT);
        least
    };
    let mut least = f64::NEG_INFINITY;
    for (position, score) in scores.enumerate() {
        if !score.is_finite() {
            return None;
        }
        if score > least {
            rows.push((position, score));
        }
        if rows.len() == 2 * LIMIT {
            least = trim(&mut rows);
        }
    }
    trim(&mut rows);
    let mut positions = rows.into_iter().map(|row| row.0).collect::<Vec<_>>();
    positions.sort_unstable();
    Some(positions)
}

/// The softmax of every head over the positions, in place, and the sums it is not yet divided by; and whether fact 2
/// covers every share.
fn share_out<const H: usize>(scores: &mut [Wide<H>]) -> (Wide<H>, bool) {
    let mut most = [[f64::NEG_INFINITY; 2]; H];
    for row in scores.iter() {
        for (most, &score) in most.as_flattened_mut().iter_mut().zip(row.as_flattened()) {
            *most = most.max(score);
        }
    }
    let mut sums = [[nothing(); 2]; H];
    let mut covered = true;
    for row in scores {
        let heads = row.as_flattened_mut().iter_mut().zip(most.as_flattened());
        for ((score, most), sum) in heads.zip(sums.as_flattened_mut()) {
            let share = (*score - most).exp();
            *score = share;
            *sum += share;
            covered &= share == 0. || share >= LEAST;
        }
    }
    (sums, covered)
}

/// `significand * share / sum` of one position for every significand and head.
fn divide<const H: usize>(table: &mut [Wide<H>; SIGNIFICANDS], shares: &Wide<H>, sums: &Wide<H>) {
    for (step, row) in table.iter_mut().enumerate() {
        let significand = 1. + step as f64 / 8.;
        let heads = shares.as_flattened().iter().zip(sums.as_flattened());
        for (quotient, (share, sum)) in row.as_flattened_mut().iter_mut().zip(heads) {
            *quotient = significand * share / sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_numerics::nvfp4::e4m3_value;
    use tenta_schedule::nemochonk::Alone;

    #[test]
    fn a_codes_parts_are_its_value() {
        let codes = Codes::new();
        for code in 0..=255u8 {
            if e4m3_value(code).is_nan() {
                assert!(codes.values[usize::from(code)].is_nan());
                assert!(codes.parts[usize::from(code)].1.is_nan());
                continue;
            }
            let value = codes.values[usize::from(code)];
            assert_eq!(value.to_bits(), f64::from(e4m3_value(code)).to_bits());
            let (step, power) = codes.parts[usize::from(code)];
            let whole = (1. + step as f64 / 8.) * power;
            assert_eq!(whole.to_bits(), value.to_bits(), "code {code:#x}");
        }
    }

    #[test]
    fn a_reused_quotient_is_the_divisions_bits() {
        let codes = Codes::new();
        for turn in 0..64 {
            let share = |at: usize| (1. - at as f64 / 40.) * 2f64.powi(-15 * turn);
            let shares: Wide<PAIRS> = std::array::from_fn(|at| [share(at), share(at + 8)]);
            let sums: Wide<PAIRS> =
                std::array::from_fn(|at| [1. + (at * at) as f64 * 31.7, 2047. / (at + 1) as f64]);
            let mut table = [[[0.; 2]; PAIRS]; SIGNIFICANDS];
            divide(&mut table, &shares, &sums);
            for (value, (step, power)) in codes.values.iter().zip(codes.parts) {
                let heads = shares.as_flattened().iter().zip(sums.as_flattened());
                for (quotient, (share, sum)) in table[step].as_flattened().iter().zip(heads) {
                    let defined = value * share / sum;
                    assert_eq!((quotient * power).to_bits(), defined.to_bits());
                }
            }
        }
    }

    #[test]
    fn the_best_positions_come_in_order_and_an_equal_score_keeps_the_earlier() {
        assert_eq!(best([3., 1., 2.].into_iter()).unwrap(), [0, 1, 2]);
        // every score equal but two late ones: they enter, and the last two of the equals leave
        let score = |at: usize| if at >= LIMIT + 8 { 1. } else { 0. };
        let own = best((0..LIMIT + 10).map(score)).unwrap();
        let mut wanted = (0..LIMIT - 2).collect::<Vec<_>>();
        wanted.extend([LIMIT + 8, LIMIT + 9]);
        assert_eq!(own, wanted);
    }

    #[test]
    fn sparse_selection_handles_late_winners_and_invalid_cache_words() {
        let n = 7 * LIMIT + 13;
        let score = |i: usize| ((i * 197) % 97) as f64;
        let mut wanted: Vec<_> = (0..n).collect();
        wanted.sort_by(|&a, &b| score(b).total_cmp(&score(a)));
        wanted.truncate(LIMIT);
        wanted.sort_unstable();
        assert_eq!(best((0..n).map(score)).unwrap(), wanted);
        assert!(best((0..n).map(score).chain([f64::NAN])).is_none());
        let codes = Codes::new();
        for bad in [127, 255] {
            let mut extent = vec![0u8; crate::nano_price::EXTENT_BYTES];
            for index in [plane_at(0), plane_at(0) + SIDE_WIDTH, index_at(0)] {
                extent[index] = bad;
                let past = Past {
                    extents: vec![&extent, &extent],
                    block: 0,
                };
                if index == index_at(0) {
                    let asked = (&[1.; INDEX_SIDES * INDEX][..], &[1.; INDEX_SIDES][..]);
                    assert!(
                        codes
                            .positions(&past, LIMIT + 1, Some(asked), &Alone)
                            .is_none()
                    );
                } else {
                    let (query, mut out) = ([1.; SIDES * SIDE_WIDTH], [0.; SIDES * SIDE_WIDTH]);
                    let own = codes.attend::<PAIRS, 2>(&past, &query, &[0], &mut out);
                    assert!(own.is_none());
                }
                extent[index] = 0;
            }
        }
    }

    /// The definition as it is written: one sum after another, no number reused.
    fn defined(past: &Past<'_>, query: &[f32], positions: &[usize]) -> Vec<f32> {
        let value = |code: u8| f64::from(e4m3_value(code));
        let mut out = Vec::new();
        for query in query.as_chunks::<SIDE_WIDTH>().0 {
            let scores = positions.iter().map(|&at| {
                let channels = query.iter().zip(past.sides(at).0);
                channels
                    .map(|(&q, &k)| f64::from(q) * value(k))
                    .sum::<f64>()
                    / 16.
            });
            let scores = scores.collect::<Vec<_>>();
            let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let shares = scores.iter().map(|s| (s - most).exp()).collect::<Vec<_>>();
            let mass = shares.iter().sum::<f64>();
            out.extend((0..SIDE_WIDTH).map(|channel| {
                let parts = positions.iter().zip(&shares);
                let parts = parts.map(|(&at, s)| value(past.sides(at).1[channel]) * s / mass);
                parts.sum::<f64>() as f32
            }));
        }
        out
    }

    #[test]
    fn a_rows_heads_worked_apart_have_the_definitions_bits() {
        let mut state = 0x9e37_79b9_u32;
        let mut draw = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 16
        };
        let mut extents = vec![vec![0u8; crate::nano_price::EXTENT_BYTES]; 2];
        // every finite code of both signs: 0x7f and 0xff name no number
        for byte in extents.iter_mut().flatten() {
            *byte = (draw() % 0x7f) as u8 | (draw() as u8 & 0x80);
        }
        let past = Past {
            extents: extents.iter().map(Vec::as_slice).collect(),
            block: 3,
        };
        let codes = Codes::new();
        // queries that spread a softmax a little, and so far that shares fall below 2^-1000 and to zero
        for scale in [2e-4f32, 6e-2] {
            let query = (0..SIDES * SIDE_WIDTH)
                .map(|_| (draw() % 2001) as f32 * scale - 1000. * scale)
                .collect::<Vec<_>>();
            // no whole group of 16, a lone position, and positions of both extents with gaps
            for positions in [
                vec![0],
                (0..39).collect(),
                (5..2 * LIMIT).step_by(37).collect::<Vec<_>>(),
            ] {
                let wanted = defined(&past, &query, &positions);
                let wanted = wanted.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                let mut whole = vec![0f32; SIDES * SIDE_WIDTH];
                codes
                    .attend::<PAIRS, 2>(&past, &query, &positions, &mut whole)
                    .expect("finite rows");
                let mut apart = vec![0f32; SIDES * SIDE_WIDTH];
                let pairs = apart.as_chunks_mut::<{ 2 * SIDE_WIDTH }>().0.iter_mut();
                for (out, query) in pairs.zip(query.as_chunks::<{ 2 * SIDE_WIDTH }>().0) {
                    codes
                        .attend::<1, 16>(&past, query, &positions, out)
                        .expect("finite rows");
                }
                for own in [whole, apart] {
                    let own = own.into_iter().map(f32::to_bits);
                    assert!(own.eq(wanted.iter().copied()), "{} rows", positions.len());
                }
            }
        }
    }

    #[test]
    fn a_dot_adds_in_channel_order_for_every_head() {
        let codes = Codes::new();
        let row = (0..SIDES * SIDE_WIDTH)
            .map(|at| ((at * 7919 % 1009) as f32 - 500.) / 37.)
            .collect::<Vec<_>>();
        let stored: [u8; SIDE_WIDTH] = std::array::from_fn(|at| (at * 5 % 0x7f) as u8);
        let [own] = codes.dots(&across::<PAIRS, SIDE_WIDTH>(&row), [&stored]);
        for (head, own) in own.as_flattened().iter().enumerate() {
            let channels = row[head * SIDE_WIDTH..][..SIDE_WIDTH].iter().zip(&stored);
            let defined = channels
                .map(|(&q, &code)| f64::from(q) * f64::from(e4m3_value(code)))
                .sum::<f64>();
            assert_eq!(own.to_bits(), defined.to_bits(), "head {head}");
        }
    }
}
