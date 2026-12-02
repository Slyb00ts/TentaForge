// =============================================================================
// File: q4_0.rs
// Description: The n-gram table's 4-bit row form: GGUF `Q4_0` blocks (an f16 scale and 32 four-bit codes, value f32(d) * (q - 8)) chosen by ADR-0068 §1.4's exact search over nine candidate scales in f64, so the converted rows are a pure function of the BF16 rows.
// Example: let block = quantize_block(&values)?; let row = quantize_bf16_row(&bf16_bytes)?;
// =============================================================================

//! **The quantizer, exactly** (ADR-0068 §1.4). For a block of 32 values `x_i` (BF16, so exact in
//! `f64`): `m` is the `x_i` of largest magnitude, the lowest `i` on ties. A block with `m = 0`
//! has `d = 0` and every code 8. Otherwise for each `k = 0..=8` the candidate scale is
//! `d_k = f16_rne(m / (-8 + k/8))` (the quotient in `f64`, rounded once to binary16), the codes
//! are `q_i = clamp(rne(x_i / d_k) + 8, 0, 15)` in `f64`, and the error is
//! `E_k = sum_i (x_i - d_k (q_i - 8))^2` in `f64`, added in ascending `i`. The block takes the `k`
//! of least `E_k`, the lowest `k` on ties. A NaN or an infinite value, or a candidate scale past
//! binary16's finite range, refuses the conversion by name (row and block).
//!
//! **One case the ADR does not write**: a nonzero `m` so small that a candidate scale rounds to
//! zero in binary16 (`|m| <= 2^-22`, so `|m| / 8 <= 2^-25`). Such a candidate has every code 8 (the value zero, the
//! only one a zero scale can hold) and its error is `sum x_i²`; it is compared like any other.
//! The real table has no such block (the conversion counts them; see the evidence note).
//!
//! **The stored block** is ggml's `Q4_0`: the scale's binary16 bits little-endian, then 16 bytes,
//! byte `j` holding `q_j` in its low nibble and `q_(j+16)` in its high nibble. Its value is
//! `f32(d) * (q - 8)`, exact in `f32`.

use tenta_core_types::encoding_code::Q4_0_BLOCK_BYTES;

/// Values one block covers.
pub const Q4_0_BLOCK: usize = 32;
/// How many candidate scales a block tries (`k = 0..=8`).
const CANDIDATES: u32 = 9;

/// Why a block could not be quantized.
#[derive(Clone, Debug, PartialEq)]
pub enum Q4_0Refusal {
    /// A NaN or an infinity at this element of the block.
    NotFinite { element: usize },
    /// The candidate scale of this `k` is past binary16's largest finite value.
    ScaleOverflow { k: u32 },
}

impl std::fmt::Display for Q4_0Refusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFinite { element } => write!(formatter, "element {element} is not finite"),
            Self::ScaleOverflow { k } => {
                write!(
                    formatter,
                    "candidate scale {k} is past binary16's finite range"
                )
            }
        }
    }
}

/// **`x` rounded once to binary16, ties to even**: its bits, or `None` past the largest finite
/// value (`65504`) or for a NaN. Subnormal results are kept.
#[must_use]
pub fn f16_rne(x: f64) -> Option<u16> {
    if x.is_nan() {
        return None;
    }
    let sign = if x.is_sign_negative() { 0x8000_u16 } else { 0 };
    let magnitude = x.abs();
    if magnitude == 0.0 {
        return Some(sign);
    }
    // the binary16 grid near `magnitude`: the spacing is 2^(e - 10) for normal results and 2^-24
    // below 2^-14
    let exponent = magnitude.log2().floor() as i32;
    // `log2` can be one off at a power of two; settle it exactly
    let exponent = if 2.0_f64.powi(exponent) > magnitude {
        exponent - 1
    } else if 2.0_f64.powi(exponent + 1) <= magnitude {
        exponent + 1
    } else {
        exponent
    };
    let quantum_exponent = exponent.max(-14) - 10;
    let quantum = 2.0_f64.powi(quantum_exponent);
    // exact: `magnitude / quantum` is a power-of-two scaling of a binary64 value
    let steps = (magnitude / quantum).round_ties_even();
    let rounded = steps * quantum;
    if rounded > 65504.0 {
        return None;
    }
    let bits = if rounded < 2.0_f64.powi(-14) {
        // subnormal (or rounded up to the smallest normal, which the same encoding spells)
        steps as u16
    } else {
        let exponent = rounded.log2().floor() as i32;
        let exponent = if 2.0_f64.powi(exponent) > rounded {
            exponent - 1
        } else {
            exponent
        };
        let mantissa = (rounded / 2.0_f64.powi(exponent - 10)) as u16 - 1024;
        (((exponent + 15) as u16) << 10) | mantissa
    };
    Some(sign | bits)
}

/// A binary16 value's bits widened to `f64`, exactly.
#[must_use]
pub fn f16_to_f64(bits: u16) -> f64 {
    f64::from(tenta_quant::fp16_to_f32(bits))
}

/// **Quantizes one block of 32 values** by the exact search. Answers the 18 stored bytes and the
/// `k` chosen (`None` for an all-zero block).
///
/// # Errors
///
/// [`Q4_0Refusal`].
pub fn quantize_block(
    values: &[f32; Q4_0_BLOCK],
) -> Result<([u8; Q4_0_BLOCK_BYTES], Option<u32>), Q4_0Refusal> {
    let mut largest = 0.0_f64;
    for (element, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(Q4_0Refusal::NotFinite { element });
        }
        // strictly larger: the lowest index keeps a tie
        if f64::from(*value).abs() > largest.abs() {
            largest = f64::from(*value);
        }
    }
    let mut stored = [0_u8; Q4_0_BLOCK_BYTES];
    if largest == 0.0 {
        stored[2..].fill(0x88);
        return Ok((stored, None));
    }
    // k = 0 first, then the others where they are strictly better: the lowest k keeps a tie
    let mut best = candidate(values, largest, 0)?;
    for k in 1..CANDIDATES {
        let next = candidate(values, largest, k)?;
        if next.0 < best.0 {
            best = next;
        }
    }
    let (_, k, scale_bits, codes) = best;
    stored[..2].copy_from_slice(&scale_bits.to_le_bytes());
    let (low, high) = codes.split_at(16);
    for ((slot, low), high) in stored[2..].iter_mut().zip(low).zip(high) {
        *slot = low | (high << 4);
    }
    Ok((stored, Some(k)))
}

/// The `k`-th candidate of a block whose largest-magnitude value is `largest`: its error, `k`, the
/// scale's bits and the codes.
fn candidate(
    values: &[f32; Q4_0_BLOCK],
    largest: f64,
    k: u32,
) -> Result<(f64, u32, u16, [u8; Q4_0_BLOCK]), Q4_0Refusal> {
    let divisor = -8.0 + f64::from(k) / 8.0;
    let scale_bits = f16_rne(largest / divisor).ok_or(Q4_0Refusal::ScaleOverflow { k })?;
    let scale = f16_to_f64(scale_bits);
    let mut codes = [8_u8; Q4_0_BLOCK];
    let mut error = 0.0_f64;
    for (code, value) in codes.iter_mut().zip(values) {
        let x = f64::from(*value);
        if scale != 0.0 {
            *code = ((x / scale).round_ties_even() + 8.0).clamp(0.0, 15.0) as u8;
        }
        let residual = x - scale * (f64::from(*code) - 8.0);
        error += residual * residual;
    }
    Ok((error, k, scale_bits, codes))
}

/// **Decodes one stored block**: `f32(d) * (q - 8)`, exact.
#[must_use]
pub fn dequantize_block(stored: &[u8; Q4_0_BLOCK_BYTES]) -> [f32; Q4_0_BLOCK] {
    let [first, second, bytes @ ..] = stored;
    let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([*first, *second]));
    let mut values = [0.0_f32; Q4_0_BLOCK];
    let (low, high) = values.split_at_mut(16);
    for ((low, high), byte) in low.iter_mut().zip(high).zip(bytes) {
        *low = scale * (f32::from(byte & 15) - 8.0);
        *high = scale * (f32::from(byte >> 4) - 8.0);
    }
    values
}

/// What quantizing a run of rows counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q4_0Census {
    /// Blocks whose values were all zero.
    pub zero_blocks: u64,
    /// Blocks where some candidate scale rounded to zero in binary16.
    pub underflowing_blocks: u64,
    /// How often each `k` won.
    pub chosen: [u64; CANDIDATES as usize],
}

impl Q4_0Census {
    /// Adds another run's counts.
    pub fn absorb(&mut self, other: &Self) {
        self.zero_blocks += other.zero_blocks;
        self.underflowing_blocks += other.underflowing_blocks;
        for (mine, theirs) in self.chosen.iter_mut().zip(other.chosen) {
            *mine += theirs;
        }
    }
}

/// **Quantizes rows of BF16 values** (`bf16` holds whole rows of `width` values, little-endian),
/// appending each row's blocks to `out`.
///
/// # Errors
///
/// A row width that is not whole blocks, or a refused block, naming the row and block.
pub fn quantize_bf16_rows(
    bf16: &[u8],
    width: usize,
    first_row: u64,
    out: &mut Vec<u8>,
    census: &mut Q4_0Census,
) -> Result<(), String> {
    if width == 0 || !width.is_multiple_of(Q4_0_BLOCK) || !bf16.len().is_multiple_of(width * 2) {
        return Err(format!(
            "{} bytes are not whole rows of {width} BF16 values",
            bf16.len()
        ));
    }
    let blocks_per_row = width / Q4_0_BLOCK;
    for (index, block) in bf16.as_chunks::<{ Q4_0_BLOCK * 2 }>().0.iter().enumerate() {
        let mut values = [0.0_f32; Q4_0_BLOCK];
        for (value, pair) in values.iter_mut().zip(block.as_chunks::<2>().0) {
            *value = f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16);
        }
        let (stored, chosen) = quantize_block(&values).map_err(|refusal| {
            format!(
                "row {}, block {}: {refusal}",
                first_row + (index / blocks_per_row) as u64,
                index % blocks_per_row
            )
        })?;
        match chosen {
            None => census.zero_blocks += 1,
            Some(k) => {
                if let Some(count) = census.chosen.get_mut(k as usize) {
                    *count += 1;
                }
            }
        }
        let largest = values
            .iter()
            .map(|value| f64::from(*value).abs())
            .fold(0.0_f64, f64::max);
        if largest != 0.0 && largest <= 2.0_f64.powi(-22) {
            census.underflowing_blocks += 1;
        }
        out.extend_from_slice(&stored);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **`f16_rne` is the one correctly rounded binary16 conversion**: every binary16 value is a
    /// fixed point, every midpoint between neighbours rounds to the even one, values a hair either
    /// side round to the nearer, and the edges (subnormals, 65504, the overflow) are exact.
    ///
    /// Mutation caught: rounding a midpoint away from zero, a subnormal quantum of `2^-25`, an
    /// overflow at 65520 admitted as infinity's neighbour.
    #[test]
    fn f16_rne_rounds_once_to_the_nearest_even() {
        for bits in 0..0x7c00_u16 {
            let value = f16_to_f64(bits);
            assert_eq!(f16_rne(value), Some(bits), "fixed point {bits:#06x}");
            assert_eq!(f16_rne(-value), Some(bits | 0x8000));
            if bits + 1 < 0x7c00 {
                let next = f16_to_f64(bits + 1);
                let middle = (value + next) / 2.0;
                let even = if bits % 2 == 0 { bits } else { bits + 1 };
                assert_eq!(f16_rne(middle), Some(even), "midpoint after {bits:#06x}");
                let below = middle - (next - value) / 1024.0;
                let above = middle + (next - value) / 1024.0;
                assert_eq!(f16_rne(below), Some(bits));
                assert_eq!(f16_rne(above), Some(bits + 1));
            }
        }
        assert_eq!(f16_rne(65504.0), Some(0x7bff));
        assert_eq!(f16_rne(65519.99), Some(0x7bff));
        assert_eq!(f16_rne(65520.0), None);
        assert_eq!(f16_rne(f64::NAN), None);
        assert_eq!(f16_rne(2.0_f64.powi(-26)), Some(0)); // ties to the even zero
        assert_eq!(f16_rne(3.0 * 2.0_f64.powi(-26)), Some(1));
        assert_eq!(f16_rne(3.0 * 2.0_f64.powi(-25)), Some(2)); // a tie between 1 and 2
    }

    /// The search written a second time, plainly: the same bytes and `k` for every block.
    fn plain_search(values: &[f32; 32]) -> ([u8; 18], Option<u32>) {
        let x: Vec<f64> = values.iter().map(|v| f64::from(*v)).collect();
        let mut m = 0.0_f64;
        for value in &x {
            if value.abs() > m.abs() {
                m = *value;
            }
        }
        if m == 0.0 {
            let mut stored = [0x88_u8; 18];
            stored[0] = 0;
            stored[1] = 0;
            return (stored, None);
        }
        let mut chosen = (f64::INFINITY, 0_u32, 0_u16, vec![8_i64; 32]);
        for k in 0..9_u32 {
            let bits = f16_rne(m / (-8.0 + f64::from(k) / 8.0)).expect("finite");
            let d = f16_to_f64(bits);
            let q: Vec<i64> = x
                .iter()
                .map(|value| {
                    if d == 0.0 {
                        8
                    } else {
                        ((value / d).round_ties_even() as i64 + 8).clamp(0, 15)
                    }
                })
                .collect();
            let mut error = 0.0;
            for (value, code) in x.iter().zip(&q) {
                let residual = value - d * (*code as f64 - 8.0);
                error += residual * residual;
            }
            if error < chosen.0 {
                chosen = (error, k, bits, q);
            }
        }
        let mut stored = [0_u8; 18];
        stored[..2].copy_from_slice(&chosen.2.to_le_bytes());
        for j in 0..16 {
            stored[2 + j] = (chosen.3[j] as u8) | ((chosen.3[j + 16] as u8) << 4);
        }
        (stored, Some(chosen.1))
    }

    /// **The quantizer is the ADR's search** on blocks that exercise it: ties of the largest
    /// magnitude (the lowest index wins, its sign decides the scale's), the all-zero block, a
    /// block whose scale underflows, and pseudo-random blocks at several magnitudes; and every
    /// stored value decodes to `f32(d) * (q - 8)`. A candidate past 65504 and a NaN are refused.
    #[test]
    fn the_quantizer_is_the_exact_search() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..4000 {
            let magnitude = [1e-3_f32, 0.02, 0.4, 7.0, 3e-7][round % 5];
            let mut values = [0.0_f32; 32];
            for value in &mut values {
                let unit = (next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                // through BF16, as the table stores them
                *value = f32::from_bits((unit * magnitude).to_bits() & 0xffff_0000);
            }
            if round % 7 == 0 {
                values[3] = values[9].abs().max(magnitude);
                values[20] = -values[3];
            }
            let (stored, chosen) = quantize_block(&values).expect("a finite block");
            assert_eq!((stored, chosen), plain_search(&values), "round {round}");
            let decoded = dequantize_block(&stored);
            let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([stored[0], stored[1]]));
            for (j, value) in decoded.iter().enumerate() {
                let code = if j < 16 {
                    stored[2 + j] & 15
                } else {
                    stored[2 + j - 16] >> 4
                };
                assert_eq!(*value, scale * (f32::from(code) - 8.0));
            }
        }
        // ties: +m at index 3 and -m at 20; the lowest index's sign gives a negative scale
        let mut tie = [0.0_f32; 32];
        tie[3] = 0.5;
        tie[20] = -0.5;
        let (stored, _) = quantize_block(&tie).expect("finite");
        assert!(tenta_quant::fp16_to_f32(u16::from_le_bytes([stored[0], stored[1]])) < 0.0);
        assert_eq!(quantize_block(&[0.0; 32]).expect("zero").1, None);
        let tiny = {
            let mut tiny = [0.0_f32; 32];
            tiny[0] = 1e-9;
            tiny
        };
        assert_eq!(quantize_block(&tiny).expect("finite"), plain_search(&tiny));
        let mut huge = [0.0_f32; 32];
        huge[0] = 1e6;
        assert_eq!(
            quantize_block(&huge),
            Err(Q4_0Refusal::ScaleOverflow { k: 0 })
        );
        let mut nan = [0.0_f32; 32];
        nan[5] = f32::NAN;
        assert_eq!(
            quantize_block(&nan),
            Err(Q4_0Refusal::NotFinite { element: 5 })
        );
    }

    /// A row of 160 BF16 values is five blocks, 90 bytes; a refused block names its row.
    #[test]
    fn a_row_of_160_is_ninety_bytes() {
        let row: Vec<u8> = (0..160_u16)
            .flat_map(|index| ((index as f32 - 80.0) * 0.001).to_bits().to_le_bytes()[2..].to_vec())
            .collect();
        let mut out = Vec::new();
        let mut census = Q4_0Census::default();
        quantize_bf16_rows(&row, 160, 7, &mut out, &mut census).expect("a row");
        assert_eq!(out.len(), 90);
        assert_eq!(census.chosen.iter().sum::<u64>(), 5);
        let mut bad = row.clone();
        bad[2 * 33..2 * 33 + 2].copy_from_slice(&0x7fc0_u16.to_le_bytes());
        let refusal =
            quantize_bf16_rows(&bad, 160, 7, &mut Vec::new(), &mut census).expect_err("a NaN");
        assert_eq!(refusal, "row 7, block 1: element 1 is not finite");
    }
}
