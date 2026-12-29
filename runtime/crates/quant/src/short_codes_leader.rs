// =============================================================================
// File: short_codes_leader.rs
// Description: Reference for a greedy record that tests its apparent leader first.
// Example: let (record, visited) = leader::pick(&matrix, &readout, &[])?;
// =============================================================================

//! ADR-0050, 29 December 2026. A four-bit score is an estimate, never
//! the result. A single exact score supplies a lower bound for all the
//! other rows. A backend can visit more rows as its error bounds round up.

use super::{BLOCK, SHORT_COLUMNS, blocks, reach, up};

/// Per-dot relative allowance, and absolute allowance for both dots.
pub const RELATIVE: f32 = f32::from_bits((127 - 15) << 23);
pub const ABSOLUTE: f32 = f32::from_bits((127 - 100) << 23);
/// Beyond this norm a finite score is not assumed.
pub const LIMIT: f32 = f32::from_bits((127 + 90) << 23);

/// The centre of the sixteen consecutive signed codes with this high nibble.
#[must_use]
pub fn centre(code: i8) -> f32 {
    16. * f32::from(code >> 4) + 7.5
}

/// Bound the residual and the rounding of both products. As in
/// [super::row_bound], allow for rounding in this reference as well.
#[must_use]
pub fn bound(row: &[u8]) -> f32 {
    let (mut gap, mut original, mut estimate) = (0_f64, 0_f64, 0_f64);
    for (scale, codes) in blocks(row) {
        for &code in codes {
            let code = code.cast_signed();
            let w = f64::from(code) * scale;
            let q = f64::from(centre(code)) * scale;
            gap += (w - q).powi(2);
            original += w * w;
            estimate += q * q;
        }
    }
    let rounding = f64::from(RELATIVE) * (original.sqrt() + estimate.sqrt());
    up((gap.sqrt() + rounding) * (1. + 1e-10))
}

/// The same 32 accumulators and five sums in both products. Only the
/// code changes. A weight is an exact product of its code and scale.
fn dot(row: &[u8], x: &[f32], code_value: impl Fn(i8) -> f32) -> f32 {
    let mut lanes = [0_f32; SHORT_COLUMNS];
    for ((scale, codes), inputs) in blocks(row).zip(x.as_chunks::<SHORT_COLUMNS>().0) {
        for ((sum, &code), &input) in lanes.iter_mut().zip(codes).zip(inputs) {
            let w = code_value(code.cast_signed()) * (scale as f32);
            *sum = w.mul_add(input, *sum);
        }
    }
    let mut active = lanes.as_mut_slice();
    while active.len() > 1 {
        let (low, high) = active.split_at_mut(active.len() / 2);
        for (sum, &other) in low.iter_mut().zip(high.iter()) {
            *sum += other;
        }
        active = low;
    }
    lanes.into_iter().next().unwrap_or_default()
}

fn better(best: &mut (u32, f32), id: u32, value: f32) {
    if value > best.1 || (value == best.1 && id < best.0) {
        *best = (id, value);
    }
}

/// Return the four words of the greedy record and the indices evaluated
/// in full, in order. The first of the latter is the leader when the
/// screen has a finite domain. A mask replaces a number by negative
/// infinity and leaves a NaN unchanged, as the native mask does.
/// With all scores NaN the token is u32::MAX. No answer is defined for a
/// partial block or matrix, a width beyond the proof or an empty input.
#[must_use]
pub fn pick(matrix: &[u8], readout: &[f32], mask: &[u32]) -> Option<([u32; 4], Vec<u32>)> {
    let width = readout.len();
    if width == 0 || !width.is_multiple_of(SHORT_COLUMNS) || width > 3072 {
        return None;
    }
    let stride = width / SHORT_COLUMNS * BLOCK;
    if matrix.is_empty() || !matrix.len().is_multiple_of(stride) {
        return None;
    }
    let height = u32::try_from(matrix.len() / stride).ok()?;
    let rows = matrix.chunks_exact(stride).zip(0..height);
    let mut apparent = (u32::MAX, f32::NEG_INFINITY);
    let mut best = apparent;
    let length = reach(readout);
    let mut safe = length < LIMIT;
    let mut upper = Vec::with_capacity(height as usize);
    for (row, id) in rows.clone() {
        let radius = bound(row);
        safe &= radius.is_finite();
        if mask.contains(&id) {
            upper.push(None);
        } else {
            let score = dot(row, readout, centre);
            better(&mut apparent, id, score);
            let error = f64::from(radius) * f64::from(length) + f64::from(ABSOLUTE);
            upper.push(Some(up(f64::from(score) + f64::from(up(error)))));
        }
    }
    let mut visited = Vec::new();
    let mut count = 0;
    if safe && apparent.0 != u32::MAX {
        let (row, id) = rows.clone().nth(apparent.0 as usize)?;
        let value = dot(row, readout, f32::from);
        better(&mut best, id, value);
        visited.push(id);
        count += u32::from(value > f32::NEG_INFINITY);
    }
    let floor = best.1;
    for ((row, id), high) in rows.zip(upper) {
        let Some(high) = high else {
            if !safe {
                visited.push(id);
                if dot(row, readout, f32::from).is_nan() {
                    continue;
                }
            }
            better(&mut best, id, f32::NEG_INFINITY);
            continue;
        };
        if safe && id == apparent.0 {
            continue;
        }
        if safe && high < floor {
            count += 1;
            continue;
        }
        let value = dot(row, readout, f32::from);
        visited.push(id);
        count += u32::from(value > f32::NEG_INFINITY);
        better(&mut best, id, value);
    }
    Some(([best.0, count, best.1.to_bits(), 0], visited))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::short_codes::cases;

    fn row(code: i8) -> [u8; BLOCK] {
        let mut r = [code.cast_unsigned(); BLOCK];
        r[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        r
    }

    fn full(matrix: &[u8], x: &[f32], mask: &[u32]) -> [u32; 4] {
        let mut best = (u32::MAX, f32::NEG_INFINITY);
        let mut count = 0;
        for (row, id) in matrix.chunks_exact(x.len() / 32 * BLOCK).zip(0_u32..) {
            let native = dot(row, x, f32::from);
            let value = if mask.contains(&id) && !native.is_nan() {
                f32::NEG_INFINITY
            } else {
                native
            };
            count += u32::from(value > f32::NEG_INFINITY);
            better(&mut best, id, value);
        }
        [best.0, count, best.1.to_bits(), 0]
    }

    #[test]
    fn all_signed_buckets_have_their_midpoint() {
        for c in i8::MIN..=i8::MAX {
            assert_eq!(centre(c), f32::from(c.div_euclid(16)) * 16. + 7.5);
            assert!((centre(c) - f32::from(c)).abs() <= 7.5);
        }
    }

    #[test]
    fn an_apparent_winner_can_lose_and_a_tie_goes_to_the_first() {
        let matrix = [row(16), row(31), row(31), row(-128)].concat();
        let x = [1.; 32];
        let (record, open) = pick(&matrix, &x, &[]).unwrap();
        assert_eq!(open, [0, 1, 2]);
        assert_eq!(record, [1, 4, 992_f32.to_bits(), 0]);
        assert_eq!(
            pick(&matrix, &x, &[1]).unwrap().0,
            [2, 3, 992_f32.to_bits(), 0]
        );
        let mut best = (3, -0_f32);
        better(&mut best, 1, 0.);
        better(&mut best, 2, -0.);
        assert_eq!((best.0, best.1.to_bits()), (1, 0));
    }

    #[test]
    fn the_record_includes_the_exceptional_count_and_all_four_words() {
        let mut matrix = [row(0), row(15), row(-15), row(-128)].concat();
        for bad in [false, true] {
            if bad {
                matrix[..2].copy_from_slice(&0x7e00u16.to_le_bytes());
            }
            for v in [
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                0.,
                f32::MIN_POSITIVE,
                LIMIT,
                f32::MAX,
                1.,
            ] {
                let x = [v; 32];
                for mask in [&[][..], &[0, 2], &[0, 1, 2, 3]] {
                    let (record, open) = pick(&matrix, &x, mask).unwrap();
                    assert_eq!(record, full(&matrix, &x, mask));
                    if bad || v != 1. {
                        assert_eq!(open.len(), 4);
                    }
                }
            }
        }
        assert!(pick(&matrix, &[], &[]).is_none());
        assert!(pick(&matrix[1..], &[1.; 32], &[]).is_none());
        assert!(pick(&matrix, &[1.; 33], &[]).is_none());
    }

    #[test]
    fn near_ties_cancellation_and_live_width_match_a_full_product() {
        for case in cases::all(256, 256) {
            for x in &case.readouts {
                for mask in &case.hushed {
                    let (record, _) = pick(&case.matrix, x, mask).unwrap();
                    assert_eq!(record, full(&case.matrix, x, mask), "{}", case.name);
                }
            }
        }
        let matrix = [row(3).repeat(96), row(-2).repeat(96), row(111).repeat(96)].concat();
        let x = [0.1; 3072];
        assert_eq!(pick(&matrix, &x, &[]).unwrap().0, full(&matrix, &x, &[]));
    }
}
