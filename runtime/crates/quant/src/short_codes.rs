// =============================================================================
// File: short_codes.rs
// Description: The greatest score of a readout over a `Q8_0` output matrix out of the high five bits of its codes: what a short
//              code stands for, the bound on what it leaves out, and the rule that names the rows a whole product still has to
//              decide. One definition for every backend.
// Example: let own = short_codes::pick(&matrix, &readout, rounding, &[], |row| product(row)); assert_eq!(own.token, Some(7));
// =============================================================================

//! **A greedy pick needs the greatest score and not all of them.** A copy with five of a code's eight bits is two thirds of the
//! matrix's bytes, and a pick of one row takes as long as its bytes take to be read. What the copy leaves out of a row has a
//! norm, which is known before any readout is. So every row's score lies between two bounds, a row whose upper bound lies below
//! the greatest lower one is not the answer, and the few others are multiplied whole. **No bit of a pick moves**: its value is
//! the whole product's, and the copy only names the rows that may hold it.
//!
//! **A code** `c` is read as `8 (c >> 3) + 3.5` ([`short`], [`stands_for`]), so what is left out of a weight is at most 3.5 of its
//! scale. **The short score** of a row is the sum of `scale * stands_for(short(c)) * x` over its columns.
//!
//! **The bound** ([`row_bound`]). By Cauchy and Schwarz the part of a score that is missing is at most the norm of what the
//! row's codes leave out times the norm of the readout ([`reach`]). A device rounds, in the short sums and in the whole ones, and
//! each in an order of its own: a part of the norm of the row's weights and of the norm of its scales is added for that
//! ([`Rounding`]), and a backend proves the two for its kernels.
//!
//! **The rows that stay** ([`open`]) are those whose upper bound is not below the greatest lower one. A bound that is no number
//! keeps its row, and a readout whose norm is no number, or too small for its squares to be trusted, keeps them all. A token that
//! no pick may answer has a negative bound ([`HUSHED`]).
//!
//! **The answer** ([`pick`]) is the greatest of their whole products, the lowest token among equals. A device is held to it by its
//! pick, and by its bounds being none below the true ones. It is never held to the rows that stayed: another order of sums
//! gives a bound other last bits, and a row stays there that does not here.
//!
//! How the copy lies is a backend's own, as its kernel reads it. [`cases`] holds the matrices and readouts every backend's
//! kernels answer: made against the bound, near ties and ties, rows without a number, and codes whose high bits say nothing.

#[path = "short_codes_cases.rs"]
pub mod cases;

#[path = "short_codes_leader.rs"]
pub mod leader;

use crate::fp16_to_f32;

/// Columns under one scale of a stored row.
pub const SHORT_COLUMNS: usize = 32;
/// Bytes of them: the scale in half precision, then a code a column.
pub const BLOCK: usize = 34;
/// The bound of a token that no pick answers.
pub const HUSHED: f32 = -1.;
/// The least sum of a readout's squares whose root says how long it is.
pub const LEAST_SQUARES: f64 = 1e-30;

/// The high five bits of a code, `-16..=15`.
#[must_use]
pub const fn short(code: i8) -> i8 {
    code >> 3
}

/// What a short code is read as: the middle of the eight codes it may be.
#[must_use]
pub fn stands_for(short: i8) -> f32 {
    8. * f32::from(short) + 3.5
}

/// **What a backend's own rounding adds to a row's bound**, for the short sums and the whole ones together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rounding {
    /// A part of the norm of the row's weights.
    pub weights: f64,
    /// A part of the norm of its scales, one a block.
    pub scales: f64,
}

/// The blocks of a stored row: the scale and the codes.
fn blocks(row: &[u8]) -> impl Iterator<Item = (f64, &[u8; SHORT_COLUMNS])> {
    row.as_chunks::<BLOCK>()
        .0
        .iter()
        .map(|[low, high, codes @ ..]| {
            let scale = fp16_to_f32(u16::from_le_bytes([*low, *high]));
            (f64::from(scale), codes)
        })
}

/// The least FP32 number that is not below `value`.
#[allow(clippy::cast_possible_truncation)]
fn up(value: f64) -> f32 {
    let near = value as f32;
    if f64::from(near) < value {
        near.next_up()
    } else {
        near
    }
}

/// **What the short codes of a stored row leave out of its score, at most**, for a readout of length one.
#[must_use]
pub fn row_bound(row: &[u8], rounding: Rounding) -> f32 {
    let (mut rests, mut weights, mut scales) = (0_f64, 0_f64, 0_f64);
    for (scale, codes) in blocks(row) {
        scales += scale * scale;
        for code in codes {
            let code = code.cast_signed();
            let rest = scale * f64::from(f32::from(code) - stands_for(short(code)));
            let weight = scale * f64::from(code);
            rests += rest * rest;
            weights += weight * weight;
        }
    }
    let own = rests.sqrt() + rounding.weights * weights.sqrt() + rounding.scales * scales.sqrt();
    // the sums above are of 2^14 terms at most, each rounded to one part in 2^52
    up(own * (1. + 1e-10))
}

/// **How long a readout is**, or infinite where that is no number or its squares are too small to say.
#[must_use]
pub fn reach(readout: &[f32]) -> f32 {
    let squares = readout.iter().map(|own| f64::from(*own).powi(2));
    let squares = squares.sum::<f64>();
    if squares > LEAST_SQUARES {
        up(squares.sqrt() * (1. + 1e-10))
    } else {
        f32::INFINITY
    }
}

/// The short score of a stored row.
#[must_use]
pub fn score(row: &[u8], readout: &[f32]) -> f64 {
    let runs = blocks(row).zip(readout.chunks(SHORT_COLUMNS));
    let runs = runs.map(|((scale, codes), values)| {
        let terms = codes.iter().zip(values);
        let terms = terms.map(|(code, value)| {
            f64::from(stands_for(short(code.cast_signed()))) * f64::from(*value)
        });
        scale * terms.sum::<f64>()
    });
    runs.sum()
}

/// **The rows that may hold the greatest score**, ascending: `rows` are their short scores and their bounds in the order of the
/// tokens.
#[must_use]
pub fn open(rows: &[(f64, f32)], reach: f32) -> Vec<u32> {
    let around = rows.iter().map(|&(score, bound)| {
        let most = f64::from(bound) * f64::from(reach);
        (bound < 0., score - most, score + most)
    });
    let around = around.collect::<Vec<_>>();
    // the greatest of two is the number where one is none
    let lowers = around.iter().filter(|own| !own.0).map(|own| own.1);
    let least = lowers.fold(f64::NEG_INFINITY, f64::max);
    let stays = around.iter().zip(0_u32..).filter(|(own, _)| {
        let is_below = own.2 < least;
        !own.0 && !is_below
    });
    stays.map(|own| own.1).collect()
}

/// The pick of a readout, and the rows it was made of.
#[derive(Clone, Debug, PartialEq)]
pub struct ShortPick {
    /// The lowest token of the greatest score, none where no row has a score above negative infinity.
    pub token: Option<u32>,
    /// That score, negative infinity beside no token.
    pub value: f32,
    /// The rows whose score is above negative infinity: a row that was left out is one.
    pub candidates: u32,
    /// The rows that were multiplied whole.
    pub open: Vec<u32>,
}

/// **The reference**: the pick of `readout` over `matrix`, stored rows one behind another of as many columns as the readout has,
/// by the short codes and the whole products `exact` of the rows that stay. No pick answers a `hushed` token.
#[must_use]
pub fn pick(
    matrix: &[u8],
    readout: &[f32],
    rounding: Rounding,
    hushed: &[u32],
    exact: impl Fn(&[u8]) -> f32,
) -> ShortPick {
    let stride = (readout.len() / SHORT_COLUMNS * BLOCK).max(1);
    let stored = matrix.chunks_exact(stride);
    let rows = stored.clone().zip(0_u32..).map(|(row, token)| {
        let bound = if hushed.contains(&token) {
            HUSHED
        } else {
            row_bound(row, rounding)
        };
        (score(row, readout), bound)
    });
    let rows = rows.collect::<Vec<_>>();
    let open = open(&rows, reach(readout));
    let heard = rows.iter().filter(|own| own.1.is_nan() || own.1 >= 0.);
    let left_out = heard.count().saturating_sub(open.len());
    let mut own = ShortPick {
        token: None,
        value: f32::NEG_INFINITY,
        candidates: u32::try_from(left_out).unwrap_or(u32::MAX),
        open,
    };
    for &token in &own.open {
        let row = stored.clone().nth(token as usize);
        let value = row.map_or(f32::NAN, &exact);
        own.candidates += u32::from(value > f32::NEG_INFINITY);
        if value > own.value {
            (own.token, own.value) = (Some(token), value);
        }
    }
    own
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_int16::{INT16_BLOCK, Int16Block, quantize_block_int16};

    const WIDTH: usize = 256;
    const HEIGHT: usize = 1_024;
    /// The rounding of [`whole`]: a readout's codes lie within half a step of it, `sqrt(32) / 65278` of a block's length, and the
    /// 96 blocks of the longest row round three times each. The short scores here are exact beside it.
    const ROUNDING: Rounding = Rounding {
        weights: 1. / 8_192.,
        scales: 0.,
    };

    /// A decode pass's product of a stored row (`block_int16`).
    fn whole(row: &[u8], readout: &[f32]) -> f32 {
        let runs = blocks(row).zip(readout.as_chunks::<INT16_BLOCK>().0);
        runs.fold(0., |sum, ((scale, codes), values)| {
            let own = Int16Block {
                codes: codes.map(u8::cast_signed),
                groups: [1; 2],
                scale: scale as f32,
                minimum: None,
            };
            let (codes, scale) = quantize_block_int16(values);
            own.step(&codes, scale, sum)
        })
    }

    /// The pick over every score: the greatest, the lowest token among equals, and how many are above negative infinity.
    fn over_all(
        matrix: &[u8],
        readout: &[f32],
        hushed: &[u32],
        exact: impl Fn(&[u8]) -> f32,
    ) -> (Option<u32>, u32, u32) {
        let rows = matrix.chunks_exact(readout.len() / SHORT_COLUMNS * BLOCK);
        let (mut best, mut value, mut above) = (None, f32::NEG_INFINITY, 0);
        for (row, token) in rows.zip(0_u32..) {
            let own = exact(row);
            if hushed.contains(&token) || own.is_nan() || own == f32::NEG_INFINITY {
                continue;
            }
            above += 1;
            if own > value {
                (best, value) = (Some(token), own);
            }
        }
        (best, value.to_bits(), above)
    }

    /// **Every pick is that of all scores, bit for bit**, over all the cases a backend answers.
    ///
    /// **Mutation:** halve a row's bound: the rows made against it are lost.
    #[test]
    fn a_pick_out_of_short_codes_is_that_of_every_score() {
        for case in cases::all(WIDTH, HEIGHT) {
            for (at, readout) in case.readouts.iter().enumerate() {
                for hushed in &case.hushed {
                    let exact = |row: &[u8]| whole(row, readout);
                    let own = pick(&case.matrix, readout, ROUNDING, hushed, exact);
                    let wanted = over_all(&case.matrix, readout, hushed, exact);
                    let got = (own.token, own.value.to_bits(), own.candidates);
                    assert_eq!(got, wanted, "{}, readout {at}, {hushed:?}", case.name);
                }
            }
        }
    }

    /// The cases are what they say: the made rows lie two bounds apart, so nine tenths of the bound lose them; codes of small
    /// numbers leave most rows open, and a row that points along the readout nearly none.
    #[test]
    fn the_cases_press_the_bound() {
        let all = cases::all(WIDTH, HEIGHT);
        let of = |name: &str| all.iter().find(|own| own.name == name).expect(name);
        let lost = |part: f32| {
            let made = of(cases::AGAINST);
            let lost = made.readouts.iter().filter(|readout| {
                let rows = made
                    .matrix
                    .as_chunks::<{ WIDTH / SHORT_COLUMNS * BLOCK }>()
                    .0;
                let rows = rows
                    .iter()
                    .map(|row| (score(row, readout), part * row_bound(row, ROUNDING)));
                let stay = open(&rows.collect::<Vec<_>>(), reach(readout));
                let (best, ..) = over_all(&made.matrix, readout, &[], |row| whole(row, readout));
                !stay.contains(&best.expect("a token"))
            });
            lost.count()
        };
        assert_eq!(lost(1.), 0);
        // the answer is the row the short codes have behind, in the third of the cases where it leads and that of the ties
        assert!(
            lost(0.9) >= of(cases::AGAINST).readouts.len() / 4,
            "{}",
            lost(0.9)
        );
        let left = |name: &str, readout: usize| {
            let own = of(name);
            let readout = &own.readouts[readout];
            let exact = |row: &[u8]| whole(row, readout);
            pick(&own.matrix, readout, ROUNDING, &[], exact).open.len()
        };
        assert!(left(cases::SMALL, 0) > HEIGHT / 2);
        assert_eq!(left(cases::ORDINARY, 0), 1);
    }

    #[test]
    fn a_short_code_is_the_middle_of_eight() {
        for code in i8::MIN..=i8::MAX {
            let rest = f32::from(code) - stands_for(short(code));
            assert!(rest.abs() <= 3.5 && (-16..16).contains(&short(code)));
        }
    }

    #[test]
    fn a_readout_without_a_length_keeps_every_row() {
        for readout in [[0.; 32], [1e-20; 32], [f32::NAN; 32], [f32::INFINITY; 32]] {
            assert_eq!(reach(&readout), f32::INFINITY);
        }
        assert!((reach(&[2.; 4]) - 4.).abs() < 1e-6 && reach(&[2.; 4]) >= 4.);
        let rows = [
            (5., 0.1),
            (-90., 0.1),
            (f64::NAN, 0.1),
            (900., HUSHED),
            (1., f32::NAN),
        ];
        assert_eq!(open(&rows, f32::INFINITY), [0, 1, 2, 4]);
        // a row without a number stays, and lifts nobody's bound
        assert_eq!(open(&rows, 1.), [0, 2, 4]);
        assert_eq!(open(&[(1., 0.), (1., 0.)], 1.), [0, 1]);
    }
}
