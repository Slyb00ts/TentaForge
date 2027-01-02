// =============================================================================
// File: experts.rs
// Description: The BF16 products of Nano's MXFP4 experts on a card: their definition, scales, limits, bits of a row, the release, time.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia nemochonk::bf16::tests::card::experts -- --ignored --test-threads 1
// =============================================================================

use super::*;
use crate::emitter::kernels::nano_prefill::columns::column_tiles;
use crate::emitter::kernels::nano_prefill::experts::{
    Matrices, TILE, TILE_TOKENS, expert_tiles, tile_descriptors, turned_descriptors,
};
use crate::emitter::kernels::nemochonk::bf16::experts::*;
use std::collections::BTreeMap;
use tenta_execution_artifact::{LineOrder, turn_mxfp4_tiles};

/// Columns of a block, which has one scale.
const BLOCK: usize = 32;
/// The values of the digits without their signs.
const DIGITS: [f64; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
const LEAST: f64 = f64::from_bits(0x36a0_0000_0000_0000);

/// Which of sixteen columns lies at each place of an instruction, in the digits and in the rows alike: the definition of the decision for
/// every target and layout, written down here and not read from the program. An `sm_86` takes the first eight places before the others.
const PLACES: [usize; 16] = [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15];
/// The order of the file, which the dense product has.
const FILE: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// A tensor of the release: its file, where it starts and its bytes.
type Place = (usize, u64, usize);

/// The programs of [`FORMS`]: as they are, and with the sums stored.
struct Cards {
    bench: Bench,
    programs: [Vec<Arc<LoadedKernel>>; 2],
}

/// Experts in the order of the file, as digits and scale codes.
struct Made {
    expert: ExpertMatrix,
    digits: Vec<u8>,
    scales: Vec<u8>,
}

fn digit(code: u8) -> f64 {
    let size = DIGITS[usize::from(code & 7)];
    if code & 8 == 0 { size } else { -size }
}

fn scale(code: u8) -> f64 {
    2f64.powi(i32::from(code) - 127)
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    words(bytes).into_iter().map(f32::from_bits).collect()
}

/// Whole numbers from nowhere in particular.
fn whole(seed: u32) -> impl FnMut() -> usize {
    let mut state = 0x9e37_79b9 ^ seed;
    move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as usize
    }
}

impl Made {
    fn blank(expert: ExpertMatrix, count: usize, scale: u8) -> Self {
        let [rows, columns] = expert.shape().map(|n| n as usize);
        let values = count * rows * columns;
        Self {
            expert,
            digits: vec![0; values],
            scales: vec![scale; values / BLOCK],
        }
    }

    fn noise(expert: ExpertMatrix, count: usize, [low, high]: [usize; 2]) -> Self {
        let mut made = Self::blank(expert, count, 0);
        let mut next = whole(high as u32);
        made.digits.fill_with(|| (next() & 15) as u8);
        made.scales
            .fill_with(|| (low + next() % (high - low + 1)) as u8);
        made
    }

    fn bank(&self, lay: Lay) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.scales.len() * 17);
        for (scale, block) in self.scales.iter().zip(self.digits.chunks(BLOCK)) {
            bytes.push(*scale);
            bytes.extend((0..16).map(|i| block[i] | block[i + 16] << 4));
        }
        if lay == Lay::Rows {
            return bytes;
        }
        let mut turned = vec![0; bytes.len()];
        let columns = self.expert.shape()[1] as usize;
        turn_mxfp4_tiles(LineOrder::Plain, &bytes, columns, &mut turned).unwrap();
        turned
    }

    /// The digits and the scales of one matrix row.
    fn row(&self, matrix: usize, row: usize) -> (&[u8], &[u8]) {
        let [rows, columns] = self.expert.shape().map(|n| n as usize);
        let at = (matrix * rows + row) * columns;
        (
            &self.digits[at..][..columns],
            &self.scales[at / BLOCK..][..columns / BLOCK],
        )
    }

    fn row_mut(&mut self, row: usize) -> (&mut [u8], &mut [u8]) {
        let columns = self.expert.shape()[1] as usize;
        let at = row * columns;
        (
            &mut self.digits[at..][..columns],
            &mut self.scales[at / BLOCK..][..columns / BLOCK],
        )
    }

    /// The weights of one matrix row in binary64, which holds them.
    fn weights(&self, matrix: usize, row: usize) -> Vec<f64> {
        let (digits, scales) = self.row(matrix, row);
        let blocks = digits.chunks(BLOCK).zip(scales);
        blocks
            .flat_map(|(block, code)| block.iter().map(|own| digit(*own) * scale(*code)))
            .collect()
    }
}

impl Cards {
    fn new() -> Self {
        let bench = Bench::new();
        let programs = [None, Some(Stored::Sums)].map(|stored| {
            FORMS
                .iter()
                .map(|&(expert, lay)| {
                    let kernel = match stored {
                        None => nano_bf16_experts(bench.target, expert, lay),
                        Some(stored) => program(bench.target, (expert, lay), stored),
                    }
                    .unwrap();
                    let loaded = bench
                        .modules
                        .load(&bench.card, &kernel.descriptor, &kernel.image);
                    let loaded = loaded.unwrap();
                    println!(
                        "{} has {} registers",
                        kernel.descriptor.name,
                        loaded.attributes().registers
                    );
                    loaded
                })
                .collect()
        });
        Self { bench, programs }
    }

    /// The lines that jobs store, in FP32 where `plain`. Nothing is written behind them.
    fn lines(
        &self,
        (form, plain): (usize, bool),
        bank: &DeviceBuffer,
        rows: &DeviceBuffer,
        jobs: &[(usize, usize)],
    ) -> Vec<u8> {
        let (expert, _) = FORMS[form];
        let line = if plain {
            4 * expert.shape()[0] as usize
        } else {
            expert.line()
        };
        let bytes = jobs.len() * line;
        let out = self.bench.card.alloc(bytes + 4096).unwrap();
        out.fill(0x5a).unwrap();
        let mut tiles = vec![0; tile_count(jobs) * TILE_BYTES];
        let grid = expert
            .address(jobs, [bank.len(), rows.len(), bytes], &mut tiles)
            .unwrap();
        let tiles = self.bench.given(&tiles);
        let args = [
            Arg::Ptr(bank),
            Arg::Ptr(&tiles),
            Arg::Ptr(rows),
            Arg::Ptr(&out),
        ];
        self.programs[usize::from(plain)][form]
            .launch(&grid, &args, None)
            .unwrap();
        let mut raw = vec![0; out.len()];
        out.read(&mut raw).unwrap();
        assert!(raw[bytes..].iter().all(|b| *b == 0x5a));
        raw.truncate(bytes);
        raw
    }

    /// The sums of matrix zero over every row of `input`, which both layouts of a bank must give alike.
    fn sums(&self, made: &Made, input: &[u16]) -> Vec<f32> {
        let columns = made.expert.shape()[1] as usize;
        let given = self.bench.given(&halves(input));
        let jobs: Vec<_> = (0..input.len() / columns).map(|row| (0, row)).collect();
        let mut all: Option<Vec<u8>> = None;
        for (form, &(expert, lay)) in FORMS.iter().enumerate() {
            if expert != made.expert {
                continue;
            }
            let bank = self.bench.given(&made.bank(lay));
            let found = self.lines((form, true), &bank, &given, &jobs);
            assert!(all.as_ref().is_none_or(|all| *all == found), "{lay:?}");
            all = Some(found);
        }
        floats(&all.unwrap())
    }

    /// The definition for the matrix rows `picked` and every row of `input`. The sums of every block come from the product of the
    /// dense matrices, another program of the unit, over a matrix that has one block a row. That program has the order of the file, so the
    /// host lays the digits and the rows by `places`. The host scales and adds the sums.
    fn defined(
        &self,
        made: &Made,
        matrix: usize,
        picked: &[usize],
        input: &[u16],
        places: &[usize; 16],
    ) -> Vec<f32> {
        let columns = made.expert.shape()[1] as usize;
        let blocks = columns / BLOCK;
        let rows = (picked.len() * blocks).next_multiple_of(64);
        let mut alone = vec![0_u16; rows * columns];
        for (i, &row) in picked.iter().enumerate() {
            let (digits, _) = made.row(matrix, row);
            for (b, block) in digits.chunks(BLOCK).enumerate() {
                let to = &mut alone[(i * blocks + b) * columns + b * BLOCK..][..BLOCK];
                for (i, to) in to.iter_mut().enumerate() {
                    *to = f32_to_bf16_bits(digit(block[i / 16 * 16 + places[i % 16]]) as f32);
                }
            }
        }
        let share = super::super::matrix([rows as u32, columns as u32]);
        let bank = self.bench.given(&halves(&alone));
        let laid: Vec<u16> = (0..input.len())
            .map(|i| input[i / 16 * 16 + places[i % 16]])
            .collect();
        let given = self.bench.given(&halves(&laid));
        let tokens = input.len() / columns;
        let sums = floats(&self.bench.product(1, share, (&bank, 0), &given, tokens));
        let mut all = Vec::new();
        for token in sums.chunks(rows) {
            for (i, &row) in picked.iter().enumerate() {
                let (_, scales) = made.row(matrix, row);
                let parts = token[i * blocks..][..blocks].iter().zip(scales);
                all.push(parts.fold(0f32, |sum, (part, code)| {
                    part.mul_add(scale(*code) as f32, sum)
                }));
            }
        }
        all
    }
}

/// Rows of every kind that the domain of a product has: in front of the down one all lie within 256.
fn rows_of(expert: ExpertMatrix, tokens: usize, seed: &mut u32) -> Vec<u16> {
    let columns = expert.shape()[1] as usize;
    let all = (0..tokens).flat_map(|token| row_of(token, columns, seed));
    all.map(|x| match expert {
        ExpertMatrix::Up => f32_to_bf16_bits(x),
        ExpertMatrix::Down => f32_to_bf16_bits(x.clamp(-256., 256.)),
    })
    .collect()
}

/// What an error takes of `c (2^-24 sum(|w x'|) + 2^-149)`, as the least `c` that would hold it.
fn needed(found: f32, weights: &[f64], row: &[u16]) -> f64 {
    assert_eq!(weights.len(), row.len());
    let [mut sum, mut size] = [0f64; 2];
    for (w, x) in weights.iter().zip(row) {
        let product = w * f64::from(value(*x));
        sum += product;
        size += product.abs();
    }
    assert!(found.is_finite() && sum.is_finite() && size.is_finite());
    (f64::from(found) - sum).abs() / (size * 2f64.powi(-24) + LEAST)
}

/// Every sum is that of the definition to the bit, under every scale of the domain and over rows of every kind, and both layouts of a down
/// bank have the same bits. What the up product stores is the model's function of it.
///
/// **Mutations caught on `sm_86`:** the two eights of an instruction changed for each other in digits and rows together, and in the rows alone.
#[test]
#[ignore = "opens card 0"]
fn experts_hold_their_definition() {
    let cards = Cards::new();
    let mut down: Vec<Vec<u32>> = Vec::new();
    for (form, &(expert, lay)) in FORMS.iter().enumerate() {
        let rows = expert.shape()[0] as usize;
        for scales in [[61, 126], [0, usize::from(expert.most_scale())]] {
            let made = Made::noise(expert, 2, scales);
            let bank = cards.bench.given(&made.bank(lay));
            let mut seed = 5;
            let tokens = 40;
            let input = rows_of(expert, tokens, &mut seed);
            let given = cards.bench.given(&halves(&input));
            let jobs: Vec<_> = (0..tokens).map(|token| (1, token)).collect();
            let picked: Vec<usize> = (0..rows).step_by(37).collect();
            let [want, file] =
                [PLACES, FILE].map(|places| cards.defined(&made, 1, &picked, &input, &places));
            let sums = floats(&cards.lines((form, true), &bank, &given, &jobs));
            assert!(sums.iter().all(|sum| sum.is_finite()));
            let of = |i: usize| i / picked.len() * rows + picked[i % picked.len()];
            let other = [&want, &file].map(|want| {
                let all = want.iter().enumerate();
                all.filter(|&(i, want)| sums[of(i)].to_bits() != want.to_bits())
                    .count()
            });
            println!(
                "{expert:?} {lay:?} scales {scales:?}: {} of {} sums other, {} in the order of the file",
                other[0],
                want.len(),
                other[1]
            );
            assert_eq!(other[0], 0);
            let stored = cards.lines((form, false), &bank, &given, &jobs);
            if expert == ExpertMatrix::Down {
                let bits: Vec<u32> = sums.iter().map(|sum| sum.to_bits()).collect();
                assert!(words(&stored) == bits);
                down.push(bits);
                continue;
            }
            let (coded, rest) = stored.as_chunks::<2>();
            assert!(rest.is_empty() && coded.len() == sums.len());
            for (code, sum) in coded.iter().zip(&sums) {
                let code = f64::from(value(u16::from_le_bytes(*code)));
                let want = (16. * (f64::from(*sum).max(0.) / 16.).tanh()).powi(2);
                assert!((0. ..=256.).contains(&code));
                assert!(
                    (code - want).abs() <= want * 1.01 / 256. + 1e-37,
                    "{code:e} for {want:e}"
                );
            }
        }
    }
    // the same experts and rows in both layouts, every sum of them
    let [rows, more, columns, others] = &down[..] else {
        panic!("two layouts under two ranges of scales")
    };
    assert!(rows == columns && more == others);
}

/// Two examples of three products: a one, a minus one and `2^-30`. An `sm_86` adds eight places at a time, and the small product is lost
/// beside a one. In the first example the order of the definition loses it, and that of the file cancels the ones before it comes. In
/// the second the definition keeps it, and the file loses it. Neither the order of the file nor one with the two eights changed passes
/// both. A unit that takes all sixteen at once may give every order the same.
///
/// **Mutations caught on `sm_86`:** the two eights of an instruction changed for each other in digits and rows together, and in the rows alone.
#[test]
#[ignore = "opens card 0"]
fn the_places_of_an_instruction_are_told_apart() {
    const SMALL: f32 = f32::from_bits(0x3080_0000);
    // the columns of the three, then the sum by the definition and by the order of the file
    const EXAMPLES: [([usize; 3], [f32; 2]); 2] =
        [([0, 2, 8], [0., SMALL]), ([0, 1, 2], [SMALL, 0.])];
    let cards = Cards::new();
    for expert in [ExpertMatrix::Up, ExpertMatrix::Down] {
        let columns = expert.shape()[1] as usize;
        for (places, sums) in EXAMPLES {
            let mut made = Made::blank(expert, 1, 127);
            let (digits, _) = made.row_mut(0);
            let mut input = vec![0_u16; columns];
            // the codes of one and of minus one
            for (column, (code, x)) in places.into_iter().zip([(2, 1.), (10, 1.), (2, SMALL)]) {
                digits[column] = code;
                input[column] = f32_to_bf16_bits(x);
            }
            // both layouts of a down bank
            let found = cards.sums(&made, &input)[0];
            let [want, file] =
                [PLACES, FILE].map(|order| cards.defined(&made, 0, &[0], &input, &order)[0]);
            println!(
                "{expert:?}, columns {places:?}: {found:e}, defined {want:e}, in the order of the file {file:e}"
            );
            assert_eq!(found.to_bits(), want.to_bits());
            if cards.bench.target == Target::Sm86 {
                assert_eq!([want, file], sums);
            }
        }
    }
}

/// One digit a row that is not zero, under every scale of the format: the sum is the product of digit, scale and value, rounded once to FP32.
/// The other digits are zeros of both signs under any scale.
#[test]
#[ignore = "opens card 0"]
fn every_digit_is_taken_under_every_scale() {
    let cards = Cards::new();
    for expert in [ExpertMatrix::Up, ExpertMatrix::Down] {
        let [rows, columns] = expert.shape().map(|n| n as usize);
        let cases: Vec<(u8, u8)> = (0..=252)
            .flat_map(|code| (0..16).map(move |digit| (code, digit)))
            .collect();
        let values: [u16; 14] = [
            0x0001, 0x8001, 0x0003, 0x007f, 0x0080, 0x80ff, 0x2f55, 0x3f80, 0xbf81, 0x3fff, 0x4380,
            0x5f7f, 0x5f80, 0xdf80,
        ];
        let input: Vec<u16> = values.iter().flat_map(|x| vec![*x; columns]).collect();
        let (mut small, mut subnormal, mut seen) = (0, 0, 0);
        for (first, some) in cases.chunks(rows).enumerate() {
            let mut made = Made::blank(expert, 1, 0);
            let mut next = whole(first as u32);
            made.digits.fill_with(|| (next() & 1) as u8 * 8);
            made.scales.fill_with(|| (next() % 253) as u8);
            let mut places = Vec::new();
            for (row, &(code, digit)) in some.iter().enumerate() {
                // over the rows every column has a turn
                let place = (row * 7 + row / 16 + first) % columns;
                places.push(place);
                let (digits, scales) = made.row_mut(row);
                digits[place] = digit;
                scales[place / BLOCK] = code;
            }
            let sums = cards.sums(&made, &input);
            for (token, x) in values.iter().enumerate() {
                for (row, &(code, own)) in some.iter().enumerate() {
                    let exact = digit(own) * f64::from(value(*x)) * scale(code);
                    let want = exact as f32;
                    let found = sums[token * rows + row];
                    assert!(
                        found == want,
                        "digit {own}, code {code}, {x:04x} at {}: {found:e} for {want:e}",
                        places[row]
                    );
                    seen += 1;
                    small += usize::from(exact != 0. && f64::from(want) != exact);
                    subnormal += usize::from(want != 0. && want.abs() < f32::MIN_POSITIVE);
                }
            }
        }
        println!(
            "{expert:?}: {seen} products, {subnormal} subnormal, {small} that FP32 does not hold"
        );
        assert!(subnormal > 1000 && small > 1000);
    }
}

/// The smallest row value by the smallest digit, the only pair whose product a lift by `2^7` alone leaves subnormal: nothing of it is lost,
/// in sums of one sign and of both, and under the smallest scales.
#[test]
#[ignore = "opens card 0"]
fn the_smallest_products_are_kept() {
    let cards = Cards::new();
    for (expert, quarter) in [
        (ExpertMatrix::Up, 6_291_456_f64),
        (ExpertMatrix::Down, 33_554_432.),
    ] {
        let [rows, columns] = expert.shape().map(|n| n as usize);
        let mut made = Made::blank(expert, 1, 125);
        for row in 0..rows {
            let (digits, scales) = made.row_mut(row);
            match row % 8 {
                // all of one sign, then of both by column, by half a block, by block and by half of the row
                0 => digits.fill(1),
                1 => digits.fill(9),
                n @ 2..6 => {
                    let run = [1, 16, 32, columns / 2][n - 2];
                    let signs = digits.iter_mut().enumerate();
                    signs.for_each(|(i, to)| *to = [1, 9][i / run % 2]);
                }
                n => {
                    digits.fill(1);
                    scales.fill((n - 6) as u8);
                }
            }
        }
        let input = vec![0x0001_u16; 9 * columns];
        for (i, found) in cards.sums(&made, &input).into_iter().enumerate() {
            let want = match i % rows % 8 {
                0 => quarter,
                1 => -quarter,
                _ => 0.,
            } * LEAST;
            assert_eq!(f64::from(found), want, "{expert:?} row {}", i % rows);
            assert!(want != 0. || found.is_sign_positive());
        }
        // ordinary values under the smallest scales are kept as well: 2^-127 and 2^-126 of whole numbers
        let ones: Vec<u16> = (0..columns)
            .map(|column| f32_to_bf16_bits([1., 2., 5.][column % 3]))
            .collect();
        let sums = cards.sums(&made, &ones);
        for row in (0..rows).filter(|row| row % 8 > 5) {
            let weights = made.weights(0, row);
            let want: f64 = weights
                .iter()
                .zip(&ones)
                .map(|(w, x)| w * f64::from(value(*x)))
                .sum();
            assert_eq!(f64::from(sums[row]), want);
            assert!(want > 0.);
        }
    }
}

/// Sums made to lose the most keep the bound: large products of both signs, which cancel within a block, in the next one or at the end, and
/// beside them products around the last place of the large ones and around the least FP32 value.
#[test]
#[ignore = "opens card 0"]
fn mixed_blocks_keep_the_bound() {
    let cards = Cards::new();
    for expert in [ExpertMatrix::Up, ExpertMatrix::Down] {
        let shape = expert.shape();
        let [rows, columns] = shape.map(|n| n as usize);
        let limit = limit(cards.bench.target, shape);
        let blocks = columns / BLOCK;
        let mut next = whole(9);
        let mut most = [(0f64, String::new()), (0., String::new())];
        // the large products are about `2^high`, and the small ones so many places below
        for (round, high) in [0, 40, -100, -126, -140].into_iter().enumerate() {
            let mut made = Made::blank(expert, 1, 0);
            let mut kinds = Vec::new();
            for row in 0..rows {
                let (digits, scales) = made.row_mut(row);
                let below = 21 + row % 9;
                let signs = row / 9 % 5;
                let place = row / 45 % 6;
                kinds.push((below, signs, place));
                let small = (127 + high - below as i32).clamp(0, 252) as u8;
                for (i, to) in digits.iter_mut().enumerate() {
                    let minus = match signs {
                        0 => 0,
                        1 => i % 2,
                        2 => i / 16 % 2,
                        3 => i / BLOCK % 2,
                        _ => next() % 2,
                    };
                    *to = (1 + next() % 7) as u8 | (minus as u8) << 3;
                }
                scales.fill(small);
                // large products in whole blocks of their own, or beside small ones in the same block
                let large = (127 + high).clamp(0, 252) as u8;
                let pair = match place {
                    0 => [0, 1],
                    1 => [0, blocks - 1],
                    2 => [blocks / 2, blocks / 2 + 1],
                    3 => [0, blocks / 2],
                    _ => [blocks - 2, blocks - 1],
                };
                if place < 5 {
                    for (b, sign) in pair.into_iter().zip([0, 8]) {
                        scales[b] = large;
                        digits[b * BLOCK..][..BLOCK].fill(7 | sign);
                    }
                } else {
                    for b in (0..blocks).step_by(2) {
                        scales[b] = large;
                        scales[b + 1] = large;
                    }
                }
            }
            // rows of ones, of other fractions, and of one large value a block beside small ones
            let input: Vec<u16> = (0..12 * columns)
                .map(|i| {
                    let (token, column) = (i / columns, i % columns);
                    let fraction = 1. + (next() % 128) as f32 / 128.;
                    let sign = [1., -1.][next() % 2];
                    f32_to_bf16_bits(match token {
                        0 => 1.,
                        1..4 => fraction,
                        4..7 => sign * fraction,
                        7..10 if column % BLOCK == 5 * token % BLOCK => sign * 128.,
                        7..10 => fraction * 2f32.powi(token as i32 - 26),
                        10 if column % 16 == 0 => 128.,
                        10 => sign * fraction * 2f32.powi(-17),
                        _ => fraction * 2f32.powi(-(next() as i32 % 30)),
                    })
                })
                .collect();
            let sums = cards.sums(&made, &input);
            let least = usize::from(high < -120);
            for (row, kind) in kinds.iter().enumerate() {
                let weights = made.weights(0, row);
                for (token, own) in input.chunks(columns).enumerate() {
                    let units = needed(sums[token * rows + row], &weights, own);
                    if units > most[least].0 {
                        most[least] = (units, format!("round {round}, row {token}, {kind:?}"));
                    }
                }
            }
        }
        println!("{expert:?}, of {limit}: {most:?}");
        assert!(most.iter().all(|(units, _)| *units <= limit), "{most:?}");
    }
}

/// The products of a block whose scale leaves halves of the least FP32 value: one rounding a block loses at most a half each.
#[test]
#[ignore = "opens card 0"]
fn a_block_loses_half_of_the_least_value() {
    let cards = Cards::new();
    for expert in [ExpertMatrix::Up, ExpertMatrix::Down] {
        let [rows, columns] = expert.shape().map(|n| n as usize);
        let blocks = (columns / BLOCK) as f64;
        let mut made = Made::blank(expert, 1, 0);
        let mut next = whole(3);
        for row in 0..rows {
            let (digits, _) = made.row_mut(row);
            for b in 0..columns / BLOCK {
                let minus = [0, 8, (b % 2 * 8) as u8, (next() % 2 * 8) as u8][row % 4];
                digits[b * BLOCK + next() % BLOCK] = (1 + row / 4 % 7) as u8 | minus;
            }
        }
        // a digit by 2^-127 by these is between a hundredth and some of the least value
        let sizes = [-22, -23, -24, -25, -28];
        let input: Vec<u16> = sizes
            .iter()
            .flat_map(|&by| [1., 1.0078125, 1.5, 1.9921875].map(|x| x * 2f32.powi(by)))
            .flat_map(|x| vec![f32_to_bf16_bits(x); columns])
            .collect();
        let sums = cards.sums(&made, &input);
        let mut most = 0f64;
        for row in 0..rows {
            let weights = made.weights(0, row);
            for (token, own) in input.chunks(columns).enumerate() {
                let sum: f64 = weights
                    .iter()
                    .zip(own)
                    .map(|(w, x)| w * f64::from(value(*x)))
                    .sum();
                most = most.max((f64::from(sums[token * rows + row]) - sum).abs() / LEAST);
            }
        }
        println!(
            "{expert:?}: at most {most} of the least value lost, of {}",
            blocks / 2.
        );
        assert!(most <= blocks / 2. && most > blocks / 4.);
    }
}

/// The largest sums of the domain are finite under the largest scale and the next scale makes them infinite. Large blocks that cancel
/// behind each other leave nothing.
#[test]
#[ignore = "opens card 0"]
fn the_largest_scale_holds_the_largest_sums() {
    let cards = Cards::new();
    for (expert, largest) in [(ExpertMatrix::Up, ROW_LIMIT), (ExpertMatrix::Down, 256.)] {
        let [rows, columns] = expert.shape().map(|n| n as usize);
        let limit = expert.most_scale();
        let made_of = |code: u8| {
            let mut made = Made::blank(expert, 1, code);
            for row in 0..rows {
                let (digits, _) = made.row_mut(row);
                // six of one sign, and of both with the larger half in front
                let run = [columns, columns / 2, BLOCK, 16, 1][row % 5];
                let signs = digits.iter_mut().enumerate();
                signs.for_each(|(i, to)| *to = [7, 15][(i / run + row / 5) % 2]);
            }
            made
        };
        let input = vec![f32_to_bf16_bits(largest); 3 * columns];
        let whole = 6. * columns as f64 * f64::from(largest);
        for code in [limit - 1, limit, limit + 1] {
            let sums = cards.sums(&made_of(code), &input);
            for (i, found) in sums.iter().enumerate() {
                let row = i % rows;
                let sign = [1., -1.][row / 5 % 2];
                let want = if row % 5 == 0 {
                    sign * whole * scale(code)
                } else {
                    0.
                };
                if code <= limit {
                    let off = (f64::from(*found) - want).abs();
                    assert!(
                        off <= want.abs() * 1e-5,
                        "code {code}, row {row}: {found:e} for {want:e}"
                    );
                } else if row % 5 == 0 {
                    assert!(found.is_infinite(), "code {code}: {found:e}");
                }
            }
        }
        assert!(expert.takes(&[limit]) && !expert.takes(&[limit + 1]));
    }
}

/// A row has the same bits alone, in tiles of every size, at every place, beside rows without numbers, from any place of the bank and from
/// either layout. A tile of no rows stores nothing.
#[test]
#[ignore = "opens card 0"]
fn an_experts_row_has_its_own_bits() {
    let cards = Cards::new();
    let mut before: Option<(ExpertMatrix, Vec<u8>)> = None;
    for (form, &(expert, lay)) in FORMS.iter().enumerate() {
        let columns = expert.shape()[1] as usize;
        let made = Made::noise(expert, 3, [60, 130]);
        let bytes = made.bank(lay);
        let bank = cards.bench.given(&bytes);
        let mut seed = 77;
        let tokens = 70;
        let mut input = rows_of(expert, tokens, &mut seed);
        // three rows without numbers behind the others
        for bad in [0x7f80, 0xff80, 0x7fc0] {
            input.extend(vec![bad; columns]);
        }
        let given = cards.bench.given(&halves(&input));
        let jobs_of = |matrix: usize, rows: &[usize]| -> Vec<(usize, usize)> {
            rows.iter().map(|&row| (matrix, row)).collect()
        };
        let all: Vec<usize> = (0..tokens).collect();
        let line = expert.line();
        let alone: Vec<Vec<u8>> = (0..3)
            .map(|matrix| {
                let one =
                    |&row: &usize| cards.lines((form, false), &bank, &given, &[(matrix, row)]);
                all.iter().flat_map(one).collect()
            })
            .collect();
        let check = |jobs: &[(usize, usize)], what: &str| {
            let found = cards.lines((form, false), &bank, &given, jobs);
            for (own, &(matrix, row)) in found.chunks(line).zip(jobs) {
                if row < tokens {
                    let same = *own == alone[matrix][row * line..][..line];
                    assert!(
                        same,
                        "{expert:?} {lay:?} {what}: matrix {matrix}, row {row}"
                    );
                }
            }
        };
        for count in 1..=tokens {
            check(&jobs_of(count % 3, &all[..count]), "a prefix");
            check(&jobs_of(count % 3, &all[tokens - count..]), "an end");
        }
        for turn in 0..8 {
            let order: Vec<usize> = (0..tokens).map(|i| (i * 31 + 9 * turn) % tokens).collect();
            check(&jobs_of(turn % 3, &order), "another order");
        }
        // experts behind each other, with short tiles between whole ones
        let mixed: Vec<_> = [(2, 33), (0, 1), (1, 64), (2, 7), (1, 8), (0, 9)]
            .into_iter()
            .flat_map(|(matrix, count)| jobs_of(matrix, &all[..count]))
            .collect();
        check(&mixed, "several experts");
        let mut beside = vec![70, 3, 71, 4, 72, 5];
        beside.extend([70, 71, 72].repeat(7));
        beside.extend([69, 0]);
        check(&jobs_of(1, &beside), "rows without numbers");
        // a card that cuts its own tiles may leave some empty
        let mut tiles = vec![0; 3 * TILE_BYTES];
        let jobs = jobs_of(1, &all[..32]);
        let sizes = [bank.len(), given.len(), 32 * line];
        let first = expert.address(&jobs, sizes, &mut tiles[TILE_BYTES..2 * TILE_BYTES]);
        assert!(first.is_some());
        let out = cards.bench.card.alloc(32 * line).unwrap();
        let tiles = cards.bench.given(&tiles);
        let args = [
            Arg::Ptr(&bank),
            Arg::Ptr(&tiles),
            Arg::Ptr(&given),
            Arg::Ptr(&out),
        ];
        let grid = expert.grid(3).unwrap();
        cards.programs[0][form].launch(&grid, &args, None).unwrap();
        let mut raw = vec![0; out.len()];
        out.read(&mut raw).unwrap();
        assert!(raw == alone[1][..32 * line]);
        // the two layouts of the down bank
        let own = alone.concat();
        if let Some((other, bits)) = &before {
            assert!(*other != expert || *bits == own, "the layouts differ");
        }
        before = Some((expert, own));
    }
}

/// A pass as an engine has to run it. Values up to the last below the limit pass the rounding and give finite sums. The limit itself, more,
/// an infinity or no number raise the row's word before any product. A row with a raised word gets no job, and then no byte of its
/// line is written in either product, and the other rows keep the bits that they have without it.
#[test]
#[ignore = "opens card 0"]
fn a_refused_row_is_told_first_and_leaves_no_trace() {
    let cards = Cards::new();
    let bench = &cards.bench;
    let (up, down) = (ExpertMatrix::Up, ExpertMatrix::Down);
    let columns = up.shape()[1] as usize;
    let below = f32::from_bits(ROW_LIMIT.to_bits() - 1);
    let kinds: [(f32, bool); 10] = [
        (below, true),
        (ROW_LIMIT, false),
        (-below, true),
        (-ROW_LIMIT, false),
        (0., true),
        (f32::INFINITY, false),
        (f32::from_bits(1), true),
        (f32::NAN, false),
        // the last value that is not rounded up to the limit
        (f32::from_bits(0x5f7f_7fff), true),
        (f32::MAX, false),
    ];
    // whole rows of the value, and rows with one of it among ordinary ones
    let mut seed = 21;
    let tokens = 2 * kinds.len();
    let plain: Vec<f32> = (0..tokens)
        .flat_map(|token| {
            let (x, _) = kinds[token / 2];
            let mut row = vec![x; columns];
            if token % 2 == 1 {
                row.fill_with(|| noise(&mut seed));
                row[token * 41 % columns] = x;
            }
            row
        })
        .collect();
    let (input, raised) = bench.rounded(&plain, columns, &vec![0; tokens]);
    let good: Vec<usize> = (0..tokens).filter(|token| kinds[token / 2].1).collect();
    for (token, word) in raised.iter().enumerate() {
        assert_eq!(*word, u32::from(!kinds[token / 2].1), "row {token}");
    }
    // the rounding reaches the limit from below, and no further
    assert_eq!(value(input[0]), ROW_LIMIT);
    assert_eq!(value(input[16 * columns]), 255. * 2f32.powi(56));
    let banks = [up, down].map(|expert| {
        let mut made = Made::noise(expert, 1, [60, 130]);
        // the worst rows under the largest scale among them
        for row in [0, 300, 767] {
            let (digits, scales) = made.row_mut(row);
            digits.fill([7, 15][row % 2]);
            scales.fill(expert.most_scale());
        }
        made
    });
    let given = bench.given(&halves(&input));
    for (form, &(expert, lay)) in FORMS.iter().enumerate() {
        if expert == up {
            continue;
        }
        let first = bench.given(&banks[0].bank(Lay::Rows));
        let second = bench.given(&banks[1].bank(lay));
        // a launch over the jobs of some rows, whose lines are the rows' own: the others keep what was there
        let run = |which: usize, bank: &DeviceBuffer, rows: &DeviceBuffer, used: &[usize]| {
            let expert = FORMS[which].0;
            let out = bench.card.alloc(tokens * expert.line()).unwrap();
            out.fill(0x5a).unwrap();
            let mut tiles = vec![0; used.len() * TILE_BYTES];
            for (slot, &row) in tiles.chunks_mut(TILE_BYTES).zip(used) {
                let sizes = [bank.len(), rows.len(), expert.line()];
                expert.address(&[(0, row)], sizes, slot).unwrap();
                slot[8..12].copy_from_slice(&(row as u32).to_le_bytes());
            }
            let tiles = bench.given(&tiles);
            let args = [
                Arg::Ptr(bank),
                Arg::Ptr(&tiles),
                Arg::Ptr(rows),
                Arg::Ptr(&out),
            ];
            let grid = expert.grid(used.len()).unwrap();
            cards.programs[0][which].launch(&grid, &args, None).unwrap();
            let mut raw = vec![0; out.len()];
            out.read(&mut raw).unwrap();
            for (row, line) in raw.chunks(expert.line()).enumerate() {
                let touched = line.iter().any(|b| *b != 0x5a);
                assert_eq!(touched, used.contains(&row), "{expert:?} row {row}");
            }
            (out, raw)
        };
        let (lines, coded) = run(0, &first, &given, &good);
        for row in &good {
            let line = &coded[row * up.line()..][..up.line()];
            let (line, _) = line.as_chunks::<2>();
            let all = line.iter().map(|b| value(u16::from_le_bytes(*b)));
            assert!(
                all.into_iter().all(|x| (0. ..=256.).contains(&x)),
                "row {row}"
            );
        }
        let (_, sums) = run(form, &second, &lines, &good);
        for &row in &good {
            let line = floats(&sums[row * down.line()..][..down.line()]);
            assert!(line.iter().all(|sum| sum.is_finite()), "row {row}");
            let (_, alone) = run(form, &second, &lines, &[row]);
            let own = row * down.line()..(row + 1) * down.line();
            assert!(alone[own.clone()] == sums[own], "row {row}");
        }
    }
    // a scale past the limit is refused before a launch exists, and a launch that is refused writes no descriptor
    for expert in [up, down] {
        assert!(!expert.takes(&[0, 120, expert.most_scale() + 1]));
        let mut kept = vec![0x5a; TILE_BYTES];
        let sizes = [
            expert.bytes(),
            2 * expert.shape()[1] as usize,
            expert.line(),
        ];
        assert!(expert.address(&[(0, 1)], sizes, &mut kept).is_none());
        assert!(expert.address(&[(1, 0)], sizes, &mut kept).is_none());
        assert!(kept.iter().all(|b| *b == 0x5a));
    }
}

/// The experts of the release as they are: every scale of all of them lies in the domain, rows of one value and zeros give every weight of some
/// experts back, and their sums keep the bound of a product and the whole one of the decision.
#[test]
#[ignore = "opens card 0 and reads the scales of NemoChonk Nano's original release and some of its experts"]
fn the_experts_of_the_release_are_multiplied_as_they_are() {
    let cards = Cards::new();
    let place = std::path::Path::new(tenta_test_models::path("whole/release"));
    let mut files: Vec<_> = std::fs::read_dir(place)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|end| end == "safetensors"))
        .collect();
    files.sort();
    // by the expert's name: the files and places of its codes and its scales
    let mut found: BTreeMap<String, [Option<Place>; 2]> = BTreeMap::new();
    for (which, path) in files.iter().enumerate() {
        let mut file = std::fs::File::open(path).unwrap();
        let mut size = [0; 8];
        file.read_exact(&mut size).unwrap();
        let mut head = vec![0; u64::from_le_bytes(size) as usize];
        file.read_exact(&mut head).unwrap();
        let data = 8 + head.len() as u64;
        let head = String::from_utf8(head).unwrap();
        for entry in head.split("},") {
            let Some((name, rest)) = entry.split_once(":{") else {
                continue;
            };
            let name = name.trim_matches(['{', '"', ' ', ',']);
            if !name.starts_with("layers.") || !name.contains(".experts.") {
                continue;
            }
            let (own, kind) = match name.strip_suffix(".weight_scale") {
                Some(own) => (own, 1),
                None => (name.strip_suffix(".weight").unwrap(), 0),
            };
            assert!(rest.contains("\"U8\""), "{name}");
            let (_, span) = rest.split_once("data_offsets").unwrap();
            let (_, span) = span.split_once('[').unwrap();
            let (span, _) = span.split_once(']').unwrap();
            let span: Vec<u64> = span.split(',').map(|n| n.trim().parse().unwrap()).collect();
            let at = (which, data + span[0], (span[1] - span[0]) as usize);
            found.entry(own.to_string()).or_default()[kind] = Some(at);
        }
    }
    let read = |(which, at, bytes): Place| {
        let mut file = std::fs::File::open(&files[which]).unwrap();
        let mut all = vec![0; bytes];
        file.seek(SeekFrom::Start(at)).unwrap();
        file.read_exact(&mut all).unwrap();
        all
    };
    assert_eq!(found.len(), 28 * 512 * 2);
    let mut codes = [[255_u8, 0]; 2];
    let (mut share, mut whole_share) = ([0f64; 2], [0f64; 2]);
    let mut moved = [[0f64; 2]; 2];
    let (mut experts, mut weights_back) = ([0; 2], 0_usize);
    for (name, places) in &found {
        let (side, expert) = if name.ends_with(".w1") {
            (0, ExpertMatrix::Up)
        } else {
            assert!(name.ends_with(".w2"), "{name}");
            (1, ExpertMatrix::Down)
        };
        let scales = read(places[1].unwrap());
        assert!(expert.takes(&scales), "{name}");
        for code in &scales {
            codes[side] = [codes[side][0].min(*code), codes[side][1].max(*code)];
        }
        let (_, number) = name.split_once(".experts.").unwrap();
        let (number, _) = number.split_once('.').unwrap();
        // three experts of every layer
        if !["0", "255", "511"].contains(&number) {
            continue;
        }
        experts[side] += 1;
        let [rows, columns] = expert.shape().map(|n| n as usize);
        // code `i` is nibble `i % 2` of byte `i / 2`
        let digits = read(places[0].unwrap());
        let digits: Vec<u8> = digits.iter().flat_map(|b| [b & 15, b >> 4]).collect();
        assert_eq!(digits.len(), rows * columns);
        assert_eq!(scales.len(), rows * columns / BLOCK);
        let made = Made {
            expert,
            digits,
            scales,
        };
        let mut seed = experts[side];
        let plain: Vec<f32> = [0, 7, 6, if side == 0 { 2 } else { 0 }, 1]
            .iter()
            .flat_map(|&kind| row_of(kind, columns, &mut seed))
            .map(|x| if side == 1 { x.clamp(-256., 256.) } else { x })
            .collect();
        let (input, raised) = cards.bench.rounded(&plain, columns, &[0; 5]);
        assert_eq!(raised, [0; 5]);
        let sums = cards.sums(&made, &input);
        let limit = limit(cards.bench.target, expert.shape());
        let all: Vec<Vec<f64>> = (0..rows).map(|row| made.weights(0, row)).collect();
        for (row, weights) in all.iter().enumerate() {
            for token in 0..5 {
                let (before, after) = (
                    &plain[token * columns..][..columns],
                    &input[token * columns..][..columns],
                );
                let own = sums[token * rows + row];
                share[side] = share[side].max(needed(own, weights, after) / limit);
                let [mut sum, mut size, mut rounded, mut bare] = [0f64; 4];
                for ((w, x), y) in weights.iter().zip(before).zip(after) {
                    sum += w * f64::from(*x);
                    size += (w * f64::from(*x)).abs();
                    rounded += (w * f64::from(value(*y))).abs();
                    bare += w.abs();
                }
                let most = 2f64.powi(-8) * size
                    + 2f64.powi(-134) * bare
                    + limit * (2f64.powi(-24) * rounded + LEAST);
                let off = (f64::from(own) - sum).abs();
                whole_share[side] = whole_share[side].max(off / most);
                if token == 0 {
                    moved[side] = [moved[side][0] + off * off, moved[side][1] + sum * sum];
                }
            }
        }
        for from in (0..columns).step_by(1024) {
            let count = (columns - from).min(1024);
            let mut ones = vec![0_u16; count * columns];
            (0..count).for_each(|token| ones[token * columns + from + token] = 0x3f80);
            let back = cards.sums(&made, &ones);
            for (token, own) in back.chunks(rows).enumerate() {
                for (row, found) in own.iter().enumerate() {
                    let weight = all[row][from + token];
                    assert!(
                        f64::from(*found) == weight,
                        "{name}: {row}, {}",
                        from + token
                    );
                }
            }
            weights_back += back.len();
        }
    }
    println!("scale codes of the up and the down experts: {codes:?}");
    println!("{experts:?} experts, {weights_back} weights back to the bit");
    println!(
        "at most {share:.4?} of the bound of a product, {whole_share:.4?} of that with the rounding"
    );
    for (name, [off, size]) in ["up", "down"].iter().zip(moved) {
        println!(
            "{name}: a rounded row moves the sums by {:.3} %",
            100. * (off / size).sqrt()
        );
    }
    assert!(share.iter().chain(&whole_share).all(|share| *share <= 1.));
    assert_eq!(codes, [[61, 124], [90, 125]]);
    assert_eq!(experts, [84; 2]);
}

/// **Diagnostic**: the time of a layer's experts by the rows that picked each, beside that of the exact programs.
#[test]
#[ignore = "opens card 0"]
fn the_time_of_the_experts() {
    const COUNT: usize = 256;
    let cards = Cards::new();
    let bench = &cards.bench;
    let median = |run: &dyn Fn()| {
        let mut times: Vec<_> = (0..11)
            .map(|_| {
                bench.card.synchronize().unwrap();
                let from = Instant::now();
                run();
                bench.card.synchronize().unwrap();
                from.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        times[5]
    };
    for (form, &(expert, lay)) in FORMS.iter().enumerate() {
        let [rows, columns] = expert.shape().map(|n| n as usize);
        let one = Made::noise(expert, 1, [90, 120]).bank(lay);
        let bank = bench.given(&one.repeat(COUNT));
        let kernel = if lay == Lay::Columns {
            column_tiles(bench.target, columns as u32)
        } else {
            expert_tiles(bench.target, 39, columns as u32, expert == ExpertMatrix::Up)
        }
        .unwrap();
        let from = Matrices {
            ggml: 39,
            columns: columns as u32,
            rows: rows as u32,
            bytes: bank.len() as u64,
        };
        let exact = bench
            .modules
            .load(&bench.card, &kernel.descriptor, &kernel.image)
            .unwrap();
        for each in [1, 2, 4, 8, 10, 16, 24, 32, 40, 64, 128] {
            let jobs: Vec<_> = (0..COUNT * each).map(|i| (i / each, i)).collect();
            let mut seed = 3;
            // the down rows have a fifth of their values other than zero, as behind the model's function
            let some: Vec<f32> = (0..1_048_573)
                .map(|i| match expert {
                    ExpertMatrix::Up => noise(&mut seed),
                    ExpertMatrix::Down if i % 5 == 0 => noise(&mut seed).abs(),
                    ExpertMatrix::Down => 0.,
                })
                .collect();
            let plain = some.iter().cycle().take(jobs.len() * columns);
            let input: Vec<u16> = plain.clone().map(|x| f32_to_bf16_bits(*x)).collect();
            let given = bench.given(&halves(&input));
            let out = bench.card.alloc(jobs.len() * 4 * rows).unwrap();
            let work = (jobs.len() * rows * columns) as f64;
            let mut tiles = vec![0; tile_count(&jobs) * TILE_BYTES];
            let sizes = [bank.len(), given.len(), out.len()];
            let grid = expert.address(&jobs, sizes, &mut tiles).unwrap();
            let tiles = bench.given(&tiles);
            let args = [
                Arg::Ptr(&bank),
                Arg::Ptr(&tiles),
                Arg::Ptr(&given),
                Arg::Ptr(&out),
            ];
            let own = median(&|| cards.programs[0][form].launch(&grid, &args, None).unwrap());
            let mut packet = vec![0; COUNT * each.div_ceil(TILE_TOKENS) * TILE];
            let sizes = [jobs.len() * 4 * columns, jobs.len() * 4 * rows];
            let address = if lay == Lay::Columns {
                turned_descriptors
            } else {
                tile_descriptors
            };
            let grid = address(from, &jobs, sizes, &mut packet).unwrap();
            packet.extend(plain.flat_map(|x| x.to_le_bytes()));
            let packet = bench.given(&packet);
            let args = [
                Arg::Ptr(&bank),
                Arg::Ptr(&packet),
                Arg::Ptr(&out),
                Arg::U32(rows as u32),
            ];
            let time = median(&|| exact.launch(&grid, &args, None).unwrap());
            println!(
                "{expert:?} {lay:?} {COUNT} by {each}: {own:.3} ms ({:.1} T), exact {time:.3} ms ({:.1} T), {:.2} times as fast",
                work / own / 1e9,
                work / time / 1e9,
                time / own
            );
        }
    }
}
