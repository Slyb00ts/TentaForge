// =============================================================================
// File: columns.rs
// Description: BF16 sums of Nano whose columns a tensor group divides: four quarters on one card, against their own parts and binary64.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia bf16::tests::card::columns -- --ignored --test-threads 1
// =============================================================================

//! The program of a quarter lifts its operands in registers and stores sums that keep the scale of `2^31`. Beside it these tests lift the
//! operands on the host, which BF16 holds exactly, and launch the form of a whole sum without a lift over the columns of the quarter.
//! Both store the same lifted sums.
//!
//! **What stands for what.** The bits of an instruction come from the card alone: every part is launched by itself, and the host adds
//! the parts in FP32 as the decision says. Binary64 is the reference of the error, never of a bit.

use super::*;
use crate::emitter::kernels::nemochonk::bf16::columns::*;
use std::ops::Range;

mod chain;
mod exchange;
mod tiles;
mod whole;

const QUARTERS: usize = super::super::super::columns::QUARTERS as usize;
/// Columns that a turn of the program reads.
const TURN: usize = 128;
/// The scale of a lifted sum, taken off: `2^-31`.
const DOWN: f32 = f32::from_bits(0x3000_0000);
/// The matrices whose columns are divided, rows before columns: `wo`, and `w2` of the shared and the dense pairs.
const DIVIDED: [[u32; 2]; 3] = [[3072, 1536], [3072, 4096], [3072, 12_288]];

/// Columns of a part, by the whole matrix, and those of a quarter.
fn cut_of(columns: usize) -> [usize; 2] {
    let [.., part] = nano_bf16_words(matrix([64, columns as u32]), 1).unwrap();
    let (part, own) = (part as usize, columns / QUARTERS);
    assert!(own.is_multiple_of(part) && own.is_multiple_of(TURN));
    [part, own]
}

/// Some columns of rows that have `columns` each.
fn taken<T: Copy>(rows: &[T], columns: usize, own: Range<usize>) -> Vec<T> {
    let rows = rows.chunks_exact(columns);
    assert!(rows.remainder().is_empty());
    rows.flat_map(|row| row[own.clone()].iter().copied())
        .collect()
}

/// The bits of a BF16 value times `2^by`. A zero stays as it is, and a subnormal value becomes a normal one.
fn raised(half: u16, by: u16) -> u16 {
    let (sign, size) = (half & 0x8000, half & 0x7fff);
    let size = match size {
        0 => 0,
        // `size * 2^-133`
        1..0x80 => {
            let lead = size.ilog2() as u16;
            assert!(lead + by > 6);
            (lead + by - 6) << 7 | (size << (7 - lead) & 0x7f)
        }
        _ => size + (by << 7),
    };
    assert!(size < 0x7f80, "{half:04x} by 2^{by} is no number of BF16");
    sign | size
}

fn lifted(values: &[u16], by: u16) -> Vec<u16> {
    values.iter().map(|&half| raised(half, by)).collect()
}

/// Rows of sums, added in order from the first.
fn in_order(sums: &[Vec<f32>]) -> Vec<f32> {
    let (first, rest) = sums.split_first().unwrap();
    let mut total = first.clone();
    for sums in rest {
        assert_eq!(sums.len(), total.len());
        total
            .iter_mut()
            .zip(sums)
            .for_each(|(all, own)| *all += own);
    }
    total
}

fn unscaled(sums: &[f32]) -> Vec<f32> {
    sums.iter().map(|sum| sum * DOWN).collect()
}

fn same(a: &[f32], b: &[f32]) -> bool {
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    bits(a) == bits(b)
}

/// The operands of a matrix and some rows, lifted.
struct Lifted {
    weights: Vec<u16>,
    input: Vec<u16>,
    rows: usize,
    columns: usize,
    tokens: usize,
}

impl Lifted {
    fn of(weights: &[u16], input: &[u16], columns: usize) -> Self {
        Self {
            weights: lifted(weights, 24),
            input: lifted(input, 7),
            rows: weights.len() / columns,
            columns,
            tokens: input.len() / columns,
        }
    }

    /// The sums over some columns alone, from buffers that hold nothing else.
    fn sums(&self, bench: &Bench, own: Range<usize>, part: usize) -> Vec<f32> {
        let size = [self.rows, own.len(), self.tokens, part];
        let bank = bench.given(&halves(&taken(&self.weights, self.columns, own.clone())));
        let input = bench.given(&halves(&taken(&self.input, self.columns, own)));
        bench.chains((&bank, 0), &input, size)
    }

    fn quarters(&self, bench: &Bench) -> Vec<Vec<f32>> {
        let [part, own] = cut_of(self.columns);
        (0..QUARTERS)
            .map(|quarter| self.sums(bench, quarter * own..(quarter + 1) * own, part))
            .collect()
    }

    /// Every part of the matrix by a launch of its own. Where a turn holds several, the weights of the others are zero in it, so
    /// their sums are zero and change nothing.
    fn parts(&self, bench: &Bench) -> Vec<Vec<f32>> {
        let [part, _] = cut_of(self.columns);
        let mut all = Vec::new();
        for from in (0..self.columns).step_by(TURN) {
            let bank = taken(&self.weights, self.columns, from..from + TURN);
            let input = taken(&self.input, self.columns, from..from + TURN);
            let input = bench.given(&halves(&input));
            for first in (0..TURN).step_by(part) {
                let mut alone = bank.clone();
                for (i, weight) in alone.iter_mut().enumerate() {
                    if !(first..first + part).contains(&(i % TURN)) {
                        *weight = 0;
                    }
                }
                let alone = bench.given(&halves(&alone));
                all.push(bench.chains((&alone, 0), &input, [self.rows, TURN, self.tokens, part]));
            }
        }
        all
    }
}

impl Bench {
    /// The form without a lift over columns that lie tightly, with the part of another matrix than the one it is given.
    /// `[rows, columns, tokens, part]`.
    fn chains(
        &self,
        bank: (&DeviceBuffer, usize),
        input: &DeviceBuffer,
        size: [usize; 4],
    ) -> Vec<f32> {
        let [rows, columns, tokens, part] = size;
        assert!(columns.is_multiple_of(TURN) && rows.is_multiple_of(ROWS_A_BLOCK as usize));
        assert!([32, 64, 128].contains(&part) && input.len() >= 2 * tokens * columns);
        assert_eq!(KINDS[0], (Stored::Sums, Lift::None));
        let bytes = 4 * tokens * rows;
        let out = self.card.alloc(bytes + 4096).unwrap();
        out.fill(0x5a).unwrap();
        let bank = bank.0.view(bank.1, 2 * rows * columns).unwrap();
        let [rows, columns, tokens, part] = size.map(|n| n as u32);
        let grid = LaunchConfig {
            grid: [1, rows / ROWS_A_BLOCK, tokens.div_ceil(TOKENS_A_BLOCK)],
            block: [32, 4, 1],
            dynamic_shared_bytes: 0,
        };
        let args = [
            Arg::View(&bank),
            Arg::Ptr(input),
            Arg::Ptr(&out),
            Arg::U32(rows),
            Arg::U32(columns),
            Arg::U32(tokens),
            Arg::U32(part),
        ];
        self.products[0].launch(&grid, &args, None).unwrap();
        let mut raw = vec![0; out.len()];
        out.read(&mut raw).unwrap();
        assert!(raw[bytes..].iter().all(|b| *b == 0x5a), "stores behind");
        raw.truncate(bytes);
        words(&raw).into_iter().map(f32::from_bits).collect()
    }
}

/// What lies beside the columns of a card: no numbers of both kinds and signs, infinities and the largest values.
const BAD: [u16; 9] = [
    0x7fc0, 0xffc1, 0x7f81, 0xffff, 0x7f80, 0xff80, 0x7f7f, 0xff7f, 0xffbf,
];

/// The columns that a card holds of some rows, each at a stride, behind eight values of no row. All room beside them is bad, and the
/// buffer ends with the last column.
fn placed(
    rows: &[u16],
    columns: usize,
    held: Range<usize>,
    stride: usize,
    turn: usize,
) -> Vec<u16> {
    let bad = |count: usize| (0..count).map(|i| BAD[(i + turn) % BAD.len()]);
    let mut all: Vec<u16> = bad(BEFORE).collect();
    for row in rows.chunks_exact(columns) {
        all.extend(&row[held.clone()]);
        all.extend(bad(stride - held.len()));
    }
    all.truncate(all.len() - (stride - held.len()));
    all
}

/// Values that lie before the first row of a card.
const BEFORE: usize = 8;

/// The programs of a quarter and of the row owner.
struct Group {
    quarter: Arc<LoadedKernel>,
    sum: Arc<LoadedKernel>,
}

impl Group {
    fn new(bench: &Bench) -> Self {
        let load = |kernel: PtxKernel| {
            let loaded = bench
                .modules
                .load(&bench.card, &kernel.descriptor, &kernel.image);
            loaded.unwrap()
        };
        let product = nano_bf16_product(bench.target, Stored::Sums, Lift::Kept);
        let own = Self {
            quarter: load(product.unwrap()),
            sum: load(nano_bf16_quarters(bench.target).unwrap()),
        };
        let registers = [&own.quarter, &own.sum].map(|kernel| kernel.attributes().registers);
        println!("a quarter and the sum of four: {registers:?} registers");
        own
    }

    /// The lifted sums of a quarter, or none where its launch is refused. Nothing is stored behind them, and nothing at all then.
    fn lifted(
        &self,
        bench: &Bench,
        own: Quarter,
        tokens: usize,
        [weights, input]: [(&DeviceBuffer, Lines); 2],
    ) -> Option<Vec<f32>> {
        let bytes = 4 * tokens * own.whole.rows as usize;
        let out = bench.card.alloc(bytes + 4096).unwrap();
        out.fill(0x5a).unwrap();
        let launch = own.launch(
            tokens,
            [weights.1, input.1],
            [weights.0.len(), input.0.len(), bytes],
        );
        if let Some(launch) = launch {
            let [bank, rows] = launch.views;
            let bank = weights.0.view(bank[0], bank[1]).unwrap();
            let rows = input.0.view(rows[0], rows[1]).unwrap();
            let views = [Arg::View(&bank), Arg::View(&rows), Arg::Ptr(&out)];
            let args: Vec<Arg<'_>> = views
                .into_iter()
                .chain(launch.words.map(Arg::U32))
                .collect();
            self.quarter.launch(&launch.grid, &args, None).unwrap();
        }
        let mut raw = vec![0; out.len()];
        out.read(&mut raw).unwrap();
        let stored = if launch.is_some() { bytes } else { 0 };
        assert!(
            raw[stored..].iter().all(|b| *b == 0x5a),
            "stores beside its sums"
        );
        raw.truncate(bytes);
        launch.map(|_| floats(&raw))
    }

    /// The sums of the owner from four lifted quarters, for the rows from `first` on.
    fn owned(&self, bench: &Bench, quarters: &[Vec<f32>], first: usize) -> Vec<f32> {
        let [a, b, c, d] = quarters else {
            panic!("four quarters")
        };
        let sums = a.len() - first;
        let held = [a, b, c, d].map(|own| bench.given(&bytes_of(own)));
        let out = bench.card.alloc(4 * sums + 4096).unwrap();
        out.fill(0x5a).unwrap();
        let places = held.each_ref().map(|own| [4 * first, own.len()]);
        let grid = nano_bf16_quarters_grid(sums, places, 4 * sums).unwrap();
        let [a, b, c, d] = held
            .each_ref()
            .map(|own| own.view(4 * first, 4 * sums).unwrap());
        let views = [&a, &b, &c, &d].map(Arg::View);
        let args: Vec<Arg<'_>> = views
            .into_iter()
            .chain([Arg::Ptr(&out), Arg::U32(sums as u32)])
            .collect();
        self.sum.launch(&grid, &args, None).unwrap();
        let mut raw = vec![0; out.len()];
        out.read(&mut raw).unwrap();
        assert!(raw[4 * sums..].iter().all(|b| *b == 0x5a), "stores behind");
        raw.truncate(4 * sums);
        floats(&raw)
    }

    /// The four quarters of some rows as the cards of a group hold them: each card's columns in buffers of its own, at strides that
    /// are longer than they are, with bad values beside them.
    fn quarters(
        &self,
        bench: &Bench,
        [weights, input]: [&[u16]; 2],
        columns: usize,
        cards: usize,
    ) -> Vec<Vec<f32>> {
        let (held, width) = (columns / cards, columns / QUARTERS);
        let whole = matrix([weights.len() / columns, columns].map(|n| n as u32));
        // the matrix as a card stores it, in whole steps of 256 columns, and the rows at another stride
        let strides = [held.next_multiple_of(256), held + 128];
        let mut all = Vec::new();
        for card in 0..cards {
            let own = card * held..(card + 1) * held;
            let [bank, rows] = [(weights, 0), (input, 1)].map(|(values, which)| {
                let some = placed(values, columns, own.clone(), strides[which], card + which);
                bench.given(&halves(&some))
            });
            let [on, given] = strides.map(|stride| Lines {
                at: 2 * BEFORE,
                stride,
            });
            for from in own.step_by(width) {
                let quarter = Quarter {
                    whole,
                    cards: cards as u32,
                    from: from as u32,
                };
                let tokens = input.len() / columns;
                let sums = self.lifted(bench, quarter, tokens, [(&bank, on), (&rows, given)]);
                all.push(sums.unwrap());
            }
        }
        all
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    words(bytes).into_iter().map(f32::from_bits).collect()
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Weights of the domain with its largest values and every subnormal one among them, and rows of every kind.
fn made([rows, columns]: [usize; 2], tokens: usize) -> [Vec<u16>; 2] {
    let mut seed = (rows ^ columns) as u32;
    let weight = |i: usize, seed: &mut u32| match i % 4099 {
        0 => 0x427f,
        1 => 0xc27f,
        n @ 2..130 => (n as u16 - 2) | ((i as u16 & 1) << 15),
        _ => f32_to_bf16_bits(0.02 * noise(seed)),
    };
    let weights = (0..rows * columns).map(|i| weight(i, &mut seed)).collect();
    let rows = (0..tokens).flat_map(|token| row_of(token, columns, &mut seed));
    let input = rows.map(f32_to_bf16_bits).collect();
    [weights, input]
}

/// Every value of both domains, with its sign: the lift of the host by its bits is the product in FP32, and no operand stays subnormal.
#[test]
fn a_lift_by_bits_keeps_every_value_of_the_domain() {
    for (limit, by) in [(WEIGHT_LIMIT, 24), (ROW_LIMIT, 7)] {
        let most = (limit.to_bits() >> 16) as u16;
        for half in (0..=most).flat_map(|half| [half, 0x8000 | half]) {
            let word = raised(half, by);
            let want = value(half) * 2f32.powi(i32::from(by));
            assert_eq!(value(word).to_bits(), want.to_bits(), "{half:04x}");
            assert!(word & 0x7fff == 0 || word & 0x7fff >= 0x80);
        }
    }
}

/// A quarter has the bits of its own parts, added in order from the first. All parts of a matrix in that order are the sum of one
/// card, which holds the parts and the lift of the host to the program that is there already. The four quarters of a group stay
/// within the bound of the whole matrix.
///
/// **Mutations caught:** one chain over all columns of a launch, and a turn too many.
#[test]
#[ignore = "opens card 0"]
fn a_quarter_is_the_sum_of_its_own_parts() {
    let bench = Bench::new();
    for shape in DIVIDED {
        let [rows, columns] = shape.map(|n| n as usize);
        let tokens = 136;
        let [weights, input] = made([rows, columns], tokens);
        let own = Lifted::of(&weights, &input, columns);
        let (parts, quarters) = (own.parts(&bench), own.quarters(&bench));
        let [part, width] = cut_of(columns);
        assert_eq!(parts.len(), columns / part);
        for (quarter, parts) in quarters.iter().zip(parts.chunks(width / part)) {
            assert!(same(quarter, &in_order(parts)), "{shape:?}");
        }
        let (bank, given) = (bench.given(&halves(&weights)), bench.given(&halves(&input)));
        let whole = bench.product(1, matrix(shape), (&bank, 0), &given, tokens);
        let whole: Vec<f32> = words(&whole).into_iter().map(f32::from_bits).collect();
        assert!(same(&whole, &unscaled(&in_order(&parts))), "{shape:?}");

        let sums = unscaled(&in_order(&quarters));
        let limit = limit(bench.target, shape);
        let picks: Vec<_> = (0..tokens)
            .flat_map(|token| (token % 29..rows).step_by(29).map(move |row| (token, row)))
            .collect();
        let [most, tiny, needed] = errors(&weights, &input, columns, &picks, |token, row| {
            sums[token * rows + row]
        });
        println!("{shape:?}: {most:.2} units, tiny {tiny:e}, needs {needed:.2} of {limit}");
        assert!(most <= limit && needed <= limit && tiny <= limit * 2f64.powi(-149));
        let pairs = [0, 2].map(|at| in_order(&quarters[at..at + 2]));
        assert!(!same(&sums, &unscaled(&in_order(&pairs))), "{shape:?}");
    }
}

/// Two ranks and four hold their columns in buffers of their own, one quarter behind another, and launch each by itself. Every quarter
/// has the same bits on both, in passes of every size, for any run of the rows and in another order of them.
///
/// **Mutation caught:** a turn too many.
#[test]
#[ignore = "opens card 0"]
fn two_and_four_ranks_make_the_same_quarters() {
    let bench = Bench::new();
    for shape in DIVIDED {
        let [rows, columns] = shape.map(|n| n as usize);
        let tokens = 1025;
        let [weights, input] = made([rows, columns], tokens);
        let own = Lifted::of(&weights, &input, columns);
        let quarters = own.quarters(&bench);
        let [part, width] = cut_of(columns);
        for ranks in [2, 4] {
            let held = QUARTERS / ranks;
            for rank in 0..ranks {
                let ours = rank * held..(rank + 1) * held;
                let columns_of = |quarter: usize| quarter * width..(quarter + 1) * width;
                let bank: Vec<u16> = ours
                    .clone()
                    .flat_map(|quarter| taken(&own.weights, columns, columns_of(quarter)))
                    .collect();
                let bank = bench.given(&halves(&bank));
                for (place, quarter) in ours.enumerate() {
                    let at = place * 2 * rows * width;
                    let want = &quarters[quarter];
                    let input = taken(&own.input, columns, columns_of(quarter));
                    let run = |tokens: Range<usize>| {
                        let some = &input[tokens.start * width..tokens.end * width];
                        let size = [rows, width, tokens.len(), part];
                        let found = bench.chains((&bank, at), &bench.given(&halves(some)), size);
                        let want = &want[tokens.start * rows..tokens.end * rows];
                        assert!(same(&found, want), "{shape:?} {ranks} {quarter} {tokens:?}");
                    };
                    for count in [1, 127, 128, 129, tokens] {
                        run(0..count);
                    }
                    // the rows of each owner, whose numbers differ
                    for (from, to) in [(0, 257), (257, 513), (513, 769), (769, tokens)] {
                        run(from..to);
                    }
                    let order: Vec<usize> = (0..tokens).map(|i| (i * 1031 + 77) % tokens).collect();
                    let turned: Vec<u16> = order
                        .iter()
                        .flat_map(|token| input[token * width..][..width].iter().copied())
                        .collect();
                    let size = [rows, width, tokens, part];
                    let found = bench.chains((&bank, at), &bench.given(&halves(&turned)), size);
                    for (place, token) in order.iter().enumerate() {
                        let [found, want] = [(&found, place), (want, *token)]
                            .map(|(of, at)| &of[at * rows..][..rows]);
                        assert!(same(found, want), "{shape:?} {token} at {place}");
                    }
                }
            }
        }
    }
}

/// A quarter whose bytes end where its buffer ends, and one between values that are none of its own: no numbers, infinities and the
/// largest ones. Neither reads them. A view that begins a turn or a byte too late passes the buffer and is refused.
///
/// **Mutation caught:** a turn too many.
#[test]
#[ignore = "opens card 0"]
fn a_quarter_reads_nothing_beside_its_columns() {
    let bench = Bench::new();
    for shape in DIVIDED {
        let [rows, columns] = shape.map(|n| n as usize);
        let tokens = 130;
        let [weights, input] = made([rows, columns], tokens);
        let own = Lifted::of(&weights, &input, columns);
        let [part, width] = cut_of(columns);
        let quarters = own.quarters(&bench);
        let poison = |count: usize| (0..count).map(|i| BAD[i % BAD.len()]).collect::<Vec<_>>();
        for (quarter, want) in quarters.iter().enumerate() {
            let columns_of = quarter * width..(quarter + 1) * width;
            let bank = taken(&own.weights, columns, columns_of.clone());
            let given = bench.given(&halves(&taken(&own.input, columns, columns_of)));
            // the values beside it fill whole rows of the matrix, so that a wrong stride meets them
            for (before, behind) in [(0, 0), (TURN, 0), (rows * width, 0), (TURN, rows * columns)] {
                let all = [poison(before), bank.clone(), poison(behind)].concat();
                let all = bench.given(&halves(&all));
                let size = [rows, width, tokens, part];
                let found = bench.chains((&all, 2 * before), &given, size);
                assert!(same(&found, want), "{shape:?} {quarter} {before} {behind}");
                let bytes = 2 * rows * width;
                for late in [1, 2 * TURN] {
                    assert!(all.view(all.len() - bytes + late, bytes).is_err());
                }
            }
        }
    }
}

/// Large products where quarters begin and end, alone and in pairs that cancel within a quarter, in the next one and at the end, beside
/// others around the last place of the large ones. Near one, and near the least normal value. Every sum keeps the bound of the matrix.
///
/// **Mutations caught:** one chain over all columns of a launch, and a turn too many.
#[test]
#[ignore = "opens card 0"]
fn quarters_that_cancel_keep_the_bound() {
    let bench = Bench::new();
    let signs: [fn(usize) -> bool; 6] = [
        |_| false,
        |_| true,
        |c| c % 2 == 1,
        |c| c / 8 % 2 == 1,
        |c| c / 16 % 2 == 1,
        |c| c % 16 == 15,
    ];
    for shape in DIVIDED {
        let columns = shape[1] as usize;
        let [part, width] = cut_of(columns);
        let starts = || (0..QUARTERS).map(|quarter| quarter * width);
        let mut places: Vec<(&str, Vec<(usize, bool)>)> = vec![
            ("none", vec![]),
            ("every quarter", starts().map(|c| (c, false)).collect()),
            (
                "every other quarter cancels",
                starts().map(|c| (c, c / width % 2 == 1)).collect(),
            ),
            (
                "halves cancel",
                starts().map(|c| (c, c / width >= 2)).collect(),
            ),
            ("cancels at the end", vec![(0, false), (columns - 1, true)]),
        ];
        for from in starts() {
            places.push(("a quarter begins", vec![(from, false)]));
            places.push(("a quarter ends", vec![(from + width - 1, false)]));
            places.push((
                "cancels in a quarter",
                vec![(from, false), (from + width - 1, true)],
            ));
            places.push((
                "its second part",
                vec![(from + part, false), (from + width - part, true)],
            ));
            if from > 0 {
                places.push((
                    "cancels over the border",
                    vec![(from - 1, false), (from, true)],
                ));
            }
        }
        let mut rows = Vec::new();
        for (kind, large) in &places {
            for half in [0.125, 0.25, 0.5, 1., 2.] {
                for near in [255. / 256., 1., 129. / 128.] {
                    for size in [1., -1., 255. / 128., -255. / 128.] {
                        rows.push((*kind, large, half * near, size));
                    }
                }
            }
        }
        let used = rows.len();
        let held = used.next_multiple_of(ROWS_A_BLOCK as usize);
        let mut weights = vec![0_u16; held * columns];
        for (weights, (_, large, small, size)) in weights.chunks_mut(columns).zip(&rows) {
            weights.fill(f32_to_bf16_bits((small * 2f64.powi(-63)) as f32));
            for &(column, other) in *large {
                let size = if other { -size } else { *size };
                weights[column] = f32_to_bf16_bits((size * 2f64.powi(-40)) as f32);
            }
        }
        let input: Vec<u16> = [40, 40 - 126]
            .iter()
            .flat_map(|&scale| {
                let size = 2f32.powi(scale);
                signs.iter().flat_map(move |sign| {
                    (0..columns).map(move |c| f32_to_bf16_bits(if sign(c) { -size } else { size }))
                })
            })
            .collect();
        let own = Lifted::of(&weights, &input, columns);
        let sums = unscaled(&in_order(&own.quarters(&bench)));
        let limit = limit(bench.target, shape);
        let mut said = format!("{columns} columns, of {limit}:");
        let kinds: BTreeSet<&str> = rows.iter().map(|row| row.0).collect();
        let mut most = 0f64;
        for kind in kinds {
            let picks: Vec<_> = (0..used)
                .filter(|&row| rows[row].0 == kind)
                .flat_map(|row| (0..own.tokens).map(move |token| (token, row)))
                .collect();
            let [.., needed] = errors(&weights, &input, columns, &picks, |token, row| {
                sums[token * held + row]
            });
            said += &format!(" {kind} {needed:.2},");
            most = most.max(needed);
        }
        println!("{said}");
        assert!(most <= limit, "{said}");
    }
}

/// Two cards and four hold their columns with bad values beside them, 128 behind the 384 of `wo` among these. Each quarter lifts its
/// operands in registers and has the bits of operands that the host lifted. The owner's sum has those of the three additions and
/// the one product of the decision, for all rows and for those behind some others.
///
/// **Mutations caught:** the strides of the operands changed for each other, either stride taken from the columns, a start that leaves out
/// the quarters before it, the part taken from a quarter, the quarters added in pairs, and the scale taken off each.
#[test]
#[ignore = "opens card 0"]
fn cards_of_a_group_make_the_sums_of_the_decision() {
    let bench = Bench::new();
    let group = Group::new(&bench);
    for shape in DIVIDED {
        let [rows, columns] = shape.map(|n| n as usize);
        let [weights, input] = made([rows, columns], 257);
        for tokens in [1, 127, 128, 129, 257] {
            let input = &input[..tokens * columns];
            let want = Lifted::of(&weights, input, columns).quarters(&bench);
            let sums = unscaled(&in_order(&want));
            for cards in [2, 4] {
                let found = group.quarters(&bench, [&weights, input], columns, cards);
                for (quarter, (found, want)) in found.iter().zip(&want).enumerate() {
                    assert!(same(found, want), "{shape:?} {cards} {quarter} {tokens}");
                }
                for first in [0, tokens / 2, tokens - 1] {
                    let owned = group.owned(&bench, &found, first * rows);
                    assert!(same(&owned, &sums[first * rows..]), "{shape:?} {first}");
                }
            }
            if tokens > 128 {
                let pairs = [0, 2].map(|at| in_order(&want[at..at + 2]));
                assert!(!same(&sums, &unscaled(&in_order(&pairs))), "{shape:?}");
            }
        }
    }
}

/// The sum of the owner near the least FP32 value: quarters that are subnormal without their scale, that cancel, and zeros of both
/// signs. The bits are those of the host, and differ from a scale that each quarter loses by itself.
///
/// **Mutations caught:** the quarters added in pairs, and the scale taken off each.
#[test]
#[ignore = "opens card 0"]
fn the_owner_takes_the_scale_off_once() {
    let bench = Bench::new();
    let group = Group::new(&bench);
    let mut seed = 11;
    let count = 4 * 4099;
    let mut quarters: Vec<Vec<f32>> = (0..QUARTERS)
        .map(|_| {
            (0..count)
                .map(|i| noise(&mut seed) * 2f32.powi(-95 - i % 24))
                .collect()
        })
        .collect();
    let some = [
        0.,
        -0.,
        f32::from_bits(1),
        -f32::from_bits(1),
        2f32.powi(114),
        -2f32.powi(114),
    ];
    for (i, place) in (0..some.len().pow(4)).enumerate() {
        for (quarter, own) in quarters.iter_mut().enumerate() {
            own[place] = some[i / some.len().pow(quarter as u32) % some.len()];
        }
    }
    let want = unscaled(&in_order(&quarters));
    assert!(same(&group.owned(&bench, &quarters, 0), &want));
    let each: Vec<_> = quarters.iter().map(|own| unscaled(own)).collect();
    assert!(!same(&in_order(&each), &want));
}

/// A quarter of `wo` on one of four cards has 384 columns in rows of 512. The whole width for the stride passes its buffer and is refused,
/// and so is a start behind its first byte: no byte of the outputs changes. Where a longer buffer or a shorter stride hides the slip
/// from the range, the sums of bad values show it.
///
/// **Mutations caught:** a range that nobody checks, and either stride taken from the columns.
#[test]
#[ignore = "opens card 0"]
fn a_wrong_stride_is_refused_or_seen() {
    let bench = Bench::new();
    let group = Group::new(&bench);
    for shape in DIVIDED {
        let [rows, columns] = shape.map(|n| n as usize);
        let (tokens, held) = (130, columns / 4);
        let [weights, input] = made([rows, columns], tokens);
        let want = Lifted::of(&weights, &input, columns).quarters(&bench);
        let stride = held + 128;
        for (card, want) in want.iter().enumerate() {
            let columns_of = card * held..(card + 1) * held;
            let own = Quarter {
                whole: matrix(shape),
                cards: 4,
                from: (card * held) as u32,
            };
            let held_of =
                |values: &[u16]| placed(values, columns, columns_of.clone(), stride, card);
            // behind the rows lies as much again as a wrong stride could reach
            let behind: Vec<u16> = (0..rows * columns).map(|i| BAD[i % BAD.len()]).collect();
            let [bank, rows_on] = [&weights, &input].map(|values| held_of(values));
            let long =
                [&bank, &rows_on].map(|own| bench.given(&halves(&[&own[..], &behind].concat())));
            let tight = [&bank, &rows_on].map(|own| bench.given(&halves(own)));
            let right = Lines {
                at: 2 * BEFORE,
                stride,
            };
            let run = |on: &[DeviceBuffer; 2], lines: [Lines; 2]| {
                group.lifted(
                    &bench,
                    own,
                    tokens,
                    [(&on[0], lines[0]), (&on[1], lines[1])],
                )
            };
            for on in [&tight, &long] {
                assert!(
                    same(&run(on, [right; 2]).unwrap(), want),
                    "{shape:?} {card}"
                );
            }
            for which in 0..2 {
                let with = |at: usize, stride: usize| {
                    let mut lines = [right; 2];
                    lines[which] = Lines { at, stride };
                    lines
                };
                let whole = with(right.at, columns);
                assert!(run(&tight, whole).is_none() && run(&tight, with(32, stride)).is_none());
                for lines in [
                    whole,
                    with(right.at, held),
                    with(0, stride),
                    with(32, stride),
                ] {
                    let found = run(&long, lines).unwrap();
                    assert!(!same(&found, want), "{shape:?} {card} {lines:?}");
                }
            }
        }
    }
}

/// Every card rounds the columns that it makes itself, in rows of the group's own. A value outside the domain raises the row's word on that
/// card alone. All words of a row together are the word of the whole row, and the rows beside it keep the bits of their sums.
#[test]
#[ignore = "opens card 0"]
fn a_bad_value_raises_the_word_of_its_card() {
    let bench = Bench::new();
    let group = Group::new(&bench);
    let bad = [
        ROW_LIMIT,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
    ];
    for shape in DIVIDED {
        let [rows, columns] = shape.map(|n| n as usize);
        let (tokens, mut seed) = (41, shape[1]);
        let [weights, _] = made([rows, columns], 1);
        let good: Vec<f32> = (0..tokens)
            .flat_map(|token| row_of(token, columns, &mut seed))
            .collect();
        // every second row has a bad value, at the first and the last column of each quarter in turn
        let (mut given, width) = (good.clone(), columns / QUARTERS);
        let at = |token: usize| {
            let turn = token / 2;
            turn % QUARTERS * width + [0, width - 1][turn / QUARTERS % 2]
        };
        for token in (1..tokens).step_by(2) {
            given[token * columns + at(token)] = bad[token / 2 % bad.len()];
        }
        let before: Vec<u32> = (0..tokens).map(|token| [0, 0x40][token % 3 / 2]).collect();
        let (whole, raised) = bench.rounded(&given, columns, &before);
        let clean = bench.rounded(&good, columns, &before).0;
        let want = group.owned(
            &bench,
            &Lifted::of(&weights, &clean, columns).quarters(&bench),
            0,
        );
        for cards in [2, 4] {
            let held = columns / cards;
            let (mut all, mut joined) = (before.clone(), vec![0_u16; whole.len()]);
            for card in 0..cards {
                let some = taken(&given, columns, card * held..(card + 1) * held);
                let (own, words) = bench.rounded(&some, held, &before);
                for (token, word) in words.iter().enumerate() {
                    let here = token % 2 == 1 && at(token) / held == card;
                    assert_eq!(
                        *word,
                        before[token] | u32::from(here),
                        "{shape:?} {card} {token}"
                    );
                    all[token] |= word;
                    joined[token * columns + card * held..][..held]
                        .copy_from_slice(&own[token * held..][..held]);
                }
            }
            assert_eq!(all, raised);
            assert!(joined == whole);
            let found = group.quarters(&bench, [&weights, &joined], columns, cards);
            let found = group.owned(&bench, &found, 0);
            for token in (0..tokens).step_by(2) {
                let [found, want] = [&found, &want].map(|of| &of[token * rows..][..rows]);
                assert!(same(found, want), "{shape:?} {cards} {token}");
            }
        }
    }
}

/// The matrices of the release that end so and have this shape, each with its name and weights.
fn of_the_release(ends: &[(&str, [u32; 2])], mut each: impl FnMut(usize, &str, &[u16])) {
    let place = std::path::Path::new(tenta_test_models::path("whole/release"));
    let mut files: Vec<_> = std::fs::read_dir(place)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|end| end == "safetensors"))
        .collect();
    files.sort();
    for path in files {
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
            let list = |key: &str| -> Option<Vec<u64>> {
                let (_, rest) = rest.split_once(key)?;
                let (_, rest) = rest.split_once('[')?;
                let (list, _) = rest.split_once(']')?;
                list.split(',').map(|n| n.trim().parse().ok()).collect()
            };
            let Some(shape) = list("shape").filter(|_| name.starts_with("layers.")) else {
                continue;
            };
            let Some(which) = ends
                .iter()
                .position(|(end, own)| name.ends_with(end) && shape == own.map(u64::from))
            else {
                continue;
            };
            assert!(rest.contains("\"BF16\""), "{name}");
            let span = list("data_offsets").unwrap();
            let mut bytes = vec![0; (span[1] - span[0]) as usize];
            file.seek(SeekFrom::Start(data + span[0])).unwrap();
            file.read_exact(&mut bytes).unwrap();
            let (pairs, rest) = bytes.as_chunks::<2>();
            assert!(rest.is_empty());
            let weights: Vec<u16> = pairs.iter().map(|b| u16::from_le_bytes(*b)).collect();
            each(which, name, &weights);
        }
    }
}

/// Every matrix of the release whose columns a group divides. A card rounds the columns of its quarter alone as it rounds them in a whole
/// row. Each quarter has the bits of its own parts, the cards of a group make the same sums, and every sum keeps the bound of the matrix.
#[test]
#[ignore = "opens card 0 and reads the divided BF16 matrices of NemoChonk Nano's original release, 1.3 GB"]
fn the_divided_matrices_of_the_release_keep_their_bound() {
    let bench = Bench::new();
    let group = Group::new(&bench);
    let ends = [
        (".attention.wo.weight", DIVIDED[0]),
        (".shared_experts.w2.weight", DIVIDED[1]),
        (".ffn.ffn.w2.weight", DIVIDED[2]),
    ];
    let (mut found, mut share) = ([0; 3], [0f64; 3]);
    of_the_release(&ends, |which, name, weights| {
        found[which] += 1;
        let shape = ends[which].1;
        let [rows, columns] = shape.map(|n| n as usize);
        let [part, width] = cut_of(columns);
        let mut seed = 40 * found[which] + which as u32;
        let before: Vec<f32> = [0, 7, 6, 2, 1]
            .iter()
            .flat_map(|&kind| row_of(kind, columns, &mut seed))
            .collect();
        let (input, raised) = bench.rounded(&before, columns, &[0; 5]);
        assert_eq!(raised, [0; 5], "{name}");
        for from in (0..columns).step_by(width) {
            let some = taken(&before, columns, from..from + width);
            let (some, raised) = bench.rounded(&some, width, &[0; 5]);
            assert_eq!(raised, [0; 5], "{name}");
            assert!(some == taken(&input, columns, from..from + width), "{name}");
        }
        let own = Lifted::of(weights, &input, columns);
        let (parts, quarters) = (own.parts(&bench), own.quarters(&bench));
        for (quarter, parts) in quarters.iter().zip(parts.chunks(width / part)) {
            assert!(same(quarter, &in_order(parts)), "{name}");
        }
        let sums = unscaled(&in_order(&quarters));
        for cards in [2, 4] {
            let found = group.quarters(&bench, [weights, &input], columns, cards);
            let all = found.iter().zip(&quarters);
            assert!(all.fold(true, |held, (a, b)| held && same(a, b)), "{name}");
            assert!(same(&group.owned(&bench, &found, 0), &sums), "{name}");
        }
        let picks: Vec<_> = (0..5)
            .flat_map(|token| (0..rows).map(move |row| (token, row)))
            .collect();
        let [most, tiny, needed] = errors(weights, &input, columns, &picks, |token, row| {
            sums[token * rows + row]
        });
        let limit = limit(bench.target, shape);
        assert!(most <= limit && needed <= limit, "{name}: {most} {needed}");
        assert!(tiny <= limit * 2f64.powi(-149), "{name}: {tiny:e}");
        share[which] = share[which].max(needed / limit);
    });
    println!("matrices {found:?}, at most {share:?} of their bounds");
    assert_eq!(found, [32, 28, 4]);
}
