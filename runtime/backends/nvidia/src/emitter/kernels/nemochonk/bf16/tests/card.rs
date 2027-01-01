// =============================================================================
// File: card.rs
// Description: The BF16 products of a Nano prompt on a card: subnormal values, bits of a row, the release's own matrices, time.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia nemochonk::bf16::tests::card -- --ignored --test-threads 1
// =============================================================================

use super::*;
use crate::driver::{Arg, Card, DeviceBuffer, Driver, LoadedKernel, ModuleMap};
use crate::emitter::kernels::bf16_gemm::f32_to_bf16_bits;
use crate::emitter::kernels::nano_prefill::prefill_product;
use std::collections::BTreeSet;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::sync::Arc;
use std::time::Instant;

mod columns;
mod experts;
mod times;

const KINDS: [(Stored, Lift); 4] = [
    (Stored::Sums, Lift::None),
    (Stored::Sums, Lift::Exponents),
    (Stored::Activated, Lift::None),
    (Stored::Activated, Lift::Exponents),
];

struct Bench {
    card: Arc<Card>,
    target: Target,
    modules: ModuleMap,
    round: Arc<LoadedKernel>,
    products: Vec<Arc<LoadedKernel>>,
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let (words, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty());
    words.iter().map(|word| u32::from_le_bytes(*word)).collect()
}

fn halves(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn value(half: u16) -> f32 {
    f32::from_bits(u32::from(half) << 16)
}

fn noise(seed: &mut u32) -> f32 {
    let mut one = || {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*seed >> 8) as f32 / (1 << 24) as f32 - 0.5
    };
    2. * (one() + one() + one())
}

impl Bench {
    fn new() -> Self {
        Self::on(0)
    }

    fn on(ordinal: u32) -> Self {
        let card = Driver::load().unwrap().open(ordinal).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let modules = ModuleMap::new();
        let load = |kernel: PtxKernel| {
            let loaded = modules.load(&card, &kernel.descriptor, &kernel.image);
            loaded.unwrap()
        };
        let round = load(nano_bf16_rows(target).unwrap());
        let products: Vec<_> = KINDS
            .iter()
            .map(|&(stored, lift)| load(nano_bf16_product(target, stored, lift).unwrap()))
            .collect();
        for (kind, product) in KINDS.iter().zip(&products) {
            println!("{kind:?}: {} registers", product.attributes().registers);
        }
        Self {
            card,
            target,
            modules,
            round,
            products,
        }
    }

    fn given(&self, bytes: &[u8]) -> DeviceBuffer {
        let buffer = self.card.alloc(bytes.len()).unwrap();
        buffer.write(bytes).unwrap();
        buffer
    }

    /// The bytes of a launch over `tokens` rows, which stores nothing behind them.
    fn product(
        &self,
        kind: usize,
        matrix: MatrixShare,
        weights: (&DeviceBuffer, usize),
        input: &DeviceBuffer,
        tokens: usize,
    ) -> Vec<u8> {
        let (stored, _) = KINDS[kind];
        let size = tokens * matrix.rows as usize * stored.bytes();
        let out = self.card.alloc(size + 4096).unwrap();
        out.fill(0x5a).unwrap();
        let bank = 2 * matrix.rows as usize * matrix.columns as usize;
        let bank = weights.0.view(weights.1, bank).unwrap();
        let grid = nano_bf16_grid(matrix, tokens, [bank.len(), input.len(), size], stored).unwrap();
        let [rows, columns, count, part] = nano_bf16_words(matrix, tokens as u32).unwrap();
        let args = [
            Arg::View(&bank),
            Arg::Ptr(input),
            Arg::Ptr(&out),
            Arg::U32(rows),
            Arg::U32(columns),
            Arg::U32(count),
            Arg::U32(part),
        ];
        self.products[kind].launch(&grid, &args, None).unwrap();
        let mut raw = vec![0; out.len()];
        out.read(&mut raw).unwrap();
        assert!(
            raw[size..].iter().all(|b| *b == 0x5a),
            "{tokens} tokens store behind them"
        );
        raw.truncate(size);
        raw
    }

    /// The rounded rows and their words.
    fn rounded(&self, rows: &[f32], columns: usize, before: &[u32]) -> (Vec<u16>, Vec<u32>) {
        let tokens = rows.len() / columns;
        assert_eq!(before.len(), tokens);
        let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        let input = self.given(&bytes);
        let out = self.card.alloc(bytes.len() / 2).unwrap();
        let held: Vec<u8> = before.iter().flat_map(|v| v.to_le_bytes()).collect();
        let raised = self.given(&held);
        let sizes = [input.len(), out.len(), raised.len()];
        let grid = nano_bf16_rows_grid(tokens, columns, sizes).unwrap();
        let args = [
            Arg::Ptr(&input),
            Arg::Ptr(&out),
            Arg::Ptr(&raised),
            Arg::U32(columns as u32),
        ];
        self.round.launch(&grid, &args, None).unwrap();
        let (mut raw, mut flags) = (vec![0; out.len()], vec![0; raised.len()]);
        out.read(&mut raw).unwrap();
        raised.read(&mut flags).unwrap();
        let (pairs, rest) = raw.as_chunks::<2>();
        assert!(rest.is_empty() && pairs.len() == rows.len());
        let rounded = pairs.iter().map(|b| u16::from_le_bytes(*b)).collect();
        (rounded, words(&flags))
    }
}

impl Bench {
    /// The subnormal weights of a matrix at their places, the others left out in this check alone, by 128 rows of whole numbers from
    /// one to seven of both signs. FP32 holds every sum and every part of it, so each must be exact. Returns the sums other than zero
    /// and those of them below the normal values.
    fn small_weights_alone(&self, matrix: MatrixShare, weights: &[u16], name: &str) -> [usize; 2] {
        const TOKENS: usize = 128;
        let [rows, columns] = [matrix.rows, matrix.columns].map(|n| n as usize);
        let is_small = |w: u16| (1..128).contains(&(w & 0x7fff));
        let masked: Vec<u16> = weights
            .iter()
            .map(|&w| if is_small(w) { w } else { 0 })
            .collect();
        let whole = |token: usize, column: usize| {
            let size = 1 + (token * 5 + column * 3) % 7;
            let sign = [1., -1.][(token + column / 7) % 2];
            sign * size as f32
        };
        let input: Vec<u16> = (0..TOKENS * columns)
            .map(|i| f32_to_bf16_bits(whole(i / columns, i % columns)))
            .collect();
        let (bank, given) = (self.given(&halves(&masked)), self.given(&halves(&input)));
        let sums =
            [0, 1].map(|kind| words(&self.product(kind, matrix, (&bank, 0), &given, TOKENS)));
        let mut counted = [0; 2];
        for (row, own) in masked.chunks(columns).enumerate() {
            let places: Vec<usize> = (0..columns).filter(|&column| own[column] != 0).collect();
            for token in 0..TOKENS {
                let want: f64 = places
                    .iter()
                    .map(|&column| f64::from(value(own[column])) * f64::from(whole(token, column)))
                    .sum();
                for sums in &sums {
                    let found = f32::from_bits(sums[token * rows + row]);
                    assert_eq!(f64::from(found), want, "{name}: row {row}, token {token}");
                }
                counted[0] += usize::from(want != 0.);
                counted[1] += usize::from(want != 0. && want.abs() < f64::from(f32::MIN_POSITIVE));
            }
        }
        counted
    }
}

/// The sum of the products of a row in binary64, and that of their magnitudes.
fn exact(weights: &[u16], row: &[u16]) -> [f64; 2] {
    assert_eq!(weights.len(), row.len());
    let mut sums = [0.; 2];
    for (w, x) in weights.iter().zip(row) {
        let product = f64::from(value(*w)) * f64::from(value(*x));
        sums[0] += product;
        sums[1] += product.abs();
    }
    sums
}

/// A row is rounded to the nearest value, ties to even, with the sign of a zero, and its word tells whether it left the domain.
#[test]
#[ignore = "opens card 0"]
fn a_row_is_rounded_once_and_tells_when_it_leaves_the_domain() {
    let bench = Bench::new();
    let below = f32::from_bits(ROW_LIMIT.to_bits() - 1);
    let good = [
        0.0,
        -0.0,
        1.0,
        f32::from_bits(0x3f80_8000),
        f32::from_bits(0x3f81_8000),
        f32::from_bits(0x3f80_8001),
        f32::from_bits(1),
        f32::from_bits(0x0000_8000),
        f32::from_bits(0x0000_8001),
        f32::from_bits(0x007f_ffff),
        -f32::from_bits(0x0001_8000),
        below,
        -below,
    ];
    let bad = [
        ROW_LIMIT,
        -ROW_LIMIT,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
    ];
    for columns in [768, 1536, 3072, 4096, 12_288] {
        let mut seed = columns as u32;
        let tokens = good.len() + bad.len() + 3;
        let mut rows: Vec<f32> = (0..tokens * columns).map(|_| noise(&mut seed)).collect();
        let mut want = vec![0; tokens];
        for (token, v) in good.iter().chain(&bad).enumerate() {
            // every place of a row, its first and last among them
            let at = [0, columns - 1, 1023 % columns, token * 53 % columns][token % 4];
            rows[token * columns + at] = *v;
            want[token] = u32::from(token >= good.len());
        }
        let (rounded, raised) = bench.rounded(&rows, columns, &vec![0; tokens]);
        assert_eq!(raised, want, "{columns} columns");
        assert_eq!(rounded.len(), rows.len());
        for (v, half) in rows.iter().zip(rounded) {
            if v.is_nan() {
                assert!(value(half).is_nan());
            } else {
                assert_eq!(half, f32_to_bf16_bits(*v), "{v:e}");
            }
        }
    }
}

/// Every subnormal value of either operand against every ordinary value of the domain of the other. A matrix row has one weight and a
/// token one value in all columns, so a sum is one product and zeros: that product to the bit where FP32 holds it, and within the
/// least FP32 value of it where not.
#[test]
#[ignore = "opens card 0"]
fn what_the_unit_makes_of_subnormal_values() {
    let bench = Bench::new();
    let small: Vec<u16> = (0..128).flat_map(|n| [n, 0x8000 | n]).collect();
    let (rows, columns) = (256, 768);
    for (case, limit) in [("weights", ROW_LIMIT), ("rows", WEIGHT_LIMIT)] {
        let mut others: Vec<u16> = (0x0080..=(limit.to_bits() >> 16) as u16)
            .map(|word| word | (word & 1) << 15)
            .collect();
        others.resize(others.len().next_multiple_of(64), 0x3f80);
        let (given, tokens) = if case == "weights" {
            (&small, &others)
        } else {
            (&others, &small)
        };
        let matrix = MatrixShare {
            rows: given.len() as u32,
            columns: columns as u32,
        };
        let mut bank = vec![0_u16; given.len() * columns];
        for (row, weight) in given.iter().enumerate() {
            bank[row * columns + row * 7 % columns] = *weight;
        }
        let input: Vec<u16> = tokens.iter().flat_map(|x| vec![*x; columns]).collect();
        let (bank, input) = (bench.given(&halves(&bank)), bench.given(&halves(&input)));
        for kind in [0, 1] {
            let found = words(&bench.product(kind, matrix, (&bank, 0), &input, tokens.len()));
            assert_eq!(found.len(), given.len() * tokens.len());
            let (mut whole, mut rounded, mut wrong, mut most) = (0, 0, 0, 0f64);
            for (sums, x) in found.chunks(given.len()).zip(tokens) {
                for (sum, w) in sums.iter().zip(given) {
                    let want = f64::from(value(*w)) * f64::from(value(*x));
                    let sum = f32::from_bits(*sum);
                    assert!(sum.is_finite(), "{w:04x} by {x:04x}: {sum}");
                    let off = (f64::from(sum) - want).abs();
                    if f64::from(want as f32) == want {
                        whole += 1;
                        wrong += usize::from(off != 0.);
                    } else {
                        rounded += 1;
                        most = most.max(off / 2f64.powi(-149));
                    }
                }
            }
            println!(
                "subnormal {case}, {:?}: {wrong} of {whole} products wrong, {rounded} off by at most {most} of the least value",
                KINDS[kind].1
            );
            assert_eq!(wrong, 0);
            assert!(most < 1.);
        }
    }
    // ordinary operands whose product is a subnormal FP32 value
    let matrix = MatrixShare {
        rows: 256,
        columns: 768,
    };
    let pairs = [(-60, -70), (-64, -63), (-70, -75), (-100, -48), (-100, -49)];
    for (a, b) in pairs {
        let (w, x) = (
            f32_to_bf16_bits(2f32.powi(a)),
            f32_to_bf16_bits(2f32.powi(b)),
        );
        let (mut bank, mut input) = (vec![0_u16; rows * columns], vec![0_u16; columns]);
        bank[5] = w;
        input[5] = x;
        let (bank, input) = (bench.given(&halves(&bank)), bench.given(&halves(&input)));
        for kind in [0, 1] {
            let found = words(&bench.product(kind, matrix, (&bank, 0), &input, 1));
            assert_eq!(f64::from(f32::from_bits(found[0])), 2f64.powi(a + b));
        }
    }
}

/// Any number of values outside the domain in a row, in one block and in several, set one bit of its own word. What the words held
/// stays, and the rows beside it keep theirs.
#[test]
#[ignore = "opens card 0"]
fn many_bad_values_of_a_row_raise_its_word_alone() {
    let bench = Bench::new();
    let bad = [ROW_LIMIT, -f32::MAX, f32::INFINITY, f32::NAN];
    for columns in [768_usize, 1536, 3072, 4096, 12_288] {
        let places: [Vec<usize>; 7] = [
            vec![],
            (0..4).collect(),
            vec![],
            (0..1024.min(columns)).collect(),
            (0..columns).step_by(1024).collect(),
            (0..columns).collect(),
            vec![columns - 1],
        ];
        // a good row before and behind each bad one, and words that are empty, hold other bits or are raised already
        let tokens = 3 * 2 * places.len() + 1;
        for held in [[0, 0x40, 0x8000_0001], [0xffff_fffe, 1, 0]] {
            let mut rows = vec![1.5_f32; tokens * columns];
            let before: Vec<u32> = (0..tokens).map(|token| held[token % 3]).collect();
            let mut want = before.clone();
            for token in (1..tokens).step_by(2) {
                let own = &places[token / 2 % places.len()];
                for &place in own {
                    rows[token * columns + place] = bad[(place + place / 1024) % 4];
                }
                want[token] |= u32::from(!own.is_empty());
            }
            for _ in 0..20 {
                let (_, raised) = bench.rounded(&rows, columns, &before);
                assert_eq!(raised, want, "{columns} columns");
            }
        }
    }
}

/// Sums whose products lie around the least FP32 value, and around the last place of a sum that is already there: what a unit loses when
/// it cuts each of sixteen products off. Every error is held to the bound of the decision.
#[test]
#[ignore = "opens card 0"]
fn what_a_sum_loses_of_products_below_its_last_place() {
    let bench = Bench::new();
    let least = 2f64.powi(-149);
    // the weight, the exponent of the row, and the product as a multiple of the least value, or of the last place of one
    let sizes: [(u16, i32, &str); 9] = [
        (0x007f, -23, "127/128"),
        (0x0080, -24, "1/2"),
        (0x0081, -24, "129/256"),
        (0x007f, -24, "127/256"),
        (0x0081, -23, "129/128"),
        (0x00ff, -23, "255/128"),
        (0x00c0, -23, "3/2"),
        (0x001f, -23, "31/128"),
        (0x003f, -24, "63/256"),
    ];
    type Sign = fn(usize) -> f64;
    let signs: [(&str, Sign); 6] = [
        ("all +", |_| 1.),
        ("all -", |_| -1.),
        ("+ - by column", |c| [1., -1.][c % 2]),
        ("+ - by eight", |c| [1., -1.][c / 8 % 2]),
        ("+ - by sixteen", |c| [1., -1.][c / 16 % 2]),
        ("one - of sixteen", |c| [1., -1.][usize::from(c % 16 == 15)]),
    ];
    let (mut failed, mut refused) = (Vec::new(), 0);
    for columns in [768_usize, 1536, 3072, 4096, 12_288] {
        let matrix = MatrixShare {
            rows: 64,
            columns: columns as u32,
        };
        let limit = bound(matrix, 2);
        for beside in [None, Some(0), Some(columns / 2 - 1), Some(columns - 1)] {
            // alone the products are near the least value; beside a one they are as near to its last place
            let raise = if beside.is_some() { 63 } else { 0 };
            let mut bank = vec![0_u16; 64 * columns];
            for (row, weights) in bank.chunks_mut(columns).enumerate() {
                let (word, _, _) = sizes[row % sizes.len()];
                let weight = f64::from(value(word)) * 2f64.powi(raise);
                weights.fill(f32_to_bf16_bits(weight as f32));
                if let Some(column) = beside {
                    weights[column] = 0x3f80;
                }
            }
            let mut input = Vec::new();
            for shift in [-23, -24] {
                for (_, sign) in &signs {
                    input.extend((0..columns).map(|column| {
                        let size = if beside == Some(column) {
                            1.
                        } else {
                            sign(column) * 2f64.powi(shift + raise)
                        };
                        f32_to_bf16_bits(size as f32)
                    }));
                }
            }
            let tokens = 2 * signs.len();
            let (on, given) = (bench.given(&halves(&bank)), bench.given(&halves(&input)));
            for kind in [0, 1] {
                let sums = words(&bench.product(kind, matrix, (&on, 0), &given, tokens));
                let mut worst = (0f64, String::new());
                for token in 0..tokens {
                    for (row, &(_, shift, size)) in sizes.iter().enumerate() {
                        if shift != [-23, -24][token / signs.len()] {
                            continue;
                        }
                        let [sum, magnitude] = exact(
                            &bank[row * columns..][..columns],
                            &input[token * columns..][..columns],
                        );
                        let found = f32::from_bits(sums[token * 64 + row]);
                        assert!(found.is_finite() && sum.is_finite());
                        let off = (f64::from(found) - sum).abs();
                        let needed = off / (magnitude * 2f64.powi(-24) + least);
                        if needed > worst.0 {
                            let sign = signs[token % signs.len()].0;
                            worst = (needed, format!("{size}, {sign}: {found:e} for {sum:e}"));
                        }
                        if needed > limit && kind == 1 {
                            failed.push((columns, beside, size, needed));
                        }
                        refused += usize::from(needed > limit && kind == 0);
                    }
                }
                println!(
                    "{columns} columns, a one at {beside:?}, {:?}: needs c = d = {:.2} of {limit}, {}",
                    KINDS[kind].1, worst.0, worst.1
                );
            }
        }
    }
    println!("without a lift, which no plan may take: {refused} sums past the bound");
    assert!(
        failed.is_empty(),
        "{} sums past the bound: {failed:?}",
        failed.len()
    );
}

/// The same with large products at the places where a part begins, goes on and ends, for the parts of every width of the model: one
/// of them in a row, one in every part, and pairs that cancel. The others lie just below, at and just above 1/8, 1/4, 1/2, 1 and 2
/// last places of the large one.
#[test]
#[ignore = "opens card 0"]
fn a_large_product_costs_the_others_of_its_part_alone() {
    let bench = Bench::new();
    let signs: [fn(usize) -> bool; 6] = [
        |_| false,
        |_| true,
        |c| c % 2 == 1,
        |c| c / 8 % 2 == 1,
        |c| c / 16 % 2 == 1,
        |c| c % 16 == 15,
    ];
    for columns in [768_usize, 1536, 3072, 4096, 12_288] {
        let shapes = SHAPES.iter().filter(|shape| shape[1] as usize == columns);
        let limit = shapes
            .map(|&shape| limit(bench.target, shape))
            .fold(f64::INFINITY, f64::min);
        assert!(limit.is_finite());
        let [.., part] = nano_bf16_words(matrix([64, columns as u32]), 1).unwrap();
        let part = part as usize;
        // the columns of the large products, and whether one has the other sign
        let starts = (0..columns).step_by(part);
        let mut places: Vec<(&str, Vec<(usize, bool)>)> = vec![("none", vec![])];
        places.extend(starts.clone().map(|c| ("a part's first", vec![(c, false)])));
        for from in [0, columns / part / 2 * part, columns - part] {
            for at in [1, 8, 15, 16, 17, part / 2, part - 16, part - 1] {
                places.push(("inside a part", vec![(from + at, false)]));
            }
            let ends = vec![(from, false), (from + part - 1, true)];
            places.push(("cancels in a part", ends));
        }
        places.push((
            "every part's first",
            starts.clone().map(|c| (c, false)).collect(),
        ));
        let pairs = starts
            .clone()
            .flat_map(|c| [(c, false), (c + part - 1, true)]);
        places.push(("cancels in every part", pairs.collect()));
        let turns = starts.clone().map(|c| (c, c / part % 2 == 1));
        places.push(("cancels in the next part", turns.collect()));
        places.push(("cancels at the end", vec![(0, false), (columns - 1, true)]));
        let mut rows = Vec::new();
        for (which, (_, large)) in places.iter().enumerate() {
            for half in [0.125, 0.25, 0.5, 1., 2.] {
                for near in [255. / 256., 1., 129. / 128.] {
                    for size in [1., 255. / 128.] {
                        for other in [false, true] {
                            rows.push((
                                which,
                                large,
                                half * near,
                                if other { -size } else { size },
                            ));
                        }
                    }
                }
            }
        }
        let used = rows.len();
        let held = used.next_multiple_of(64);
        let mut bank = vec![0_u16; held * columns];
        for (weights, (_, large, small, size)) in bank.chunks_mut(columns).zip(&rows) {
            weights.fill(f32_to_bf16_bits((small * 2f64.powi(-63)) as f32));
            for &(column, other) in *large {
                let size = if other { -size } else { *size };
                weights[column] = f32_to_bf16_bits((size * 2f64.powi(-40)) as f32);
            }
        }
        // the large products near one and, with the others near the least value, at 2^-126
        let input: Vec<u16> = [40, 40 - 126]
            .iter()
            .flat_map(|&scale| {
                signs.iter().flat_map(move |sign| {
                    let size = 2f32.powi(scale);
                    (0..columns).map(move |c| f32_to_bf16_bits(if sign(c) { -size } else { size }))
                })
            })
            .collect();
        let tokens = 2 * signs.len();
        let (on, given) = (bench.given(&halves(&bank)), bench.given(&halves(&input)));
        let share = matrix([held as u32, columns as u32]);
        let sums = words(&bench.product(1, share, (&on, 0), &given, tokens));
        let mut said = format!("{columns} columns, parts of {part}, of {limit}:");
        let mut most = 0f64;
        let kinds: BTreeSet<&str> = places.iter().map(|(name, _)| *name).collect();
        for kind in kinds {
            let picks: Vec<_> = (0..used)
                .filter(|&row| places[rows[row].0].0 == kind)
                .flat_map(|row| (0..tokens).map(move |token| (token, row)))
                .collect();
            let [.., needed] = errors(&bank, &input, columns, &picks, |token, row| {
                f32::from_bits(sums[token * held + row])
            });
            said += &format!(" {kind} {needed:.2},");
            most = most.max(needed);
        }
        println!("{said}");
        assert!(most <= limit, "{said}");
    }
}

/// Values of every kind that the domain has: ordinary ones, small and large ones, subnormals and zeros of both signs.
fn row_of(kind: usize, columns: usize, seed: &mut u32) -> Vec<f32> {
    let mut row: Vec<f32> = (0..columns).map(|_| noise(seed)).collect();
    match kind % 8 {
        1 => row.iter_mut().for_each(|x| *x *= 2f32.powi(-131)),
        2 => row.iter_mut().for_each(|x| *x *= 2f32.powi(61)),
        3 => row.fill(-0.0),
        4 => (0..columns)
            .step_by(97)
            .for_each(|i| row[i] = 1.9921875 * 2f32.powi(63)),
        5 => row
            .iter_mut()
            .enumerate()
            .for_each(|(i, x)| *x = [1.5, -1.5][i % 2] * 2f32.powi(20)),
        6 => row
            .iter_mut()
            .enumerate()
            .for_each(|(i, x)| *x *= 2f32.powi(i as i32 % 40 - 20)),
        _ => {}
    }
    row
}

/// The largest error of some outputs against their definition, in units of `2^-24` of the sum of the magnitudes, the largest error alone
/// among the outputs whose products are all tiny, and the least `c = d` that the bound of the decision would need for every output.
fn errors(
    weights: &[u16],
    input: &[u16],
    columns: usize,
    picks: &[(usize, usize)],
    found: impl Fn(usize, usize) -> f32 + Sync,
) -> [f64; 3] {
    let share = picks.len().div_ceil(16);
    std::thread::scope(|scope| {
        let parts: Vec<_> = picks
            .chunks(share)
            .map(|picks| {
                let found = &found;
                scope.spawn(move || {
                    let mut most = [0f64; 3];
                    for &(token, row) in picks {
                        let [sum, size] = exact(
                            &weights[row * columns..][..columns],
                            &input[token * columns..][..columns],
                        );
                        let off = (f64::from(found(token, row)) - sum).abs();
                        assert!(
                            found(token, row).is_finite() && sum.is_finite() && size.is_finite(),
                            "token {token}, row {row}"
                        );
                        let least = 2f64.powi(-149);
                        most[2] = most[2].max(off / (size * 2f64.powi(-24) + least));
                        // below this a unit of the relative bound is less than the least FP32 value
                        if size < 2f64.powi(-125) {
                            most[1] = most[1].max(off);
                        } else {
                            most[0] = most[0].max(off / size * 2f64.powi(24));
                        }
                    }
                    most
                })
            })
            .collect();
        parts
            .into_iter()
            .map(|part| part.join().unwrap())
            .fold([0f64; 3], |a, b| std::array::from_fn(|i| a[i].max(b[i])))
    })
}

/// Largest error that the sums of a matrix may have, in units of `2^-24` of the sum of the magnitudes: two a step of sixteen columns
/// and one for every slice of the chains that the sums were at first. The parts are held to the same bound.
fn bound(matrix: MatrixShare, slices: u32) -> f64 {
    f64::from(2 * matrix.columns / 16 + slices)
}

/// The bound of one of the model's matrices.
fn limit(target: Target, [rows, columns]: [u32; 2]) -> f64 {
    bound(matrix([rows, columns]), k_slices(target, columns, rows))
}

/// The sums are near their definition, and a row has the same bits alone, in every pass, at every place, beside rows without numbers and
/// from a share of the matrix.
#[test]
#[ignore = "opens card 0"]
fn the_sums_of_a_row_are_its_own() {
    let bench = Bench::new();
    for shape in SHAPES {
        let began = Instant::now();
        let (matrix, limit) = (matrix(shape), limit(bench.target, shape));
        let [rows, columns] = shape.map(|n| n as usize);
        let mut seed = shape[0] ^ shape[1];
        let weights: Vec<u16> = (0..rows * columns)
            .map(|i| match i % 4099 {
                0 => 0x427f,
                1 => 0xc27f,
                n @ 2..130 => (n as u16 - 2) | ((i as u16 & 1) << 15),
                _ => f32_to_bf16_bits(0.02 * noise(&mut seed)),
            })
            .collect();
        let tokens = 2049;
        let input: Vec<u16> = (0..tokens)
            .flat_map(|token| row_of(token, columns, &mut seed))
            .map(f32_to_bf16_bits)
            .collect();
        let bank = bench.given(&halves(&weights));
        let given = bench.given(&halves(&input));
        for (kind, &(stored, lift)) in KINDS.iter().enumerate() {
            let wide = rows * stored.bytes();
            let whole = bench.product(kind, matrix, (&bank, 0), &given, tokens);
            if stored == Stored::Sums {
                let sums = words(&whole);
                let mut said = format!("{shape:?} {lift:?}, of {limit} units:");
                for own in 0..8 {
                    let picks: Vec<_> = (own..tokens)
                        .step_by(168)
                        .flat_map(|token| {
                            (token % 29..rows).step_by(29).map(move |row| (token, row))
                        })
                        .collect();
                    let most = errors(&weights, &input, columns, &picks, |token, row| {
                        f32::from_bits(sums[token * rows + row])
                    });
                    said += &format!(" {:.2}", most[0]);
                    if most[1] > 0. {
                        said += &format!(" (tiny {:e})", most[1]);
                    }
                    assert!(most[0] <= limit, "{said}");
                    assert!(most[1] <= limit * 2f64.powi(-149), "{said}");
                }
                println!("{said}");
            }
            for tokens in [1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 1024, 2047, 2048] {
                let some = bench.product(kind, matrix, (&bank, 0), &given, tokens);
                assert!(some == whole[..tokens * wide], "{shape:?} {tokens} tokens");
            }
            // another order of the whole pass
            let order: Vec<usize> = (0..tokens).map(|i| (i * 1031 + 77) % tokens).collect();
            let turned: Vec<u16> = order
                .iter()
                .flat_map(|&token| input[token * columns..][..columns].iter().copied())
                .collect();
            let found = bench.product(
                kind,
                matrix,
                (&bank, 0),
                &bench.given(&halves(&turned)),
                tokens,
            );
            for (place, token) in order.iter().enumerate() {
                let own = &whole[token * wide..][..wide];
                assert!(
                    found[place * wide..][..wide] == *own,
                    "{shape:?} {token} at {place}"
                );
            }
            // alone, and between rows without numbers
            for token in [0, 5, 130, 2046, 2048] {
                let own = &input[token * columns..][..columns];
                let alone = bench.product(kind, matrix, (&bank, 0), &bench.given(&halves(own)), 1);
                assert!(
                    alone == whole[token * wide..][..wide],
                    "{shape:?} {token} alone"
                );
                let mut beside =
                    [vec![0x7f80; columns], own.to_vec(), vec![0x7fc0; columns]].concat();
                beside[7] = 0;
                let found =
                    bench.product(kind, matrix, (&bank, 0), &bench.given(&halves(&beside)), 3);
                assert!(
                    found[wide..2 * wide] == whole[token * wide..][..wide],
                    "{shape:?} {token}"
                );
            }
            // the shares of two and four ranks
            for ranks in [2, 4] {
                let share = MatrixShare {
                    rows: matrix.rows / ranks,
                    ..matrix
                };
                let part = wide / ranks as usize;
                for rank in 0..ranks as usize {
                    let at = rank * 2 * share.rows as usize * columns;
                    let found = bench.product(kind, share, (&bank, at), &given, 130);
                    for token in 0..130 {
                        let own = &whole[token * wide + rank * part..][..part];
                        assert!(
                            found[token * part..][..part] == *own,
                            "{shape:?} rank {rank}"
                        );
                    }
                }
            }
        }
        let sums = [0, 1].map(|kind| bench.product(kind, matrix, (&bank, 0), &given, tokens));
        let [plain, lifted] = sums.map(|bytes| words(&bytes));
        assert!(plain.len() == tokens * rows && lifted.len() == plain.len());
        let mut other = [0; 8];
        for (i, (a, b)) in plain.iter().zip(&lifted).enumerate() {
            other[i / rows % 8] += usize::from(a != b);
        }
        // the function of the model, as a product applies it to its own sums
        for (kind, sums) in [(2, &plain), (3, &lifted)] {
            let coded = bench.product(kind, matrix, (&bank, 0), &given, 300);
            let (codes, rest) = coded.as_chunks::<2>();
            assert!(rest.is_empty() && codes.len() == 300 * rows);
            for (code, sum) in codes.iter().zip(&sums[..300 * rows]) {
                let sum = f64::from(f32::from_bits(*sum));
                let code = f64::from(value(u16::from_le_bytes(*code)));
                assert!(sum.is_finite() && code.is_finite(), "{code} for {sum}");
                let want = (16. * (sum.max(0.) / 16.).tanh()).powi(2);
                assert!(
                    (code - want).abs() <= want * 1.01 / 256. + 1e-37,
                    "{code:e} for {want:e}"
                );
            }
        }
        println!(
            "{shape:?}: {other:?} of {} sums other when lifted, {:?}",
            plain.len(),
            began.elapsed()
        );
    }
}

/// The largest share of the decision's whole bound that the sums of some rows take, every one against the exact sum of the row before
/// its rounding, and for the first row the squares of the errors and of the sums.
fn with_the_rounding(
    weights: &[u16],
    before: &[f32],
    after: &[u16],
    columns: usize,
    limit: f64,
    found: impl Fn(usize, usize) -> f32 + Sync,
) -> (f64, [f64; 2]) {
    assert!(weights.len().is_multiple_of(columns) && before.len().is_multiple_of(columns));
    assert_eq!(before.len(), after.len());
    let rows = weights.len() / columns;
    let count = rows.div_ceil(16);
    let sums_of = |row: usize| {
        let own = &weights[row * columns..][..columns];
        let tokens = before.chunks(columns).zip(after.chunks(columns));
        let mut most = (0f64, [0f64; 2]);
        for (token, (before, after)) in tokens.enumerate() {
            let [mut sum, mut size, mut rounded, mut plain] = [0f64; 4];
            for ((w, x), y) in own.iter().zip(before).zip(after) {
                let w = f64::from(value(*w));
                sum += w * f64::from(*x);
                size += (w * f64::from(*x)).abs();
                rounded += (w * f64::from(value(*y))).abs();
                plain += w.abs();
            }
            let found = f64::from(found(token, row));
            assert!(found.is_finite() && sum.is_finite() && rounded.is_finite());
            assert!(size.is_finite() && plain.is_finite());
            let whole = 2f64.powi(-8) * size
                + 2f64.powi(-134) * plain
                + limit * (2f64.powi(-24) * rounded + 2f64.powi(-149));
            most.0 = most.0.max((found - sum).abs() / whole);
            if token == 0 {
                most.1 = [(found - sum).powi(2), sum * sum];
            }
        }
        most
    };
    std::thread::scope(|scope| {
        let parts: Vec<_> = (0..rows)
            .step_by(count)
            .map(|from| {
                let sums_of = &sums_of;
                scope.spawn(move || {
                    (from..(from + count).min(rows))
                        .map(sums_of)
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let all = parts.into_iter().flat_map(|part| part.join().unwrap());
        all.fold((0., [0.; 2]), |a, b| {
            (b.0.max(a.0), [a.1[0] + b.1[0], a.1[1] + b.1[1]])
        })
    })
}

/// Every matrix of the release that a prompt pass multiplies in BF16: its weights are of the domain, and the sums over its own bits are
/// near their definition.
#[test]
#[ignore = "opens card 0 and reads the BF16 matrices of NemoChonk Nano's original release, 9 GB"]
fn the_matrices_of_the_release_are_multiplied_as_they_are() {
    let bench = Bench::new();
    let place = std::path::Path::new(tenta_test_models::path("whole/release"));
    let mut files: Vec<_> = std::fs::read_dir(place)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|end| end == "safetensors"))
        .collect();
    files.sort();
    const NAMES: [&str; 11] = [
        ".attention.wq.weight",
        ".attention.wk.weight",
        ".attention.wv.weight",
        ".attention.wo_gate.weight",
        ".attention.wo.weight",
        ".ffn.ffn.w1.weight",
        ".ffn.ffn.w2.weight",
        ".shared_experts.w1.weight",
        ".shared_experts.w2.weight",
        ".routed_expert_down_proj.weight",
        ".routed_expert_up_proj.weight",
    ];
    let mut found = [0; NAMES.len()];
    let (mut subnormal, mut most) = (0, [0f64; 3]);
    let mut moved = [[0f64; 2]; NAMES.len()];
    let mut alone = [0; 3];
    // the largest share of the two bounds that a sum of the release takes
    let (mut share, mut whole) = (0f64, 0f64);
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
            let which = NAMES.iter().position(|end| name.ends_with(end));
            let (Some(which), true) = (which, name.starts_with("layers.")) else {
                continue;
            };
            let list = |key: &str| -> Vec<u64> {
                let (_, rest) = rest.split_once(key).unwrap();
                let (_, rest) = rest.split_once('[').unwrap();
                let (list, _) = rest.split_once(']').unwrap();
                list.split(',').map(|n| n.trim().parse().unwrap()).collect()
            };
            let shape: Vec<u32> = list("shape").iter().map(|&n| n as u32).collect();
            let shape = [shape[0], shape[1]];
            // the projections of the sparse attention keep their own product
            if !SHAPES.contains(&shape) || (which < 5 && shape[1] == 4096) {
                continue;
            }
            if which < 5
                && ![
                    [3072, 3072],
                    [9216, 3072],
                    [4608, 3072],
                    [1536, 3072],
                    [3072, 1536],
                ]
                .contains(&shape)
            {
                continue;
            }
            assert!(rest.contains("\"BF16\""), "{name}");
            let span = list("data_offsets");
            let mut bytes = vec![0; (span[1] - span[0]) as usize];
            file.seek(SeekFrom::Start(data + span[0])).unwrap();
            file.read_exact(&mut bytes).unwrap();
            assert!(bf16_weights_fit(&bytes), "{name}");
            found[which] += 1;
            let weights: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            let small = weights
                .iter()
                .filter(|w| (1..128).contains(&(**w & 0x7fff)))
                .count();
            subnormal += small;
            let (matrix, limit) = (matrix(shape), limit(bench.target, shape));
            let [rows, columns] = shape.map(|n| n as usize);
            let mut seed = which as u32 + 40 * found[which];
            // two ordinary rows, one of wide range, one of large values and one near the least, as the card rounds them
            let rows_given: Vec<f32> = [0, 7, 6, 2, 1]
                .iter()
                .flat_map(|&kind| row_of(kind, columns, &mut seed))
                .collect();
            let (input, raised) = bench.rounded(&rows_given, columns, &[0; 5]);
            assert_eq!(raised, [0; 5], "{name}");
            let (bank, given) = (bench.given(&bytes), bench.given(&halves(&input)));
            let sums = words(&bench.product(1, matrix, (&bank, 0), &given, 5));
            // every sum of the matrix
            let picks: Vec<_> = (0..5)
                .flat_map(|token| (0..rows).map(move |row| (token, row)))
                .collect();
            let own = errors(&weights, &input, columns, &picks, |token, row| {
                f32::from_bits(sums[token * rows + row])
            });
            assert!(own[0] <= limit, "{name}: {own:?}");
            assert!(own[1] <= limit * 2f64.powi(-149), "{name}: {own:?}");
            assert!(own[2] <= limit, "{name}: {own:?}");
            share = share.max(own[2] / limit);
            // the whole bound of the decision for every sum of every row, and what the one rounding moves an ordinary row
            let (taken, [off, size]) = with_the_rounding(
                &weights,
                &rows_given,
                &input,
                columns,
                limit,
                |token, row| f32::from_bits(sums[token * rows + row]),
            );
            assert!(taken <= 1., "{name}: {taken} of the whole bound");
            whole = whole.max(taken);
            moved[which] = [moved[which][0] + off, moved[which][1] + size];
            // rows of one value and zeros give every weight back, to the bit but for the sign of a zero
            for from in (0..columns).step_by(1024) {
                let count = (columns - from).min(1024);
                let mut ones = vec![0_u16; count * columns];
                (0..count).for_each(|token| ones[token * columns + from + token] = 0x3f80);
                let ones = bench.given(&halves(&ones));
                let back = bench.product(1, matrix, (&bank, 0), &ones, count);
                assert_eq!(back.len(), 4 * rows * count);
                for (token, own) in back.chunks(4 * rows).enumerate() {
                    for (row, word) in own.as_chunks::<4>().0.iter().enumerate() {
                        let weight = weights[row * columns + from + token];
                        let found = f32::from_le_bytes(*word);
                        assert!(
                            found == value(weight),
                            "{name}: row {row}, column {}",
                            from + token
                        );
                    }
                }
            }
            most = std::array::from_fn(|i| most[i].max(own[i]));
            if small > 0 {
                let [all, tiny] = bench.small_weights_alone(matrix, &weights, name);
                alone = [alone[0] + 1, alone[1] + all, alone[2] + tiny];
            }
        }
    }
    println!("at most {share:.4} of the bound of a product, {whole:.4} of that with the rounding");
    println!("matrices {found:?}, {subnormal} subnormal weights, at most {most:?}");
    for (name, [off, size]) in NAMES.iter().zip(moved) {
        println!(
            "{name}: a rounded row moves the sums by {:.3} %",
            100. * (off / size).sqrt()
        );
    }
    assert_eq!(found, [32, 32, 32, 32, 32, 4, 4, 28, 28, 28, 28]);
    assert_eq!(subnormal, 150_445);
    println!(
        "{alone:?}: matrices of their subnormal weights alone, sums, and those below the normal FP32 values"
    );
    assert_eq!(alone[0], 26);
}

/// **Diagnostic**: the time of every product of a pass beside that of the exact plan, and that of the rounding.
#[test]
#[ignore = "opens card 0"]
fn the_time_of_the_products() {
    let bench = Bench::new();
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
    for shape in SHAPES {
        let matrix = matrix(shape);
        let [rows, columns] = shape.map(|n| n as usize);
        let mut seed = 7;
        let weights: Vec<u16> = (0..rows * columns)
            .map(|_| f32_to_bf16_bits(0.02 * noise(&mut seed)))
            .collect();
        let bank = bench.given(&halves(&weights));
        for tokens in [128, 512, 2048] {
            let wide: Vec<u8> = (0..tokens * columns)
                .flat_map(|_| noise(&mut seed).to_le_bytes())
                .collect();
            let wide = bench.given(&wide);
            let input = bench.card.alloc(2 * tokens * columns).unwrap();
            let raised = bench.card.alloc(4 * tokens).unwrap();
            let out = bench.card.alloc(4 * tokens * rows).unwrap();
            let sizes = [wide.len(), input.len(), raised.len()];
            let grid = nano_bf16_rows_grid(tokens, columns, sizes).unwrap();
            let args = [
                Arg::Ptr(&wide),
                Arg::Ptr(&input),
                Arg::Ptr(&raised),
                Arg::U32(columns as u32),
            ];
            let round = median(&|| bench.round.launch(&grid, &args, None).unwrap());
            let sizes = [bank.len(), input.len(), out.len()];
            let own = nano_bf16_grid(matrix, tokens, sizes, Stored::Sums).unwrap();
            let [n, k, m, part] = nano_bf16_words(matrix, tokens as u32).unwrap();
            let args = [
                Arg::Ptr(&bank),
                Arg::Ptr(&input),
                Arg::Ptr(&out),
                Arg::U32(n),
                Arg::U32(k),
                Arg::U32(m),
                Arg::U32(part),
            ];
            let work = (rows * columns * tokens) as f64;
            let mut line = format!("{shape:?} {tokens}: round {round:.3}");
            for (form, product) in KINDS.iter().zip(&bench.products) {
                let time = median(&|| product.launch(&own, &args, None).unwrap());
                line += &format!(", {:?} {time:.3} ms ({:.1} T)", form, work / time / 1e9);
            }
            let blocks = (tokens as u32).div_ceil(TOKENS_A_BLOCK);
            for stripe in [2, 4, 8, 16].into_iter().filter(|&n| n <= blocks) {
                let other = LaunchConfig {
                    grid: [stripe, own.grid[1], blocks.div_ceil(stripe)],
                    ..own
                };
                let time = median(&|| bench.products[1].launch(&other, &args, None).unwrap());
                line += &format!(", stripe {stripe} {time:.3}");
            }
            let sizes = [bank.len() as u64, wide.len() as u64, out.len() as u64];
            let axes = [rows as u32, tokens as u32];
            let (kernel, grid) =
                prefill_product(bench.target, 30, columns as u32, axes, sizes, false).unwrap();
            let exact = bench
                .modules
                .load(&bench.card, &kernel.descriptor, &kernel.image)
                .unwrap();
            let args = [
                Arg::Ptr(&bank),
                Arg::Ptr(&wide),
                Arg::Ptr(&out),
                Arg::U32(axes[0]),
                Arg::U32(axes[1]),
            ];
            let time = median(&|| exact.launch(&grid, &args, None).unwrap());
            println!(
                "{line}, exact plan {time:.3} ms ({:.1} T)",
                work / time / 1e9
            );
        }
    }
}
