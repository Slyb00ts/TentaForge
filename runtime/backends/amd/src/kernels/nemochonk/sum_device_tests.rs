// =============================================================================
// File: sum_device_tests.rs
// Description: The longest sums of Nano's BF16 products on made inputs, against exact sums and the exact FP32 products.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::sum_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================
//! **Why made inputs.** A sum of random terms hides what a matrix unit drops. Here one large term stands beside thousands that are
//! as small as its last place, so a unit that cuts a term to the place of the largest one loses a part of every one of them.
//!
//! **The reference** is the sum of the rounded activations by the stored weights in FP64. Every product has sixteen bits, and with the
//! exponents used here a whole sum is exact in FP64 but for the rows over a spread of exponents, where it is off by far less than
//! any bound.

use super::matrix_device_tests::{
    Digits, Faults, cut_halves, digit, expert_answers, floats, grouped_rows, halves_of, laid,
    nearest_half, read, runner, storage,
};
use super::plan::{Lines, ProductMatrix, Sheet, TILE_LIMIT, TILE_RECORD, over_rows};
use super::plan_tests::Noise;
use crate::kernels::qwen::DispatchRunner;

/// Half a last place of a one in FP32.
const U: f64 = 1. / 16_777_216.;
/// The terms beside the large one, in its last places.
const TERMS: [f32; 9] = [
    127. / 128.,
    31. / 128.,
    0.5,
    129. / 256.,
    127. / 256.,
    129. / 128.,
    255. / 128.,
    1.5,
    63. / 256.,
];
const ROWS: usize = 128;
/// What a span of 32 columns may lose in the unit, in parts of `2^-24` of the summed sizes: measured, and rounded up.
const SPAN_LOSS: f64 = 12.;

fn power(of: i32) -> f32 {
    2_f64.powi(of) as f32
}

/// How far a sum of the BF16 matrices may be from the exact one: two roundings a step of sixteen columns and one more, as parts
/// of the summed sizes. Below the normal numbers a part of the sizes says nothing, since a last place is `2^-149` there whatever
/// the number. So the other bound is what a chain of one FMA a column may lose, half such a place each. It is set before any
/// measurement, and a unit that takes small products for zero does not hold it on the rows used here.
fn allowed(columns: usize, size: f64) -> f64 {
    ((2 * columns / 16 + 1) as f64 * U * size).max(columns as f64 * 2_f64.powi(-150))
}

/// The same for the experts, as their note has it: eight for the unit and one a block. One span alone may lose more than eight
/// (`SPAN_LOSS`), so this is a budget for the whole sum and not for its parts.
fn allowed_by_experts(columns: usize, size: f64) -> f64 {
    let blocks = (columns / 32) as f64;
    (8. + blocks) * U * size + blocks * 2_f64.powi(-150)
}

/// The exact sum of a token row by a matrix row, and that of the sizes.
fn exact(token: &[f32], weights: &[f32]) -> (f64, f64) {
    let parts = token.iter().zip(weights);
    parts.fold((0., 0.), |(sum, size), (a, w)| {
        let part = f64::from(*a) * f64::from(*w);
        (sum + part, size + part.abs())
    })
}

/// The exact FP32 products' sums of whole token rows, token behind token. They take whole runs of 256 columns.
fn ordered(
    runner: &mut DispatchRunner,
    matrix: ProductMatrix,
    tokens: &[f32],
    activated: bool,
) -> Vec<f32> {
    let count = tokens.len() / matrix.columns;
    let (_held, from) = laid(runner, tokens, matrix.columns, 0);
    let out = runner.allocate_device((count * matrix.rows * 4) as u64);
    let out = out.unwrap();
    let to = Lines {
        first: out.va(),
        stride: matrix.rows,
    };
    let table = runner.allocate_device((TILE_LIMIT * TILE_RECORD * 4) as u64);
    let mut table = table.unwrap();
    let mut sheet = Sheet::at(table.va());
    let plan = over_rows(&mut sheet, &[matrix], count, from, to, activated);
    table.write(0, &sheet.bytes()).unwrap();
    runner.submit(&[plan.unwrap().unwrap()]).unwrap();
    floats(&read(runner, &out, count * matrix.rows * 4))
}

/// The sums of [`grouped_rows`] and the token rows it noted.
fn grouped(
    runner: &mut DispatchRunner,
    matrix: ProductMatrix,
    tokens: &[f32],
    activated: bool,
) -> (Vec<f32>, Vec<usize>) {
    let count = tokens.len() / matrix.columns;
    let (_held, from) = laid(runner, tokens, matrix.columns, 0);
    let out = runner.allocate_device((count * matrix.rows * 4) as u64);
    let out = out.unwrap();
    let to = Lines {
        first: out.va(),
        stride: matrix.rows,
    };
    let mut faults = Faults::of(runner, count);
    let plan = grouped_rows(matrix, count, from, to, activated, faults.va());
    runner.submit(&[plan]).unwrap();
    let sums = floats(&read(runner, &out, count * matrix.rows * 4));
    (sums, faults.take())
}

/// The largest distance of some sums from the exact ones, as a part of `2^-24` of the sizes and of what is allowed, and the row and the
/// kind it has. `lean` is the mean of the distances towards zero, in the same unit.
#[derive(Clone, Copy, Default)]
struct Worst {
    size: f64,
    part: f64,
    lean: f64,
    kind: &'static str,
}

fn worst_of(
    sums: &[f32],
    tokens: &[(&'static str, Vec<f32>)],
    weights: &[f32],
    bound: impl Fn(f64) -> f64,
) -> Vec<Worst> {
    let columns = tokens[0].1.len();
    let rows = weights.len() / columns;
    assert!(rows > 0 && weights.len() == rows * columns);
    assert!(tokens.iter().all(|(_, token)| token.len() == columns));
    assert_eq!(sums.len(), tokens.len() * rows);
    let mut kinds: Vec<Worst> = Vec::new();
    for (at, (kind, token)) in tokens.iter().enumerate() {
        if kinds.last().is_none_or(|last| last.kind != *kind) {
            kinds.push(Worst {
                kind,
                ..Worst::default()
            });
        }
        let worst = kinds.last_mut().unwrap();
        let share = tokens.iter().filter(|(other, _)| other == kind).count() * rows;
        for (row, weights) in weights.chunks_exact(columns).enumerate() {
            let (sum, size) = exact(token, weights);
            let card = f64::from(sums[at * rows + row]);
            // a maximum passes over a NaN, so every number is looked at before it is taken into one
            assert!(
                card.is_finite() && sum.is_finite() && size.is_finite(),
                "{kind}, token row {at}, matrix row {row}: {card:e}, exact {sum:e}, sizes {size:e}"
            );
            if size == 0. {
                assert_eq!(card, 0., "{kind}, token row {at}, matrix row {row}");
                continue;
            }
            let allowed = bound(size);
            assert!(allowed.is_finite() && allowed > 0.);
            let error = card - sum;
            worst.size = worst.size.max(error.abs() / (U * size));
            worst.part = worst.part.max(error.abs() / allowed);
            worst.lean -= error * sum.signum() / (U * size) / share as f64;
        }
    }
    kinds
}

fn told(what: &str, kinds: &[Worst]) {
    for Worst {
        size,
        part,
        lean,
        kind,
    } in kinds
    {
        println!(
            "{what:<28} {kind:<34} {size:>9.1} x 2^-24 of the sizes, {part:>7.3} of the bound, {lean:>8.1} towards zero"
        );
    }
}

const SIGNS: [fn(usize) -> f32; 3] = [|_| 1., |_| -1., |at| if at % 2 == 0 { 1. } else { -1. }];

/// Token rows for [`weights_beside_a_one`], rows of one kind together.
fn tokens_beside_a_one(columns: usize, noise: &mut Noise) -> Vec<(&'static str, Vec<f32>)> {
    let mut all = Vec::new();
    let small = |sign: fn(usize) -> f32, by: i32| {
        (0..columns)
            .map(|at| sign(at) * power(by))
            .collect::<Vec<_>>()
    };
    let places = [
        ("a one in the first column", 0),
        ("a one in the sixteenth", 15),
        ("a one in the middle", columns / 2),
        ("a one in the last column", columns - 1),
    ];
    for (kind, place) in places {
        for (sign, by) in SIGNS
            .iter()
            .flat_map(|sign| (-25..=-22).map(move |by| (*sign, by)))
        {
            for one in [1., -1.] {
                let mut row = small(sign, by);
                row[place] = one;
                all.push((kind, row));
            }
        }
    }
    for (sign, by) in SIGNS
        .iter()
        .flat_map(|sign| (-25..=-22).map(move |by| (*sign, by)))
    {
        let mut row = small(sign, by);
        (row[0], row[columns - 1]) = (1., -1.);
        all.push(("two ones that cancel", row));
    }
    for sign in SIGNS {
        for up in [false, true] {
            let stairs = (0..columns).map(|at| {
                let step = if up { columns - 1 - at } else { at };
                sign(at) * power(-((step * 24 / columns) as i32))
            });
            all.push(("sizes in stairs", stairs.collect()));
        }
    }
    for _ in 0..16 {
        let row = (0..columns).map(|_| {
            let size = (128 + noise.next() % 128) as f32 / 128.;
            let sign = if noise.next().is_multiple_of(2) {
                1.
            } else {
                -1.
            };
            sign * size * power(-((noise.next() % 25) as i32))
        });
        all.push(("random over 2^24", row.collect()));
    }
    for _ in 0..16 {
        let row = noise
            .row(columns, 3.)
            .into_iter()
            .map(|v| nearest_half(v).unwrap());
        all.push(("random of one size", row.collect()));
    }
    all
}

/// A one wherever a token row may have its own. Beside it the first half of the rows has the terms in turn, each row starting with
/// another one. Their losses partly cancel, so the next rows repeat a single term, which every addition treats alike. The last rows
/// are random.
fn weights_beside_a_one(columns: usize, noise: &mut Noise) -> Vec<f32> {
    let mut all = Vec::with_capacity(ROWS * columns);
    for row in 0..ROWS {
        for at in 0..columns {
            let random = (128 + noise.next() % 128) as f32 / 128.;
            all.push(match at {
                _ if [0, 15, columns / 2, columns - 1].contains(&at) => 1.,
                _ if row >= 120 => random,
                _ if row >= 64 => TERMS[row % TERMS.len()],
                _ => TERMS[(at + row) % TERMS.len()],
            });
        }
    }
    all
}

/// **What one span loses in the unit**, two steps of sixteen columns from `+0`, with a one in each of its columns in turn beside terms of
/// every size near its last place. Both programs start every span anew, so this is all that the unit itself can add to a sum. It
/// is a measurement over these inputs and no proof for others.
#[test]
#[ignore = "opens /dev/kfd, the R9700, under the card's lock"]
fn a_span_of_the_unit_loses_little_beside_a_one() {
    let mut runner = runner();
    let mut noise = Noise(0x10_47);
    // the second span is zeros, which the addition behind it leaves as it is
    let mut weights = Vec::with_capacity(ROWS * 64);
    for row in 0..ROWS {
        for at in 0..64 {
            weights.push(match row {
                _ if at >= 32 => 0.,
                0..72 => TERMS[row % 9],
                72..99 => TERMS[(at + row) % 9],
                _ => (128 + noise.next() % 128) as f32 / 128.,
            });
        }
    }
    let held = cut_halves(&mut runner, &weights);
    let mut tokens = Vec::new();
    for place in 0..32 {
        for (sign, by) in SIGNS
            .iter()
            .flat_map(|sign| (-27..=-20).map(move |by| (*sign, by)))
        {
            let row = (0..64).map(|at| match at {
                _ if at == place => 1.,
                0..32 => sign(at) * power(by),
                _ => 0.,
            });
            tokens.push(("a one in each column in turn", row.collect::<Vec<_>>()));
        }
    }
    let values = tokens
        .iter()
        .flat_map(|(_, row)| row)
        .copied()
        .collect::<Vec<_>>();
    let matrix = halves_of(&held, ROWS, 64);
    let (sums, noted) = grouped(&mut runner, matrix, &values, false);
    assert_eq!(noted, [0; 0]);
    let kinds = worst_of(&sums, &tokens, &weights, |size| SPAN_LOSS * U * size);
    told("one span", &kinds);
    assert!(kinds.iter().all(|worst| worst.part <= 1.));
}

/// **The long sums of the BF16 matrices keep to their bound** on rows that are made to lose the most, from 128 columns on. The
/// release has none below 768. With 64 columns the bound is smaller than what one span may lose, so they are shown and not held.
#[test]
#[ignore = "opens /dev/kfd, the R9700, under the card's lock"]
fn long_sums_of_the_matrices_keep_to_their_bound() {
    let mut runner = runner();
    let mut noise = Noise(0x10_45);
    let mut broken = Vec::new();
    for columns in [64, 128, 256, 768, 1536, 3072, 4096, 12288] {
        let weights = weights_beside_a_one(columns, &mut noise);
        let tokens = tokens_beside_a_one(columns, &mut noise);
        let values = tokens
            .iter()
            .flat_map(|(_, row)| row)
            .copied()
            .collect::<Vec<_>>();
        let held = cut_halves(&mut runner, &weights);
        let matrix = halves_of(&held, ROWS, columns);
        let (sums, noted) = grouped(&mut runner, matrix, &values, false);
        assert_eq!(noted, [0; 0]);
        let bound = |size| allowed(columns, size);
        let kinds = worst_of(&sums, &tokens, &weights, bound);
        told(&format!("BF16, {columns} columns"), &kinds);
        if columns >= 256 {
            let known = ordered(&mut runner, matrix, &values, false);
            told(
                &format!("exact, {columns} columns"),
                &worst_of(&known, &tokens, &weights, bound),
            );
        }
        let past = kinds
            .iter()
            .filter(|worst| worst.part > 1. && columns >= 128);
        broken.extend(past.map(|worst| {
            format!(
                "{columns} columns, {}: {:.2} of the bound",
                worst.kind, worst.part
            )
        }));
    }
    assert!(broken.is_empty(), "{broken:#?}");
}

/// **The same where every product lies at FP32's last place, `2^-149`**, with both factors normal, with activations below BF16's normal
/// numbers and with such weights.
#[test]
#[ignore = "opens /dev/kfd, the R9700, under the card's lock"]
fn long_sums_below_the_normal_numbers_keep_to_their_bound() {
    let mut runner = runner();
    let mut broken = Vec::new();
    for columns in [256, 768, 1536, 3072, 4096, 12288] {
        // the sizes of both sides, and whether the activations or the weights are the whole numbers
        for (what, weight, token, whole) in [
            ("both factors normal", -75, -74, None),
            ("small activations", -16, -133, Some(true)),
            ("small weights", -133, -16, Some(false)),
        ] {
            let term = |at: usize, wholes: bool| match wholes {
                true => [1_f32, 2., 3., 5., 7., 11., 1., 13.][at % 8],
                false => TERMS[at % TERMS.len()],
            };
            let weights = (0..ROWS * columns)
                .map(|at| term(at / columns + at % columns, whole == Some(false)) * power(weight))
                .collect::<Vec<_>>();
            let rows = SIGNS.iter().flat_map(|sign| {
                (0..8).map(move |turn| {
                    let row = (0..columns).map(|at| {
                        let own = match whole {
                            Some(true) => term(at * 3 + turn, true),
                            _ => power(turn as i32 % 4 - 2),
                        };
                        sign(at) * own * power(token)
                    });
                    (what, row.collect::<Vec<_>>())
                })
            });
            let tokens = rows.collect::<Vec<_>>();
            let values = tokens
                .iter()
                .flat_map(|(_, row)| row)
                .copied()
                .collect::<Vec<_>>();
            assert!(
                values
                    .iter()
                    .chain(&weights)
                    .all(|v| v.to_bits() & 0xffff == 0 && *v != 0.)
            );
            let held = cut_halves(&mut runner, &weights);
            let matrix = halves_of(&held, ROWS, columns);
            let (sums, noted) = grouped(&mut runner, matrix, &values, false);
            assert_eq!(noted, [0; 0]);
            let bound = |size| allowed(columns, size);
            let kinds = worst_of(&sums, &tokens, &weights, bound);
            told(&format!("BF16, {columns} columns"), &kinds);
            let known = ordered(&mut runner, matrix, &values, false);
            told(
                &format!("exact, {columns} columns"),
                &worst_of(&known, &tokens, &weights, bound),
            );
            // zeros for all products would not pass
            let passes = tokens.iter().all(|(_, token)| {
                let size = exact(token, &weights[..columns]).1;
                size <= allowed(columns, size)
            });
            assert!(!passes, "{columns} columns, {what}");
            broken.extend(kinds.iter().filter(|worst| worst.part > 1.).map(|worst| {
                format!(
                    "{columns} columns, {}: {:.2} of the bound",
                    worst.kind, worst.part
                )
            }));
        }
    }
    assert!(broken.is_empty(), "{broken:#?}");
}

/// **An activation below BF16's normal numbers is the nearest such number**, of two as near the even one, in both programs that
/// round. A weight of one shows every value of the matrices' program. The experts' up program shows its own through the largest scale,
/// whose activated answers have to be those of the values the host has rounded. The sign of a zero cannot be seen: a sum starts from
/// `+0`, and a zero of either sign leaves it there.
#[test]
#[ignore = "opens /dev/kfd, the R9700, under the card's lock"]
fn activations_below_the_normal_numbers_are_rounded_to_the_nearest_even() {
    let mut runner = runner();
    let lows = [0_u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff];
    let values = (0..129_u32).flat_map(|high| lows.map(|low| f32::from_bits(high << 16 | low)));
    let values = values.flat_map(|v| [v, -v]).collect::<Vec<_>>();
    // a value a token row, in the first column
    let row = |columns: usize, value: f32| {
        let mut row = vec![0.; columns];
        row[0] = value;
        row
    };
    let rows = |columns: usize, all: &[f32]| {
        let rows = all.iter().flat_map(|value| row(columns, *value));
        rows.collect::<Vec<_>>()
    };
    let held = cut_halves(&mut runner, &vec![1.; ROWS * 64]);
    let matrix = halves_of(&held, ROWS, 64);
    let (sums, noted) = grouped(&mut runner, matrix, &rows(64, &values), false);
    assert_eq!(noted, [0; 0]);
    let mut small = 0;
    for (value, sums) in values.iter().zip(sums.as_chunks::<ROWS>().0) {
        let want = nearest_half(*value).unwrap();
        small += usize::from(want.is_subnormal());
        assert!(
            sums.iter().all(|sum| *sum == want),
            "{:#x}",
            value.to_bits()
        );
    }
    // 1.0 under code 252
    let one = Digits {
        columns: 256,
        digits: vec![2; 256 * 256],
        scales: vec![252; 256 * 8],
    };
    let one = one.stored();
    let positive = values.iter().copied().filter(|v| v.is_sign_positive());
    let positive = positive.collect::<Vec<_>>();
    let even = positive
        .iter()
        .map(|v| nearest_half(*v).unwrap())
        .collect::<Vec<_>>();
    let (own, noted) = expert_answers(&mut runner, &one, &rows(256, &positive), true);
    let (want, _) = expert_answers(&mut runner, &one, &rows(256, &even), true);
    assert_eq!(noted, [0; 0]);
    assert!(
        own.iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    let mut kinds = want
        .as_chunks::<256>()
        .0
        .iter()
        .map(|row| row[0].to_bits())
        .collect::<Vec<_>>();
    kinds.dedup();
    println!(
        "{small} of {} answers below the normal numbers; the experts tell {} of 130 values apart",
        values.len(),
        kinds.len()
    );
    assert!(kinds.len() > 100);
}

/// **The sums of the experts keep to their bound** where blocks that follow each other have far scales, where two large blocks
/// cancel, and where a large value stands beside small ones within a step.
#[test]
#[ignore = "opens /dev/kfd, the R9700, under the card's lock"]
fn long_sums_of_the_experts_keep_to_their_bound() {
    const LINES: usize = 256;
    const LARGE: u8 = 157;
    let mut runner = runner();
    let mut noise = Noise(0x10_46);
    let mut broken = Vec::new();
    for columns in [768, 4096] {
        let blocks = columns / 32;
        let mut matrix = Digits {
            columns,
            digits: Vec::with_capacity(LINES * columns),
            scales: Vec::with_capacity(LINES * blocks),
        };
        let places = [0, blocks / 2, blocks - 1];
        let mut lines = Vec::new();
        for gap in [0, 8, 16, 23, 24, 30] {
            for sign in 0..3 {
                for at in 0..3 {
                    lines.push((gap, sign, places[at], None));
                    lines.push((gap, sign, places[at], Some(places[(at + 1) % 3])));
                }
            }
        }
        for line in 0..LINES {
            let made = lines.get(line).copied();
            for block in 0..blocks {
                let large = made
                    .is_none_or(|(_, _, first, second)| block == first || Some(block) == second);
                matrix.scales.push(match made {
                    Some((gap, ..)) if !large => LARGE - gap,
                    Some(_) => LARGE,
                    None if line >= LINES - 28 && line % 2 == 0 => LARGE,
                    None => LARGE - (noise.next() % 31) as u8,
                });
                for at in 0..32 {
                    matrix.digits.push(match made {
                        // a second large block takes the first one back
                        Some((.., second)) if large => 2 | u8::from(Some(block) == second) << 3,
                        Some((_, sign, ..)) => {
                            let size = [1, 2, 3, 4, 5, 6, 7][(at + block + line) % 7];
                            size | u8::from(sign == 1 || sign == 2 && at % 2 == 1) << 3
                        }
                        // one digit in the whole row
                        None if line >= LINES - 28 => {
                            let size = [1, 2, 3, 4, 5, 6, 7][line % 7];
                            size | u8::from(line % 4 >= 2 && at % 2 == 1) << 3
                        }
                        None => noise.next() as u8 & 15,
                    });
                }
            }
        }
        let mut tokens = Vec::new();
        for turn in 0..9 {
            let row = (0..columns).map(|at| TERMS[(at + turn) % 9]);
            tokens.push(("near sizes", row.collect::<Vec<_>>()));
        }
        for (by, term) in (20..=26).flat_map(|by| TERMS.map(|term| (by, term))) {
            for sign in SIGNS {
                let row = (0..columns).map(|at| match at % 32 {
                    0 => 1.,
                    _ => sign(at) * term * power(-by),
                });
                tokens.push(("a one and one term in every block", row.collect::<Vec<_>>()));
            }
        }
        for by in [7, 12, 20, 23, 24] {
            for sign in SIGNS {
                let row = (0..columns).map(|at| match at % 32 {
                    0 => 1.,
                    _ => sign(at) * TERMS[at % 9] * power(-by),
                });
                tokens.push(("a one in every block", row.collect::<Vec<_>>()));
            }
        }
        for _ in 0..8 {
            let row = noise
                .row(columns, 3.)
                .into_iter()
                .map(|v| nearest_half(v).unwrap());
            tokens.push(("random", row.collect()));
        }
        let weights = matrix
            .digits
            .iter()
            .enumerate()
            .map(|(at, own)| digit(*own) * power(i32::from(matrix.scales[at / 32]) - 127));
        let weights = weights.collect::<Vec<_>>();
        let values = tokens
            .iter()
            .flat_map(|(_, row)| row)
            .copied()
            .collect::<Vec<_>>();
        let stored = matrix.stored();
        let (sums, noted) = expert_answers(&mut runner, &stored, &values, false);
        assert_eq!(noted, [0; 0]);
        let bound = |size| allowed_by_experts(columns, size);
        let kinds = worst_of(&sums, &tokens, &weights, bound);
        told(&format!("BF16 experts, {columns}"), &kinds);
        let mut held = runner
            .allocate_device(stored.bytes.len() as u64 + 256)
            .unwrap();
        held.write(0, &stored.bytes).unwrap();
        let shape = ProductMatrix {
            storage: storage(39),
            ..halves_of(&held, LINES, columns)
        };
        let known = ordered(&mut runner, shape, &values, false);
        told(
            &format!("exact experts, {columns}"),
            &worst_of(&known, &tokens, &weights, bound),
        );
        broken.extend(kinds.iter().filter(|worst| worst.part > 1.).map(|worst| {
            format!(
                "{columns} columns, {}: {:.2} of the bound",
                worst.kind, worst.part
            )
        }));
    }
    assert!(broken.is_empty(), "{broken:#?}");
}

/// **What the exact products hide.** Their activation makes 256 of a sum that is `+inf` and 0 of one that is `-inf`, so a down product
/// behind it has a finite answer and the host, which looks at that answer, sees nothing. A sum that is no number stays none. The BF16
/// programs note all three before the activation.
#[test]
#[ignore = "opens /dev/kfd, the R9700, under the card's lock"]
fn the_exact_activation_hides_an_infinite_sum() {
    let mut runner = runner();
    let large = power(100);
    let held = cut_halves(&mut runner, &vec![large; ROWS * 256]);
    let matrix = halves_of(&held, ROWS, 256);
    let mut values = vec![large; 256];
    values.extend([-large; 256]);
    values.extend([0.; 255]);
    values.push(f32::NAN);
    values.extend([1e-30; 256]);
    let plain = ordered(&mut runner, matrix, &values, false);
    let up = ordered(&mut runner, matrix, &values, true);
    let row = |all: &[f32], at: usize| all[at * ROWS..][..ROWS].to_vec();
    assert!(row(&plain, 0).iter().all(|v| *v == f32::INFINITY));
    assert!(row(&plain, 1).iter().all(|v| *v == f32::NEG_INFINITY));
    assert_eq!(row(&up, 0), [256.; ROWS]);
    assert_eq!(row(&up, 1), [0.; ROWS]);
    assert!(
        row(&plain, 2)
            .iter()
            .chain(&row(&up, 2))
            .all(|v| v.is_nan())
    );
    assert!(row(&up, 3).iter().all(|v| v.is_finite()));
    for activated in [false, true] {
        assert_eq!(
            grouped(&mut runner, matrix, &values, activated).1,
            [0, 1, 2]
        );
    }
}
