// =============================================================================
// File: tests.rs
// Description: The tower's kernels between its products against their definitions, block by block on the host.
// Example: cargo test -p tenta-backend-nvidia nano_tower
// =============================================================================

use super::super::interpreter::{Memory, run};
use super::super::pair_product::pair_code;
use super::*;
use TowerRows::{Exact, Halves, Panels};

const TARGETS: [Target; 3] = [Target::Sm86, Target::Sm89, Target::Sm121a];
const FORMS: [TowerRows; 3] = [Exact, Halves, Panels];
const HIDDEN: usize = TOWER_HIDDEN as usize;
const EPSILON: f32 = 1e-5;

/// Reproducible values of several magnitudes.
struct Noise(u64);

impl Noise {
    fn values(&mut self, count: usize) -> Vec<f32> {
        let mut value = || {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            let unit = (self.0 >> 40) as f32 / (1 << 24) as f32 - 0.5;
            unit * [0.02, 1.0, 1.0, 9.0][(self.0 & 3) as usize]
        };
        (0..count).map(|_| value()).collect()
    }
}

const fn noise() -> Noise {
    Noise(0x9e37_79b9_7f4a_7c15)
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let words = bytes.as_chunks::<4>().0;
    words.iter().map(|&word| f32::from_le_bytes(word)).collect()
}

fn halves(bytes: &[u8]) -> Vec<f64> {
    let words = bytes.as_chunks::<2>().0;
    let value = |&word| f64::from(tenta_quant::fp16_to_f32(u16::from_le_bytes(word)));
    words.iter().map(value).collect()
}

/// Sums of a product over `form` that join to `values`, and what they join to.
fn sums(form: TowerRows, values: &[f32], columns: usize) -> (Vec<u8>, Vec<f64>) {
    if form.parts() == 1 {
        return (
            bytes(values),
            values.iter().copied().map(f64::from).collect(),
        );
    }
    let (mut lines, mut joined) = (Vec::new(), Vec::new());
    for row in values.chunks_exact(columns) {
        let low: Vec<f32> = row.iter().rev().map(|value| value * 0.3).collect();
        lines.extend(bytes(row));
        lines.extend(bytes(&low));
        let join = |(&high, &low): (&f32, &f32)| f64::from(low.mul_add(1.0 / 2048.0, high));
        joined.extend(row.iter().zip(&low).map(join));
    }
    (lines, joined)
}

/// What the first `rows` rows of `columns` for the products over `form` hold.
fn held(form: TowerRows, bytes: &[u8], [rows, columns]: [usize; 2]) -> Vec<f64> {
    assert_eq!(bytes.len(), form.bytes(rows, columns));
    match form {
        Exact => floats(bytes).into_iter().map(f64::from).collect(),
        Halves => bytes
            .chunks_exact(4 * columns)
            .flat_map(|row| {
                let own = halves(row);
                (0..columns).map(move |c| own[c] + own[columns + c] / 2048.0)
            })
            .collect(),
        Panels => (0..rows * columns)
            .map(|i| {
                let (row, c) = (i / columns, i % columns);
                let stage = &bytes[(row / 64 * (columns / 64) + c / 64) * VALUES_STAGE as usize..];
                let part =
                    |part| f64::from(stage[pair_code(2 * (row % 64) + part, c % 64)].cast_signed());
                let scale = &stage[PANEL_CODES as usize + 8 * (row % 64) + 4 * (c / 32 % 2)..];
                let scale = f32::from_le_bytes(scale[..4].try_into().unwrap());
                (256.0 * part(0) + part(1)) * f64::from(scale)
            })
            .collect(),
    }
}

/// Hold rows to `want`: the exact ones to a few roundings, two parts of FP16 to 21 bits, codes to half a step of their
/// block beside that.
fn holds(form: TowerRows, rows: &[u8], want: &[f64], columns: usize, case: &str) {
    let own = held(form, rows, [want.len() / columns, columns]);
    assert_eq!(own.len(), want.len(), "{case}");
    for (at, (own, want)) in own.chunks(32).zip(want.chunks(32)).enumerate() {
        let most = want
            .iter()
            .fold(0.0_f64, |most, value| most.max(value.abs()));
        let step = match form {
            // an exponential multiplies the rounding of its argument by it, where the answer is already small
            Exact => 1e-10,
            Halves => 3e-8,
            Panels => 0.501 * most / 32639.0,
        };
        for (own, want) in own.iter().zip(want) {
            let slack = 2e-6 * want.abs() + step;
            assert!(
                (own - want).abs() <= slack,
                "{case} block {at}: {own} for {want}"
            );
        }
    }
}

/// Run a kernel over `rows` rows of `columns`.
fn launch(kernel: &PtxKernel, [rows, columns]: [usize; 2], args: &[u64], memory: &mut Memory) {
    let grid = tower_grid(rows as u32, columns as u32).unwrap();
    run(kernel, &grid, args, memory);
}

#[test]
fn every_kernel_builds_for_every_card() {
    let mut names = std::collections::HashSet::new();
    for target in TARGETS {
        names.clear();
        let mut built = Vec::new();
        for from in FORMS {
            built.push(norm(target, TowerUpdate::First, from, Exact));
            for into in [from, Exact] {
                built.push(norm(target, TowerUpdate::None, from, into));
            }
            for step in [
                TowerStep::Carry,
                TowerStep::Join,
                TowerStep::Gelu,
                TowerStep::Merge,
            ] {
                built.push(write(target, step, from, from));
            }
            built.push(land(target, from));
        }
        built.push(take(target));
        for kernel in built {
            let kernel = kernel.unwrap();
            assert_eq!(kernel.descriptor.bounds.exact_block, Some([32, WARPS, 1]));
            names.insert(kernel.image.text().to_owned());
        }
        // three of the six norms without an update are one exact kernel, and one is pushed twice
        assert_eq!(names.len(), 3 + 3 + 12 + 3 + 1);
    }
    assert!(tower_grid(0, 2048).is_none() && tower_grid(1, 2040).is_none());
    assert_eq!(tower_grid(3, 6144).unwrap().grid, [3, 3, 1]);
    assert_eq!(tower_grid(3, 768).unwrap().grid, [1, 3, 1]);
}

/// The norm's row by its definition.
fn normed(row: &[f64], gain: &[f32]) -> Vec<f64> {
    let mean = row.iter().map(|value| value * value).sum::<f64>() / row.len() as f64;
    let inverse = 1.0 / (mean + f64::from(EPSILON)).sqrt();
    let turned = row.iter().zip(gain);
    turned
        .map(|(value, &gain)| value * inverse * f64::from(gain))
        .collect()
}

#[test]
fn a_norm_leaves_rows() {
    const ROWS: usize = 3;
    let mut noise = noise();
    let mut stream = noise.values(ROWS * HIDDEN);
    // a block of zeros, whose scale is zero, and a row far from one
    stream[64..96].fill(0.0);
    for value in &mut stream[HIDDEN..2 * HIDDEN] {
        *value *= 300.0;
    }
    let first = noise.values(ROWS * HIDDEN);
    let gain = noise.values(HIDDEN);
    let epsilon = u64::from(EPSILON.to_bits());
    for form in FORMS {
        let (lines, joined) = sums(form, &first, HIDDEN);
        for kind in [TowerUpdate::None, TowerUpdate::First] {
            let case = format!("{form:?} {kind:?}");
            let mut memory = Memory::default();
            let own = memory.add(bytes(&stream));
            let sums = memory.add(lines.clone());
            let gains = memory.add(bytes(&gain));
            let length = form.bytes(ROWS, HIDDEN);
            let out = memory.add(vec![0; length]);
            let kernel = norm(Target::Sm121a, kind, form, form).unwrap();
            let args: &[u64] = match kind {
                TowerUpdate::None => &[own, gains, out, epsilon],
                TowerUpdate::First => &[own, sums, gains, epsilon],
            };
            launch(&kernel, [ROWS, HIDDEN], args, &mut memory);
            let before = |i: usize| match kind {
                TowerUpdate::None => f64::from(stream[i]),
                TowerUpdate::First => joined[i],
            };
            let before: Vec<f64> = (0..ROWS * HIDDEN).map(before).collect();
            let want: Vec<f64> = before
                .as_chunks::<HIDDEN>()
                .0
                .iter()
                .flat_map(|row| normed(row, &gain))
                .collect();
            if kind == TowerUpdate::First {
                holds(Exact, memory.bytes(own), &want, HIDDEN, &case);
                continue;
            }
            holds(form, memory.bytes(out), &want, HIDDEN, &case);
            holds(Exact, memory.bytes(own), &before, HIDDEN, &case);
        }
    }
}

#[test]
fn sums_become_rows() {
    const ROWS: usize = 2;
    let mut noise = noise();
    for (form, columns) in FORMS
        .into_iter()
        .flat_map(|form| [(form, 768), (form, 6144)])
    {
        let values = noise.values(ROWS * columns);
        let (lines, joined) = sums(form, &values, columns);
        for step in [TowerStep::Carry, TowerStep::Join, TowerStep::Gelu] {
            let mut memory = Memory::default();
            let from = memory.add(if step == TowerStep::Carry {
                bytes(&values)
            } else {
                lines.clone()
            });
            let length = form.bytes(ROWS, columns);
            let out = memory.add(vec![0; length]);
            let kernel = write(Target::Sm86, step, form, form).unwrap();
            let args = [from, out, columns as u64];
            launch(&kernel, [ROWS, columns], &args, &mut memory);
            let want = |i: usize| {
                let x = joined[i];
                match step {
                    TowerStep::Carry => f64::from(values[i]),
                    TowerStep::Join => x,
                    _ => {
                        let u = std::f64::consts::FRAC_2_PI.sqrt() * (x + 0.044_715 * x.powi(3));
                        x / (1.0 + (-2.0 * u).exp())
                    }
                }
            };
            let want: Vec<f64> = (0..ROWS * columns).map(want).collect();
            let case = format!("{form:?} {step:?} {columns}");
            holds(form, memory.bytes(out), &want, columns, &case);
        }
    }
}

#[test]
fn a_value_without_a_number_leaves_none() {
    let mut row = noise().values(256);
    row[40] = f32::NAN;
    row[70] = f32::INFINITY;
    for form in FORMS {
        let mut memory = Memory::default();
        let own = memory.add(bytes(&row));
        let out = memory.add(vec![0; form.bytes(1, 256)]);
        let kernel = write(Target::Sm86, TowerStep::Carry, form, form).unwrap();
        launch(&kernel, [1, 256], &[own, out, 256], &mut memory);
        let own = held(form, memory.bytes(out), [1, 256]);
        assert!(!own[40].is_finite() && !own[70].is_finite(), "{form:?}");
        assert!(own[..32].iter().all(|value| value.is_finite()), "{form:?}");
    }
}

#[test]
fn a_cell_is_its_four_patches_inside_each_channel() {
    const ACROSS: usize = 3;
    const CELLS: usize = 2 * ACROSS;
    let patches = noise().values(4 * CELLS * HIDDEN);
    let want: Vec<f64> = (0..CELLS)
        .flat_map(|cell| (0..4 * HIDDEN).map(move |at| (cell, at)))
        .map(|(cell, at)| {
            let (channel, l) = (at / 4, at % 4);
            let line = 2 * (cell / ACROSS) + l / 2;
            let patch = line * 2 * ACROSS + 2 * (cell % ACROSS) + l % 2;
            f64::from(patches[patch * HIDDEN + channel])
        })
        .collect();
    for form in FORMS {
        let mut memory = Memory::default();
        let rows = memory.add(bytes(&patches));
        let columns = 4 * TOWER_HIDDEN;
        let out = memory.add(vec![0; form.bytes(CELLS, columns as usize)]);
        let kernel = write(Target::Sm121a, TowerStep::Merge, form, form).unwrap();
        let args = [rows, out, u64::from(columns), ACROSS as u64];
        launch(&kernel, [CELLS, columns as usize], &args, &mut memory);
        holds(
            form,
            memory.bytes(out),
            &want,
            columns as usize,
            &format!("{form:?}"),
        );
    }
}

#[test]
fn a_picture_lands_in_a_region_and_is_taken_from_it() {
    const COLUMNS: usize = 3072;
    const ACROSS: usize = 4;
    const DOWN: usize = 6;
    const FIRST: usize = 11;
    const ROWS: usize = (ACROSS + 1) * DOWN - 1;
    let mut noise = noise();
    let values = noise.values(ACROSS * DOWN * COLUMNS);
    let ending = noise.values(COLUMNS);
    let table: Vec<u8> = [4_u32, 0, 3]
        .iter()
        .flat_map(|block| block.to_le_bytes())
        .collect();
    let short = |value: f64| tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(value as f32));
    for form in FORMS {
        let (lines, joined) = sums(form, &values, COLUMNS);
        let mut memory = Memory::default();
        let from = memory.add(lines);
        let last = memory.add(bytes(&ending));
        let pool = memory.add(vec![0x7c; 5 * 16 * COLUMNS * 2]);
        let table = memory.add(table.clone());
        let args = [
            from,
            last,
            pool,
            table,
            COLUMNS as u64,
            ACROSS as u64,
            FIRST as u64,
        ];
        let kernel = land(Target::Sm121a, form).unwrap();
        launch(&kernel, [ROWS, COLUMNS], &args, &mut memory);
        let out = memory.add(vec![0; ROWS * COLUMNS * 4]);
        let args = [pool, table, out, COLUMNS as u64, FIRST as u64];
        let kernel = take(Target::Sm121a).unwrap();
        launch(&kernel, [ROWS, COLUMNS], &args, &mut memory);
        let own = floats(memory.bytes(out));
        for (row, own) in own.as_chunks::<COLUMNS>().0.iter().enumerate() {
            let (line, at) = (row / (ACROSS + 1), row % (ACROSS + 1));
            for (c, &own) in own.iter().enumerate() {
                let want = if at == ACROSS {
                    short(f64::from(ending[c]))
                } else {
                    short(joined[(line * ACROSS + at) * COLUMNS + c])
                };
                assert_eq!(
                    own.to_bits(),
                    want.to_bits(),
                    "{form:?} row {row} column {c}"
                );
            }
        }
        // the rows of the three blocks that are not the picture's keep what they held
        let untouched = halves(memory.bytes(pool));
        let block = |row: usize| 4 * 16 * COLUMNS + row * COLUMNS;
        assert!(
            untouched[block(0)..block(FIRST)]
                .iter()
                .all(|value| !value.is_finite())
        );
    }
}
