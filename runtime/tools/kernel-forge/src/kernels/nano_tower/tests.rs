// =============================================================================
// File: tests.rs
// Description: The tower's programs held to their definitions on the wave interpreter.
// Example: cargo test -p kernel-forge nano_tower
// =============================================================================

use super::*;
use crate::kernels::lane::{f16_to_f32, f64_to_f16};
use crate::kernels::wave::Grid;

const EPSILON: f32 = 1e-5;
/// Bytes of the arguments of every program.
const KERNARG_BYTES: usize = 64;
/// Bytes of a token tile of the stream's width.
const STREAM_TILE: usize = TOWER_STREAM / 32 * BLOCK_BYTES;

/// A grid's memory with the arguments at its start.
struct Bed(Vec<u8>);

impl Bed {
    fn new() -> Self {
        Self(vec![0; 256])
    }

    fn add(&mut self, bytes: &[u8]) -> u64 {
        let at = self.0.len();
        self.0.extend_from_slice(bytes);
        self.0
            .resize(self.0.len().next_multiple_of(256) + 256, 0xa5);
        at as u64
    }

    fn room(&mut self, bytes: usize) -> u64 {
        self.add(&vec![0xa5; bytes])
    }

    /// Runs the program over the arguments: words of eight and of four bytes, in this order.
    fn run(
        self,
        name: &str,
        threads: usize,
        groups: usize,
        wide: &[u64],
        words: &[u32],
    ) -> Vec<u8> {
        let mut memory = self.0;
        for (at, value) in wide.iter().enumerate() {
            memory[8 * at..8 * at + 8].copy_from_slice(&value.to_le_bytes());
        }
        for (at, value) in words.iter().enumerate() {
            let at = 8 * wide.len() + 4 * at;
            memory[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        assert!(8 * wide.len() + 4 * words.len() <= KERNARG_BYTES);
        let mut grid = Grid::new(memory);
        grid.stale = 0x7fc0_0123;
        grid.dispatch(&source(name).unwrap().0, threads, groups as u32, 0);
        grid.memory
    }
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn floats(memory: &[u8], at: u64, count: usize) -> Vec<f32> {
    let at = at as usize;
    let words = memory[at..at + 4 * count].as_chunks::<4>().0;
    words.iter().map(|word| f32::from_le_bytes(*word)).collect()
}

fn half(memory: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([memory[at], memory[at + 1]]))
}

fn rounded(value: f32) -> f32 {
    f16_to_f32(f64_to_f16(f64::from(value)))
}

/// Values of about `size`, another one at every place.
fn noise(seed: u32, count: usize, size: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
    let next = |_| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / (1 << 23) as f32 * size - size
    };
    (0..count).map(next).collect()
}

/// **The definition of a coded row**: a scale for each 32 columns and a code of sixteen bits a column.
fn coded_row(row: &[f32]) -> Vec<(u32, [i32; 32])> {
    let block = |values: &[f32; 32]| {
        let most = values.iter().fold(0_f32, |most, value| {
            if value.is_nan() || most.is_nan() {
                f32::NAN
            } else {
                most.max(value.abs())
            }
        });
        if !most.is_finite() {
            return (0x7fc0_0000, [0; 32]);
        }
        if most < f32::from_bits(0x0d80_0000) {
            return (0, [0; 32]);
        }
        let inverse = 32639.0 / most;
        let codes = values.map(|value| (value * inverse).round_ties_even() as i32);
        ((most / 32639.0).to_bits(), codes)
    };
    row.as_chunks::<32>().0.iter().map(block).collect()
}

/// Row `row` of token tiles of `columns` columns.
fn read_coded(memory: &[u8], at: u64, columns: usize, row: usize) -> Vec<(u32, [i32; 32])> {
    let (tile, t) = (row / TILE, row % TILE);
    let block = |b: usize| {
        let at = at as usize + (tile * (columns / 32) + b) * BLOCK_BYTES;
        let scale = u32::from_le_bytes(memory[at + 4 * t..at + 4 * t + 4].try_into().unwrap());
        let codes = std::array::from_fn(|c| {
            let (h, place) = (c / 8 % 2, c / 16 * 8 + c % 8);
            let byte =
                |plane: usize| memory[at + 64 + 512 * plane + 16 * (16 * h + t) + place] as i8;
            256 * i32::from(byte(0)) + i32::from(byte(1))
        });
        (scale, codes)
    };
    (0..columns / 32).map(block).collect()
}

/// A row's norm in the order a group adds its squares.
fn normed(row: &[f32], gain: &[f32]) -> Vec<f32> {
    let share = TOWER_STREAM / NORM_WAVES;
    let lane = |first: usize| {
        let mut own =
            (0..share / 16).flat_map(|run| (0..8).map(move |i| row[first + 16 * run + i]));
        let first = own.next().unwrap();
        own.fold(first * first, |sum, value| value.mul_add(value, sum))
    };
    let waves = (0..NORM_WAVES).map(|wave| lane(share * wave) + lane(share * wave + 8));
    let sum = waves.reduce(|sum, wave| sum + wave).unwrap();
    let mean = (1.0 / TOWER_STREAM as f32).mul_add(sum, EPSILON);
    let factor = (1.0 / f64::from(mean).sqrt()) as f32;
    row.iter()
        .zip(gain)
        .map(|(x, gain)| x * factor * gain)
        .collect()
}

#[test]
fn a_norm_adds_an_update_and_leaves_the_next_products_rows() {
    const ROWS: usize = 19;
    let stream = noise(1, ROWS * TOWER_STREAM, 3.0);
    let update = noise(2, ROWS * TOWER_STREAM, 1.0);
    let gain = noise(3, TOWER_STREAM, 2.0);
    for updated in [false, true] {
        for name in ["nano-tower-norm", "nano-tower-norm-rows"] {
            let mut bed = Bed::new();
            let own = bed.add(&bytes_of(&stream));
            let more = if updated {
                bed.add(&bytes_of(&update))
            } else {
                0
            };
            let factors = bed.add(&bytes_of(&gain));
            let out = bed.room(ROWS * 4 * TOWER_STREAM);
            let memory = bed.run(
                name,
                32 * NORM_WAVES,
                ROWS.div_ceil(TILE),
                &[own, more, factors, out],
                &[ROWS as u32, EPSILON.to_bits()],
            );
            for row in 0..ROWS {
                let place = row * TOWER_STREAM;
                let sum: Vec<f32> = (place..place + TOWER_STREAM)
                    .map(|at| stream[at] + if updated { update[at] } else { 0.0 })
                    .collect();
                assert_eq!(
                    floats(&memory, own + 4 * place as u64, TOWER_STREAM),
                    sum,
                    "stream {row}"
                );
                let expected = normed(&sum, &gain);
                if name == "nano-tower-norm" {
                    assert!(
                        read_coded(&memory, out, TOWER_STREAM, row) == coded_row(&expected),
                        "row {row}"
                    );
                } else {
                    assert_eq!(
                        floats(&memory, out + 4 * place as u64, TOWER_STREAM),
                        expected
                    );
                }
            }
            // nothing behind the last row of the stream is written, and a tile's other rows are zeros
            assert_eq!(memory[own as usize + 4 * ROWS * TOWER_STREAM], 0xa5);
            if name == "nano-tower-norm" {
                assert!(
                    read_coded(&memory, out, TOWER_STREAM, ROWS)
                        .iter()
                        .all(|own| *own == (0, [0; 32]))
                );
            } else {
                assert_eq!(memory[out as usize + 4 * ROWS * TOWER_STREAM], 0xa5);
            }
        }
    }
}

/// The panel of one head, `[tile][step][lane]`: channel `c` of row `row`.
fn panel(memory: &[u8], at: u64, tiles: usize, [head, row, c]: [usize; 3]) -> f32 {
    let lane = 16 * (c / 8 % 2) + row % TILE;
    let tile = head * tiles + row / TILE;
    half(
        memory,
        at as usize + tile * PANEL_TILE_BYTES + 512 * (c / 16) + 16 * lane + 2 * (c % 8),
    )
}

#[test]
fn a_turn_leaves_panels_of_the_heads() {
    // a window of 5 × 7 patches in two slices, the second from row 16
    const DOWN: usize = 5;
    const ACROSS: usize = 7;
    const FIRST: usize = 16;
    let (rows, places) = (DOWN * ACROSS, 9);
    let tiles = rows.div_ceil(TILE);
    let sums = noise(5, tiles * TILE * 3 * TOWER_STREAM, 2.0);
    let angle =
        |half: usize, place: usize, pair: usize| (place * (pair + 1) + 3 * half) as f32 * 0.01;
    let turns: Vec<f32> = (0..2 * places * TURNS)
        .flat_map(|at| {
            let angle = angle(at / TURNS / places, at / TURNS % places, at % TURNS);
            [angle.cos(), angle.sin()]
        })
        .collect();
    let mut bed = Bed::new();
    let table = bed.add(&bytes_of(&turns));
    let [q, k, v] = [(); 3].map(|()| bed.room(HEADS * tiles * PANEL_TILE_BYTES));
    let mut memory = bed.0;
    for first in [0, FIRST] {
        let mut bed = Bed(memory);
        let own = bed.add(&bytes_of(&sums[first * 3 * TOWER_STREAM..]));
        let groups = HEADS * if first == 0 { 1 } else { tiles - 1 };
        let words = [rows, first, ACROSS, places, tiles].map(|word| word as u32);
        memory = bed.run(
            "nano-tower-turn",
            32,
            groups,
            &[own, q, k, v, table],
            &words,
        );
    }
    for row in 0..tiles * TILE {
        for head in 0..HEADS {
            for c in 0..TOWER_CHANNELS {
                let place = [head, row, c];
                let read = [q, k, v].map(|at| panel(&memory, at, tiles, place));
                if row >= rows {
                    assert_eq!(read, [0.0; 3]);
                    continue;
                }
                let value = |part: usize, c: usize| {
                    sums[(3 * row + part) * TOWER_STREAM + head * TOWER_CHANNELS + c]
                };
                let half = c / (TOWER_CHANNELS / 2);
                let at = [row / ACROSS, row % ACROSS][half];
                let pair = c % (TOWER_CHANNELS / 2) / 2;
                let turn = TURNS * (half * places + at) + pair;
                let (cos, sin) = (turns[2 * turn], turns[2 * turn + 1]);
                let turned = |part: usize| {
                    let (a, b) = (value(part, c & !1), value(part, c | 1));
                    if c % 2 == 0 {
                        a.mul_add(cos, -(b * sin))
                    } else {
                        a.mul_add(sin, b * cos)
                    }
                };
                assert_eq!(
                    read,
                    [turned(0), turned(1), value(2, c)].map(rounded),
                    "{place:?}"
                );
            }
        }
    }
}

/// Panels of `heads` heads of values.
fn panels(values: &[f32], rows: usize) -> Vec<u8> {
    let tiles = rows.div_ceil(TILE);
    let mut bytes = vec![0; HEADS * tiles * PANEL_TILE_BYTES];
    for row in 0..rows {
        for head in 0..HEADS {
            for c in 0..TOWER_CHANNELS {
                let lane = 16 * (c / 8 % 2) + row % TILE;
                let tile = head * tiles + row / TILE;
                let at = tile * PANEL_TILE_BYTES + 512 * (c / 16) + 16 * lane + 2 * (c % 8);
                let value = values[row * TOWER_STREAM + head * TOWER_CHANNELS + c];
                bytes[at..at + 2].copy_from_slice(&f64_to_f16(f64::from(value)).to_le_bytes());
            }
        }
    }
    bytes
}

#[test]
fn a_query_attends_to_every_patch_of_the_window() {
    // an odd and an even number of key tiles, the last one whole and not
    for rows in [7_usize, 32, 35, 53] {
        let tiles = rows.div_ceil(TILE);
        let [q, k, v] = [11, 12, 13].map(|seed| noise(seed, rows * TOWER_STREAM, 1.5));
        let mut bed = Bed::new();
        let given = [&q, &k, &v].map(|values| bed.add(&panels(values, rows)));
        let out = bed.room(tiles * STREAM_TILE);
        let scale = std::f32::consts::LOG2_E / (TOWER_CHANNELS as f32).sqrt();
        let memory = bed.run(
            "nano-tower-attend",
            32,
            HEADS * tiles,
            &[given[0], given[1], given[2], out],
            &[rows as u32, tiles as u32, scale.to_bits()],
        );
        for row in 0..tiles * TILE {
            let answer = read_coded(&memory, out, TOWER_STREAM, row);
            if row >= rows {
                assert!(answer.iter().all(|own| *own == (0, [0; 32])));
                continue;
            }
            for head in 0..HEADS {
                let of = |values: &[f32], row: usize, c: usize| {
                    f64::from(rounded(
                        values[row * TOWER_STREAM + head * TOWER_CHANNELS + c],
                    ))
                };
                let score = |key: usize| -> f64 {
                    let dot: f64 = (0..TOWER_CHANNELS)
                        .map(|c| of(&q, row, c) * of(&k, key, c))
                        .sum();
                    dot / (TOWER_CHANNELS as f64).sqrt()
                };
                let scores: Vec<f64> = (0..rows).map(score).collect();
                let most = scores.iter().copied().fold(f64::MIN, f64::max);
                let shares: Vec<f64> = scores.iter().map(|own| (own - most).exp()).collect();
                let total: f64 = shares.iter().sum();
                for c in 0..TOWER_CHANNELS {
                    let sum: f64 = (0..rows).map(|key| shares[key] * of(&v, key, c)).sum();
                    let (scale, codes) = &answer[(head * TOWER_CHANNELS + c) / 32];
                    let read = f64::from(f32::from_bits(*scale)) * f64::from(codes[c % 32]);
                    assert!(
                        (read - sum / total).abs() < 1e-3,
                        "{rows} rows, row {row}, head {head}, channel {c}: {read} for {}",
                        sum / total
                    );
                }
            }
        }
    }
}

#[test]
fn a_gate_leaves_the_next_products_rows() {
    const ROWS: usize = 18;
    for (name, columns) in [("nano-tower-gate", 512), ("nano-tower-gelu", 256)] {
        let gated = name == "nano-tower-gate";
        let width = if gated { 2 * columns } else { columns };
        let mut sums = noise(21, ROWS * width, 6.0);
        sums[0] = f32::NAN;
        let mut bed = Bed::new();
        let given = bed.add(&bytes_of(&sums));
        let runs = columns / GATE_COLUMNS;
        let tiles = ROWS.div_ceil(TILE);
        let out = bed.room(tiles * columns / 32 * BLOCK_BYTES);
        let words = [ROWS, runs, 4 * width, 4 * columns].map(|word| word as u32);
        let memory = bed.run(name, 32, runs * tiles, &[given, out], &words);
        for row in 0..tiles * TILE {
            let answer = read_coded(&memory, out, columns, row);
            if row >= ROWS {
                assert!(answer.iter().all(|own| *own == (0, [0; 32])));
                continue;
            }
            let once = |value: f64| value as f32;
            let expected: Vec<f32> = (0..columns)
                .map(|c| {
                    let x = sums[row * width + c];
                    let (product, power) = if gated {
                        let z = sums[row * width + columns + c];
                        (x * z, z * f32::from_bits(0xbfb8_aa3b))
                    } else {
                        let argument = (x * x).mul_add(0.044_715, 1.0) * x;
                        let factor =
                            -2.0 * std::f64::consts::LOG2_E * (2.0 / std::f64::consts::PI).sqrt();
                        (x, argument * factor as f32)
                    };
                    let below = 1.0 + once(f64::from(power).exp2());
                    product * once(1.0 / f64::from(below))
                })
                .collect();
            assert!(answer == coded_row(&expected), "{name}: row {row}");
        }
    }
}

/// The gate of [`Gate::Own`] is the GELU the file names.
#[test]
fn the_merged_rows_gate_is_the_tanh_gelu() {
    for i in -60..60 {
        let x = f64::from(i) * 0.1;
        let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x * x * x);
        let gelu = 0.5 * x * (1.0 + inner.tanh());
        assert!((x / (1.0 + (-2.0 * inner).exp()) - gelu).abs() < 1e-12);
    }
}

#[test]
fn a_cell_is_its_four_patches_inside_each_channel() {
    const DOWN: usize = 2;
    const ACROSS: usize = 3;
    let patches = noise(31, 4 * DOWN * ACROSS * TOWER_STREAM, 1.0);
    let mut bed = Bed::new();
    let given = bed.add(&bytes_of(&patches));
    let out = bed.room(4 * DOWN * ACROSS * TOWER_STREAM * 4);
    let words = [DOWN * ACROSS, ACROSS].map(|word| word as u32);
    let memory = bed.run(
        "nano-tower-merge",
        32,
        MERGE_WAVES * DOWN * ACROSS,
        &[given, out],
        &words,
    );
    let answer = floats(&memory, out, 4 * DOWN * ACROSS * TOWER_STREAM);
    for (at, value) in answer.iter().enumerate() {
        let (cell, channel, lane) = (at / (4 * TOWER_STREAM), at % (4 * TOWER_STREAM) / 4, at % 4);
        let line = 2 * (cell / ACROSS) + lane / 2;
        let patch = line * 2 * ACROSS + 2 * (cell % ACROSS) + lane % 2;
        assert_eq!(
            *value,
            patches[patch * TOWER_STREAM + channel],
            "cell {cell}, {channel}, {lane}"
        );
    }
}

#[test]
fn a_line_of_rows_leaves_a_place_for_its_break() {
    const DOWN: usize = 3;
    const ACROSS: usize = 5;
    let sums = noise(41, DOWN * ACROSS * TOWER_OUTPUT, 4.0);
    let mut bed = Bed::new();
    let given = bed.add(&bytes_of(&sums));
    let out = bed.room(DOWN * (ACROSS + 1) * TOWER_OUTPUT * 2);
    let memory = bed.run(
        "nano-tower-lines",
        32,
        DOWN * ACROSS,
        &[given, out],
        &[ACROSS as u32],
    );
    for row in 0..DOWN * (ACROSS + 1) {
        let (line, place) = (row / (ACROSS + 1), row % (ACROSS + 1));
        for c in 0..TOWER_OUTPUT {
            let at = out as usize + 2 * (row * TOWER_OUTPUT + c);
            if place == ACROSS {
                assert_eq!(memory[at..at + 2], [0xa5; 2]);
            } else {
                assert_eq!(
                    half(&memory, at),
                    rounded(sums[(line * ACROSS + place) * TOWER_OUTPUT + c])
                );
            }
        }
    }
}
