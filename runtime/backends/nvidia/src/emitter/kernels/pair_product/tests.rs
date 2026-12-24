// =============================================================================
// File: tests.rs
// Description: The products over rows of two bytes a value as text and against their definition on the host.
// Example: cargo test -p tenta-backend-nvidia --features nvidia pair_product
// =============================================================================

use super::super::interpreter::{Memory, run};
use super::ends::PLANE;
use super::*;

const TILES: [PairTile; 6] = [
    PairTile::of(Target::Sm86),
    PairTile {
        high: 2,
        warps: 4,
        wide: 1,
        depth: 2,
    },
    PairTile {
        high: 2,
        warps: 8,
        wide: 1,
        depth: 3,
    },
    PairTile {
        high: 1,
        warps: 8,
        wide: 2,
        depth: 2,
    },
    PairTile {
        high: 4,
        warps: 2,
        wide: 1,
        depth: 2,
    },
    PairTile {
        high: 4,
        warps: 4,
        wide: 1,
        depth: 3,
    },
];

struct Noise(u64);

impl Noise {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// The sum of a row of the matrix over a patch's codes `v` and scales.
fn answer(row: &[u8], codes: &[[i8; 2]], scales: &[f32]) -> f32 {
    let mut sum = 0f32;
    for ((block, codes), d) in row
        .as_chunks::<34>()
        .0
        .iter()
        .zip(codes.as_chunks::<32>().0.iter())
        .zip(scales)
    {
        let w = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let integer: i32 = block[2..]
            .iter()
            .zip(codes)
            .map(|(&weight, code)| {
                i32::from(weight.cast_signed()) * (256 * i32::from(code[0]) + i32::from(code[1]))
            })
            .sum();
        sum = (integer as f32 * d).mul_add(w, sum);
    }
    sum
}

#[test]
fn every_tile_builds() {
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        for tile in TILES {
            for columns in [2048, 6144] {
                for end in [
                    PairEnd::Sums,
                    PairEnd::Planes,
                    PairEnd::Gate,
                    PairEnd::Stream,
                ] {
                    let built = pair_product(target, tile, columns, end);
                    assert_eq!(
                        built.is_ok(),
                        end.suits(tile),
                        "{tile:?} {end:?}: {:?}",
                        built.err()
                    );
                }
            }
        }
        pair_scales(target).unwrap();
        let own = PairTile::of(target);
        assert!(PairEnd::Gate.suits(own) && PairEnd::Stream.suits(own));
    }
}

/// Blocks of `34` bytes at random, a row's one behind another.
fn some_matrix(noise: &mut Noise, [rows, columns]: [usize; 2]) -> Vec<u8> {
    let mut matrix = Vec::new();
    for _ in 0..rows * columns / 32 {
        let bits = noise.next();
        let w = (1e-4 + (bits % 977) as f32 * 1e-5) * if bits >> 63 == 1 { -1.0 } else { 1.0 };
        matrix.extend(tenta_quant::f32_to_fp16(w).to_le_bytes());
        matrix.extend((0..32).map(|_| noise.next() as u8));
    }
    // the largest codes of either sign in the first block
    matrix[2..34].fill(0x80);
    matrix
}

/// The codes of a patch and its scales.
type Values = (Vec<[i8; 2]>, Vec<f32>);

/// Patches at random, whole panels of them, and the panels.
fn some_values(noise: &mut Noise, [patches, columns]: [usize; 2]) -> (Vec<Values>, Vec<u8>) {
    let stages = columns / STAGE as usize;
    let mut input = vec![0u8; patches / 64 * stages * VALUES_STAGE as usize];
    let mut values = Vec::new();
    for p in 0..patches {
        let codes: Vec<[i8; 2]> = (0..columns)
            .map(|c| {
                let bits = noise.next();
                if p == 0 && c < 32 {
                    [127, -128]
                } else {
                    [((bits >> 8) % 255) as i8, bits as i8]
                }
            })
            .collect();
        let scales: Vec<f32> = (0..columns / 32)
            .map(|_| 1e-6 * (1 + noise.next() % 999) as f32)
            .collect();
        let at = |column: usize| (p / 64 * stages + column / 64) * VALUES_STAGE as usize;
        for (c, code) in codes.iter().enumerate() {
            for part in 0..2 {
                input[at(c) + pair_code(2 * (p % 64) + part, c % 64)] = code[part].cast_unsigned();
            }
        }
        for (b, d) in scales.iter().enumerate() {
            input[at(32 * b) + PANEL_CODES as usize + p % 64 * 8 + b % 2 * 4..][..4]
                .copy_from_slice(&d.to_le_bytes());
        }
        values.push((codes, scales));
    }
    (values, input)
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let words = bytes.as_chunks::<4>().0;
    words.iter().map(|&word| f32::from_le_bytes(word)).collect()
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|own| own.to_le_bytes()).collect()
}

/// A product of `rows` rows of 192 columns, over all but the last three patches of its panels, that ends as `end` says
/// with `pointers` and `words`: the sums by their definition, a line for every patch counted.
struct Case {
    memory: Memory,
    sums: Vec<Vec<f32>>,
}

const TILED: [Target; 2] = [Target::Sm86, Target::Sm121a];
const COUNTED: usize = 128 - 3;

impl Case {
    fn new(
        noise: &mut Noise,
        target: Target,
        end: PairEnd,
        rows: usize,
        more: &[Vec<u8>],
        words: &[u64],
    ) -> Self {
        let tile = PairTile::of(target);
        let matrix = some_matrix(noise, [rows, 192]);
        let (values, input) = some_values(noise, [128, 192]);
        let mut memory = Memory::default();
        let mut args = vec![
            memory.add(matrix_panels(&matrix, 192).unwrap()),
            memory.add(input),
        ];
        args.extend(more.iter().map(|own| memory.add(own.clone())));
        args.extend([rows as u64, COUNTED as u64]);
        args.extend(words);
        let kernel = pair_product(target, tile, 192, end).unwrap();
        let grid = pair_grid(tile, [rows as u32, COUNTED as u32]).unwrap();
        run(&kernel, &grid, &args, &mut memory);
        let line = |(codes, scales): &Values| {
            let rows = matrix.as_chunks::<{ 6 * 34 }>().0.iter();
            rows.map(|row| answer(row, codes, scales)).collect()
        };
        Self {
            memory,
            sums: values.iter().take(COUNTED).map(line).collect(),
        }
    }

    /// What the `at`-th of the end's buffers holds.
    fn left(&self, at: u64) -> &[u8] {
        self.memory.bytes((at + 3) << 32)
    }
}

/// Holds the codes of `rows` in panels to their definition, bit for bit, and answers their scales.
fn holds_codes(panels: &[u8], rows: &[Vec<f32>], case: &str) -> Vec<Vec<[f32; 2]>> {
    let stages = rows[0].len() / 64;
    let block = |p: usize, b: usize, values: &[f32]| {
        let most = values
            .iter()
            .fold(0f32, |most, value| most.max(value.abs()));
        let stage = &panels[(p / 64 * stages + b / 2) * VALUES_STAGE as usize..];
        for (c, value) in values.iter().enumerate() {
            let code = (value * (32639.0 / most)).round_ties_even() as i32;
            let high = (code + 128) >> 8;
            let own = [0, 1].map(|part| stage[pair_code(2 * (p % 64) + part, b % 2 * 32 + c)]);
            let want = [high as u8, (code - 256 * high) as u8];
            assert_eq!(
                own, want,
                "{case} patch {p} block {b} column {c}: {value} of {most}"
            );
        }
        let scale = &stage[PANEL_CODES as usize + p % 64 * 8 + b % 2 * 4..][..4];
        [
            f32::from_le_bytes(scale.try_into().unwrap()),
            most / 32639.0,
        ]
    };
    let of = |(p, row): (usize, &Vec<f32>)| {
        let blocks = row.as_chunks::<32>().0.iter().enumerate();
        blocks.map(|(b, values)| block(p, b, values)).collect()
    };
    rows.iter().enumerate().map(of).collect()
}

#[test]
fn a_product_is_its_definition_whatever_the_tile() {
    const COLUMNS: usize = 256;
    let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
    for tile in TILES {
        let rows = 2 * (tile.panels() * PANEL_ROWS) as usize;
        let patches = (tile.wide * PANEL_PATCHES) as usize + 3;
        let whole = patches.next_multiple_of((tile.wide * PANEL_PATCHES) as usize);
        let matrix = some_matrix(&mut noise, [rows, COLUMNS]);
        let panels = matrix_panels(&matrix, COLUMNS).unwrap();
        let (values, input) = some_values(&mut noise, [whole, COLUMNS]);
        let mut memory = Memory::default();
        let args = [memory.add(panels), memory.add(input)];
        let out = memory.add(vec![0xa5; (patches + 1) * rows * 4]);
        let kernel = pair_product(Target::Sm86, tile, COLUMNS as u32, PairEnd::Sums).unwrap();
        let grid = pair_grid(tile, [rows as u32, patches as u32]).unwrap();
        run(
            &kernel,
            &grid,
            &[args[0], args[1], out, rows as u64, patches as u64],
            &mut memory,
        );
        let got = memory.bytes(out);
        for (p, (codes, scales)) in values.iter().enumerate().take(patches) {
            for (r, row) in matrix
                .as_chunks::<{ COLUMNS / 32 * 34 }>()
                .0
                .iter()
                .enumerate()
            {
                let own = f32::from_le_bytes(got[4 * (p * rows + r)..][..4].try_into().unwrap());
                let want = answer(row, codes, scales);
                assert_eq!(
                    own.to_bits(),
                    want.to_bits(),
                    "{tile:?} patch {p} row {r}: {own} for {want}"
                );
                // and near the plain product of the 16-bit codes
                let plain: f64 = row
                    .as_chunks::<34>()
                    .0
                    .iter()
                    .enumerate()
                    .map(|(b, block)| {
                        let w = f64::from(tenta_quant::fp16_to_f32(u16::from_le_bytes([
                            block[0], block[1],
                        ])));
                        let dot: f64 = (0..32)
                            .map(|c| {
                                let [a, low] = codes[32 * b + c];
                                f64::from(block[2 + c].cast_signed())
                                    * (256.0 * f64::from(a) + f64::from(low))
                            })
                            .sum();
                        dot * w * f64::from(scales[b])
                    })
                    .sum();
                let size: f64 = scales
                    .iter()
                    .map(|&d| f64::from(d) * 32639.0)
                    .fold(0.0, f64::max);
                assert!(
                    (plain - f64::from(own)).abs() <= 1e-5 * size,
                    "{own} {plain} {size}"
                );
            }
        }
        assert!(
            got[patches * rows * 4..].iter().all(|&byte| byte == 0xa5),
            "past the last patch"
        );
    }
}

#[test]
fn a_product_ends_in_turned_planes() {
    const ACROSS: usize = 14;
    const SLICE: usize = 200;
    const SIDE: usize = 25;
    const ROOM: usize = COUNTED + 2;
    let width = PLANE as usize;
    let table: Vec<f32> = (0..2 * SIDE * 32)
        .flat_map(|at| [(at as f32 * 0.37).cos(), (at as f32 * 0.37).sin()])
        .collect();
    let mut noise = Noise(11);
    for target in TILED {
        let more = [vec![0xa5; 3 * ROOM * width * 2], bytes(&table)];
        let words = [SLICE, ACROSS, SIDE, ROOM].map(|word| word as u64);
        let case = Case::new(
            &mut noise,
            target,
            PairEnd::Planes,
            3 * width,
            &more,
            &words,
        );
        let own = case.left(0);
        for (p, sums) in case.sums.iter().enumerate() {
            let at = SLICE + p;
            for (r, &sum) in sums.iter().enumerate() {
                let (plane, c) = (r / width, r % width);
                let (pair, half) = (c % 128 / 2, c % 128 / 64);
                let place = [at / ACROSS, SIDE + at % ACROSS][half] * 32 + pair % 32;
                let (cos, sin) = (table[2 * place], table[2 * place + 1]);
                let other = sums[r ^ 1];
                let want = match (plane, c % 2) {
                    (2, _) => sum,
                    (_, 0) => sum.mul_add(cos, -(other * sin)),
                    _ => sum.mul_add(cos, other * sin),
                };
                let from = 2 * ((plane * ROOM + p) * width + c);
                let own = u16::from_le_bytes([own[from], own[from + 1]]);
                assert_eq!(
                    own,
                    tenta_quant::f32_to_fp16(want),
                    "{target:?} patch {p} row {r}"
                );
            }
        }
        for plane in 0..3 {
            let behind = &own[2 * width * (plane * ROOM + COUNTED)..2 * width * (plane + 1) * ROOM];
            assert!(
                behind.iter().all(|&byte| byte == 0xa5),
                "past the last patch"
            );
        }
    }
}

#[test]
fn a_product_of_two_sides_ends_in_the_gated_rows_codes() {
    const WIDE: usize = 384;
    let mut noise = Noise(13);
    for target in TILED {
        let room = 2 * WIDE / 64 * VALUES_STAGE as usize;
        let case = Case::new(
            &mut noise,
            target,
            PairEnd::Gate,
            2 * WIDE,
            &[vec![0; room]],
            &[],
        );
        let gated = |sums: &Vec<f32>| {
            let (up, gate) = sums.split_at(WIDE);
            let sides = up.iter().zip(gate);
            sides
                .map(|(up, gate)| {
                    let below = (gate * -std::f32::consts::LOG2_E).exp2() + 1.0;
                    up * gate * below.recip()
                })
                .collect()
        };
        let rows: Vec<Vec<f32>> = case.sums.iter().map(gated).collect();
        for [own, want] in holds_codes(case.left(0), &rows, "gate").concat() {
            assert_eq!(own.to_bits(), want.to_bits());
        }
        // and the exponential is the one of the gate
        for (c, &own) in rows[7].iter().enumerate() {
            let [up, gate] = [c, WIDE + c].map(|at| f64::from(case.sums[7][at]));
            let want = up * gate / (1.0 + (-gate).exp());
            let slack = 2e-7 * (1.0 + gate.abs()) * want.abs() + 1e-30;
            assert!((f64::from(own) - want).abs() <= slack, "{own} for {want}");
        }
    }
}

#[test]
fn a_product_ends_in_the_stream_and_the_codes_of_its_norm() {
    const EPSILON: f32 = 1e-5;
    let width = PLANE as usize;
    let mut noise = Noise(17);
    let mut some = |count: usize, size: f32| -> Vec<f32> {
        let mut value = || (noise.next() % 2001) as f32 / 1000.0 - 1.0;
        (0..count).map(|_| size * value()).collect()
    };
    let (gain, mut stream) = (some(width, 1.7), some(128 * width, 0.4));
    // a row far from the others
    for value in &mut stream[5 * width..6 * width] {
        *value *= 900.0;
    }
    let mut noise = Noise(19);
    for target in TILED {
        let blocks = width / 32;
        let more = [
            vec![0; width / 64 * 2 * VALUES_STAGE as usize],
            bytes(&stream),
            bytes(&gain),
            vec![0xa5; 128 * blocks * 4],
        ];
        let mut case = Case::new(&mut noise, target, PairEnd::Stream, width, &more, &[]);
        let lines = floats(case.left(1));
        for (p, sums) in case.sums.iter().enumerate() {
            for (c, sum) in sums.iter().enumerate() {
                let (own, before) = (lines[p * width + c], stream[p * width + c]);
                assert_eq!(
                    own.to_bits(),
                    (before + sum).to_bits(),
                    "patch {p} column {c}"
                );
            }
        }
        assert_eq!(lines[COUNTED * width..], stream[COUNTED * width..]);
        assert!(
            case.left(3)[COUNTED * blocks * 4..]
                .iter()
                .all(|&byte| byte == 0xa5)
        );
        let kernel = pair_scales(target).unwrap();
        let args = [
            6 << 32,
            3 << 32,
            COUNTED as u64,
            u64::from(EPSILON.to_bits()),
        ];
        run(
            &kernel,
            &scales_grid(COUNTED as u32).unwrap(),
            &args,
            &mut case.memory,
        );
        let rows: Vec<Vec<f32>> = lines
            .chunks_exact(width)
            .take(COUNTED)
            .map(|row| row.iter().zip(&gain).map(|(x, gain)| x * gain).collect())
            .collect();
        let scales = holds_codes(case.left(0), &rows, "stream");
        for (row, scales) in lines.chunks_exact(width).zip(scales) {
            let squares: f64 = row.iter().map(|&x| f64::from(x).powi(2)).sum();
            let root = (squares / width as f64 + f64::from(EPSILON)).sqrt();
            for [own, plain] in scales {
                let want = f64::from(plain) / root;
                assert!(
                    (f64::from(own) - want).abs() <= 4e-7 * want,
                    "{own} for {want}"
                );
            }
        }
    }
}

#[test]
fn a_panel_holds_each_code_and_scale_at_its_place() {
    const COLUMNS: usize = 128;
    let mut noise = Noise(7);
    let mut rows = Vec::new();
    for _ in 0..256 * COLUMNS / 32 {
        rows.extend(tenta_quant::f32_to_fp16((noise.next() % 999) as f32).to_le_bytes());
        rows.extend((0..32).map(|_| noise.next() as u8));
    }
    let panels = matrix_panels(&rows, COLUMNS).unwrap();
    assert_eq!(panels.len(), 2 * 2 * MATRIX_STAGE as usize);
    for (r, row) in rows
        .as_chunks::<{ COLUMNS / 32 * 34 }>()
        .0
        .iter()
        .enumerate()
    {
        for c in 0..COLUMNS {
            let stage = &panels[(r / 128 * 2 + c / 64) * MATRIX_STAGE as usize..];
            let block = &row[c / 32 * 34..][..34];
            assert_eq!(stage[pair_code(r % 128, c % 64)], block[2 + c % 32]);
            let scale = &stage[PANEL_CODES as usize + r % 128 * 8 + c / 32 % 2 * 4..][..4];
            let own = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            assert_eq!(scale, own.to_le_bytes());
        }
    }
    assert!(matrix_panels(&rows[..rows.len() / 2 - 34], COLUMNS).is_none());
    // a scale without a number
    rows[34..36].copy_from_slice(&0x7c00_u16.to_le_bytes());
    assert!(matrix_panels(&rows, COLUMNS).is_none());
}
