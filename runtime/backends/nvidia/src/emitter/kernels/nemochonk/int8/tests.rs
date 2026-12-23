// =============================================================================
// File: tests.rs
// Description: The INT8 prompt products as text and against their definition, block by block on the host.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::int8
// =============================================================================

use super::*;
use definition::{Group, answer, blocks, coded, groups, table};
use interpreter::{Memory, run};

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card;
mod definition;
mod interpreter;

const TARGETS: [Target; 3] = [Target::Sm86, Target::Sm89, Target::Sm121a];
const TILES: [u32; 4] = [2, 4, 8, 16];
const ALL: [Int8Weights; 12] = [
    Int8Weights::Q8_0,
    Int8Weights::Mxfp4,
    Int8Weights::Q6K,
    Int8Weights::Q5K,
    Int8Weights::Q4K,
    Int8Weights::Iq4Xs,
    Int8Weights::Iq3S,
    Int8Weights::Iq3Xxs,
    Int8Weights::Iq2S,
    Int8Weights::Iq2Xs,
    Int8Weights::Iq2Xxs,
    Int8Weights::Iq1S,
];

fn dense(weights: Int8Weights, tiles: u32, ahead: bool) -> Int8Matrix {
    let form = Int8Form::Dense { tiles, ahead };
    Int8Matrix { weights, form }
}

fn routed(weights: Int8Weights) -> Int8Matrix {
    let form = Int8Form::Routed;
    Int8Matrix { weights, form }
}

/// Reproducible noise.
struct Noise(u64);

impl Noise {
    fn new() -> Self {
        Self(0x9e37_79b9_7f4a_7c15)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Activations of several magnitudes.
    fn row(&mut self, values: usize) -> Vec<f32> {
        let mut value = || {
            let bits = self.next();
            let unit = (bits >> 40) as f32 / (1 << 24) as f32 - 0.5;
            unit * [0.01, 1.0, 1.0, 8.0][(bits & 3) as usize]
        };
        (0..values).map(|_| value()).collect()
    }

    /// Stored rows of `columns`: any bits for codes, signs and scale levels, and factors of a weight's magnitude. The
    /// first unit holds the largest codes and scales, the second zeros.
    fn matrix(&mut self, weights: Int8Weights, [rows, columns]: [usize; 2]) -> Vec<u8> {
        // where a unit's own factor lies, and its length
        let (factor, length) = match weights {
            Int8Weights::Q8_0 => (0, 34),
            Int8Weights::Mxfp4 => (0, 17),
            Int8Weights::Q6K => (208, 210),
            _ => (0, weights.unit()[1] as usize),
        };
        let bytes = rows * weights.stride(columns as u32).unwrap() as usize;
        let mut bank: Vec<u8> = (0..bytes).map(|_| self.next() as u8).collect();
        bank[..length].fill(0xff);
        bank[length..2 * length].fill(0);
        for unit in bank.chunks_exact_mut(length) {
            let bits = self.next();
            if weights == Int8Weights::Mxfp4 {
                unit[0] = 118 + (bits % 9) as u8;
                continue;
            }
            let value = 1e-4 + (bits % 977) as f32 * 1e-5;
            let value = if bits >> 63 == 1 { -value } else { value };
            let half = tenta_quant::f32_to_fp16(value).to_le_bytes();
            unit[factor..factor + 2].copy_from_slice(&half);
            if matches!(weights, Int8Weights::Q4K | Int8Weights::Q5K) {
                // the factor of the minimums
                let least = 1e-4 + (bits >> 20 & 1023) as f32 * 1e-5;
                let half = tenta_quant::f32_to_fp16(least).to_le_bytes();
                unit[2..4].copy_from_slice(&half);
            }
        }
        bank
    }
}

/// The codes of every row of a bank of `columns`.
fn all_groups(weights: Int8Weights, bank: &[u8], columns: usize) -> Vec<Vec<Group>> {
    let grid = weights.tabled().then(|| table(weights).split_off(4224));
    bank.chunks_exact(weights.stride(columns as u32).unwrap() as usize)
        .map(|row| groups(weights, row, grid.as_deref().unwrap_or_default()))
        .collect()
}

/// Hold a line to the definition: every plain output to its bits, any NaN for a NaN, and a stored activation to a code
/// and the device's exponential around the activation of the definition's sum.
fn holds(line: &[u8], out: Int8Out, rows: &[Vec<Group>], token: &[f32], case: &str) {
    let (token, n) = (blocks(token), rows.len());
    for (r, row) in rows.iter().enumerate() {
        let sum = answer(row, &token);
        if out == Int8Out::Plain {
            let own = f32::from_le_bytes(line.as_chunks::<4>().0[r]);
            let same = own.to_bits() == sum.to_bits() || own.is_nan() && sum.is_nan();
            assert!(same, "{case} row {r}: {own} for {sum}");
            continue;
        }
        let scale = f32::from_le_bytes(line[n..].as_chunks::<4>().0[r / 32]);
        let own = f32::from(line[int8_place(r)].cast_signed()) * scale;
        let up = (16. * (sum.max(0.) / 16.).tanh()).powi(2);
        let slack = 0.51 * scale + 1e-5 + 1e-4 * up;
        assert!(
            (own - up).abs() <= slack,
            "{case} row {r}: {own} {up} {scale}"
        );
    }
}

#[test]
fn a_lane_finds_its_columns_side_by_side() {
    let mut places: Vec<_> = (0..128).map(int8_place).collect();
    for lane in 0..4 {
        for block in 0..4 {
            let at = |half: usize, i: usize| places[32 * block + 16 * half + 4 * lane + i];
            let first = 64 * (block / 2) + 32 * (block % 2) + 4 * lane;
            assert!((0..8).all(|i| at(i % 2, i / 2) == first + i % 4 + 16 * (i / 4)));
        }
    }
    places.sort_unstable();
    assert!(places.into_iter().eq(0..128));
}

/// The definition's codes times its scales are the values that the registry decodes.
#[test]
fn the_codes_and_scales_are_the_files_own_values() {
    use tenta_quant::{
        BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry, RegisteredSemanticRef,
        ScalarByteOrder, decode_block, standard_alias,
    };
    let registry = NumericRegistry::with_standard_formats().unwrap();
    for (weights, name) in [
        (Int8Weights::Q6K, "gguf-q6-k"),
        (Int8Weights::Q5K, "gguf-q5-k"),
        (Int8Weights::Q4K, "gguf-q4-k"),
        (Int8Weights::Iq4Xs, "gguf-iq4-xs"),
        (Int8Weights::Iq3S, "gguf-iq3-s"),
        (Int8Weights::Iq3Xxs, "gguf-iq3-xxs"),
        (Int8Weights::Iq2S, "gguf-iq2-s"),
        (Int8Weights::Iq2Xs, "gguf-iq2-xs"),
        (Int8Weights::Iq2Xxs, "gguf-iq2-xxs"),
        (Int8Weights::Iq1S, "gguf-iq1-s"),
    ] {
        let id = standard_alias(&registry, name).unwrap();
        let storage = RegisteredSemanticRef::of(registry.resolve(&id).unwrap()).unwrap();
        let bank = Noise::new().matrix(weights, [16, 256]);
        let size = weights.unit()[1] as usize;
        for (unit, own) in bank.chunks_exact(size).zip(all_groups(weights, &bank, 256)) {
            let mut values = [0; 256];
            let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                blocks: 1,
                input_bytes: size as u64,
                output_elements: 256,
            });
            let input = BlockInput {
                bytes: unit,
                offset: 0,
                order: ScalarByteOrder::Little,
            };
            decode_block(&registry, &storage, input, &mut values, &mut budget).unwrap();
            let own = own.iter().flat_map(|(codes, scale, least)| {
                codes.iter().map(move |&code| code as f32 * scale - least)
            });
            for (i, (own, value)) in own.zip(values.map(f32::from_bits)).enumerate() {
                assert!(own == value, "{name} column {i}: {own} for {value}");
            }
        }
    }
}

#[test]
fn every_program_runs_on_the_matrix_unit_without_local_memory() {
    for target in TARGETS {
        for weights in ALL {
            let forms = [false, true];
            let matrices = forms.map(|ahead| TILES.map(|n| (dense(weights, n, ahead), 3072)));
            let banks = [768, 4096].map(|columns| (routed(weights), columns));
            for (matrix, columns) in matrices.into_iter().flatten().chain(banks) {
                if matrix.form.tiles() > weights.widest(target) {
                    assert!(int8_product(target, matrix, columns, Int8Out::Plain).is_err());
                    continue;
                }
                for out in [Int8Out::Plain, Int8Out::Activated] {
                    let kernel = int8_product(target, matrix, columns, out).unwrap();
                    let bounds = kernel.descriptor.bounds;
                    assert_eq!(bounds.max_local_bytes, 0);
                    let shared = [bounds.static_shared_bytes, bounds.max_dynamic_shared_bytes];
                    assert_eq!(shared, matrix.shared());
                    assert!(shared[0] + shared[1] <= 96 << 10, "{matrix:?} {shared:?}");
                    let text = kernel.image.text();
                    assert!(text.contains(".row.col.s32.s8.s8.s32"));
                    let asks = !matches!(matrix.form, Int8Form::Dense { ahead: false, .. });
                    assert_eq!(text.contains("prefetch.global.L2"), asks, "{matrix:?}");
                }
            }
        }
        int8_rows(target).unwrap();
    }
    for columns in [0, 128, 260, 1 << 17] {
        for weights in ALL {
            let program = int8_product(
                Target::Sm121a,
                dense(weights, 2, false),
                columns,
                Int8Out::Plain,
            );
            assert!(program.is_err());
        }
    }
}

#[test]
fn a_launch_covers_every_row_and_token_once() {
    let weights = Int8Weights::Q6K;
    for tiles in TILES {
        for (rows, tokens) in [(16, 1), (72, 17), (4608, 1024), (3072, 65)] {
            let grid = int8_dense_grid(weights, tiles, Int8Out::Plain, [rows, tokens]);
            let grid = grid.unwrap().grid;
            assert_eq!(grid, [tokens.div_ceil(8 * tiles), rows.div_ceil(64), 1]);
        }
        assert!(int8_dense_grid(weights, tiles, Int8Out::Plain, [15, 4]).is_none());
        assert!(int8_dense_grid(weights, tiles, Int8Out::Plain, [16, 0]).is_none());
        assert!(int8_dense_grid(weights, tiles, Int8Out::Activated, [72, 4]).is_none());
        let wide = 8 * tiles as usize;
        assert_eq!(
            [1, wide, wide + 1].map(|n| int8_dense_tokens(tiles, n)),
            [wide, wide, 2 * wide]
        );
    }
    for shape in [[255, 1], [0, 1], [256, 0]] {
        assert!(int8_rows_grid(shape).is_none());
    }
    assert_eq!(int8_rows_grid([3072, 5]).unwrap().grid, [3, 5, 1]);
    assert_eq!(int8_rows_grid([768, 1]).unwrap().grid, [1, 1, 1]);
}

#[test]
fn a_tile_names_its_matrix_its_rows_and_its_lines() {
    let weights = Int8Weights::Mxfp4;
    let (shape, matrix) = ([768, 4096], 768 / 32 * 17 * 4096);
    let jobs: Vec<_> = (0..40).map(|i| (3, i)).chain([(1, 7)]).collect();
    let header = int8_header(&jobs);
    assert_eq!(header, 3 * INT8_TILE);
    let (input, output) = (40 * 864, jobs.len() * 4608);
    let mut bytes = vec![0; header];
    let at = header + 4096;
    let bank = 4 * matrix as u64;
    let up = Int8Out::Activated;
    let sizes = [input, output];
    let launch = int8_descriptors((weights, shape), bank, &jobs, up, at, sizes, &mut bytes);
    assert_eq!(launch.unwrap().grid, [8, 3, 1]);
    let words: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b) as usize)
        .collect();
    let tiles = words.as_chunks::<{ INT8_TILE / 4 }>().0;
    let heads: Vec<_> = tiles
        .iter()
        .map(|tile| [tile[0], tile[1], tile[2]])
        .collect();
    assert_eq!(
        heads,
        [[3 * matrix, 32, 0], [3 * matrix, 8, 32], [matrix, 1, 40]]
    );
    assert_eq!(tiles[1][4..6], [at + 32 * 864, at + 33 * 864]);
    // A lane past the last token reads the last one.
    assert!(tiles[2][4..].iter().all(|&row| row == at + 7 * 864));
    let mut refuse = |jobs: &[(usize, usize)], at, sizes| {
        int8_descriptors((weights, shape), bank, jobs, up, at, sizes, &mut bytes).is_none()
    };
    assert!(refuse(&jobs, header - 16, [input, output]));
    assert!(refuse(&jobs, at + 8, [input, output]));
    assert!(refuse(&jobs, at, [input, output - 2]));
    assert!(refuse(&jobs, at, [input - 864 * 8, output]));
    let mut far = jobs.clone();
    far[40].0 = 4;
    assert!(refuse(&far, at, [input, output]));
}

/// A dense launch on the host. The rows behind the last token hold no number.
fn dense_answer(
    matrix: Int8Matrix,
    out: Int8Out,
    bank: &[u8],
    [rows, columns]: [usize; 2],
    x: &[f32],
) -> Vec<u8> {
    let Int8Form::Dense { tiles, .. } = matrix.form else {
        unreachable!()
    };
    let weights = matrix.weights;
    let target = if tiles > weights.widest(Target::Sm121a) {
        Target::Sm86
    } else {
        Target::Sm121a
    };
    let kernel = int8_product(target, matrix, columns as u32, out).unwrap();
    let tokens = x.len() / columns;
    let mut input = coded(x, columns);
    let reads = int8_dense_tokens(tiles, tokens);
    input.resize(reads * int8_row_bytes(columns), 0xff);
    let mut memory = Memory::default();
    let to = [bank.to_vec(), input, vec![0xa5; tokens * out.line(rows)]];
    let [bank, input, to] = to.map(|data| memory.add(data));
    let mut args = vec![bank, input, to, rows as u64, tokens as u64];
    if weights.tabled() {
        args.push(memory.add(table(weights)));
    }
    let grid = int8_dense_grid(weights, tiles, out, [rows as u32, tokens as u32]);
    run(&kernel, &grid.unwrap(), &args, &mut memory);
    memory.bytes(to).to_vec()
}

#[test]
fn a_dense_program_answers_the_definition_in_every_tile() {
    for weights in ALL {
        let mut noise = Noise::new();
        // the last tile of rows begins inside the one before, and each row of eight starts elsewhere in a piece
        for ([rows, columns], out) in [
            ([72, 256], Int8Out::Plain),
            ([30, 768], Int8Out::Plain),
            ([128, 512], Int8Out::Activated),
        ] {
            let bank = noise.matrix(weights, [rows, columns]);
            let own = all_groups(weights, &bank, columns);
            let tokens = 19;
            let mut x = noise.row(tokens * columns);
            x[..32].fill(0.);
            x[columns + 32..columns + 64].fill(1e-38);
            if out == Int8Out::Plain {
                x[2 * columns + 40] = f32::NAN;
                x[3 * columns + 100] = f32::NEG_INFINITY;
            }
            let run = |tiles, ahead, x: &[f32]| {
                let matrix = dense(weights, tiles, ahead);
                dense_answer(matrix, out, &bank, [rows, columns], x)
            };
            let case = format!("{weights:?} [{rows}, {columns}]");
            let first = run(2, false, &x);
            for (t, line) in first.chunks_exact(out.line(rows)).enumerate() {
                let token = &x[t * columns..][..columns];
                holds(line, out, &own, token, &format!("{case} token {t}"));
            }
            let widest = weights.widest(Target::Sm86);
            for (tiles, ahead) in [(4, false), (widest, false), (2, true), (widest, true)] {
                let same = run(tiles, ahead, &x) == first;
                assert!(same, "{case} in tiles of {tiles}, ahead {ahead}");
            }
            let last = (tokens - 1) * columns;
            let alone = run(2, true, &x[last..]);
            assert!(first.ends_with(&alone), "{case} alone");
        }
    }
}

#[test]
fn a_routed_program_answers_the_definition_in_every_tile() {
    for weights in ALL {
        let mut noise = Noise::new();
        for (columns, rows, out) in [(768, 512, Int8Out::Activated), (4096, 128, Int8Out::Plain)] {
            let experts = 3;
            let bank = noise.matrix(weights, [experts * rows, columns]);
            let own = all_groups(weights, &bank, columns);
            let x = noise.row(11 * columns);
            let input = coded(&x, columns);
            let kernel = int8_product(Target::Sm121a, routed(weights), columns as u32, out);
            let kernel = kernel.unwrap();
            let run = |jobs: &[(usize, usize)]| {
                let header = int8_header(jobs);
                let mut packet = vec![0; header];
                let shape = [columns, rows].map(|n| n as u32);
                let sizes = [input.len(), jobs.len() * out.line(rows)];
                let size = bank.len() as u64;
                let grid = int8_descriptors(
                    (weights, shape),
                    size,
                    jobs,
                    out,
                    header,
                    sizes,
                    &mut packet,
                );
                packet.extend(&input);
                let mut memory = Memory::default();
                let data = [bank.clone(), packet, vec![0xa5; sizes[1]]];
                let [bank, packet, to] = data.map(|data| memory.add(data));
                let mut args = vec![bank, packet, to, rows as u64];
                if weights.tabled() {
                    args.push(memory.add(table(weights)));
                }
                run(&kernel, &grid.unwrap(), &args, &mut memory);
                memory.bytes(to).to_vec()
            };
            let jobs: Vec<_> = (0..11).map(|t| (2, t)).chain([(0, 4)]).collect();
            let together = run(&jobs);
            let lines = together.chunks_exact(out.line(rows));
            for (&(id, t), line) in jobs.iter().zip(lines) {
                let case = format!("{weights:?} of {columns}, expert {id} token {t}");
                let token = &x[t * columns..][..columns];
                holds(line, out, &own[id * rows..][..rows], token, &case);
            }
            let line = out.line(rows);
            assert!(
                run(&[(2, 9)]) == together[9 * line..][..line],
                "{weights:?} alone"
            );
        }
    }
}
