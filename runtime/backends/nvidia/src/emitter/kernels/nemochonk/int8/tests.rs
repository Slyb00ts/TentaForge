// =============================================================================
// File: tests.rs
// Description: The INT8 prompt products as text and against their definition, block by block on the host.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::int8
// =============================================================================

use super::*;
use definition::{
    Group, answer, blocks, coded, groups, int16_answer, int16_blocks, int16_coded, int16_codes,
    spanned, table, threaded,
};
use interpreter::{Memory, run};
use tenta_execution_artifact::{LineOrder, TURNED_ROWS, turn_mxfp4_tiles};

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card;
pub(in super::super) mod definition;
mod interpreter;

const TARGETS: [Target; 3] = [Target::Sm86, Target::Sm89, Target::Sm121a];

#[test]
fn a_coarse_scan_covers_the_last_partial_group() {
    let columns = 3072;
    for target in TARGETS {
        for width in COARSE_SCAN_GROUPS {
            let kernel = coarse_scan_group(target, columns, width).unwrap();
            let shared = kernel.descriptor.bounds.static_shared_bytes;
            assert_eq!(
                shared as usize,
                width as usize * coarse_planes_bytes(columns)
            );
            for count in [1, width, width + 1, 13] {
                let (launch, turns) = coarse_scan_group_grid([262_144, count], 48, width);
                assert!(turns > 0);
                assert_eq!(launch.grid[1], count.div_ceil(width));
            }
        }
        for width in [0, 3, 16] {
            assert!(coarse_scan_group(target, columns, width).is_err());
        }
    }
}

const TILES: [u32; 5] = [2, 4, 8, 16, 24];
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

/// A tile that stores `out` as a prompt's block takes it.
fn dense((weights, out): (Int8Weights, Int8Out), tiles: u32, ahead: bool) -> Int8Matrix {
    let small = matches!(
        weights,
        Int8Weights::Q8_0 | Int8Weights::Mxfp4 | Int8Weights::Spans | Int8Weights::Threads
    );
    let tall = out == Int8Out::Activated || tiles >= 16 && small;
    let ahead = ahead && weights.loads_ahead(tiles);
    Int8Matrix {
        weights,
        form: Int8Form::Dense { tiles, ahead, tall },
        codes: Int8Codes::Eight,
    }
}

/// The same over sixteen-bit codes.
fn wide(weights: Int8Weights, tiles: u32, ahead: bool) -> Int8Matrix {
    Int8Matrix {
        weights,
        form: Int8Form::Dense {
            tiles,
            ahead,
            tall: false,
        },
        codes: Int8Codes::Sixteen,
    }
}

/// The program of one row over so many matrices.
fn lone(weights: Int8Weights, parts: usize) -> Int8Matrix {
    Int8Matrix {
        weights,
        form: Int8Form::Lone {
            parts: parts as u32,
        },
        codes: Int8Codes::Sixteen,
    }
}

/// The programs of one row over so many matrices of these weights, and behind them those of two and more.
fn lones(weights: Int8Weights, parts: usize) -> Vec<Int8Matrix> {
    let matrix = lone(weights, parts);
    let parts = parts as u32;
    let walks = (1..=MOST_WALKED).filter(|_| !weights.tabled());
    let walks = walks.map(|tokens| Int8Matrix {
        form: Int8Form::Walk { parts, tokens },
        ..matrix
    });
    [matrix].into_iter().chain(walks).collect()
}

/// The rows that such a program reads.
fn walked(matrix: Int8Matrix) -> usize {
    match matrix.form {
        Int8Form::Walk { tokens, .. } => tokens as usize,
        _ => 1,
    }
}

fn routed(weights: Int8Weights) -> Int8Matrix {
    picking(weights, 8)
}

/// Picked matrices in tiles of so many eights of tokens.
fn picking(weights: Int8Weights, tiles: u32) -> Int8Matrix {
    Int8Matrix {
        weights,
        form: Int8Form::Routed { tiles },
        codes: Int8Codes::Eight,
    }
}

/// The packet of picked matrices of `size` bytes over sixteen-bit codes, `step` of them a row, as the card's cutter
/// writes it: tiles of one matrix and up to four rows, one tile with none, the rows behind them. And the tiles' count.
fn picked(jobs: &[(usize, usize)], size: usize, step: usize, rows: &[u8]) -> (Vec<u8>, usize) {
    let cut: Vec<_> = jobs
        .chunk_by(|a, b| a.0 == b.0)
        .flat_map(|run| run.chunks(4))
        .collect();
    let at = 32 * (cut.len() + 1);
    let mut words = Vec::new();
    let mut line = 0;
    for tile in &cut {
        words.extend([size * tile[0].0, tile.len(), line, 0]);
        words.extend((0..4).map(|t| at + step * tile[t.min(tile.len() - 1)].1));
        line += tile.len();
    }
    words.extend([0; 8]);
    let mut packet: Vec<u8> = words
        .iter()
        .flat_map(|&word| (word as u32).to_le_bytes())
        .collect();
    packet.extend(rows);
    (packet, cut.len() + 1)
}

/// Bytes of a stored row of whole units, an odd number of spans too: a card's share in tiles may be one.
fn row_bytes(weights: Int8Weights, columns: usize) -> usize {
    let [unit, bytes] = weights.unit().map(|n| n as usize);
    assert!(columns.is_multiple_of(unit));
    columns / unit * bytes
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
        if weights == Int8Weights::Spans {
            return spanned(&self.matrix(Int8Weights::Q8_0, [rows, columns]), columns);
        }
        // where a unit's own factor lies, and its length
        let (factor, length) = match weights {
            Int8Weights::Q8_0 => (0, 34),
            Int8Weights::Mxfp4 => (0, 17),
            Int8Weights::Q6K => (208, 210),
            _ => (0, weights.unit()[1] as usize),
        };
        let bytes = rows * row_bytes(weights, columns);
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
    bank.chunks_exact(row_bytes(weights, columns))
        .map(|row| groups(weights, row, grid.as_deref().unwrap_or_default()))
        .collect()
}

/// What each row of a bank of `columns` answers a token of sixteen-bit codes.
fn int16_answers(weights: Int8Weights, bank: &[u8], token: &[f32]) -> Vec<f32> {
    let grid = weights.tabled().then(|| table(weights).split_off(4224));
    let token_codes = int16_codes(token);
    bank.chunks_exact(weights.stride(token.len() as u32).unwrap() as usize)
        .map(|row| int16_blocks(weights, row, grid.as_deref().unwrap_or_default()))
        .map(|row| int16_answer(&row, &token_codes))
        .collect()
}

/// Hold a line to the definition: every plain output to its bits, any NaN for a NaN, and a stored activation to a code
/// and the device's exponential around the activation of the definition's sum.
fn holds(
    line: &[u8],
    (weights, out): (Int8Weights, Int8Out),
    rows: &[Vec<Group>],
    token: &[f32],
    case: &str,
) {
    let token = blocks(token);
    let sums: Vec<_> = rows
        .iter()
        .map(|row| answer(weights, row, &token))
        .collect();
    holds_sums(line, out, Int8Codes::Eight, &sums, case);
}

fn holds_sums(line: &[u8], out: Int8Out, codes: Int8Codes, sums: &[f32], case: &str) {
    let n = sums.len();
    for (r, &sum) in sums.iter().enumerate() {
        if out == Int8Out::Plain {
            let own = f32::from_le_bytes(line.as_chunks::<4>().0[r]);
            let same = own.to_bits() == sum.to_bits() || own.is_nan() && sum.is_nan();
            assert!(same, "{case} row {r}: {own} for {sum}");
            continue;
        }
        if out == Int8Out::Halves {
            let own = u16::from_le_bytes(line.as_chunks::<2>().0[r]);
            let same =
                own == tenta_quant::f32_to_fp16(sum) || own & 0x7fff > 0x7c00 && sum.is_nan();
            assert!(same, "{case} row {r}: {own:#x} for {sum}");
            continue;
        }
        let scale = f32::from_le_bytes(line[n..].as_chunks::<4>().0[r / 32]);
        let byte =
            |row: usize| f32::from(line[row * int8_row_bytes(n) + int8_place(r)].cast_signed());
        let own = match codes {
            Int8Codes::Eight => byte(0) * scale,
            Int8Codes::Sixteen => (256. * byte(1) + byte(0)) * scale,
        };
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
            let outs = [Int8Out::Plain, Int8Out::Activated];
            let pairs = forms.map(|ahead| [1, 2, 4, 8].map(|n| (wide(weights, n, ahead), 3072)));
            let codes = [Int8Codes::Eight, Int8Codes::Sixteen];
            let banks = codes.map(|codes| {
                let matrix = Int8Matrix {
                    codes,
                    ..routed(weights)
                };
                [768, 4096].map(|columns| (matrix, columns))
            });
            let picked = picking(weights, weights.picked(target));
            let banks = banks
                .into_iter()
                .flatten()
                .chain([768, 4096].map(|n| (picked, n)));
            let rows = [1, 2, MOST_PARTS].map(|parts| (lone(weights, parts), 3072));
            let wide = [(lone(weights, 1), 12288)];
            let others = pairs.into_iter().flatten().chain(rows).chain(wide);
            let others = others.chain(banks);
            let others =
                others.flat_map(|(matrix, columns)| outs.map(|out| (matrix, columns, out)));
            let tiles = outs.into_iter().flat_map(|out| {
                let of = |ahead| TILES.map(|n| (dense((weights, out), n, ahead), 3072, out));
                forms.map(of).into_iter().flatten()
            });
            for (matrix, columns, out) in tiles.chain(others) {
                if matrix.tiles() > weights.widest(target, out) {
                    assert!(int8_product(target, matrix, columns, out).is_err());
                    continue;
                }
                let kernel = int8_product(target, matrix, columns, out).unwrap();
                let bounds = kernel.descriptor.bounds;
                assert_eq!(bounds.max_local_bytes, 0);
                let shared = [bounds.static_shared_bytes, bounds.max_dynamic_shared_bytes];
                assert_eq!(shared, matrix.shared(columns, out));
                assert!(shared[0] + shared[1] <= 96 << 10, "{matrix:?} {shared:?}");
                let text = kernel.image.text();
                assert!(text.contains(".row.col.s32.s8.s8.s32"));
                let asks = match matrix.form {
                    Int8Form::Dense { ahead, .. } => ahead,
                    Int8Form::Routed { .. } => matrix.codes == Int8Codes::Eight,
                    Int8Form::Ring { .. } => false,
                    Int8Form::Lone { .. } => target == Target::Sm121a,
                    Int8Form::Walk { .. } | Int8Form::Boxes => false,
                };
                assert_eq!(text.contains("prefetch.global.L2"), asks, "{matrix:?}");
            }
        }
        for codes in [Int8Codes::Eight, Int8Codes::Sixteen] {
            int8_rows(target, codes).unwrap();
        }
    }
    for columns in [0, 128, 260, 1 << 17] {
        for weights in ALL {
            let program = int8_product(
                Target::Sm121a,
                dense((weights, Int8Out::Plain), 2, false),
                columns,
                Int8Out::Plain,
            );
            assert!(program.is_err());
        }
    }
}

/// The tile whose stages are boxes.
const BOXES: Int8Matrix = Int8Matrix {
    weights: Int8Weights::Spans,
    form: Int8Form::Boxes,
    codes: Int8Codes::Eight,
};

#[test]
fn a_tile_of_boxes_is_the_newest_cards_alone_and_reads_whole_rows() {
    for (out, columns) in [
        (Int8Out::Plain, 768),
        (Int8Out::Halves, 9216),
        (Int8Out::Activated, 3072),
    ] {
        for target in [Target::Sm86, Target::Sm89] {
            assert!(int8_product(target, BOXES, columns, out).is_err());
            assert!(!int8_boxed(target, Int8Weights::Spans, 24));
        }
        let kernel = int8_product(Target::Sm121a, BOXES, columns, out).unwrap();
        let bounds = kernel.descriptor.bounds;
        assert_eq!(bounds.max_local_bytes, 0);
        let shared = [bounds.static_shared_bytes, bounds.max_dynamic_shared_bytes];
        assert_eq!(shared, BOXES.shared(columns, out));
        assert!(shared[0] + shared[1] <= 96 << 10, "{shared:?}");
        let text = kernel.image.text();
        assert!(text.contains(".extern .shared .align 128 .b8 smem[]"));
        assert!(text.contains(".param .align 64 .b8 code_map[128]"));
        assert!(text.contains("cvta.param.u64"));
        // three views and two words, then the maps at the next multiple of 64
        let (places, bytes) = kernel.descriptor.layout();
        assert_eq!(places, [0, 8, 16, 24, 28, 64, 192, 320]);
        assert_eq!(bytes, 448);
        // a stage of each parity on the way at first, one more a turn
        let copies = text.matches("cp.async.bulk.tensor.2d").count();
        assert_eq!(copies, 3 * 3);
    }
    for weights in ALL {
        assert!(!int8_boxed(Target::Sm121a, weights, 24));
        let of = Int8Matrix { weights, ..BOXES };
        assert!(int8_product(Target::Sm121a, of, 3072, Int8Out::Plain).is_err());
    }
    assert!(int8_boxed(Target::Sm121a, Int8Weights::Spans, 24));
    assert!(!int8_boxed(Target::Sm121a, Int8Weights::Spans, 16));
    let wide = Int8Matrix {
        codes: Int8Codes::Sixteen,
        ..BOXES
    };
    assert!(int8_product(Target::Sm121a, wide, 3072, Int8Out::Plain).is_err());
    // the last box of rows begins inside the one before
    let grid = |rows, tokens| int8_dense_grid(BOXES, Int8Out::Plain, [rows, tokens]);
    assert_eq!(grid(224, 193).unwrap().grid, [2, 2, 1]);
    assert_eq!(grid(9216, 2048).unwrap().grid, [11, 72, 1]);
    assert!(grid(127, 4).is_none() && grid(128, 0).is_none());
    let [weights, codes, scales] = int8_boxes(3072);
    assert_eq!([weights.inner, weights.stride], [3264; 2]);
    assert_eq!([codes.inner, codes.stride], [3072, 3456]);
    assert_eq!([scales.inner, scales.stride, scales.width], [384, 3456, 16]);
}

#[test]
fn a_launch_covers_every_row_and_token_once() {
    let cases = TILES.map(|tiles| {
        [
            (Int8Weights::Q6K, tiles, 64),
            (Int8Weights::Q8_0, tiles, 64),
        ]
    });
    for (weights, tiles, mut height) in cases.into_iter().flatten() {
        let matrix = dense((weights, Int8Out::Plain), tiles, false);
        if weights == Int8Weights::Q8_0 && tiles >= 16 {
            height = 128;
        }
        for (rows, tokens) in [(16, 1), (72, 17), (4608, 1024), (3072, 65)] {
            let grid = int8_dense_grid(matrix, Int8Out::Plain, [rows, tokens]);
            let grid = grid.unwrap().grid;
            assert_eq!(grid, [tokens.div_ceil(8 * tiles), rows.div_ceil(height), 1]);
        }
        assert!(int8_dense_grid(matrix, Int8Out::Plain, [15, 4]).is_none());
        assert!(int8_dense_grid(matrix, Int8Out::Plain, [16, 0]).is_none());
        assert!(int8_dense_grid(matrix, Int8Out::Activated, [72, 4]).is_none());
        let wide = 8 * tiles as usize;
        assert_eq!(
            [1, wide, wide + 1].map(|n| int8_dense_tokens(matrix, n)),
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
    let jobs: Vec<_> = (0..72).map(|i| (3, i)).chain([(1, 7)]).collect();
    let header = int8_header(routed(weights), &jobs);
    assert_eq!(header, 3 * int8_tile(64));
    let (input, output) = (72 * 864, jobs.len() * 4608);
    let mut bytes = vec![0; header];
    let at = header + 4096;
    let bank = 4 * matrix as u64;
    let up = Int8Out::Activated;
    let sizes = [input, output];
    let read = routed(weights);
    let launch = int8_descriptors((read, shape), bank, &jobs, up, at, sizes, &mut bytes);
    assert_eq!(launch.unwrap().grid, [8, 3, 1]);
    let words: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b) as usize)
        .collect();
    let tiles = words.as_chunks::<{ int8_tile(64) / 4 }>().0;
    let heads: Vec<_> = tiles
        .iter()
        .map(|tile| [tile[0], tile[1], tile[2]])
        .collect();
    assert_eq!(
        heads,
        [[3 * matrix, 64, 0], [3 * matrix, 8, 64], [matrix, 1, 72]]
    );
    assert_eq!(tiles[1][4..6], [at + 64 * 864, at + 65 * 864]);
    // A lane past the last token reads the last one.
    assert!(tiles[2][4..].iter().all(|&row| row == at + 7 * 864));
    let mut refuse = |jobs: &[(usize, usize)], at, sizes| {
        int8_descriptors((read, shape), bank, jobs, up, at, sizes, &mut bytes).is_none()
    };
    assert!(refuse(&jobs, header - 16, [input, output]));
    assert!(refuse(&jobs, at + 8, [input, output]));
    assert!(refuse(&jobs, at, [input, output - 2]));
    assert!(refuse(&jobs, at, [input - 864 * 8, output]));
    let mut far = jobs.clone();
    far[72].0 = 4;
    assert!(refuse(&far, at, [input, output]));
}

/// The copy that a card writes is the definition's, of every row and to the last scale, and its values are off by no more
/// than half a step of theirs.
#[test]
fn a_copy_with_one_scale_a_span_is_written_as_defined() {
    let [rows, columns] = [5, 1536];
    let bank = Noise::new().matrix(Int8Weights::Q8_0, [rows, columns]);
    let own = spanned(&bank, columns);
    assert_eq!(own.len(), bank.len());
    let grid = int8_spans_grid([columns as u32, rows as u32]).unwrap();
    assert_eq!(grid.grid, [2, 5, 1]);
    for target in TARGETS {
        let kernel = int8_spans(target).unwrap();
        assert_eq!(kernel.descriptor.bounds.max_local_bytes, 0);
        let mut memory = Memory::default();
        let [from, to] = [bank.clone(), vec![0; bank.len()]].map(|data| memory.add(data));
        run(&kernel, &grid, &[from, to, columns as u64], &mut memory);
        assert!(memory.bytes(to) == own, "{target:?}");
    }
    let [file, copy] = [(Int8Weights::Q8_0, &bank), (Int8Weights::Spans, &own)]
        .map(|(weights, bank)| all_groups(weights, bank, columns));
    for (file, copy) in file.iter().flatten().zip(copy.iter().flatten()) {
        for (a, b) in file.0.iter().zip(&copy.0) {
            let [a, b] = [(a, file.1), (b, copy.1)].map(|(&code, scale)| code as f32 * scale);
            assert!((a - b).abs() <= 0.501 * copy.1, "{a} {b} {}", copy.1);
        }
    }
    for shape in [[128, 1], [0, 1], [256, 0]] {
        assert!(int8_spans_grid(shape).is_none());
    }
    // a decode row and a picked matrix have no use for the copy
    for matrix in [
        wide(Int8Weights::Spans, 2, true),
        routed(Int8Weights::Spans),
        lone(Int8Weights::Spans, 1),
    ] {
        assert!(int8_product(Target::Sm121a, matrix, 3072, Int8Out::Plain).is_err());
    }
}

/// The lanes' order of a matrix is the definition's, and a product over it has the bits of one over the file's rows, in every tile
/// and for every number of tokens.
#[test]
fn weights_in_the_order_of_the_lanes_leave_the_bits_of_the_file() {
    let mut noise = Noise::new();
    for ([rows, columns], out) in [
        ([144, 256], Int8Out::Plain),
        ([48, 768], Int8Out::Plain),
        ([80, 256], Int8Out::Halves),
        ([128, 1536], Int8Out::Activated),
    ] {
        let bank = noise.matrix(Int8Weights::Q8_0, [rows, columns]);
        let own = threaded(&bank, columns);
        assert_eq!(own.len(), bank.len());
        let grid = int8_threads_grid([columns as u32, rows as u32]).unwrap();
        for target in TARGETS {
            let kernel = int8_threads(target).unwrap();
            assert_eq!(kernel.descriptor.bounds.max_local_bytes, 0);
            let mut memory = Memory::default();
            let [from, to] = [bank.clone(), vec![0; bank.len()]].map(|data| memory.add(data));
            run(&kernel, &grid, &[from, to, columns as u64], &mut memory);
            assert!(memory.bytes(to) == own, "{target:?}");
        }
        for tokens in [1, 19, 129] {
            let x = noise.row(tokens * columns);
            let answer = |weights, bank: &[u8], tiles, ahead| {
                let matrix = dense((weights, out), tiles, ahead);
                dense_answer(matrix, out, bank, [rows, columns], &x)
            };
            let file = answer(Int8Weights::Q8_0, &bank, 4, false);
            for (tiles, ahead) in [(2, false), (2, true), (4, true), (8, true), (16, false)] {
                let same = answer(Int8Weights::Threads, &own, tiles, ahead) == file;
                assert!(
                    same,
                    "[{rows}, {columns}] {out:?} {tokens} in {tiles} {ahead}"
                );
            }
        }
    }
    // whole warps' rows and whole pairs of spans, and a prompt's dense product alone
    for shape in [[128, 16], [0, 16], [256, 24], [256, 0]] {
        assert!(int8_threads_grid(shape).is_none());
    }
    let tile = dense((Int8Weights::Threads, Int8Out::Plain), 2, true);
    assert!(int8_dense_grid(tile, Int8Out::Plain, [72, 4]).is_none());
    for matrix in [
        wide(Int8Weights::Threads, 2, true),
        routed(Int8Weights::Threads),
        lone(Int8Weights::Threads, 1),
    ] {
        assert!(int8_product(Target::Sm86, matrix, 3072, Int8Out::Plain).is_err());
    }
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
    let codes = matrix.codes;
    let target = if tiles > weights.widest(Target::Sm121a, out) {
        Target::Sm86
    } else {
        Target::Sm121a
    };
    let kernel = int8_product(target, matrix, columns as u32, out).unwrap();
    let tokens = x.len() / columns;
    let mut input = match codes {
        Int8Codes::Eight => coded(x, columns),
        Int8Codes::Sixteen => int16_coded(x, columns),
    };
    let reads = int8_dense_tokens(matrix, tokens);
    input.resize(reads * codes.row_bytes(columns), 0xff);
    let mut memory = Memory::default();
    let to = [
        bank.to_vec(),
        input,
        vec![0xa5; tokens * out.line(codes, rows)],
    ];
    let [bank, input, to] = to.map(|data| memory.add(data));
    let mut args = vec![bank, input, to, rows as u64, tokens as u64];
    if weights.tabled() {
        args.push(memory.add(table(weights)));
    }
    let grid = int8_dense_grid(matrix, out, [rows as u32, tokens as u32]);
    run(&kernel, &grid.unwrap(), &args, &mut memory);
    memory.bytes(to).to_vec()
}

#[test]
fn a_dense_program_answers_the_definition_in_every_tile() {
    for weights in ALL.into_iter().chain([Int8Weights::Spans]) {
        let mut noise = Noise::new();
        // the last tile of rows begins inside the one before, and each row of eight starts elsewhere in a piece
        for ([rows, columns], out) in [
            ([72, 256], Int8Out::Plain),
            ([30, 768], Int8Out::Plain),
            ([72, 256], Int8Out::Halves),
            ([128, 512], Int8Out::Activated),
        ] {
            let bank = noise.matrix(weights, [rows, columns]);
            let own = all_groups(weights, &bank, columns);
            let tokens = 19;
            let mut x = noise.row(tokens * columns);
            x[..32].fill(0.);
            x[columns + 32..columns + 64].fill(1e-38);
            if out != Int8Out::Activated {
                x[2 * columns + 40] = f32::NAN;
                x[3 * columns + 100] = f32::NEG_INFINITY;
            }
            let run = |tiles, ahead, x: &[f32]| {
                let matrix = dense((weights, out), tiles, ahead);
                dense_answer(matrix, out, &bank, [rows, columns], x)
            };
            let case = format!("{weights:?} [{rows}, {columns}]");
            let first = run(2, false, &x);
            for (t, line) in first
                .chunks_exact(out.line(Int8Codes::Eight, rows))
                .enumerate()
            {
                let token = &x[t * columns..][..columns];
                let case = format!("{case} token {t}");
                holds(line, (weights, out), &own, token, &case);
            }
            // a narrow tile without the activation is half as tall
            let widest = [Target::Sm86, Target::Sm121a].map(|target| weights.widest(target, out));
            let tiles = [4, widest[0], widest[1]].map(|tiles| (tiles, false));
            for (tiles, ahead) in tiles.into_iter().chain([(2, true), (widest[1], true)]) {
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
fn a_decode_row_has_the_bits_of_the_shared_definition_alone_and_in_every_tile() {
    for weights in ALL {
        let mut noise = Noise::new();
        for ([rows, columns], out) in [
            ([72, 256], Int8Out::Plain),
            ([30, 768], Int8Out::Plain),
            ([128, 512], Int8Out::Activated),
        ] {
            let bank = noise.matrix(weights, [rows, columns]);
            let tokens = 9;
            let mut x = noise.row(tokens * columns);
            x[..32].fill(0.);
            x[columns + 32..columns + 64].fill(1e-38);
            if out == Int8Out::Plain {
                x[2 * columns + 40] = f32::NAN;
                x[3 * columns + 100] = f32::NEG_INFINITY;
            }
            let run = |tiles, ahead, x: &[f32]| {
                let matrix = wide(weights, tiles, ahead);
                dense_answer(matrix, out, &bank, [rows, columns], x)
            };
            let case = format!("{weights:?} [{rows}, {columns}]");
            let first = run(1, false, &x);
            let line = out.line(Int8Codes::Sixteen, rows);
            for (t, line) in first.chunks_exact(line).enumerate() {
                let sums = int16_answers(weights, &bank, &x[t * columns..][..columns]);
                let case = format!("{case} token {t}");
                holds_sums(line, out, Int8Codes::Sixteen, &sums, &case);
            }
            for (tiles, ahead) in [(1, true), (2, true), (4, false), (8, true)] {
                let same = run(tiles, ahead, &x) == first;
                assert!(same, "{case} in tiles of {tiles}, ahead {ahead}");
            }
            let last = (tokens - 1) * columns;
            let alone = run(1, true, &x[last..]);
            assert!(first.ends_with(&alone), "{case} alone");
        }
    }
}

#[test]
fn a_few_rows_have_the_bits_of_the_shared_definition_over_every_matrix_of_their_launch() {
    for weights in ALL {
        let mut noise = Noise::new();
        for (columns, parts, out) in [
            (256, vec![72], Int8Out::Plain),
            (768, vec![30, 128, 72], Int8Out::Plain),
            (1536, vec![128], Int8Out::Activated),
            // more blocks of columns than a block has threads
            (8192, vec![16], Int8Out::Plain),
        ] {
            let programs = lones(weights, parts.len()).into_iter();
            let programs =
                programs.flat_map(|matrix| [Target::Sm86, Target::Sm121a].map(|t| (matrix, t)));
            for (matrix, target) in programs {
                let banks: Vec<_> = parts
                    .iter()
                    .map(|&rows| noise.matrix(weights, [rows, columns]))
                    .collect();
                let tokens = walked(matrix);
                let mut x = noise.row(tokens * columns);
                x[32..64].fill(1e-38);
                let sums: Vec<Vec<_>> = banks
                    .iter()
                    .map(|bank| {
                        let rows = x.chunks_exact(columns);
                        rows.flat_map(|x| int16_answers(weights, bank, x)).collect()
                    })
                    .collect();
                let rows: Vec<_> = parts.iter().map(|&rows| rows as u32).collect();
                let kernel = int8_product(target, matrix, columns as u32, out).unwrap();
                let units = [2, 5][usize::from(target == Target::Sm121a)];
                let (grid, firsts, turns) =
                    int8_lone_grid(matrix, columns as u32, &rows, units).unwrap();
                let mut memory = Memory::default();
                let input = x.iter().flat_map(|v| v.to_le_bytes()).collect();
                let input = memory.add(input);
                let banks: Vec<_> = banks.into_iter().map(|bank| memory.add(bank)).collect();
                let lines: Vec<_> = parts
                    .iter()
                    .map(|rows| memory.add(vec![0xa5; 4 * rows * tokens]))
                    .collect();
                let mut args = vec![banks[0], input, lines[0], u64::from(rows[0])];
                if weights.tabled() {
                    args.push(memory.add(table(weights)));
                }
                for part in 1..parts.len() {
                    let words = [rows[part], firsts[part]].map(u64::from);
                    args.extend([banks[part], lines[part]].into_iter().chain(words));
                }
                args.extend(turns.map(u64::from));
                run(&kernel, &grid, &args, &mut memory);
                for (sums, line) in sums.into_iter().zip(lines) {
                    let line = memory.bytes(line).to_vec();
                    let case = format!("{matrix:?} of {columns} on {target:?}");
                    if out == Int8Out::Plain {
                        holds_sums(&line, out, Int8Codes::Sixteen, &sums, &case);
                        continue;
                    }
                    for (own, sum) in line.as_chunks::<4>().0.iter().zip(sums) {
                        let own = f32::from_le_bytes(*own);
                        let up = (16. * (sum.max(0.) / 16.).tanh()).powi(2);
                        assert!((own - up).abs() <= 1e-5 + 1e-4 * up, "{case}: {own} {up}");
                    }
                }
            }
        }
    }
}

#[test]
fn a_decode_rows_pick_has_the_bits_of_the_shared_definition_in_every_tile() {
    for weights in ALL {
        let mut noise = Noise::new();
        for (columns, rows, out) in [(768, 512, Int8Out::Activated), (4096, 128, Int8Out::Plain)] {
            let bank = noise.matrix(weights, [3 * rows, columns]);
            let size = bank.len() / 3;
            let mut x = noise.row(7 * columns);
            if out == Int8Out::Plain {
                x[4 * columns + 70] = f32::INFINITY;
            }
            let input = int16_coded(&x, columns);
            let matrix = Int8Matrix {
                codes: Int8Codes::Sixteen,
                ..routed(weights)
            };
            let kernel = int8_product(Target::Sm86, matrix, columns as u32, out).unwrap();
            let line = out.line(Int8Codes::Sixteen, rows);
            let run = |jobs: &[(usize, usize)]| {
                let (packet, tiles) =
                    picked(jobs, size, Int8Codes::Sixteen.row_bytes(columns), &input);
                let shape = [columns, rows].map(|n| n as u32);
                let grid = int8_picks_grid(matrix, shape, out, tiles).unwrap();
                let mut memory = Memory::default();
                let data = [bank.clone(), packet, vec![0xa5; jobs.len() * line]];
                let [bank, packet, to] = data.map(|data| memory.add(data));
                let mut args = vec![bank, packet, to, rows as u64];
                if weights.tabled() {
                    args.push(memory.add(table(weights)));
                }
                run(&kernel, &grid, &args, &mut memory);
                memory.bytes(to).to_vec()
            };
            // tiles of four, three, two and one
            let jobs: Vec<_> = (0..7)
                .map(|t| (2, t))
                .chain([(0, 4), (0, 6), (1, 3)])
                .collect();
            let together = run(&jobs);
            for (&(id, t), line) in jobs.iter().zip(together.chunks_exact(line)) {
                let case = format!("{weights:?} of {columns}, expert {id} token {t}");
                let own = &bank[id * size..][..size];
                let sums = int16_answers(weights, own, &x[t * columns..][..columns]);
                holds_sums(line, out, Int8Codes::Sixteen, &sums, &case);
            }
            assert!(
                run(&[(2, 5)]) == together[5 * line..][..line],
                "{weights:?} alone"
            );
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
            let run = |jobs: &[(usize, usize)], tiles: u32| {
                let matrix = picking(weights, tiles);
                let kernel = int8_product(Target::Sm121a, matrix, columns as u32, out).unwrap();
                let header = int8_header(matrix, jobs);
                let mut packet = vec![0; header];
                let shape = [columns, rows].map(|n| n as u32);
                let sizes = [input.len(), jobs.len() * out.line(Int8Codes::Eight, rows)];
                let size = bank.len() as u64;
                let grid =
                    int8_descriptors((matrix, shape), size, jobs, out, header, sizes, &mut packet);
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
            let together = run(&jobs, 8);
            let widest = weights.picked(Target::Sm121a);
            assert!(widest == 8 || run(&jobs, widest) == together, "{weights:?}");
            let lines = together.chunks_exact(out.line(Int8Codes::Eight, rows));
            for (&(id, t), line) in jobs.iter().zip(lines) {
                let case = format!("{weights:?} of {columns}, expert {id} token {t}");
                let token = &x[t * columns..][..columns];
                holds(
                    line,
                    (weights, out),
                    &own[id * rows..][..rows],
                    token,
                    &case,
                );
            }
            let line = out.line(Int8Codes::Eight, rows);
            assert!(
                run(&[(2, 9)], widest) == together[9 * line..][..line],
                "{weights:?} alone"
            );
        }
    }
}

/// A turned bank gives every token the line that the file's rows give it, and the blocks of a tile ask ahead for each sector
/// of its codes once, and for nothing else.
#[test]
fn a_turned_bank_answers_what_the_files_rows_do() {
    let mut noise = Noise::new();
    let (columns, rows, experts) = (4096, TURNED_ROWS, 2);
    let mut bank = noise.matrix(Int8Weights::Mxfp4, [experts * rows, columns]);
    // a row of the smallest scale there is, whose byte is zero
    let line = bank.len() / (experts * rows);
    let least = &mut bank[(rows + 5) * line..][..line];
    for block in least.as_chunks_mut::<17>().0 {
        block[0] = 0;
    }
    let own = all_groups(Int8Weights::Mxfp4, &bank, columns);
    let mut turned = vec![0; bank.len()];
    turn_mxfp4_tiles(LineOrder::Plain, &bank, columns, &mut turned).unwrap();
    let x = noise.row(11 * columns);
    let input = coded(&x, columns);
    let out = Int8Out::Plain;
    let weights = Int8Weights::Mxfp4Columns;
    let matrix = routed(weights);
    let kernel = int8_product(Target::Sm121a, matrix, columns as u32, out).unwrap();
    let jobs: Vec<_> = (0..11).map(|t| (1, t)).chain([(0, 4)]).collect();
    let header = int8_header(matrix, &jobs);
    let mut packet = vec![0; header];
    let sizes = [input.len(), jobs.len() * 4 * rows];
    let bytes = bank.len() as u64;
    let from = (matrix, [columns, rows].map(|n| n as u32));
    let grid = int8_descriptors(from, bytes, &jobs, out, header, sizes, &mut packet);
    packet.extend(&input);
    let mut memory = Memory::default();
    let data = [turned, packet, vec![0xa5; sizes[1]]].map(|data| memory.add(data));
    let args = [data[0], data[1], data[2], rows as u64];
    run(&kernel, &grid.unwrap(), &args, &mut memory);
    for (&(id, t), line) in jobs
        .iter()
        .zip(memory.bytes(data[2]).chunks_exact(4 * rows))
    {
        let token = &x[t * columns..][..columns];
        let case = format!("expert {id} token {t}");
        let stored = (Int8Weights::Mxfp4, out);
        holds(line, stored, &own[id * rows..][..rows], token, &case);
    }
    let mut asked: Vec<u64> = memory.asked().iter().map(|at| at - data[0]).collect();
    asked.sort_unstable();
    let codes = (rows * columns / 2) as u64;
    let sectors = (0..experts as u64)
        .flat_map(|id| (0..codes / 32).map(move |sector| id * codes / 16 * 17 + 32 * sector));
    assert!(asked.into_iter().eq(sectors), "the asks of a turned bank");
    let halved = Int8Matrix {
        codes: Int8Codes::Sixteen,
        ..routed(weights)
    };
    assert!(int8_product(Target::Sm121a, halved, columns as u32, out).is_err());
}

/// A matrix of the file's rows in the tiles of a tensor group's chain, as `nano_chain_arrange` lays them.
fn in_tiles(rows: &[u8], columns: usize) -> Vec<u8> {
    let (blocks, stride) = (columns / 32, columns / 32 * 17);
    let mut tiles = vec![0; rows.len()];
    for (index, block) in rows.as_chunks::<17>().0.iter().enumerate() {
        let (row, tile) = (index / blocks, index % blocks);
        let to = &mut tiles[row / 16 * 16 * stride + tile * 272..][..272];
        let code = |column: usize| block[1 + column % 16] >> (4 * (column / 16)) & 15;
        for column in (0..32).step_by(2) {
            let at = row % 8 * 32 + column % 16 / 4 * 8 + column / 16 * 4;
            let at = at + row % 16 / 8 * 2 + column % 4 / 2;
            to[at] = code(column) | code(column + 1) << 4;
        }
        to[256 + row % 16] = block[0].max(1);
    }
    tiles
}

/// The tiles of a card's share of the experts give every token the line that the file's rows give it, whatever number of
/// spans the share has: a third of the hidden units is no power of two.
#[test]
fn a_share_in_tiles_answers_what_the_files_rows_do() {
    let weights = Int8Weights::Mxfp4Tiles;
    for units in [1024, 1280, 1408, 2048] {
        for (columns, rows, out) in [
            (768, units, Int8Out::Activated),
            (units, 768, Int8Out::Plain),
        ] {
            let mut noise = Noise::new();
            let bank = noise.matrix(Int8Weights::Mxfp4, [2 * rows, columns]);
            let own = all_groups(Int8Weights::Mxfp4, &bank, columns);
            let x = noise.row(11 * columns);
            let input = coded(&x, columns);
            for target in [Target::Sm86, Target::Sm121a] {
                let matrix = routed(weights);
                let kernel = int8_product(target, matrix, columns as u32, out).unwrap();
                let jobs: Vec<_> = (0..11).map(|t| (1, t)).chain([(0, 4)]).collect();
                let header = int8_header(matrix, &jobs);
                let mut packet = vec![0; header];
                let line = out.line(Int8Codes::Eight, rows);
                let sizes = [input.len(), jobs.len() * line];
                let from = (matrix, [columns, rows].map(|n| n as u32));
                let bytes = bank.len() as u64;
                let grid = int8_descriptors(from, bytes, &jobs, out, header, sizes, &mut packet);
                packet.extend(&input);
                let mut memory = Memory::default();
                let data = [in_tiles(&bank, columns), packet, vec![0xa5; sizes[1]]];
                let [bank, packet, to] = data.map(|data| memory.add(data));
                let args = [bank, packet, to, rows as u64];
                run(&kernel, &grid.unwrap(), &args, &mut memory);
                for (&(id, t), line) in jobs.iter().zip(memory.bytes(to).chunks_exact(line)) {
                    let case = format!("[{columns}, {rows}] expert {id} token {t}");
                    let token = &x[t * columns..][..columns];
                    let stored = (Int8Weights::Mxfp4, out);
                    holds(line, stored, &own[id * rows..][..rows], token, &case);
                }
                let mut asked: Vec<u64> = memory.asked().iter().map(|at| at - bank).collect();
                asked.sort_unstable();
                let all = (0..bytes / 32).map(|sector| 32 * sector);
                assert!(asked.into_iter().eq(all), "the asks of [{columns}, {rows}]");
            }
        }
    }
    let halved = Int8Matrix {
        codes: Int8Codes::Sixteen,
        ..routed(weights)
    };
    assert!(int8_product(Target::Sm86, halved, 1024, Int8Out::Plain).is_err());
}

/// A card with one span of an expert's hidden units has fewer stages in a block of rows than the ring holds, and is refused.
#[test]
fn a_tiled_product_over_one_span_is_refused() {
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        let weights = Int8Weights::Mxfp4Tiles;
        let matrix = picking(weights, weights.picked(target));
        let build = |columns| int8_product(target, matrix, columns, Int8Out::Plain);
        assert!(build(SPAN).is_err());
        for columns in [768, 1024, 1280, 2048, 4096] {
            build(columns).unwrap();
        }
    }
}
