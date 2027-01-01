// =============================================================================
// File: matrix_device_tests.rs
// Description: The NemoChonk products on the integer matrix unit against the host's definition, bit for bit, alone and in any tile, and their rates.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::matrix_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::device_tests::blocks_of;
use super::matrix::{
    CodeWidth, Leaves, NO_ROW, NO_TILE, PART_WORDS, ProductPart, ProductParts, Records,
    SPAN_COLUMNS, SourceRows, TILE_ROWS, TokenTiles, column, lane_table, list_bytes, listing,
    matrix_products, part_records, picked_ups, quantized, recorded_products, turned_products,
};
use super::plan::{
    Lines, Product, ProductMatrix, Sheet, TILE_LIMIT, TILE_RECORD, TileStorage, copied_quads,
    half_rows, lone_product, over_rows,
};
use super::plan_tests::{self, Noise};
use super::{LATENT_WORDS, PAIR_WORDS};
use crate::discovery::Device;
use crate::kernels::program::{Dispatch, NANO_BF16_ROWS, NANO_LIVE_LIST, Program};
use crate::kernels::qwen::DispatchRunner;
use crate::memory::MemoryBuffer;
use crate::submit::NativeContext;
use tenta_execution_artifact::{LineOrder, turn_mxfp4_tiles};
use tenta_quant::block_int16::{Int16Block, int16_halves, quantize_block_int16};

pub(super) fn runner() -> DispatchRunner {
    let context = NativeContext::open(Device::First).expect("a card");
    DispatchRunner::open_unprobed_on(context).expect("its queue")
}

/// Bytes of a card buffer, through a copy to host memory.
pub(super) fn read(runner: &mut DispatchRunner, from: &MemoryBuffer, bytes: usize) -> Vec<u8> {
    let host = runner.allocate(bytes.next_multiple_of(16) as u64).unwrap();
    let copy = copied_quads(host.va(), from.va(), bytes.div_ceil(16)).unwrap();
    runner.submit(&[copy]).unwrap();
    let words = host.read_f32(0, bytes.div_ceil(4)).unwrap();
    words
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .take(bytes)
        .collect()
}

pub(super) fn floats(bytes: &[u8]) -> Vec<f32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|word| f32::from_le_bytes(*word)).collect()
}

const WIDTHS: [CodeWidth; 2] = [CodeWidth::Int8, CodeWidth::Int16];

/// One row of eight-bit codes or of `Q16B32` by the definition.
#[derive(Clone)]
struct Codes {
    width: CodeWidth,
    codes: Vec<i32>,
    scales: Vec<f32>,
}

/// Values under one scale of eight bits. Codes of the smallest numbers are zeros, and so are those of a span that holds no
/// number, whose scale is none.
fn coded_span(values: &[f32]) -> (Vec<i32>, f32) {
    let most = values.iter().fold(0_f32, |most, own| match own.is_nan() {
        true => f32::INFINITY,
        false => most.max(own.abs()),
    });
    let none = |scale| (vec![0; values.len()], scale);
    if most.is_infinite() {
        return none(f32::from_bits(0x7fc0_0000));
    }
    if most < f32::from_bits(0x0d80_0000) {
        return none(0.);
    }
    let back = 127. / most;
    let codes = values.iter();
    let codes = codes.map(|own| (own * back).round_ties_even() as i32);
    (codes.collect(), most / 127.)
}

fn codes(row: &[f32], width: CodeWidth) -> Codes {
    let mut scales = vec![0.; row.len() / 32];
    let codes = match width {
        CodeWidth::Int8 => {
            let mut codes = Vec::with_capacity(row.len());
            for (span, scales) in row
                .chunks(SPAN_COLUMNS)
                .zip(scales.chunks_mut(SPAN_COLUMNS / 32))
            {
                let (own, scale) = coded_span(span);
                codes.extend(own);
                scales.fill(scale);
            }
            codes
        }
        CodeWidth::Int16 => {
            let mut codes = Vec::with_capacity(row.len());
            for (block, scale) in row.as_chunks::<32>().0.iter().zip(&mut scales) {
                let own;
                (own, *scale) = quantize_block_int16(block);
                codes.extend(own.map(i32::from));
            }
            codes
        }
    };
    Codes {
        width,
        codes,
        scales,
    }
}

/// The bytes the matrix unit reads of a code, the upper one first.
fn halves(code: i32, width: CodeWidth) -> Vec<u8> {
    match width {
        CodeWidth::Int8 => vec![code as u8],
        CodeWidth::Int16 => int16_halves(code as i16).map(|half| half as u8).to_vec(),
    }
}

/// The token tiles of rows, as the programs lay them.
fn tiled(rows: &[Codes], width: CodeWidth) -> Vec<u8> {
    let (blocks, bytes) = (rows[0].scales.len(), width.step_bytes());
    let mut out = vec![0; rows.len().div_ceil(TILE_ROWS) * blocks * bytes];
    for (i, row) in rows.iter().enumerate() {
        let (tile, token) = (i / TILE_ROWS, i % TILE_ROWS);
        for block in 0..blocks {
            let step = &mut out[(tile * blocks + block) * bytes..][..bytes];
            step[4 * token..][..4].copy_from_slice(&row.scales[block].to_le_bytes());
            for half in 0..2 {
                for at in 0..16 {
                    let code = row.codes[32 * block + column(half, at)];
                    for (run, byte) in halves(code, width).into_iter().enumerate() {
                        step[64 + 512 * run + (16 * half + token) * 16 + at] = byte;
                    }
                }
            }
        }
    }
    out
}

/// Whether the tiles a program left beside its rows are the definition's of the rows it left. A block with no number has
/// a scale that is none, of any sign and payload.
pub(super) fn assert_tiled(
    what: &str,
    tiles: &[u8],
    rows: &[f32],
    columns: usize,
    width: CodeWidth,
) {
    let rows = rows.chunks(columns).map(|row| codes(row, width));
    let want = tiled(&rows.collect::<Vec<_>>(), width);
    assert_eq!(tiles.len(), want.len(), "{what}");
    for (at, (got, want)) in tiles.chunks(4).zip(want.chunks(4)).enumerate() {
        let scale = at * 4 % width.step_bytes() < 64;
        let [a, b] = [got, want].map(|word| f32::from_le_bytes(word.try_into().unwrap()));
        assert!(
            got == want || scale && a.is_nan() && b.is_nan(),
            "{what}, word {at}: {got:?}, not {want:?}"
        );
    }
}

/// A stored matrix row: its integer codes, the integer scale of each sixteen of them, and the scale of each 32 with the
/// minimum below their codes, or zero.
struct StoredRow {
    codes: Vec<i32>,
    groups: Vec<i32>,
    scales: Vec<f32>,
    minimums: Vec<f32>,
}

/// The integer scales and minimums of a `Q4_K` or `Q5_K` block, from its bytes four to fifteen.
fn six_bit_pairs(block: &[u8], part: usize) -> [f32; 2] {
    let b = &block[4..16];
    [0, 1].map(|list| {
        f32::from(if part < 4 {
            b[4 * list + part] & 63
        } else {
            (b[4 + part] >> (4 * list) & 15) | (b[4 * list + part - 4] >> 6 << 4)
        })
    })
}

/// A stored matrix row by its definition. The codes of a type of 256 columns are what the registered format decodes to,
/// over the scales that lie in the block.
fn stored(row: &[u8], code: u32) -> StoredRow {
    let mut of = StoredRow {
        codes: Vec::new(),
        groups: Vec::new(),
        scales: Vec::new(),
        minimums: Vec::new(),
    };
    let half = |bytes: &[u8]| tenta_numerics_f16(u16::from_le_bytes([bytes[0], bytes[1]]));
    match code {
        8 => {
            for block in row.as_chunks::<34>().0 {
                of.scales.push(half(block));
                of.codes
                    .extend(block[2..].iter().map(|&b| i32::from(b as i8)));
            }
        }
        39 => {
            for block in row.as_chunks::<17>().0 {
                of.scales.push((f64::from(block[0]) - 128.).exp2() as f32);
                for shift in [0, 4] {
                    of.codes.extend(block[1..].iter().map(|b| {
                        let nibble = usize::from(b >> shift & 15);
                        let size = [0, 1, 2, 3, 4, 6, 8, 12][nibble % 8];
                        if nibble < 8 { size } else { -size }
                    }));
                }
            }
        }
        _ => {
            let form = blocks_of(code);
            for block in row.chunks_exact(storage(code).bytes) {
                let mut values = [0_f32; 256];
                form.decode(block, &mut values).unwrap();
                for (part, values) in values.as_chunks::<32>().0.iter().enumerate() {
                    if matches!(code, 12 | 13) {
                        let [scale, minimum] = six_bit_pairs(block, part);
                        let [scale, minimum] = [half(block) * scale, half(&block[2..]) * minimum];
                        of.scales.push(scale);
                        of.minimums.push(minimum);
                        let most = [15, 31][usize::from(code == 13)];
                        let codes = values.iter().map(|value| {
                            let near = ((value + minimum) / scale).round() as i32;
                            let is = |code: &i32| (*code as f32).mul_add(scale, -minimum) == *value;
                            // a scale of zero gives every code the same value
                            let mut some = (near - 1).max(0)..=(near + 1).min(most);
                            some.find(is).expect("a code of the value")
                        });
                        of.codes.extend(codes);
                        continue;
                    }
                    let four = |at: usize, nibble: usize| {
                        i32::from(block[at + nibble / 2] >> (4 * (nibble % 2)) & 15)
                    };
                    let odd = |four: i32| 2 * four + 1;
                    let pair = |at: usize| [0, 1].map(|g| odd(four(at, 2 * part + g)));
                    let (scale, groups) = match code {
                        14 => {
                            let groups = [0, 1].map(|g| i32::from(block[192 + 2 * part + g] as i8));
                            (half(&block[208..]), groups)
                        }
                        21 => (half(block) * odd(four(106, part)) as f32, [1, 1]),
                        18 => {
                            let own = odd(four(66 + 4 * part + 3, 1));
                            (half(block) * own as f32 / 4., [1, 1])
                        }
                        16 => {
                            let own = odd(four(2 + 8 * part + 7, 1));
                            (half(block) * own as f32 / 8., [1, 1])
                        }
                        17 => (half(block) / 8., pair(66)),
                        22 => (half(block) / 8., pair(74)),
                        19 => {
                            let own = odd(four(34 + 2 * part + 1, 1) & 7);
                            (half(block) * own as f32 / 8., [1, 1])
                        }
                        _ => {
                            let upper = i32::from(block[2 + part / 4] >> (2 * (part % 4)) & 3);
                            let own = four(4, part) + 16 * upper - 32;
                            (half(block) * own as f32, [1, 1])
                        }
                    };
                    of.scales.push(scale);
                    for (values, group) in values.as_chunks::<16>().0.iter().zip(groups) {
                        of.groups.push(group);
                        of.codes.extend(values.iter().map(|value| {
                            // a scale of zero has codes no result reads
                            if scale == 0. {
                                return 0;
                            }
                            let code = value / scale / if group == 0 { 1. } else { group as f32 };
                            assert!(code.fract() == 0. && code.abs() < 128., "{code}");
                            code as i32
                        }));
                    }
                }
            }
        }
    }
    of.groups.resize(of.codes.len() / 16, 1);
    of
}

fn tenta_numerics_f16(bits: u16) -> f32 {
    let (sign, exponent, fraction) = (bits >> 15, bits >> 10 & 31, bits & 1023);
    let size = match exponent {
        0 => f32::from(fraction) * 2_f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1024. + f32::from(fraction)) * 2_f32.powi(i32::from(exponent) - 25),
    };
    if sign == 1 { -size } else { size }
}

/// The definition of a result over a `Q8_0` row: the blocks of a span, then their one scale.
fn product_by_spans(matrix: &StoredRow, token: &Codes) -> f32 {
    const START: f32 = 12_582_912.;
    let blocks = SPAN_COLUMNS / 32;
    let spans = matrix
        .scales
        .chunks(blocks)
        .zip(matrix.codes.chunks(SPAN_COLUMNS));
    let tokens = token
        .scales
        .chunks(blocks)
        .zip(token.codes.chunks(SPAN_COLUMNS));
    spans
        .zip(tokens)
        .fold(0., |sum, ((scales, codes), (d, of))| {
            let dots = codes.chunks(32).zip(of.chunks(32)).map(|(a, b)| {
                let dot = a.iter().zip(b).map(|(a, b)| a * b).sum::<i32>();
                f32::from_bits(START.to_bits() + dot as u32)
            });
            let mut dots = dots.zip(scales);
            let first = dots.next().map_or(0., |(dot, w)| dot * w);
            let part = dots.fold(first, |part, (dot, w)| dot.mul_add(*w, part));
            let all = scales
                .iter()
                .copied()
                .reduce(|all, w| all + w)
                .unwrap_or(0.);
            all.mul_add(-START, part).mul_add(d[0], sum)
        })
}

/// The definition of a result over an MXFP4 row: one sum of a span, whose blocks' codes are shifted to one scale.
fn product_by_shifts(matrix: &StoredRow, token: &Codes) -> f32 {
    let blocks = SPAN_COLUMNS / 32;
    let spans = matrix
        .scales
        .chunks(blocks)
        .zip(matrix.codes.chunks(SPAN_COLUMNS));
    let tokens = token
        .scales
        .chunks(blocks)
        .zip(token.codes.chunks(SPAN_COLUMNS));
    spans
        .zip(tokens)
        .fold(0., |sum, ((scales, codes), (d, of))| {
            let powers = scales.iter().map(|w| f64::from(*w).log2() as i32);
            let powers = powers.collect::<Vec<_>>();
            let unit = powers.iter().max().unwrap() - 3;
            let shifted = |(at, code): (usize, &i32)| match powers[at / 32] - unit {
                up @ 0.. => code << up,
                down if down < -6 => 0,
                down => code.signum() * ((code.abs() + (1 << (-down - 1))) >> -down),
            };
            let codes = codes.iter().enumerate().map(shifted);
            let dot = codes.zip(of).map(|(a, b)| a * b).sum::<i32>();
            (dot as f32 * d[0]).mul_add(f64::from(unit).exp2() as f32, sum)
        })
}

/// The definition of a result.
fn product(matrix: &StoredRow, token: &Codes, code: u32) -> f32 {
    if token.width == CodeWidth::Int8 && code == 8 {
        return product_by_spans(matrix, token);
    }
    if token.width == CodeWidth::Int8 && code == 39 {
        return product_by_shifts(matrix, token);
    }
    product_by_blocks(matrix, token)
}

/// The definition of a result that takes a block after another, each with its own scale: the products of the other types,
/// and those of codes of two bytes.
fn product_by_blocks(matrix: &StoredRow, token: &Codes) -> f32 {
    let mut sum = 0_f32;
    for (block, (w, d)) in matrix.scales.iter().zip(&token.scales).enumerate() {
        if token.width == CodeWidth::Int16 {
            let own = Int16Block {
                codes: std::array::from_fn(|at| matrix.codes[32 * block + at] as i8),
                groups: [0, 1].map(|group| matrix.groups[2 * block + group] as i8),
                scale: *w,
                minimum: matrix.minimums.get(block).copied(),
            };
            let codes = std::array::from_fn(|at| token.codes[32 * block + at] as i16);
            sum = own.step(&codes, *d, sum);
            continue;
        }
        let dot: i64 = (2 * block..2 * block + 2)
            .map(|group| {
                let run = 16 * group..16 * group + 16;
                let codes = matrix.codes[run.clone()].iter().zip(&token.codes[run]);
                let dot = codes
                    .map(|(&a, &b)| i64::from(a) * i64::from(b))
                    .sum::<i64>();
                i64::from(matrix.groups[group]) * dot
            })
            .sum();
        sum = match matrix.minimums.get(block) {
            Some(minimum) => {
                let codes = token.codes[32 * block..][..32].iter();
                let count: i32 = codes.sum();
                (count as f32)
                    .mul_add(-minimum, dot as f32 * w)
                    .mul_add(*d, sum)
            }
            None => (dot as f32 * d).mul_add(*w, sum),
        };
    }
    sum
}

pub(super) fn storage(code: u32) -> TileStorage {
    TileStorage::of(code).unwrap()
}

/// The tables of an indexed type on the card.
fn lane_table_on(runner: &mut DispatchRunner, code: u32) -> Option<MemoryBuffer> {
    let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
    storage(code).indexed().then(|| {
        let table = lane_table(&registry, code).unwrap();
        let mut map = runner.allocate_device(table.len() as u64).unwrap();
        map.write(0, &table).unwrap();
        map
    })
}

/// What the products of a type can leave.
fn left(code: u32, stride: usize) -> Vec<Leaves> {
    let (_, activated) = CodeWidth::Int8.programs(code).unwrap();
    let activated = activated.map(|_| Leaves::Activated);
    [Leaves::Rows { stride }]
        .into_iter()
        .chain(activated)
        .collect()
}

/// Any code bits under scales that keep every sum a number.
fn made_matrix(noise: &mut Noise, code: u32, bytes: usize) -> Vec<u8> {
    let mut stored = (0..bytes).map(|_| noise.next() as u8).collect::<Vec<_>>();
    for block in stored.chunks_exact_mut(storage(code).bytes) {
        match code {
            14 => block[209] = (block[209] & 0x83) | 0x14,
            // the two smallest scales too, which are no normal FP32 numbers once halved
            39 => {
                block[0] = if block[0] < 8 {
                    block[0] % 3
                } else {
                    112 + block[0] % 16
                }
            }
            _ => {
                block[1] = (block[1] & 0x83) | 0x14;
                if matches!(code, 12 | 13) {
                    block[3] = (block[3] & 0x83) | 0x14;
                }
            }
        }
    }
    stored
}

/// Rows of every size of value, with blocks of zeros, of the smallest numbers and of no numbers.
fn made_rows(noise: &mut Noise, rows: usize, columns: usize, spoiled: bool) -> Vec<f32> {
    let mut out = noise.row(rows * columns, 1.);
    for block in out.as_chunks_mut::<32>().0 {
        let size = 2_f32.powi((noise.next() % 24) as i32 - 12);
        match noise.next() % 64 {
            0 => block.fill(0.),
            1 => block.iter_mut().for_each(|v| *v *= 2_f32.powi(-102)),
            2 if spoiled => block[noise.next() as usize % 32] = f32::NAN,
            3 if spoiled => block[noise.next() as usize % 32] = f32::NEG_INFINITY,
            _ => block.iter_mut().for_each(|v| *v *= size),
        }
    }
    out
}

fn same(got: f32, want: f32, place: &str) {
    assert!(
        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
        "{place}: {got:e} ({:08x}) for {want:e} ({:08x})",
        got.to_bits(),
        want.to_bits()
    );
}

/// The quantizer's token tiles are the definition's, with a list of rows and without one. A tile behind the end of its
/// list is left as it was.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn token_tiles_hold_the_definition() {
    let mut runner = runner();
    let mut noise = Noise(7);
    let shapes = [(256, 5), (768, 40), (3072, 33), (4096, 16)];
    for (width, (columns, rows)) in WIDTHS.iter().flat_map(|&w| shapes.map(|shape| (w, shape))) {
        let tile_bytes = |columns| width.tile_bytes(columns);
        let stride = columns + 256;
        let made = made_rows(&mut noise, rows, stride, true);
        let mut from = runner.allocate_device((made.len() * 4) as u64).unwrap();
        from.write_f32(0, &made).unwrap();
        let ended = 2 * TILE_ROWS;
        let slots = (0..rows.next_multiple_of(TILE_ROWS) + ended + 9)
            .map(|i| match i {
                _ if (TILE_ROWS..ended).contains(&i) => NO_TILE,
                _ if i % 7 == 3 => NO_ROW,
                _ => noise.next() as u32 % rows as u32,
            })
            .collect::<Vec<_>>();
        let mut list = runner.allocate_device(4096).unwrap();
        let words = slots
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        list.write(0, &words).unwrap();
        let plain = (0..rows as u32).collect::<Vec<_>>();
        for (named, slots) in [(None, &plain), (Some(list.va()), &slots)] {
            let bytes = slots.len().div_ceil(TILE_ROWS) * tile_bytes(columns);
            let mut to = runner.allocate_device(bytes as u64 + 64).unwrap();
            to.write(0, &vec![0xa5; bytes + 64]).unwrap();
            let rows = SourceRows {
                address: from.va(),
                stride,
                list: named,
                slots: slots.len(),
            };
            let tiles = TokenTiles {
                address: to.va(),
                columns,
                width,
            };
            runner.submit(&[quantized(&rows, tiles).unwrap()]).unwrap();
            let got = read(&mut runner, &to, bytes + 64);
            let want = slots
                .iter()
                .map(|&row| match row {
                    NO_ROW | NO_TILE => codes(&vec![0.; columns], width),
                    row => codes(&made[row as usize * stride..][..columns], width),
                })
                .collect::<Vec<_>>();
            let mut want = tiled(&want, width);
            for (tile, of) in slots.chunks(TILE_ROWS).enumerate() {
                if of[0] == NO_TILE {
                    want[tile * tile_bytes(columns)..][..tile_bytes(columns)].fill(0xa5);
                }
            }
            let astray = got.iter().zip(&want).position(|(a, b)| a != b);
            assert_eq!(astray, None, "{width:?}, {columns} columns, list {named:?}");
            assert!(got[bytes..].iter().all(|&b| b == 0xa5));
        }
        println!("{width:?}, {columns} columns, {rows} rows: the definition's tiles");
    }
}

/// Every result has the bits of its matrix row and its token row alone, whatever tile and wave it is in, as FP32 rows
/// and as activated token tiles, over whole stored rows and over some of their columns.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn products_hold_the_definition() {
    let mut runner = runner();
    let mut noise = Noise(11);
    let types = [8, 39, 14, 21, 18, 13, 12, 23, 22, 17, 16, 19];
    for (width, code) in WIDTHS.iter().flat_map(|&w| types.map(|code| (w, code))) {
        let tile_bytes = |columns| width.tile_bytes(columns);
        let map = lane_table_on(&mut runner, code);
        // the rows, the columns the products take, and those the file stores
        for (height, part, whole, counts) in [
            (32, 0..256, 256, [1, 16, 17]),
            (64, 0..768, 768, [33, 5, 64]),
            (96, 0..3072, 3072, [70, 48, 3]),
            (64, 768..1536, 1536, [1, 33, 17]),
            (32, 0..2048, 4096, [32, 1, 5]),
            // half a turn of the types of 256 columns
            match storage(code).elements {
                256 => (64, 0..512, 512, [9, 2, 30]),
                _ => (64, 0..128, 128, [9, 2, 30]),
            },
        ] {
            // A workgroup of eight-bit codes has 128 rows, and the loop of its `Q8_0` and MXFP4 products a turn of 256
            // columns.
            let height = match width {
                CodeWidth::Int8 => 4 * height,
                CodeWidth::Int16 => height,
            };
            let (part, whole) = match (width, code) {
                (CodeWidth::Int8, 8 | 39) => (part.start..part.end.max(256), whole.max(256)),
                _ => (part, whole),
            };
            let columns = part.len();
            let shape = ProductMatrix {
                rank: 0,
                rows: height,
                columns: whole,
                weights: 0,
                map: map.as_ref().map_or(0, MemoryBuffer::va),
                storage: storage(code),
                skipped: 0,
            };
            let bytes = height * shape.stride();
            // A matrix of whole rows may have half a turn, which `of_columns` refuses.
            let taken = |matrix: ProductMatrix| match columns == whole {
                true => matrix,
                false => matrix.of_columns(part.clone()).unwrap(),
            };
            let place = |column: usize| column / shape.storage.elements * shape.storage.bytes;
            let taken_bytes = place(part.start)..place(part.end);
            // each matrix ends its own buffer's data: a read past a row's end would find another matrix
            let made = made_matrix(&mut noise, code, counts.len() * bytes);
            let mut weights = runner.allocate_device(made.len() as u64).unwrap();
            weights.write(0, &made).unwrap();
            let slots: usize = counts
                .iter()
                .map(|n: &usize| n.next_multiple_of(TILE_ROWS))
                .sum();
            let rows = made_rows(&mut noise, slots, columns, false);
            let tokens = rows.chunks_exact(columns);
            let tokens = tokens.map(|row| codes(row, width)).collect::<Vec<_>>();
            let host_tiles = tiled(&tokens, width);
            let mut held = runner.allocate_device(host_tiles.len() as u64).unwrap();
            held.write(0, &host_tiles).unwrap();
            let tiles = TokenTiles {
                address: held.va(),
                columns,
                width,
            };
            let stride = height + 32;
            let mut table = runner.allocate_device(4096).unwrap();
            let row_bytes = slots * stride * 4;
            let tile_space = slots / TILE_ROWS * tile_bytes(height);
            let mut out = runner
                .allocate_device(row_bytes.max(tile_space) as u64)
                .unwrap();
            for leaves in left(code, stride) {
                out.write(0, &vec![0xff; row_bytes.max(tile_space)])
                    .unwrap();
                let mut parts = ProductParts::at(table.va(), 128, width);
                let mut slot = 0;
                let mut list = Vec::new();
                for (index, &rows) in counts.iter().enumerate() {
                    let place = match leaves {
                        Leaves::Rows { .. } => slot * stride * 4,
                        Leaves::Activated => slot / TILE_ROWS * tile_bytes(height),
                    };
                    list.push(ProductPart {
                        matrix: taken(ProductMatrix {
                            weights: weights.va() + (index * bytes) as u64,
                            ..shape
                        }),
                        tile: slot / TILE_ROWS,
                        rows,
                        output: out.va() + place as u64,
                    });
                    slot += rows.next_multiple_of(TILE_ROWS);
                }
                // the last matrix alone too: a packet of one part walks its records first
                let (last, others) = list.split_last().unwrap();
                let mut plan: Vec<Dispatch> = [others, std::slice::from_ref(last)]
                    .into_iter()
                    .filter_map(|list| matrix_products(&mut parts, list, tiles, leaves).unwrap())
                    .collect();
                // records of no rows over the first matrix's results, which they leave alone
                let mut held_records = parts.bytes();
                for by_part in [false, true] {
                    let records = Records {
                        address: table.va() + held_records.len() as u64,
                        count: 2,
                        by_part,
                    };
                    let first = list[0];
                    let idle =
                        recorded_products(first.matrix, tiles, first.output, records, leaves);
                    plan.push(idle.unwrap());
                }
                held_records.resize(held_records.len() + 2 * PART_WORDS * 4, 0);
                table.write(0, &held_records).unwrap();
                runner.submit(&plan).unwrap();
                let got = read(&mut runner, &out, row_bytes.max(tile_space));
                let mut slot = 0;
                for (index, &rows) in counts.iter().enumerate() {
                    let of = (0..height)
                        .map(|row| {
                            let row = &made[index * bytes + row * shape.stride()..];
                            stored(&row[taken_bytes.clone()], code)
                        })
                        .collect::<Vec<_>>();
                    let sums = (slot..slot + rows)
                        .map(|at| {
                            of.iter()
                                .map(|row| product(row, &tokens[at], code))
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>();
                    let place = |token: usize, row: usize| {
                        format!(
                            "{width:?}, type {code}, {height} by {part:?} of {whole}, {leaves:?}, matrix {index}, token {token}, row {row}"
                        )
                    };
                    match leaves {
                        Leaves::Rows { .. } => {
                            let all = floats(&got[..row_bytes]);
                            for (token, sums) in sums.iter().enumerate() {
                                let line = &all[(slot + token) * stride..][..stride];
                                for (row, want) in sums.iter().enumerate() {
                                    same(line[row], *want, &place(token, row));
                                }
                                assert!(line[height..].iter().all(|v| v.to_bits() == u32::MAX));
                            }
                        }
                        Leaves::Activated => {
                            let activated = sums
                                .iter()
                                .map(|sums| codes(&activations(&mut runner, sums), width))
                                .collect::<Vec<_>>();
                            let want = tiled(&activated, width);
                            let from = slot / TILE_ROWS * tile_bytes(height);
                            let got = &got[from..][..want.len()];
                            let astray = got.iter().zip(&want).position(|(a, b)| a != b);
                            assert_eq!(astray, None, "{}", place(0, 0));
                        }
                    }
                    slot += rows.next_multiple_of(TILE_ROWS);
                }
            }
            println!(
                "{width:?}, type {code}, {height} rows by columns {part:?} of {whole}, {counts:?} token rows: exact"
            );
        }
    }
}

/// Matrices of 768 rows by 4,096 columns as the load lays them out.
fn by_columns(stored: &[u8]) -> Vec<u8> {
    let mut out = vec![0; stored.len()];
    turn_mxfp4_tiles(LineOrder::Strided, stored, PAIR_WORDS, &mut out).unwrap();
    out
}

/// The hidden rows of one record with the live neurons of each block in front, and the list that names them. A neuron is
/// live if one of the rows has a code for it that is not zero.
fn fronted(rows: &[Codes]) -> (Vec<Codes>, Vec<u8>) {
    let mut out = rows.to_vec();
    let mut list = vec![0; NANO_LIVE_LIST];
    for block in 0..PAIR_WORDS / 32 {
        let of = 32 * block;
        let lives = |n: &usize| rows.iter().any(|row| row.codes[of + n] != 0);
        let (live, dead): (Vec<_>, Vec<_>) = (0..32).partition(lives);
        let first = live.first().copied().unwrap_or(0);
        for (place, &neuron) in live.iter().chain(&dead).enumerate() {
            for (to, row) in out.iter_mut().zip(rows) {
                to.codes[of + place] = row.codes[of + neuron];
            }
            let named = if place < live.len() { neuron } else { first };
            list[1024 * (place / 8) + 8 * block + place % 8] = (8 * named) as u8;
        }
        let ill = rows.iter().any(|row| row.scales[block].is_nan());
        list[PAIR_WORDS + block] = live.len().div_ceil(8).max(usize::from(ill)) as u8;
    }
    (out, list)
}

/// The tiles and the lists of the hidden rows of several matrices, each of whose rows start a token tile.
fn listed(parts: &[Vec<Codes>], width: CodeWidth) -> (Vec<u8>, Vec<u8>) {
    let (mut tiles, mut lists) = (Vec::new(), Vec::new());
    for part in parts {
        for record in part.chunks(width.record_rows()) {
            let (rows, list) = fronted(record);
            tiles.extend(tiled(&rows, width));
            lists.extend(list);
            // A record has one list, at its first token tile.
            lists.resize(
                tiles.len() / width.tile_bytes(PAIR_WORDS) * NANO_LIVE_LIST,
                0xee,
            );
        }
    }
    (tiles, lists)
}

const LIVE_COUNTS: [usize; 6] = [1, 4, 17, 38, 64, 71];

/// A down product over matrices that lie by their columns has the bits of the definition, for any number of rows of a
/// record and any share of live neurons, with blocks that have none, all or no numbers: a prompt's reads every column, a
/// step's those of the live neurons alone.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn turned_products_hold_the_definition() {
    let mut runner = runner();
    let mut noise = Noise(23);
    let shape = ProductMatrix {
        rank: 0,
        rows: LATENT_WORDS,
        columns: PAIR_WORDS,
        weights: 0,
        map: 0,
        storage: storage(39),
        skipped: 0,
    };
    let bytes = shape.bytes();
    let made = made_matrix(&mut noise, 39, LIVE_COUNTS.len() * bytes);
    let mut weights = runner.allocate_device(made.len() as u64).unwrap();
    weights.write(0, &by_columns(&made)).unwrap();
    for width in WIDTHS {
        let parts = LIVE_COUNTS.map(|rows| {
            let kinds = (0..PAIR_WORDS / 32).map(|_| noise.next() % 8);
            let kinds = kinds.collect::<Vec<_>>();
            let rows = (0..rows).map(|at| {
                let mut row = noise.row(PAIR_WORDS, 1.);
                for (block, kind) in row.as_chunks_mut::<32>().0.iter_mut().zip(&kinds) {
                    for value in block.iter_mut() {
                        let lives = match kind {
                            0 => false,
                            1 => true,
                            _ => noise.next().is_multiple_of(2 + 3 * kind),
                        };
                        *value = if lives { value.abs() } else { 0. };
                    }
                    if at == 2 && noise.next().is_multiple_of(16) {
                        block[noise.next() as usize % 32] = f32::NAN;
                    }
                }
                codes(&row, width)
            });
            rows.collect::<Vec<_>>()
        });
        // A step's rows come with their live neurons in front and the lists that name them, a prompt's as they are.
        let steps = width == CodeWidth::Int16;
        let (tiles, lists) = if steps {
            listed(&parts, width)
        } else {
            let tiles = parts.iter().flat_map(|rows| tiled(rows, width));
            (tiles.collect(), vec![0; 4])
        };
        let held = [&tiles, &lists].map(|bytes| {
            let mut to = runner.allocate_device(bytes.len() as u64).unwrap();
            to.write(0, bytes).unwrap();
            to
        });
        let stride = LATENT_WORDS + 32;
        let (mut words, mut tile, mut rows) = (Vec::new(), 0, 0);
        for (index, part) in parts.iter().enumerate() {
            let places = ((index * bytes) as u64, (rows * stride * 4) as u64);
            let leaves = (Leaves::Rows { stride }, width);
            let most = (LATENT_WORDS, width.turned_rows());
            part_records(&mut words, places, (tile, part.len()), leaves, most).unwrap();
            tile += part.len().div_ceil(TILE_ROWS);
            rows += part.len();
        }
        // Records of no rows leave the first matrix's results alone.
        words.resize(words.len() + 3 * PART_WORDS, 0);
        let table = words.iter().flat_map(|v| v.to_le_bytes());
        let table = table.collect::<Vec<_>>();
        let mut records = runner.allocate_device(table.len() as u64).unwrap();
        records.write(0, &table).unwrap();
        let mut out = runner.allocate_device((rows * stride * 4) as u64).unwrap();
        out.write(0, &vec![0xff; rows * stride * 4]).unwrap();
        let matrix = ProductMatrix {
            weights: weights.va(),
            ..shape
        };
        let records = Records {
            address: records.va(),
            count: words.len() / PART_WORDS,
            by_part: false,
        };
        let tiles = matrix.tiles(held[0].va(), width);
        let to = (out.va(), stride);
        let lists = steps.then(|| held[1].va());
        let packet = turned_products(matrix, tiles, to, records, lists).unwrap();
        runner.submit(&[packet]).unwrap();
        let got = floats(&read(&mut runner, &out, rows * stride * 4));
        let mut lines = got.chunks(stride);
        for (index, (part, of)) in parts.iter().zip(made.chunks(bytes)).enumerate() {
            let of = of.chunks(shape.stride()).map(|row| stored(row, 39));
            let of = of.collect::<Vec<_>>();
            for (token, codes) in part.iter().enumerate() {
                let line = lines.next().unwrap();
                for (row, matrix) in of.iter().enumerate() {
                    let place = format!("{width:?}, matrix {index}, token {token}, row {row}");
                    same(line[row], product(matrix, codes, 39), &place);
                }
                assert!(line[LATENT_WORDS..].iter().all(|v| v.to_bits() == u32::MAX));
            }
        }
        println!("{width:?}, {LIVE_COUNTS:?} token rows over matrices by their columns: exact");
    }
}

/// A step's up product with an address for its lists leaves the live neurons of each block in front and names them, and
/// leaves what the definition says otherwise, whether each record has token tiles of its own or slots that name the rows.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn an_up_product_lists_its_live_neurons() {
    // Cross the grid stride, with a second record behind both the short and full stores.
    const COUNTS: [usize; 20] = [
        1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 16, 17, 18, 21, 25, 29, 38, 64, 71,
    ];
    let mut runner = runner();
    let mut noise = Noise(29);
    let shape = ProductMatrix {
        rank: 0,
        rows: PAIR_WORDS,
        columns: LATENT_WORDS,
        weights: 0,
        map: 0,
        storage: storage(39),
        skipped: 0,
    };
    let bytes = shape.bytes();
    let mut made = made_matrix(&mut noise, 39, COUNTS.len() * bytes);
    // Blocks of neurons of which none, few or all have a sum.
    for block in made.chunks_mut(32 * shape.stride()) {
        let share = [0, 1, 6, 12, 1][noise.next() as usize % 5];
        for row in block.chunks_mut(shape.stride()) {
            if share == 0 || !noise.next().is_multiple_of(share) {
                let blocks = row.chunks_mut(shape.storage.bytes);
                blocks.for_each(|block| block[1..].fill(0));
            }
        }
    }
    let mut weights = runner.allocate_device(made.len() as u64).unwrap();
    weights.write(0, &made).unwrap();
    let width = CodeWidth::Int16;
    let latents = COUNTS.map(|rows| {
        let mut made = made_rows(&mut noise, rows, LATENT_WORDS, false);
        if rows == 17 {
            made[5 * LATENT_WORDS + 9] = f32::NAN;
        }
        let rows = made.chunks(LATENT_WORDS).map(|row| codes(row, width));
        rows.collect::<Vec<_>>()
    });
    let tiles = latents.iter().flat_map(|rows| tiled(rows, width));
    let tiles = tiles.collect::<Vec<_>>();
    let mut held = runner.allocate_device(tiles.len() as u64).unwrap();
    held.write(0, &tiles).unwrap();
    let tile_bytes = width.tile_bytes(PAIR_WORDS);
    let (mut words, mut tile) = (Vec::new(), 0);
    for (index, rows) in COUNTS.into_iter().enumerate() {
        let places = ((index * bytes) as u64, (tile * tile_bytes) as u64);
        let leaves = (Leaves::Activated, width);
        let most = (PAIR_WORDS, width.record_rows());
        part_records(&mut words, places, (tile, rows), leaves, most).unwrap();
        tile += rows.div_ceil(TILE_ROWS);
    }
    // Empty records behind the last live one must not touch their zero output offset.
    words.resize(words.len() + 5 * PART_WORDS, 0);
    let table = words.iter().flat_map(|v| v.to_le_bytes());
    let table = table.collect::<Vec<_>>();
    let mut records = runner.allocate_device(table.len() as u64).unwrap();
    records.write(0, &table).unwrap();
    // The same rows in the order of a step, each once, and the slots that find them there.
    let rows = latents.iter().flatten().cloned().collect::<Vec<_>>();
    let stepped = |at: usize| (at * 37 + 11) % rows.len();
    let mut step = rows.clone();
    for (at, row) in rows.iter().enumerate() {
        step[stepped(at)] = row.clone();
    }
    let tiles = tiled(&step, width);
    let mut steps = runner.allocate_device(tiles.len() as u64).unwrap();
    steps.write(0, &tiles).unwrap();
    let (mut named, mut at) = (Vec::new(), 0);
    for rows in COUNTS {
        named.extend((at..at + rows).map(|at| stepped(at) as u32));
        named.resize(named.len().next_multiple_of(TILE_ROWS), NO_ROW);
        at += rows;
    }
    let named = named.iter().flat_map(|v| v.to_le_bytes());
    let named = named.collect::<Vec<_>>();
    let mut slots = runner.allocate_device(named.len() as u64).unwrap();
    slots.write(0, &named).unwrap();
    let matrix = ProductMatrix {
        weights: weights.va(),
        ..shape
    };
    let records = Records {
        address: records.va(),
        count: words.len() / PART_WORDS,
        by_part: false,
    };
    let parts = latents.iter().zip(made.chunks(bytes)).map(|(latents, of)| {
        let of = of.chunks(shape.stride()).map(|row| stored(row, 39));
        let of = of.collect::<Vec<_>>();
        let rows = latents.iter().map(|token| {
            let sums = of.iter().map(|row| product(row, token, 39));
            let sums = sums.collect::<Vec<_>>();
            codes(&activations(&mut runner, &sums), width)
        });
        rows.collect::<Vec<_>>()
    });
    let parts = parts.collect::<Vec<_>>();
    let (want, want_lists) = listed(&parts, width);
    let plain = parts
        .iter()
        .flat_map(|rows| tiled(rows, width))
        .collect::<Vec<_>>();
    let mut picked_tiles = want.clone();
    // A listed, picked product writes even the padding of the last four-row group, then stops.
    // Hold every other byte of the tile to its initial value, including both halves of each code.
    let mut remaining = picked_tiles.as_mut_slice();
    for count in COUNTS {
        let (part, rest) = remaining.split_at_mut(count.div_ceil(TILE_ROWS) * tile_bytes);
        remaining = rest;
        let written = (count - 1) % TILE_ROWS + 1;
        for block in part
            .rchunks_exact_mut(tile_bytes)
            .next()
            .unwrap()
            .chunks_exact_mut(width.step_bytes())
        {
            for row in written.next_multiple_of(width.turned_rows())..TILE_ROWS {
                block[4 * row..4 * row + 4].fill(0xa5);
                for half in block[64..].as_chunks_mut::<{ TILE_ROWS * 16 }>().0 {
                    half[16 * row..16 * row + 16].fill(0xa5);
                }
            }
        }
    }
    assert!(remaining.is_empty());
    let untouched = vec![0xee; want_lists.len()];
    for (picked, turn, want, want_lists) in [
        (false, true, &want, &want_lists),
        (true, true, &picked_tiles, &want_lists),
        (true, false, &plain, &untouched),
    ] {
        let mut out = runner.allocate_device((tile * tile_bytes) as u64).unwrap();
        out.write(0, &vec![0xa5; tile * tile_bytes]).unwrap();
        let mut lists = runner.allocate_device(list_bytes(tile) as u64).unwrap();
        lists.write(0, &vec![0xee; list_bytes(tile)]).unwrap();
        let packet = if picked {
            let from = matrix.tiles(steps.va(), width);
            picked_ups(
                matrix,
                from,
                out.va(),
                records,
                (slots.va(), turn.then(|| lists.va())),
            )
        } else {
            let from = matrix.tiles(held.va(), width);
            let up = recorded_products(matrix, from, out.va(), records, Leaves::Activated);
            listing(up.unwrap(), lists.va())
        };
        runner.submit(&[packet.unwrap()]).unwrap();
        let got_lists = read(&mut runner, &lists, want_lists.len());
        let astray = got_lists.iter().zip(want_lists);
        let astray = astray.clone().position(|(a, b)| a != b);
        assert_eq!(
            astray.map(|at| (
                at / NANO_LIVE_LIST,
                at % NANO_LIVE_LIST,
                got_lists[at],
                want_lists[at]
            )),
            None,
            "{width:?}, picked {picked}, turned {turn}: a list"
        );
        let got = read(&mut runner, &out, want.len());
        for (at, (got, want)) in got.chunks(4).zip(want.chunks(4)).enumerate() {
            let scale = at * 4 % width.step_bytes() < 64;
            let [a, b] = [got, want].map(|word| f32::from_le_bytes(word.try_into().unwrap()));
            assert!(
                got == want || scale && a.is_nan() && b.is_nan(),
                "{width:?}, picked {picked}, turned {turn}, tile {}, word {at}: {got:?}, not {want:?}",
                at * 4 / tile_bytes
            );
        }
    }
    println!("{width:?}, {COUNTS:?} token rows with their live neurons in front: exact");
}

/// The activation of sums by `NanoProduct`, whose bits the activated products take: a unit matrix row over each sum.
pub(super) fn activations(runner: &mut DispatchRunner, sums: &[f32]) -> Vec<f32> {
    let columns = 256;
    let mut one = runner.allocate_device(columns * 4).unwrap();
    let mut unit = vec![0_f32; columns as usize];
    unit[0] = 1.;
    one.write_f32(0, &unit).unwrap();
    // Row r of the matrix is the sum in its first column, so the product with the unit row is the sum itself.
    let rows = sums.len().next_multiple_of(4);
    let mut matrix = vec![0_f32; rows * columns as usize];
    for (row, sum) in matrix.chunks_exact_mut(columns as usize).zip(sums) {
        row[0] = *sum;
    }
    let mut weights = runner.allocate_device((matrix.len() * 4) as u64).unwrap();
    weights.write_f32(0, &matrix).unwrap();
    let out = runner.allocate_device((rows * 4) as u64).unwrap();
    let product = Product {
        matrix: ProductMatrix {
            rank: 0,
            rows,
            columns: columns as usize,
            weights: weights.va(),
            map: 0,
            storage: storage(0),
            skipped: 0,
        },
        input: one.va(),
        output: out.va(),
    };
    runner
        .submit(&[lone_product(product, true).unwrap()])
        .unwrap();
    floats(&read(runner, &out, sums.len() * 4))
}

/// Rates of the experts' down products over matrices that lie by their columns, beside those over the file's rows. Of a
/// step's rows one neuron in five is alive, the same ones in all rows of an expert, as real texts nearly have it.
#[test]
#[ignore = "a rate: opens /dev/kfd, the R9700, under the card's lock"]
fn turned_product_rates() {
    let mut runner = runner();
    let mut noise = Noise(31);
    let mut shape = ProductMatrix {
        rank: 0,
        rows: LATENT_WORDS,
        columns: PAIR_WORDS,
        weights: 0,
        map: 0,
        storage: storage(39),
        skipped: 0,
    };
    let bytes = shape.bytes();
    const MOST: usize = 256;
    let made = made_matrix(&mut noise, 39, bytes);
    let turned = by_columns(&made);
    let [stored, weights] = [&made, &turned].map(|matrix| {
        let mut to = runner.allocate_device((MOST * bytes) as u64).unwrap();
        (0..MOST).for_each(|index| to.write(index * bytes, matrix).unwrap());
        to
    });
    let shapes = [
        (CodeWidth::Int16, 5, 1_usize),
        (CodeWidth::Int16, 20, 1),
        (CodeWidth::Int16, 120, 1),
        (CodeWidth::Int16, 160, 2),
        (CodeWidth::Int16, 256, 5),
        (CodeWidth::Int8, 256, 20),
        (CodeWidth::Int8, 256, 80),
        (CodeWidth::Int8, 256, 320),
    ];
    for (width, matrices, rows) in shapes {
        let live = (0..PAIR_WORDS)
            .map(|_| width == CodeWidth::Int8 || noise.next().is_multiple_of(5))
            .collect::<Vec<_>>();
        let some = (0..rows).map(|_| {
            let mut row = noise.row(PAIR_WORDS, 1.);
            for (value, live) in row.iter_mut().zip(&live) {
                *value = if *live { value.abs() } else { 0. };
            }
            codes(&row, width)
        });
        let some = [some.collect::<Vec<_>>()];
        let (one, list) = listed(&some, width);
        let (tile_count, slots) = (rows.div_ceil(TILE_ROWS), rows.next_multiple_of(TILE_ROWS));
        let mut held = [&one, &list].map(|bytes| {
            let size = (matrices * bytes.len()) as u64;
            (runner.allocate_device(size).unwrap(), bytes)
        });
        for (to, bytes) in &mut held {
            (0..matrices).for_each(|index| to.write(index * bytes.len(), bytes).unwrap());
        }
        let [tiles, lists] = held.map(|(buffer, _)| buffer);
        let space = matrices * slots * LATENT_WORDS * 4;
        let out = runner.allocate_device(space as u64).unwrap();
        let leaves = Leaves::Rows {
            stride: LATENT_WORDS,
        };
        let mut rates = Vec::new();
        for (from, most) in [
            (&stored, width.record_rows()),
            (&weights, width.turned_rows()),
        ] {
            let mut words = Vec::new();
            for index in 0..matrices {
                let far = (index * bytes) as u64;
                let to = (index * slots * LATENT_WORDS * 4) as u64;
                let (first, sizes) = ((index * tile_count, rows), (LATENT_WORDS, most));
                part_records(&mut words, (far, to), first, (leaves, width), sizes).unwrap();
            }
            let table = words.iter().flat_map(|v| v.to_le_bytes());
            let table = table.collect::<Vec<_>>();
            let mut records = runner.allocate_device(table.len() as u64).unwrap();
            records.write(0, &table).unwrap();
            let records = Records {
                address: records.va(),
                count: words.len() / PART_WORDS,
                by_part: false,
            };
            shape.weights = from.va();
            let tiles = shape.tiles(tiles.va(), width);
            let packet = if from.va() == stored.va() {
                recorded_products(shape, tiles, out.va(), records, leaves)
            } else {
                let lists = (width == CodeWidth::Int16).then(|| lists.va());
                turned_products(shape, tiles, (out.va(), LATENT_WORDS), records, lists)
            };
            let packet = [packet.unwrap()];
            let times = (0..12).map(|_| runner.submit(&packet).unwrap());
            rates.push(times.min().unwrap().as_secs_f64() * 1e3);
        }
        let macs = (matrices * rows * LATENT_WORDS * PAIR_WORDS) as f64 / 1e9;
        println!(
            "{width:?}: {matrices} downs by {rows} rows: {:.3} ms by rows, {:.3} ms by columns, {:.1} TMAC/s",
            rates[0],
            rates[1],
            macs / rates[1]
        );
    }
}

/// Rates of the shapes a prompt block of 1,024 rows runs.
#[test]
#[ignore = "a rate: opens /dev/kfd, the R9700, under the card's lock"]
fn product_rates() {
    let mut runner = runner();
    let mut noise = Noise(5);
    let mut table = runner.allocate_device(1 << 20).unwrap();
    // name, type, rows, columns, matrices, token rows of each
    let shapes = [
        ("k of a recurrent layer", 8, 9216, 3072, 1, 1024_usize),
        ("shared down", 8, 3072, 4096, 1, 1024),
        ("latent up", 8, 768, 3072, 1, 1024),
        ("expert ups", 39, 4096, 768, 256, 20),
        ("expert ups, full tiles", 39, 4096, 768, 256, 16),
        ("expert downs", 39, 768, 4096, 256, 20),
        ("k of a recurrent layer", 14, 9216, 3072, 1, 1024),
        ("shared up", 14, 4096, 3072, 1, 1024),
        ("shared down", 14, 3072, 4096, 1, 1024),
        ("expert downs", 21, 768, 4096, 256, 20),
        ("expert downs", 18, 768, 4096, 256, 20),
        ("k of a recurrent layer", 12, 9216, 3072, 1, 1024),
        ("output of a recurrent layer", 14, 3072, 1536, 1, 1024),
        ("shared up", 13, 4096, 3072, 1, 1024),
        ("shared down", 13, 3072, 4096, 1, 1024),
        ("dense up", 23, 12288, 3072, 1, 1024),
        ("dense down", 23, 3072, 12288, 1, 1024),
        ("expert ups", 16, 4096, 768, 256, 20),
        ("expert ups", 17, 4096, 768, 256, 20),
        ("expert downs", 16, 768, 4096, 256, 20),
        ("expert downs", 17, 768, 4096, 256, 20),
        ("expert downs", 19, 768, 4096, 256, 20),
        ("expert downs", 22, 768, 4096, 256, 20),
        // a decode pass of 32 rows, and one of one row
        ("head", 8, 131_072, 3072, 1, 32),
        ("k of a recurrent layer", 8, 9216, 3072, 1, 32),
        ("k of a recurrent layer", 14, 9216, 3072, 1, 32),
        ("expert ups", 39, 4096, 768, 160, 1),
        ("expert downs", 39, 768, 4096, 160, 1),
        ("head", 8, 131_072, 3072, 1, 1),
        ("k of a recurrent layer", 8, 9216, 3072, 1, 1),
        ("k of a recurrent layer", 14, 9216, 3072, 1, 1),
    ];
    for (width, (name, code, height, columns, matrices, rows)) in
        WIDTHS.iter().flat_map(|&w| shapes.map(|shape| (w, shape)))
    {
        let map = lane_table_on(&mut runner, code);
        let shape = ProductMatrix {
            rank: 0,
            rows: height,
            columns,
            weights: 0,
            map: map.as_ref().map_or(0, MemoryBuffer::va),
            storage: storage(code),
            skipped: 0,
        };
        let bytes = height * shape.stride();
        let mut weights = runner.allocate_device((matrices * bytes) as u64).unwrap();
        let some = made_matrix(&mut noise, code, bytes);
        for index in 0..matrices {
            weights.write(index * bytes, &some).unwrap();
        }
        let tile_bytes = |columns| width.tile_bytes(columns);
        let slots = matrices * rows.next_multiple_of(TILE_ROWS);
        let mut source = runner.allocate_device((1024 * columns * 4) as u64).unwrap();
        source
            .write_f32(0, &made_rows(&mut noise, 1024, columns, false))
            .unwrap();
        let list_words = (0..slots).flat_map(|i| (i as u32 % 1024).to_le_bytes());
        let mut list = runner.allocate_device((slots * 4) as u64).unwrap();
        list.write(0, &list_words.collect::<Vec<_>>()).unwrap();
        let tile_count = slots / TILE_ROWS;
        let held = runner
            .allocate_device((tile_count * tile_bytes(columns)) as u64)
            .unwrap();
        let tiles = TokenTiles {
            address: held.va(),
            columns,
            width,
        };
        let from = SourceRows {
            address: source.va(),
            stride: columns,
            list: Some(list.va()),
            slots,
        };
        let quantize = quantized(&from, tiles).unwrap();
        let mut times = Vec::new();
        for _ in 0..6 {
            times.push(runner.submit(std::slice::from_ref(&quantize)).unwrap());
        }
        let quantizing = times.iter().min().unwrap().as_secs_f64();
        for leaves in left(code, height) {
            let space = match leaves {
                Leaves::Rows { stride } => slots * stride * 4,
                Leaves::Activated => tile_count * tile_bytes(height),
            };
            let out = runner.allocate_device(space as u64).unwrap();
            let mut parts = ProductParts::at(table.va(), 1 << 15, width);
            let each = space / matrices;
            let list = (0..matrices)
                .map(|index| ProductPart {
                    matrix: ProductMatrix {
                        weights: weights.va() + (index * bytes) as u64,
                        ..shape
                    },
                    tile: index * tile_count / matrices,
                    rows,
                    output: out.va() + (index * each) as u64,
                })
                .collect::<Vec<_>>();
            let plan = matrix_products(&mut parts, &list, tiles, leaves)
                .unwrap()
                .unwrap();
            table.write(0, &parts.bytes()).unwrap();
            let mut times = Vec::new();
            for _ in 0..8 {
                times.push(runner.submit(std::slice::from_ref(&plan)).unwrap());
            }
            let best = times.iter().min().unwrap().as_secs_f64();
            let macs = (matrices * rows * height * columns) as f64;
            println!(
                "{width:?}: {name}, type {code}, {matrices} by {rows} rows: {leaves:?} {:.3} ms, {:.1} TMAC/s, {:.0} GB/s of weights, quantizer {:.3} ms",
                best * 1e3,
                macs / best / 1e12,
                (matrices * bytes) as f64 / best / 1e9,
                quantizing * 1e3
            );
        }
    }
}

/// A router in BF16: a score lies within a bound of the host's sum of the same rounded operands, and a row has the bits it
/// has alone at any place of a block of any size. No bit of the stored matrix is lost where its values are BF16.
#[test]
#[ignore = "opens /dev/kfd, the R9700, under the card's lock"]
fn a_router_in_bf16_is_near_the_host_and_its_own() {
    const ROUTES: usize = 512;
    let mut runner = runner();
    let mut noise = Noise(0xb16);
    let half = |value: f32| f32::from_bits((value.to_bits() + 0x8000) & 0xffff_0000);
    for (code, columns, rows) in [(0, 64, 37), (30, 64, 16), (0, 3072, 130), (30, 3072, 19)] {
        let stride = columns + 32;
        let weights = noise.row(ROUTES * columns, 0.25);
        let weights = weights.into_iter().map(half).collect::<Vec<_>>();
        let stored = |value: &f32| match code {
            0 => value.to_le_bytes().to_vec(),
            _ => value.to_le_bytes()[2..].to_vec(),
        };
        let bytes = weights.iter().flat_map(stored).collect::<Vec<_>>();
        let mut matrix = runner.allocate_device((bytes.len() + 256) as u64).unwrap();
        matrix.write(0, &bytes).unwrap();
        let some = noise.row(rows * stride, 3.);
        let mut tokens = runner
            .allocate_device((rows * stride * 4 + 256) as u64)
            .unwrap();
        tokens.write_f32(0, &some).unwrap();
        let shape = ProductMatrix {
            rank: 0,
            rows: ROUTES,
            columns,
            weights: matrix.va(),
            map: 0,
            storage: storage(code),
            skipped: 0,
        };
        let mut scored = |first: usize, rows: usize| {
            let out = runner.allocate_device((rows * ROUTES * 4) as u64).unwrap();
            let from = Lines {
                first: tokens.va() + (first * stride * 4) as u64,
                stride,
            };
            let to = Lines {
                first: out.va(),
                stride: ROUTES,
            };
            let packet = half_rows(shape, rows, from, to).unwrap().unwrap();
            runner.submit(&[packet]).unwrap();
            floats(&read(&mut runner, &out, rows * ROUTES * 4))
        };
        let all = scored(0, rows);
        for row in 0..rows {
            let token = &some[row * stride..][..columns];
            for route in 0..ROUTES {
                let (mut sum, mut size) = (0_f64, 0_f64);
                for (a, b) in token.iter().zip(&weights[route * columns..]) {
                    let part = f64::from(half(*a)) * f64::from(*b);
                    (sum, size) = (sum + part, size + part.abs());
                }
                let card = f64::from(all[row * ROUTES + route]);
                assert!(
                    (card - sum).abs() <= size * 2e-6,
                    "type {code}, route {route} of row {row}: {card}, the host has {sum}"
                );
            }
        }
        for (first, count) in [(0, 1), (rows - 1, 1), (7, 5), (3, rows - 3)] {
            let own = scored(first, count);
            let same = own.iter().zip(&all[first * ROUTES..]);
            assert!(
                same.into_iter().all(|(a, b)| a.to_bits() == b.to_bits()),
                "type {code}: rows {first} to {} have other bits than in the block of {rows}",
                first + count
            );
        }
    }
}

/// The time of a router over the rows of a card's half of a block, in FP32 and in BF16.
#[test]
#[ignore = "a rate: opens /dev/kfd, the R9700, under the card's lock"]
fn router_rates() {
    const ROUTES: usize = 512;
    let mut runner = runner();
    let mut noise = Noise(0xb17);
    let columns = 3072;
    let mut matrix = runner
        .allocate_device((ROUTES * columns * 4) as u64)
        .unwrap();
    matrix
        .write_f32(0, &noise.row(ROUTES * columns, 0.25))
        .unwrap();
    let mut tokens = runner.allocate_device((2048 * columns * 4) as u64).unwrap();
    tokens.write_f32(0, &noise.row(2048 * columns, 3.)).unwrap();
    let out = runner.allocate_device((2048 * ROUTES * 4) as u64).unwrap();
    let mut table = runner
        .allocate_device((TILE_LIMIT * TILE_RECORD * 4) as u64)
        .unwrap();
    for (code, rows) in [0, 30]
        .into_iter()
        .flat_map(|code| [512, 1024, 2048].map(|rows| (code, rows)))
    {
        let shape = ProductMatrix {
            rank: 0,
            rows: ROUTES,
            columns,
            weights: matrix.va(),
            map: 0,
            storage: storage(code),
            skipped: 0,
        };
        let from = Lines {
            first: tokens.va(),
            stride: columns,
        };
        let to = Lines {
            first: out.va(),
            stride: ROUTES,
        };
        let mut sheet = Sheet::at(table.va());
        let whole = over_rows(&mut sheet, &[shape], rows, from, to, false)
            .unwrap()
            .unwrap();
        table.write(0, &sheet.bytes()).unwrap();
        let half = half_rows(shape, rows, from, to).unwrap().unwrap();
        let times = [whole, half].map(|packet| {
            let packet = [packet];
            let times = (0..12).map(|_| runner.submit(&packet).unwrap());
            times.min().unwrap().as_secs_f64() * 1e6
        });
        println!(
            "router of type {code} over {rows} rows: {:.0} us in FP32, {:.0} us in BF16",
            times[0], times[1]
        );
    }
}

/// Three shapes of a prompt's other matrices in BF16, as [`a_router_in_bf16_is_near_the_host_and_its_own`]: every 61st sum of
/// a row lies within a bound of the host's over the same rounded values, every sum is finite, and a row has its bits at any
/// place of a block and in any part of the matrix.
#[test]
#[ignore = "opens /dev/kfd, the R9700, under the card's lock"]
fn a_prompts_matrix_in_bf16_is_near_the_host_and_its_own() {
    let mut runner = runner();
    let mut noise = Noise(0xb19);
    let half = |value: f32| f32::from_bits((value.to_bits() + 0x8000) & 0xffff_0000);
    for (height, columns, rows) in [(9216, 3072, 37), (3072, 12288, 18), (3072, 768, 130)] {
        let weights = noise.row(height * columns, 0.25);
        let weights = weights.into_iter().map(half).collect::<Vec<_>>();
        let bytes = weights.iter().flat_map(|v| v.to_le_bytes()[2..].to_vec());
        let bytes = bytes.collect::<Vec<_>>();
        let mut matrix = runner.allocate_device(bytes.len() as u64 + 256).unwrap();
        matrix.write(0, &bytes).unwrap();
        let some = noise.row(rows * columns, 3.);
        let mut tokens = runner
            .allocate_device((rows * columns * 4 + 256) as u64)
            .unwrap();
        tokens.write_f32(0, &some).unwrap();
        let mut product = |first: usize, count: usize, part: usize| {
            let out = runner.allocate_device((count * height * 4) as u64).unwrap();
            let plan = (0..height).step_by(part).map(|at| {
                let shape = ProductMatrix {
                    rank: 0,
                    rows: part.min(height - at),
                    columns,
                    weights: matrix.va() + (at * columns * 2) as u64,
                    map: 0,
                    storage: storage(30),
                    skipped: 0,
                };
                let from = Lines {
                    first: tokens.va() + (first * columns * 4) as u64,
                    stride: columns,
                };
                let to = Lines {
                    first: out.va() + (at * 4) as u64,
                    stride: height,
                };
                half_rows(shape, count, from, to).unwrap().unwrap()
            });
            let plan = plan.collect::<Vec<_>>();
            runner.submit(&plan).unwrap();
            let sums = floats(&read(&mut runner, &out, count * height * 4));
            assert_eq!(sums.len(), count * height);
            assert!(sums.iter().all(|sum| sum.is_finite()));
            sums
        };
        let all = product(0, rows, height);
        let mut worst = 0_f64;
        for row in 0..rows {
            let token = &some[row * columns..][..columns];
            for line in (row % 61..height).step_by(61) {
                let (mut sum, mut size) = (0_f64, 0_f64);
                for (a, b) in token.iter().zip(&weights[line * columns..]) {
                    let part = f64::from(half(*a)) * f64::from(*b);
                    (sum, size) = (sum + part, size + part.abs());
                }
                let card = f64::from(all[row * height + line]);
                assert!(sum.is_finite() && size.is_finite() && size > 0.);
                let distance = (card - sum).abs() / size;
                assert!(
                    distance <= 2e-6,
                    "row {row}, sum {line}: {card}, the host has {sum}"
                );
                worst = worst.max(distance);
            }
        }
        println!(
            "{height} rows of {columns}: at most {worst:.1e} of the summed sizes from the host"
        );
        for (first, count, part) in [
            (0, rows, 512),
            (0, 1, 128),
            (rows - 1, 1, 1024),
            (3, 14, 512),
        ] {
            let own = product(first, count, part);
            let there = &all[first * height..][..count * height];
            assert!(
                plan_tests::same(&own, there),
                "{height} rows of {columns}: other bits from row {first} on in parts of {part}"
            );
        }
    }
}

/// The nearest BF16 value of `value` by its distance from both neighbours, of two as near the one whose last bit is even. None where
/// that one is an infinity or `value` is not finite. It knows nothing of the card's way to it, which is an addition.
pub(super) fn nearest_half(value: f32) -> Option<f32> {
    const INFINITE: u32 = 0x7f80_0000;
    if !value.is_finite() {
        return None;
    }
    let low = value.abs().to_bits() & 0xffff_0000;
    let high = low + 0x1_0000;
    // the step above the largest value, as if there were one more exponent
    let known = |bits: u32| match bits {
        INFINITE => 2_f64.powi(128),
        _ => f64::from(f32::from_bits(bits)),
    };
    let exact = f64::from(value.abs());
    let (under, over) = (exact - known(low), known(high) - exact);
    let even = low >> 16 & 1 == 0;
    let bits = if under < over || under == over && even {
        low
    } else {
        high
    };
    (bits != INFINITE).then(|| f32::from_bits(bits).copysign(value))
}

pub(super) fn nearest_halves(values: &[f32]) -> Vec<f32> {
    let halves = values.iter().map(|value| nearest_half(*value));
    halves.collect::<Option<_>>().unwrap()
}

/// The fault words of some rows in host memory, where a block keeps them, between words that nobody may write.
pub(super) struct Faults {
    words: MemoryBuffer,
    rows: usize,
}

impl Faults {
    const BESIDE: usize = 64;
    const MARK: u32 = 0x5a5a_5a5a;

    pub(super) fn of(runner: &mut DispatchRunner, rows: usize) -> Self {
        let words = runner.allocate(((rows + 2 * Self::BESIDE) * 4) as u64);
        let mut faults = Self {
            words: words.unwrap(),
            rows,
        };
        faults.clear();
        faults
    }
    fn clear(&mut self) {
        let words = (0..self.rows + 2 * Self::BESIDE).flat_map(|at| {
            let inside = (Self::BESIDE..Self::BESIDE + self.rows).contains(&at);
            (if inside { 0 } else { Self::MARK }).to_le_bytes()
        });
        self.words.write(0, &words.collect::<Vec<_>>()).unwrap();
    }
    pub(super) fn va(&self) -> u64 {
        self.words.va() + (Self::BESIDE * 4) as u64
    }
    /// The rows with a one, all others having a zero, and every word beside them as it was. The words are cleared behind it.
    pub(super) fn take(&mut self) -> Vec<usize> {
        let mut found = Vec::new();
        for at in 0..self.rows + 2 * Self::BESIDE {
            let word = self.words.read_u32_volatile(at * 4).unwrap();
            match at.checked_sub(Self::BESIDE).filter(|row| *row < self.rows) {
                Some(row) if word == 1 => found.push(row),
                Some(row) => assert_eq!(word, 0, "the fault word of row {row}"),
                None => assert_eq!(word, Self::MARK, "word {at} beside the fault words"),
            }
        }
        self.clear();
        found
    }
}

/// BF16 rows of whole runs of 64 columns by 128 token rows a workgroup, rounded to the nearest even. `faults` are cleared words, one a
/// token row: a one says that the row has a value BF16 does not hold or a sum that is not finite.
pub(super) fn grouped_rows(
    matrix: ProductMatrix,
    rows: usize,
    from: Lines,
    to: Lines,
    activated: bool,
    faults: u64,
) -> Dispatch {
    assert!(faults != 0 && faults.is_multiple_of(4));
    assert!(matrix.columns.is_multiple_of(64) && matrix.rows.is_multiple_of(NANO_BF16_ROWS));
    assert!(matrix.storage.code == 30 && matrix.skipped == 0 && rows > 0);
    let groups = rows.div_ceil(NANO_BF16_ROWS);
    let workgroups = matrix.rows / NANO_BF16_ROWS * groups;
    // the bounds of the program's division and of its 24-bit products
    assert!((workgroups * groups) as u64 <= u64::from(u32::MAX));
    assert!(from.stride.max(to.stride) * 4 < 1 << 24);
    let pair = |low: usize, high: usize| low as u64 | (high as u64) << 32;
    Dispatch {
        program: match activated {
            false => Program::NanoBf16Grouped,
            true => Program::NanoBf16GroupedUp,
        },
        barrier: true,
        workgroups: workgroups as u32,
        arguments: vec![
            (0x00, matrix.weights),
            (0x08, from.first),
            (0x10, to.first),
            (0x18, pair(matrix.columns, 0)),
            (0x20, pair(rows, matrix.rows)),
            (0x28, pair(from.stride * 4, to.stride * 4)),
            (0x30, groups as u64 | super::plan::tile_magic(groups) << 32),
            (0x38, faults),
        ],
    }
}

/// A product by 128 token rows a workgroup has the bits the routers' program has over the same rows once the host has rounded them
/// to the nearest even, where that program's own rounding has nothing left to do. It has them for any number of rows and writes
/// nothing beside them, and its activated form leaves the bits that the FP32 products' activation makes of the same sums.
#[test]
#[ignore = "opens /dev/kfd, the R9700, under the card's lock"]
fn a_grouped_product_in_bf16_has_the_routers_bits() {
    const MOST: usize = 300;
    let mut runner = runner();
    let mut noise = Noise(0xb1a);
    let mut table = runner
        .allocate_device((TILE_LIMIT * TILE_RECORD * 4) as u64)
        .unwrap();
    // 128 rows of 256 columns, whose second half counts for nothing
    let one = (0..128 * 256).flat_map(|at| {
        let value = if at % 257 == 0 { 0x3f80_u16 } else { 0 };
        value.to_le_bytes()
    });
    let mut unit = runner.allocate_device(128 * 256 * 2 + 256).unwrap();
    unit.write(0, &one.collect::<Vec<_>>()).unwrap();
    for (height, columns) in [
        (128, 64),
        (768, 3072),
        (4096, 3072),
        (3072, 12288),
        (3072, 768),
    ] {
        let shape = |weights: u64, height: usize, columns: usize| ProductMatrix {
            rank: 0,
            rows: height,
            columns,
            weights,
            map: 0,
            storage: storage(30),
            skipped: 0,
        };
        let weights = noise.row(height * columns, 0.25);
        let weights = weights.iter().flat_map(|v| v.to_le_bytes()[2..].to_vec());
        let weights = weights.collect::<Vec<_>>();
        let mut matrix = runner.allocate_device(weights.len() as u64 + 256).unwrap();
        matrix.write(0, &weights).unwrap();
        let stride = columns + 16;
        let mut tokens = runner
            .allocate_device((MOST * stride * 4 + 256) as u64)
            .unwrap();
        let values = noise.row(MOST * stride, 3.);
        tokens.write_f32(0, &values).unwrap();
        let from = Lines {
            first: tokens.va(),
            stride,
        };
        let mut rounded = runner
            .allocate_device((MOST * stride * 4 + 256) as u64)
            .unwrap();
        rounded.write_f32(0, &nearest_halves(&values)).unwrap();
        let even = Lines {
            first: rounded.va(),
            stride,
        };
        let matrix = shape(matrix.va(), height, columns);
        for rows in [1, 16, 17, 100, 127, 128, 129, MOST] {
            // a row more than the product has, and words between two rows
            let wide = height + 16;
            let words = (rows + 1) * wide;
            let marks = vec![-7.5_f32; words];
            let mut faults = Faults::of(&mut runner, rows);
            let at = faults.va();
            let mut answers = |packet: &dyn Fn(Lines) -> Dispatch| {
                let mut out = runner.allocate_device((words * 4) as u64).unwrap();
                out.write_f32(0, &marks).unwrap();
                let to = Lines {
                    first: out.va(),
                    stride: wide,
                };
                runner.submit(&[packet(to)]).unwrap();
                let bits = floats(&read(&mut runner, &out, words * 4));
                (out, bits)
            };
            let (known, sums) = answers(&|to| half_rows(matrix, rows, even, to).unwrap().unwrap());
            let (_, own) = answers(&|to| grouped_rows(matrix, rows, from, to, false, at));
            assert!(
                plan_tests::same(&own, &sums),
                "{height} rows of {columns} by {rows}: other bits than the routers' program"
            );
            let (_, up) = answers(&|to| grouped_rows(matrix, rows, from, to, true, at));
            assert_eq!(
                faults.take(),
                [0; 0],
                "{height} rows of {columns} by {rows}"
            );
            assert!(up.iter().all(|value| value.is_finite()));
            // the FP32 products' activation of the sums themselves: a unit matrix over runs of 128 of them
            let picked = [0, rows / 2, rows - 1];
            for (row, part) in picked
                .into_iter()
                .flat_map(|row| (0..height / 128).map(move |part| (row, part)))
                .step_by(5)
            {
                let at = row * wide + 128 * part;
                let out = runner.allocate_device(128 * 4).unwrap();
                let mut sheet = Sheet::at(table.va());
                let line = |first: u64| Lines { first, stride: 256 };
                let packet = over_rows(
                    &mut sheet,
                    &[shape(unit.va(), 128, 256)],
                    1,
                    line(known.va() + (at * 4) as u64),
                    line(out.va()),
                    true,
                );
                table.write(0, &sheet.bytes()).unwrap();
                runner.submit(&[packet.unwrap().unwrap()]).unwrap();
                let want = floats(&read(&mut runner, &out, 128 * 4));
                assert!(
                    plan_tests::same(&up[at..at + 128], &want),
                    "{height} rows of {columns} by {rows}: other activations in row {row}, part {part}"
                );
            }
            let beside = (0..words).filter(|at| at / wide == rows || at % wide >= height);
            assert!(
                beside
                    .into_iter()
                    .all(|at| own[at] == -7.5 && up[at] == -7.5)
            );
        }
    }
}

/// A BF16 matrix in a card's buffer.
fn halves_of(weights: &MemoryBuffer, rows: usize, columns: usize) -> ProductMatrix {
    ProductMatrix {
        rank: 0,
        rows,
        columns,
        weights: weights.va(),
        map: 0,
        storage: storage(30),
        skipped: 0,
    }
}

/// `values` as BF16 on the card, the lower half of each cut off.
fn cut_halves(runner: &mut DispatchRunner, values: &[f32]) -> MemoryBuffer {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()[2..].to_vec());
    let bytes = bytes.collect::<Vec<_>>();
    let mut on_card = runner.allocate_device(bytes.len() as u64 + 256).unwrap();
    on_card.write(0, &bytes).unwrap();
    on_card
}

/// `rows` rows of `columns` values on the card with `gap` words between two. The gaps hold a value no sum may meet.
fn laid(
    runner: &mut DispatchRunner,
    values: &[f32],
    columns: usize,
    gap: usize,
) -> (MemoryBuffer, Lines) {
    let stride = columns + gap;
    let mut words = Vec::with_capacity(values.len() / columns * stride);
    for row in values.chunks_exact(columns) {
        words.extend_from_slice(row);
        words.resize(words.len() + gap, f32::NAN);
    }
    let mut on_card = runner
        .allocate_device((words.len() * 4 + 256) as u64)
        .unwrap();
    on_card.write_f32(0, &words).unwrap();
    let first = on_card.va();
    (on_card, Lines { first, stride })
}

/// The smallest, the widest and the highest matrix by row numbers beside every border of a tile, of a wave's share and of a
/// workgroup, with rows that lie close and with gaps no store is aligned to. Every sum has the bits of the routers' program,
/// and no word in front of the rows, between them or behind them changes. An infinity in the last place of the last row is noted
/// for that row alone, however many places of its tile repeat it.
#[test]
#[ignore = "opens /dev/kfd, the R9700, under the card's lock"]
fn a_grouped_product_keeps_to_its_rows_at_every_border() {
    const FRONT: usize = 3;
    let mut runner = runner();
    let mut noise = Noise(0xb1c);
    for (height, columns) in [(128, 64), (128, 12288), (12288, 64), (384, 192)] {
        let weights = noise.row(height * columns, 0.25);
        let weights = cut_halves(&mut runner, &weights);
        let matrix = halves_of(&weights, height, columns);
        for rows in [1, 15, 16, 17, 31, 33, 63, 65, 127, 128, 129, 255, 257, 1100] {
            let values = noise.row(rows * columns, 3.);
            for (between, behind) in [(0, 0), (1, 17), (32, 1), (256, 5)] {
                let (_tokens, from) = laid(&mut runner, &values, columns, between);
                let (_even, even) = laid(&mut runner, &nearest_halves(&values), columns, between);
                let mut faults = Faults::of(&mut runner, rows);
                let faulted = faults.va();
                let mut broken = values.clone();
                *broken.last_mut().unwrap() = f32::NEG_INFINITY;
                let (_broken, broken) = laid(&mut runner, &broken, columns, between);
                let wide = height + behind;
                let words = FRONT + (rows + 1) * wide;
                let marks = vec![-7.5_f32; words];
                let mut answers = |packet: &dyn Fn(Lines) -> Dispatch| {
                    let mut out = runner.allocate_device((words * 4) as u64).unwrap();
                    out.write_f32(0, &marks).unwrap();
                    let to = Lines {
                        first: out.va() + (FRONT * 4) as u64,
                        stride: wide,
                    };
                    runner.submit(&[packet(to)]).unwrap();
                    floats(&read(&mut runner, &out, words * 4))
                };
                let known = answers(&|to| half_rows(matrix, rows, even, to).unwrap().unwrap());
                let case =
                    format!("{height} by {columns}, {rows} rows, gaps {between} and {behind}");
                for activated in [false, true] {
                    let packet =
                        |from, to| grouped_rows(matrix, rows, from, to, activated, faulted);
                    let own = answers(&|to| packet(from, to));
                    assert_eq!(faults.take(), [0; 0], "{case}");
                    assert!(
                        activated || plan_tests::same(&own, &known),
                        "{case}: other sums"
                    );
                    let mut inside = 0;
                    for (at, value) in own.iter().enumerate() {
                        let place = at.checked_sub(FRONT).map(|at| (at / wide, at % wide));
                        if place.is_some_and(|(row, word)| row < rows && word < height) {
                            assert!(value.is_finite() && *value != -7.5, "{case}: word {at}");
                            inside += 1;
                        } else {
                            assert_eq!(value.to_bits(), (-7.5_f32).to_bits(), "{case}: word {at}");
                        }
                    }
                    assert_eq!(inside, rows * height, "{case}");
                    let last = answers(&|to| packet(broken, to));
                    assert_eq!(faults.take(), [rows - 1], "{case}");
                    let clean = FRONT + (rows - 1) * wide;
                    assert!(plan_tests::same(&last[..clean], &own[..clean]), "{case}");
                }
            }
        }
    }
}

/// **An activation becomes the nearest BF16 value, and of two as near the even one.** Every BF16 value there is, of both signs, with
/// nothing below its last bit, with the least there can be, with a step less than half, with half, with a step more and with the most,
/// against [`nearest_half`]. A matrix of ones on its diagonal hands the rounded values out. A row holds the 128 values of one sign
/// and exponent, so the rows with a NaN, an infinity or a value that rounds to one are known, and theirs alone are the fault words.
#[test]
#[ignore = "opens /dev/kfd, the R9700, under the card's lock"]
fn a_grouped_product_rounds_to_the_nearest_even() {
    const WIDTH: usize = 128;
    let lows = [0, 1, 0x7fff, 0x8000, 0x8001, 0xffff_u32];
    let rows = lows.len() * 512;
    let mut runner = runner();
    let values = lows.iter().flat_map(|low| {
        let halves = (0..=u32::from(u16::MAX)).map(move |high| high << 16 | low);
        halves.map(f32::from_bits)
    });
    let values = values.collect::<Vec<_>>();
    let one = (0..WIDTH * WIDTH).map(|at| if at % (WIDTH + 1) == 0 { 1. } else { 0. });
    let one = cut_halves(&mut runner, &one.collect::<Vec<_>>());
    let matrix = halves_of(&one, WIDTH, WIDTH);
    let (_tokens, from) = laid(&mut runner, &values, WIDTH, 0);
    let out = runner.allocate_device((rows * WIDTH * 4) as u64).unwrap();
    let to = Lines {
        first: out.va(),
        stride: WIDTH,
    };
    let mut faults = Faults::of(&mut runner, rows);
    let mut sums = |packet: Dispatch| {
        runner.submit(&[packet]).unwrap();
        floats(&read(&mut runner, &out, rows * WIDTH * 4))
    };
    let own = sums(grouped_rows(matrix, rows, from, to, false, faults.va()));
    let router = sums(half_rows(matrix, rows, from, to).unwrap().unwrap());
    let want = values.iter().map(|value| nearest_half(*value));
    let want = want.collect::<Vec<_>>();
    let none = |row: &usize| want[row * WIDTH..][..WIDTH].contains(&None);
    let refused = (0..rows).filter(none).collect::<Vec<_>>();
    // of either sign: the exponent of NaN and of the infinities, and half a step or more above the largest value
    assert_eq!(refused.len(), 2 * (lows.len() + 3));
    assert_eq!(faults.take(), refused);
    let (mut ties, mut tiny) = ([0; 2], 0);
    for (at, want) in want.iter().enumerate() {
        if refused.contains(&(at / WIDTH)) {
            continue;
        }
        let (bits, want) = (values[at].to_bits(), want.unwrap());
        if want.is_subnormal() {
            tiny += 1;
        }
        assert_eq!(own[at], want, "{bits:#010x}");
        // the routers' program takes the larger one of a tie, which is another one where the smaller is even
        if bits & 0xffff == 0x8000 {
            let odd = bits >> 16 & 1;
            ties[odd as usize] += 1;
            assert!((router[at] == want) == (odd == 1), "{bits:#010x}");
        } else {
            assert_eq!(router[at], want, "{bits:#010x}");
        }
    }
    // the ties of 254 exponents and of the subnormal values, less a row of either sign that is refused
    assert_eq!(ties, [2 * 254 * 64; 2]);
    assert!(tiny > 0);
}

/// **A token row with a value that is not finite or that BF16 does not hold has a one in its fault word, wherever in the row it is, and
/// no other row has one**: NaN of both signs, quiet and signalling, those among them that the rounding carries over to a zero,
/// infinities, the largest FP32 value and half a step above BF16's. The value below that half step passes. A sum that is not finite
/// is noted as well, before the activation makes 256 or 0 of it, and so is a stored value that is none. The sums of all other
/// rows keep their bits.
#[test]
#[ignore = "opens /dev/kfd, the R9700, under the card's lock"]
fn a_grouped_product_notes_what_is_not_finite() {
    const ROWS: usize = 130;
    const HEIGHT: usize = 256;
    const COLUMNS: usize = 768;
    let mut runner = runner();
    let mut noise = Noise(0xb1d);
    let stored = noise.row(HEIGHT * COLUMNS, 0.25);
    let values = noise.row(ROWS * COLUMNS, 3.);
    let magnitudes = [
        0x7fc0_0000,
        0x7f80_0001,
        0x7fff_7fff,
        0x7fff_8000,
        0x7fff_ffff,
        0x7f80_0000,
        0x7f7f_ffff,
        0x7f7f_8000,
        0x7f7f_7fff_u32,
    ];
    let signed = magnitudes.iter().flat_map(|bits| [*bits, bits | 1 << 31]);
    let mut faults = Faults::of(&mut runner, ROWS);
    let mut both = |stored: &[f32], values: &[f32]| {
        let weights = cut_halves(&mut runner, stored);
        let matrix = halves_of(&weights, HEIGHT, COLUMNS);
        let (_tokens, from) = laid(&mut runner, values, COLUMNS, 0);
        let out = runner.allocate_device((ROWS * HEIGHT * 4) as u64).unwrap();
        let to = Lines {
            first: out.va(),
            stride: HEIGHT,
        };
        [false, true].map(|activated| {
            let packet = grouped_rows(matrix, ROWS, from, to, activated, faults.va());
            runner.submit(&[packet]).unwrap();
            let sums = floats(&read(&mut runner, &out, ROWS * HEIGHT * 4));
            (sums, faults.take())
        })
    };
    let clean = both(&stored, &values);
    for (sums, noted) in &clean {
        assert!(sums.iter().all(|value| value.is_finite()) && noted.is_empty());
    }
    let unmoved = |sums: &[f32], form: usize, noted: &[usize], what: &str| {
        for row in (0..ROWS).filter(|row| !noted.contains(row)) {
            let [own, was] = [sums, &clean[form].0].map(|sums| &sums[row * HEIGHT..][..HEIGHT]);
            assert!(plan_tests::same(own, was), "{what}: row {row}");
        }
    };
    // Each value in every token tile and in the last row, which stands for the rest of its tile, and at columns that every lane, both
    // steps of a span and the first and the last span have between them.
    for (index, bits) in signed.enumerate() {
        let noted = bits & 0x7fff_ffff != 0x7f7f_7fff;
        for turn in 0..2 {
            let mut token = values.clone();
            let mut rows = (0..8).map(|tile| 16 * tile + (index + 5 * tile + 8 * turn) % 16);
            let rows = rows.by_ref().chain([128 + turn]).collect::<Vec<_>>();
            for (tile, row) in rows.iter().enumerate() {
                let column = (tile * 101 + index * 37 + turn * 383) % COLUMNS;
                let column = if tile == 0 {
                    turn * (COLUMNS - 1)
                } else {
                    column
                };
                token[row * COLUMNS + column] = f32::from_bits(bits);
            }
            let what = format!("{bits:#010x}, turn {turn}");
            for (form, (sums, found)) in both(&stored, &token).iter().enumerate() {
                assert_eq!(found, if noted { &rows[..] } else { &[] }, "{what}");
                unmoved(sums, form, &rows, &what);
                assert!(
                    noted || sums.iter().all(|value| value.is_finite()),
                    "{what}"
                );
            }
        }
    }
    // a sum past the largest value over values that are held
    let (mut large, mut token) = (stored.clone(), values.clone());
    large[200 * COLUMNS + 9] = 2_f32.powi(100);
    for (row, value) in [(77, 2_f32.powi(100)), (129, -2_f32.powi(100))] {
        token[row * COLUMNS + 9] = value;
    }
    let [(sums, found), (up, noted)] = both(&large, &token);
    assert_eq!((found, noted), (vec![77, 129], vec![77, 129]));
    let [high, low] = [77, 129].map(|row| row * HEIGHT + 200);
    assert_eq!([sums[high], sums[low]], [f32::INFINITY, f32::NEG_INFINITY]);
    assert_eq!([up[high], up[low]], [256., 0.]);
    // a stored value that is none is one in every row
    for value in [f32::NAN, f32::INFINITY] {
        let mut broken = stored.clone();
        broken[131 * COLUMNS + 700] = value;
        for (_, found) in both(&broken, &values) {
            assert_eq!(found, (0..ROWS).collect::<Vec<_>>(), "{value}");
        }
    }
}

/// The matrices of a prompt block in BF16 over the rows of a card's half: a packet for all rows of the matrix, and packets of
/// fewer of them side by side, whose waves of one matrix part follow each other. Both have the same bits. Before them the
/// product in FP32 that a prompt of this file runs today.
#[test]
#[ignore = "a rate: opens /dev/kfd, the R9700, under the card's lock"]
fn half_product_rates() {
    let mut runner = runner();
    let mut noise = Noise(0xb18);
    let mut table = runner
        .allocate_device((TILE_LIMIT * TILE_RECORD * 4) as u64)
        .unwrap();
    let shapes = [
        ("k of a recurrent layer", 9216, 3072),
        ("v of a recurrent layer", 4608, 3072),
        ("shared up", 4096, 3072),
        ("shared down", 3072, 4096),
        ("dense up", 12288, 3072),
        ("dense down", 3072, 12288),
        ("latent down", 768, 3072),
        ("latent up", 3072, 768),
    ];
    for (name, height, columns) in shapes {
        let weights = noise.row(height * columns, 0.25);
        let matrix = cut_halves(&mut runner, &weights);
        let whole = halves_of(&matrix, height, columns);
        // the same values close, 1,024 bytes apart as the FP32 tiles can name them, and 128 bytes apart, which they cannot
        let values = noise.row(1024 * columns, 3.);
        let [(_a, from), (_b, far), (_c, apart)] =
            [0, 256, 32].map(|gap| laid(&mut runner, &values, columns, gap));
        for rows in [256, 1024] {
            let mut first: Option<Vec<u8>> = None;
            let out = runner.allocate_device((rows * height * 4) as u64).unwrap();
            let to = Lines {
                first: out.va(),
                stride: height,
            };
            let mut sheet = Sheet::at(table.va());
            assert!(over_rows(&mut sheet, &[whole], rows, apart, to, false).is_err());
            let mut sheet = Sheet::at(table.va());
            let mut exact = |from| {
                let packet = over_rows(&mut sheet, &[whole], rows, from, to, false);
                [packet.unwrap().unwrap()]
            };
            let exact = [exact(from), exact(far)];
            table.write(0, &sheet.bytes()).unwrap();
            let macs = (rows * height * columns) as f64;
            let mut faults = Faults::of(&mut runner, rows);
            let noted = faults.va();
            let grouped = |from, activated| [grouped_rows(whole, rows, from, to, activated, noted)];
            let [close, wide] = exact;
            for (what, plan) in [
                ("in FP32, close rows", close),
                ("in BF16 by groups, close rows", grouped(from, false)),
                ("in FP32, 1,024 bytes apart", wide),
                ("in BF16 by groups, 1,024 bytes apart", grouped(far, false)),
                ("in BF16 by groups, 128 bytes apart", grouped(apart, false)),
                (
                    "in BF16 by groups, 128 bytes apart, activated",
                    grouped(apart, true),
                ),
            ] {
                let times = (0..8).map(|_| runner.submit(&plan).unwrap());
                let best = times.min().unwrap().as_secs_f64();
                println!(
                    "{name}, {rows} rows {what}: {:.3} ms, {:.1} TMAC/s",
                    best * 1e3,
                    macs / best / 1e12
                );
            }
            assert_eq!(faults.take(), [0; 0]);
            for part in [height, 1024, 512, 256, 128] {
                if part > height {
                    continue;
                }
                let plan = (0..height).step_by(part).map(|at| {
                    let shape = ProductMatrix {
                        rows: part.min(height - at),
                        weights: matrix.va() + (at * columns * 2) as u64,
                        ..whole
                    };
                    let to = Lines {
                        first: out.va() + (at * 4) as u64,
                        stride: height,
                    };
                    let mut packet = half_rows(shape, rows, from, to).unwrap().unwrap();
                    packet.barrier = at == 0;
                    packet
                });
                let plan = plan.collect::<Vec<_>>();
                let times = (0..8).map(|_| runner.submit(&plan).unwrap());
                let best = times.min().unwrap().as_secs_f64();
                println!(
                    "{name}, {rows} rows, parts of {part}: {:.3} ms, {:.1} TMAC/s",
                    best * 1e3,
                    macs / best / 1e12
                );
                let bits = read(&mut runner, &out, rows * height * 4);
                let known = first.get_or_insert_with(|| bits.clone());
                assert!(*known == bits, "{name}: parts of {part} have other bits");
            }
        }
    }
}

/// All BF16 matrices of a prompt over 1,024 rows, launched layer behind layer for a second or longer, so that the card's clock
/// is the one of long work: in FP32, and in BF16 by groups. The token rows have the same values everywhere. Both sides read
/// them at the same steps, close and 1,024 bytes apart, and the groups also 128 bytes apart, which the FP32 tiles cannot name.
/// Three rounds in turns.
#[test]
#[ignore = "a rate: opens /dev/kfd, the R9700, under the card's lock"]
fn a_prompts_matrices_at_length() {
    const ROWS: usize = 1024;
    /// A matrix's rows and columns, and whether its sums are activated.
    type Shape = (usize, usize, bool);
    let recurrent = [
        (3072, 3072, false),
        (9216, 3072, false),
        (4608, 3072, false),
        (1536, 3072, false),
        (3072, 1536, false),
    ];
    let sparse = [
        (4096, 3072, false),
        (256, 3072, false),
        (256, 3072, false),
        (128, 3072, false),
        (512, 3072, false),
        (3072, 4096, false),
    ];
    let routed = [
        (4096, 3072, true),
        (3072, 4096, false),
        (768, 3072, false),
        (3072, 768, false),
    ];
    let dense = [(12288, 3072, true), (3072, 12288, false)];
    let kinds: [(usize, &[Shape]); 4] =
        [(32, &recurrent), (8, &sparse), (28, &routed), (4, &dense)];
    let mut runner = runner();
    let mut noise = Noise(0xb1b);
    let some = noise.row(1 << 21, 0.25);
    let some = some.iter().flat_map(|v| v.to_le_bytes()[2..].to_vec());
    let some = some.collect::<Vec<_>>();
    let mut held = runner.allocate_device(256 << 20).unwrap();
    for at in 0..(256 << 20) / some.len() {
        held.write(at * some.len(), &some).unwrap();
    }
    // of one width the same rows at three steps
    const GAPS: [usize; 3] = [0, 256, 32];
    let widths = [768, 1536, 3072, 4096, 12288];
    let inputs = widths.map(|columns| {
        let values = noise.row(ROWS * columns, 3.);
        GAPS.map(|gap| laid(&mut runner, &values, columns, gap))
    });
    let input = |columns: usize, gap: usize| {
        let width = widths.iter().position(|width| *width == columns).unwrap();
        inputs[width][gap].1
    };
    let out = runner.allocate_device((ROWS * 12288 * 4) as u64).unwrap();
    let mut faults = Faults::of(&mut runner, ROWS);
    let noted = faults.va();
    let to = |stride| Lines {
        first: out.va(),
        stride,
    };
    let mut table = runner
        .allocate_device((800 * TILE_LIMIT * TILE_RECORD) as u64)
        .unwrap();
    let names = [
        "FP32, close",
        "BF16 by groups, close",
        "FP32, 1,024 bytes apart",
        "BF16 by groups, 1,024 bytes apart",
        "BF16 by groups, 128 bytes apart",
    ];
    let mut plans = names.map(|_| Vec::new());
    let (mut at, mut macs, mut sheets) = (0, 0, 0);
    for (layers, matrices) in kinds {
        for number in 0..layers {
            let mut layer = names.map(|_| Vec::new());
            for &(height, columns, activated) in matrices {
                let bytes = height * columns * 2;
                if at + bytes > 256 << 20 {
                    at = 0;
                }
                let matrix = ProductMatrix {
                    weights: held.va() + at as u64,
                    ..halves_of(&held, height, columns)
                };
                at += bytes;
                macs += height * columns * ROWS;
                let mut exact = |gap| {
                    let mut sheet = Sheet::at(table.va() + sheets as u64);
                    let from = input(columns, gap);
                    let packet =
                        over_rows(&mut sheet, &[matrix], ROWS, from, to(height), activated);
                    table.write(sheets, &sheet.bytes()).unwrap();
                    sheets += sheet.bytes().len().next_multiple_of(256);
                    packet.unwrap().unwrap()
                };
                let grouped = |gap| {
                    let from = input(columns, gap);
                    grouped_rows(matrix, ROWS, from, to(height), activated, noted)
                };
                let packets = [exact(0), grouped(0), exact(1), grouped(1), grouped(2)];
                if number == 0 {
                    let sums = packets.clone().map(|packet| {
                        runner.submit(&[packet]).unwrap();
                        floats(&read(&mut runner, &out, ROWS * height * 4))
                    });
                    for (one, other) in [(0, 2), (1, 3), (1, 4)] {
                        assert!(
                            plan_tests::same(&sums[one], &sums[other]),
                            "{height} by {columns}: {} and {} read other values",
                            names[one],
                            names[other]
                        );
                    }
                }
                for (layer, packet) in layer.iter_mut().zip(packets) {
                    layer.push(packet);
                }
            }
            for (plan, layer) in plans.iter_mut().zip(layer) {
                plan.push(layer);
            }
        }
    }
    for round in 1..=3 {
        for (what, plan) in names.iter().zip(&plans) {
            let (mut took, mut blocks) = (0., 0);
            while took < 1.2 {
                for layer in plan {
                    took += runner.submit(layer).unwrap().as_secs_f64();
                }
                blocks += 1;
            }
            let block = took / f64::from(blocks);
            println!(
                "round {round}, a prompt's matrices over {ROWS} rows in {what}: {:.1} ms, {:.1} TMAC/s, {blocks} blocks",
                block * 1e3,
                macs as f64 / block / 1e12
            );
        }
    }
    assert_eq!(faults.take(), [0; 0]);
}

/// The scale of a 16-bit block is its largest magnitude divided by 32639, and a code is a value times the quotient the other
/// way round. A product with a rounded reciprocal gives other bits for some magnitudes, so every fraction of one exponent is
/// asked for, then every exponent, and both sides of 2^-100, on every card.
#[test]
#[ignore = "runs on every card"]
fn int16_blocks_have_the_quotients_of_every_magnitude() {
    const COLUMNS: usize = 3072;
    const ROWS: usize = 2048;
    const BLOCKS: usize = ROWS * COLUMNS / 32;
    const FRACTIONS: u32 = 1 << 23;
    // A reciprocal gives 0x31528b48 here.
    let known = quantize_block_int16(&[f32::from_bits(0x38d1_b717); 32]);
    assert_eq!(known.1.to_bits(), 0x3152_8b47);
    let edges = [
        0,
        1,
        0x007f_ffff,
        0x0d7f_ffff,
        0x0d80_0000,
        0x0d80_0001,
        0x38d1_b717,
        0x7f7f_ffff,
    ];
    let exponents = (0..255).flat_map(|e| [0, 1, 0x0051_b717, 0x007f_ffff].map(|f| e << 23 | f));
    let some = edges.into_iter().chain(exponents);
    let all = (0..FRACTIONS).map(|fraction| 0x3800_0000 | fraction);
    let peaks = some.chain(all).collect::<Vec<u32>>();
    let mut noise = Noise(0x7fff);
    for card in Device::present() {
        let context = NativeContext::open(card).unwrap();
        let mut runner = DispatchRunner::open_unprobed_on(context).unwrap();
        let bytes = ROWS / TILE_ROWS * CodeWidth::Int16.tile_bytes(COLUMNS);
        let mut source = runner.allocate_device((ROWS * COLUMNS * 4) as u64).unwrap();
        let tiles = runner.allocate_device(bytes as u64).unwrap();
        for peaks in peaks.chunks(BLOCKS) {
            let mut values = vec![0_f32; ROWS * COLUMNS];
            for (block, &peak) in values.chunks_mut(32).zip(peaks) {
                let size = f32::from_bits(peak);
                let word = noise.next();
                for (at, value) in block.iter_mut().enumerate() {
                    let part = (word >> (at % 32)) as u16 ^ (at as u16).wrapping_mul(7919);
                    *value = size * (f32::from(part) / 32768. - 1.);
                }
                let sign = (word as u32 & 32) << 26;
                block[word as usize % 32] = f32::from_bits(peak | sign);
            }
            source.write_f32(0, &values).unwrap();
            let rows = SourceRows {
                address: source.va(),
                stride: COLUMNS,
                list: None,
                slots: ROWS,
            };
            let to = TokenTiles {
                address: tiles.va(),
                columns: COLUMNS,
                width: CodeWidth::Int16,
            };
            runner.submit(&[quantized(&rows, to).unwrap()]).unwrap();
            let got = read(&mut runner, &tiles, bytes);
            assert_tiled("every magnitude", &got, &values, COLUMNS, CodeWidth::Int16);
        }
        println!("{card:?}: {} magnitudes", peaks.len());
    }
}
