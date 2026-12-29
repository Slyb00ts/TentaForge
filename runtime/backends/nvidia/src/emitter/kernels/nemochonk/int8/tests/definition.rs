// =============================================================================
// File: definition.rs
// Description: What an INT8 prompt product answers, written once over the file's bytes and FP32 activations.
// Example: let sum = answer(&groups(Int8Weights::Q6K, row), &blocks(token));
// =============================================================================

use super::super::{Int8Weights, int8_place};
use tenta_quant::block_int16::{Int16Block, int16_halves, quantize_block_int16};
use tenta_quant::{NumericRegistry, fp16_to_f32, packed_lanes};

/// Neighbouring columns under one scale, thirty-two of them or sixteen: their integer codes, the scale, and the minimum
/// that is taken off each, zero for the encodings that have none.
pub(super) type Group = (Vec<i32>, f32, f32);

/// The levels of `ggml-iq4-literal-codebook`.
const LITERAL: [i32; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// The encoding's lane table.
pub(super) fn table(weights: Int8Weights) -> Vec<u8> {
    let registry = NumericRegistry::with_standard_formats().unwrap();
    packed_lanes::compile(&registry, code(weights)).unwrap()
}

/// The weights' ggml number.
pub(super) fn code(weights: Int8Weights) -> u32 {
    (0..64)
        .find(|&code| Int8Weights::of(code) == Some(weights))
        .unwrap()
}

fn half(bytes: &[u8], at: usize) -> f32 {
    fp16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

fn bit(bytes: &[u8], at: usize) -> usize {
    usize::from(bytes[at / 8] >> (at % 8) & 1)
}

fn bits(bytes: &[u8], at: usize, count: usize) -> usize {
    (0..count).map(|i| bit(bytes, at + i) << i).sum()
}

/// The groups of a stored row in column order. `grid` is the end of the encoding's lane table.
pub(super) fn groups(weights: Int8Weights, row: &[u8], grid: &[u8]) -> Vec<Group> {
    let signed = |code: i32, negative: bool| if negative { -code } else { code };
    let level = |index: usize, i: usize| i32::from(grid[4 * index + i]);
    let wide = |index: usize, i: usize| i32::from(grid[8 * index + i % 8].cast_signed());
    // the eighth sign makes their number even
    let even = |seven: usize, i: usize| {
        (seven | (seven.count_ones() as usize % 2) << 7) >> (i % 8) & 1 == 1
    };
    // the codes of a unit in groups of `n`, each under its scale
    let whole = |n: usize, code: &dyn Fn(usize) -> i32, scale: &dyn Fn(usize) -> f32| {
        (0..256 / n)
            .map(|g| ((n * g..n * g + n).map(code).collect(), scale(g), 0.))
            .collect::<Vec<Group>>()
    };
    let odd = |level: usize| (2 * level + 1) as f32;
    let unit = |unit: &[u8]| -> Vec<Group> {
        match weights {
            Int8Weights::Q8_0 => {
                let codes = unit[2..].iter().map(|&c| i32::from(c.cast_signed()));
                vec![(codes.collect(), half(unit, 0), 0.)]
            }
            Int8Weights::Mxfp4Columns | Int8Weights::Mxfp4Tiles | Int8Weights::Threads => {
                unreachable!("a matrix laid anew has no rows")
            }
            Int8Weights::Spans => {
                let code = |i: usize| i32::from(unit[int8_place(i)].cast_signed());
                let scale = |b: usize| {
                    let own: &[u8] = &unit[256 + b / 4 * 4..];
                    f32::from_le_bytes([own[0], own[1], own[2], own[3]])
                };
                whole(32, &code, &scale)
            }
            Int8Weights::Mxfp4 => {
                let code = |i: usize| {
                    let code = bits(&unit[1..], 8 * (i % 16) + 4 * (i / 16), 4);
                    signed([0, 1, 2, 3, 4, 6, 8, 12][code & 7], code & 8 != 0)
                };
                let scale = f64::from(unit[0]) - 128.;
                vec![((0..32).map(code).collect(), scale.exp2() as f32, 0.)]
            }
            Int8Weights::Q6K => {
                let code = |i: usize| {
                    let low = 8 * (i / 128 * 64 + i % 64) + 4 * (i % 128 / 64);
                    let top = 8 * (128 + i / 128 * 32 + i % 32) + 2 * (i % 128 / 32);
                    4 * (bits(unit, low, 4) + 16 * bits(unit, top, 2)) as i32 - 128
                };
                let scale =
                    |g: usize| f32::from(unit[192 + g].cast_signed()) * (half(unit, 208) / 4.);
                whole(16, &code, &scale)
            }
            Int8Weights::Q4K | Int8Weights::Q5K => {
                let five = weights == Int8Weights::Q5K;
                let code = |i: usize| {
                    let at = if five { 48 } else { 16 } + i / 64 * 32 + i % 32;
                    let low = bits(unit, 8 * at + 4 * (i % 64 / 32), 4);
                    let top = five && bit(&unit[16 + i % 32..], i / 32) == 1;
                    (low + 16 * usize::from(top)) as i32
                };
                // eight scales, then eight minimums: the last four of either have their low bits in the last four bytes
                let six = |b: usize, first: usize| match b {
                    0..4 => bits(&unit[first + b..], 0, 6),
                    _ => {
                        let low = bits(&unit[8 + b..], first - 4, 4);
                        low + 16 * bits(&unit[first + b - 4..], 6, 2)
                    }
                };
                let scale = |b: usize| six(b, 4) as f32 * half(unit, 0);
                let least = |b: usize| six(b, 8) as f32 * half(unit, 2);
                (0..8)
                    .map(|b| {
                        let codes = (32 * b..32 * b + 32).map(code).collect();
                        (codes, scale(b), least(b))
                    })
                    .collect()
            }
            Int8Weights::Iq4Xs => {
                let code =
                    |i: usize| LITERAL[bits(&unit[8 + i / 32 * 16 + i % 16..], i % 32 / 16 * 4, 4)];
                let level = |b: usize| bits(&unit[4..], 4 * b, 4) + 16 * bits(&unit[2..], 2 * b, 2);
                let scale = |b: usize| (level(b) as f32 - 32.) * half(unit, 0);
                whole(32, &code, &scale)
            }
            Int8Weights::Iq3S => {
                let code = |i: usize| {
                    let index = i / 4;
                    let index = usize::from(unit[2 + index]) + 256 * bit(&unit[66..], index);
                    signed(level(index, i % 4), bit(&unit[74..], i) == 1)
                };
                let scale = |b: usize| half(unit, 0) * odd(bits(&unit[106..], 4 * b, 4));
                whole(32, &code, &scale)
            }
            Int8Weights::Iq3Xxs => {
                let code = |i: usize| {
                    let seven = bits(&unit[66 + i / 32 * 4..], i % 32 / 8 * 7, 7);
                    signed(level(usize::from(unit[2 + i / 4]), i % 4), even(seven, i))
                };
                let scale = |b: usize| half(unit, 0) / 4. * odd(bits(&unit[66 + 4 * b..], 28, 4));
                whole(32, &code, &scale)
            }
            Int8Weights::Iq2Xxs => {
                let code = |i: usize| {
                    let block = &unit[2 + i / 32 * 8..];
                    let eight = i % 32 / 8;
                    let seven = bits(&block[4..], 7 * eight, 7);
                    signed(wide(usize::from(block[eight]), i), even(seven, i))
                };
                let scale = |b: usize| half(unit, 0) / 8. * odd(bits(&unit[6 + 8 * b..], 28, 4));
                whole(32, &code, &scale)
            }
            Int8Weights::Iq2Xs => {
                let code = |i: usize| {
                    let both = &unit[2 + i / 8 * 2..];
                    signed(wide(bits(both, 0, 9), i), even(bits(both, 9, 7), i))
                };
                let scale = |g: usize| half(unit, 0) / 8. * odd(bits(&unit[66..], 4 * g, 4));
                whole(16, &code, &scale)
            }
            Int8Weights::Iq2S => {
                let code = |i: usize| {
                    let index =
                        usize::from(unit[2 + i / 8]) + 256 * bits(&unit[66..], i / 8 * 2, 2);
                    signed(wide(index, i), bit(&unit[34..], i) == 1)
                };
                let scale = |g: usize| half(unit, 0) / 8. * odd(bits(&unit[74..], 4 * g, 4));
                whole(16, &code, &scale)
            }
            Int8Weights::Iq1S => {
                let tops = |b: usize| &unit[34 + 2 * b..];
                let code = |i: usize| {
                    let top = bits(tops(i / 32), i % 32 / 8 * 3, 3);
                    let moved = if bit(tops(i / 32), 15) == 1 { -1 } else { 1 };
                    8 * wide(usize::from(unit[2 + i / 8]) + 256 * top, i) + moved
                };
                let scale = |b: usize| half(unit, 0) / 8. * odd(bits(tops(b), 12, 3));
                whole(32, &code, &scale)
            }
        }
    };
    let bytes = match weights {
        Int8Weights::Q8_0 => 34,
        Int8Weights::Mxfp4 => 17,
        _ => weights.unit()[1] as usize,
    };
    row.chunks_exact(bytes).flat_map(unit).collect()
}

/// A row's blocks of 32 activations: each one's codes and its scale, which the four blocks of a span share.
pub(super) fn blocks(row: &[f32]) -> Vec<([i32; 32], f32)> {
    let span = |values: &[f32; 128]| {
        let most = values.iter().fold(0f32, |most, v| most.max(v.abs()));
        if values.iter().any(|v| !v.is_finite()) {
            return [([0; 32], f32::NAN); 4];
        }
        if most < 2f32.powi(-100) {
            return [([0; 32], 0.); 4];
        }
        let by = f64::from(127. / most);
        let code = |v: f32| (f64::from(v) * by).round_ties_even() as i32;
        let blocks = values.as_chunks::<32>().0;
        std::array::from_fn(|b| (blocks[b].map(code), most / 127.))
    };
    let (spans, rest) = row.as_chunks::<128>();
    assert!(rest.is_empty(), "a row is whole spans");
    spans.iter().flat_map(span).collect()
}

/// A `Q8_0` matrix of `columns` in the order that the lanes of a warp take it.
pub(super) fn threaded(bank: &[u8], columns: usize) -> Vec<u8> {
    let stride = columns / 32 * 34;
    let mut bytes = Vec::with_capacity(bank.len());
    for rows in bank.chunks_exact(16 * stride) {
        for stage in 0..columns / 128 {
            let block = |row: usize, b: usize| &rows[row * stride + (4 * stage + b) * 34..][..34];
            for (b, lane) in (0..4).flat_map(|b| (0..32).map(move |lane| (b, lane))) {
                let (g, t) = (lane / 4, lane % 4);
                for (at, row) in [4 * t, 4 * t + 2]
                    .into_iter()
                    .flat_map(|at| [(at, g), (at, g + 8)])
                {
                    let codes = &block(row, b)[2..];
                    bytes.extend([codes[at], codes[at + 16], codes[at + 1], codes[at + 17]]);
                }
            }
            for (g, b) in (0..8).flat_map(|g| (0..4).map(move |b| (g, b))) {
                for row in [g, g + 8] {
                    bytes.extend(&block(row, b)[..2]);
                }
            }
        }
    }
    bytes
}

/// The copy of a `Q8_0` matrix of `columns` with one scale for 128 of them.
pub(super) fn spanned(bank: &[u8], columns: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    for row in bank.chunks_exact(columns / 32 * 34) {
        let groups = groups(Int8Weights::Q8_0, row, &[]);
        let values: Vec<f32> = groups
            .iter()
            .flat_map(|(codes, scale, _)| codes.iter().map(move |&code| code as f32 * scale))
            .collect();
        for unit in blocks(&values).as_chunks::<8>().0 {
            let mut own = [0; 272];
            for (i, code) in unit.iter().flat_map(|block| block.0).enumerate() {
                own[int8_place(i)] = (code as i8).cast_unsigned();
            }
            own[256..260].copy_from_slice(&unit[0].1.to_le_bytes());
            own[260..264].copy_from_slice(&unit[4].1.to_le_bytes());
            bytes.extend(own);
        }
    }
    bytes
}

/// FP32 rows of `columns` as rows of codes.
pub(in crate::emitter::kernels::nemochonk) fn coded(rows: &[f32], columns: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    for row in rows.chunks_exact(columns) {
        let blocks = blocks(row);
        let at = bytes.len();
        bytes.resize(at + columns, 0);
        for (i, code) in blocks.iter().flat_map(|block| block.0).enumerate() {
            bytes[at + int8_place(i)] = (code as i8).cast_unsigned();
        }
        bytes.extend(blocks.iter().flat_map(|block| block.1.to_le_bytes()));
    }
    bytes
}

/// A row's answer over a token: the exact integer dot of every group, in column order, and behind it what the exact sum
/// of the token's codes takes off for the group's minimum. The four groups of a `Q8_0` or an MXFP4 span
/// join first.
pub(super) fn answer(weights: Int8Weights, row: &[Group], token: &[([i32; 32], f32)]) -> f32 {
    /// What the matrix unit adds to an integer, so that its bits are those of a float.
    const ADDEND: f32 = 12_582_912.;
    if weights == Int8Weights::Spans {
        let spans = row.as_chunks::<4>().0.iter().zip(token.as_chunks::<4>().0);
        return spans.fold(0., |sum, (row, token)| {
            let dot =
                |b: usize| -> i32 { row[b].0.iter().zip(token[b].0).map(|(w, x)| w * x).sum() };
            let whole: i32 = (0..4).map(dot).sum();
            (whole as f32 * row[0].1).mul_add(token[0].1, sum)
        });
    }
    if weights.stage_is_a_span() {
        let spans = row.as_chunks::<4>().0.iter().zip(token.as_chunks::<4>().0);
        return spans.fold(0., |sum, (row, token)| {
            let number = |b: usize| {
                let dot: i32 = row[b].0.iter().zip(token[b].0).map(|(w, x)| w * x).sum();
                ADDEND + dot as f32
            };
            let scale = |b: usize| row[b].1;
            let first = number(0) * scale(0);
            let joined = (1..4).fold(first, |sum, b| number(b).mul_add(scale(b), sum));
            let count = scale(0) + scale(1) + scale(2) + scale(3);
            count.mul_add(-ADDEND, joined).mul_add(token[0].1, sum)
        });
    }
    let mut column = 0;
    row.iter().fold(0f32, |sum, (codes, w, least)| {
        let (x, d) = &token[column / 32];
        let dot: i32 = codes
            .iter()
            .zip(&x[column % 32..])
            .map(|(w, x)| w * x)
            .sum();
        let all: i32 = x[column % 32..][..codes.len()].iter().sum();
        column += codes.len();
        let sum = (dot as f32).mul_add(w * d, sum);
        if *least == 0. {
            return sum;
        }
        (all as f32 * d).mul_add(-least, sum)
    })
}

/// The blocks of a stored row as the shared definition of sixteen-bit codes reads them. A `Q6_K` code is four times the
/// file's under a quarter of its factor.
pub(super) fn int16_blocks(weights: Int8Weights, row: &[u8], grid: &[u8]) -> Vec<Int16Block> {
    let groups = groups(weights, row, grid);
    let size = weights.unit()[1] as usize;
    let least = matches!(weights, Int8Weights::Q5K | Int8Weights::Q4K);
    let block = |(b, groups): (usize, &[Group])| {
        let unit = &row[b / 8 * size..];
        let level = |g: usize| (unit[g + b % 8] >> 4 << 1 | 1, unit[g + b % 8] << 1 & 31 | 1);
        // the integer scales of the halves and what both are multiples of
        let (own, scale) = match weights {
            Int8Weights::Q6K => {
                let own = [0, 1].map(|half| unit[192 + b % 8 * 2 + half].cast_signed());
                (own, half(unit, 208) / 4.)
            }
            Int8Weights::Iq2S | Int8Weights::Iq2Xs => {
                let at = if weights == Int8Weights::Iq2S { 74 } else { 66 };
                let (last, first) = level(at);
                ([first, last].map(u8::cast_signed), half(unit, 0) / 8.)
            }
            _ => ([1; 2], groups[0].1),
        };
        let codes: Vec<_> = groups.iter().flat_map(|group| &group.0).collect();
        Int16Block {
            codes: std::array::from_fn(|i| i8::try_from(*codes[i]).unwrap()),
            groups: own,
            scale,
            minimum: least.then_some(groups[0].2),
        }
    };
    let wide = 32 / groups[0].0.len();
    groups.chunks_exact(wide).enumerate().map(block).collect()
}

/// A row's blocks of sixteen-bit codes, each with its scale.
pub(super) fn int16_codes(row: &[f32]) -> Vec<([i16; 32], f32)> {
    row.as_chunks::<32>()
        .0
        .iter()
        .map(quantize_block_int16)
        .collect()
}

/// FP32 rows of `columns` as pairs of rows of codes, the low halves' first. The scales of the high ones, which no program
/// may read, are no number.
pub(super) fn int16_coded(rows: &[f32], columns: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    for row in rows.chunks_exact(columns) {
        let blocks = int16_codes(row);
        for half in [1, 0] {
            let at = bytes.len();
            bytes.resize(at + columns, 0);
            for (i, code) in blocks.iter().flat_map(|block| block.0).enumerate() {
                bytes[at + int8_place(i)] = int16_halves(code)[half].cast_unsigned();
            }
            let scale = |own: f32| if half == 1 { own } else { f32::NAN };
            bytes.extend(blocks.iter().flat_map(|block| scale(block.1).to_le_bytes()));
        }
    }
    bytes
}

/// A row's answer over a token of sixteen-bit codes.
pub(super) fn int16_answer(row: &[Int16Block], token: &[([i16; 32], f32)]) -> f32 {
    let steps = row.iter().zip(token);
    steps.fold(0., |sum, (block, (codes, scale))| {
        block.step(codes, *scale, sum)
    })
}
